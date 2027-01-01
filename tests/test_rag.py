"""Mock Ollama and real isolated PostgreSQL/Redis tests."""
import json
import os
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
import pytest

from config import Settings
from main import create_app
from rag_service import RagRepository, RagService, Chunk, vector_literal
from scripts.ingest import split_text, extract

TOKEN = 'test-token-not-a-real-secret-1234567890'
HEADERS = {'Authorization': f'Bearer {TOKEN}'}
MODEL = 'qwen3-embedding:0.6b'
FIXTURES = Path(__file__).parent / 'fixtures' / 'rag'


def expect(label, actual, expected):
    print(f'\n  {label}\n    Expected: {expected!r}\n    Result:   {actual!r}')
    assert actual == expected, label


def vector(axis):
    v = [0.0] * 1024
    v[axis] = 1.0
    return v


@pytest.mark.parametrize('value', [None, '', '   '])
def test_rag_disabled(value):
    settings = Settings(_env_file=None, chat_backend_api_token=TOKEN, rag_database_url=value)
    expect('No URL means RAG off', settings.rag_database_url, None)


def test_invalid_url():
    with pytest.raises(ValueError):
        Settings(_env_file=None, chat_backend_api_token=TOKEN, rag_database_url='http://not-postgres')
    expect('Non-PostgreSQL URL rejected', True, True)


def test_ingest_text_and_bounds():
    text = extract(FIXTURES / 'LAB-AP1-fw2.md')[0][1]
    expect('Read synthetic Markdown', 'blue' in text, True)
    chunks = list(split_text('あ' * 1500))
    expect('Chunk size limit', max(map(len, chunks)), 600)
    expect('Chunk overlap', chunks[0][-80:], chunks[1][:80])
    with pytest.raises(ValueError):
        vector_literal([0.0] * 1024)
    expect('Zero vector rejected', True, True)


def test_context_limit():
    settings = Settings(_env_file=None, chat_backend_api_token=TOKEN, rag_max_context_chars=100)
    service = RagService(None, None, settings)
    result = json.loads(service.context([Chunk('a', 3, 'P1', '2.x', 'x'*200, 1.0)]))
    expect('Context bound', len(result[0]['text']), 100)
    expect('Source page preserved', result[0]['page'], 3)


@pytest.fixture
async def knowledge():
    url = os.getenv('TEST_RAG_DATABASE_URL')
    if not url:
        pytest.skip('TEST_RAG_DATABASE_URL must point to a disposable pgvector test database')
    repo = RagRepository(url)
    await repo.initialize()
    prefix = f'test-{uuid4()}-'
    sources = [prefix + name for name in ['LAB-AP1-fw1.md', 'LAB-AP1-fw2.md', 'LAB-AP2-fw2.md']]
    try:
        for index, (source, product, firmware, axis) in enumerate(zip(
            sources, ['LAB-AP1', 'LAB-AP1', 'LAB-AP2'], ['1.x', '2.x', '2.x'], [1, 0, 2], strict=True
        )):
            text = (FIXTURES / source[len(prefix):]).read_text().strip()
            await repo.ingest(source, product, firmware, MODEL, [(1, text, vector(axis))])
        yield repo, sources, url
    finally:
        async with await repo.connect() as conn:
            await conn.execute('DELETE FROM rag_documents WHERE source = ANY(%s)', (sources,))


async def test_exact_search_scope_and_replace(knowledge):
    repo, sources, _ = knowledge
    hits = await repo.search(vector(0), MODEL, 3, 0.45, product='LAB-AP1', firmware='2.x')
    expect('Correct model and firmware', [h.source for h in hits], [sources[1]])
    expect('Correct text', 'blue' in hits[0].text, True)
    expect('Unknown firmware no match', await repo.search(vector(0), MODEL, 3, 0.45, product='LAB-AP1', firmware='3.x'), [])
    expect('Do not mix models', await repo.search(vector(0), 'other-model', 3, 0.45), [])
    with pytest.raises(psycopg.errors.UniqueViolation):
        await repo.ingest(sources[1], 'LAB-AP1', '2.x', MODEL, [(1, 'duplicate', vector(0))])
    expect('Duplicate does not overwrite', 'blue' in (await repo.search(vector(0), MODEL, 3, 0.45))[0].text, True)
    await repo.ingest(sources[1], 'LAB-AP1', '2.x', MODEL, [(2, 'updated blue', vector(0))], replace=True)
    expect('Explicit replacement', (await repo.search(vector(0), MODEL, 3, 0.45))[0].page, 2)


@pytest.fixture
async def rag_api(knowledge):
    repo, sources, url = knowledge
    settings = Settings(_env_file=None, chat_backend_api_token=TOKEN,
                        rag_database_url=url, redis_url='redis://127.0.0.1:6379/0',
                        redis_key_prefix=f'chatbot-rag-test-{uuid4()}', session_ttl_seconds=60)
    calls = []
    async def mock(request):
        if request.url.path == '/api/version':
            return httpx.Response(200, json={'version': 'test'})
        payload = json.loads(request.content)
        calls.append((request.url.path, payload))
        if request.url.path == '/api/embed':
            axis = 3 if 'unrelated' in payload['input'][0] else 0
            return httpx.Response(200, json={'embeddings': [vector(axis)]})
        return httpx.Response(200, json={'message': {'content': '青です。' if 'blue' in payload['messages'][-1]['content'] else '資料では確認できません。'}})
    app = create_app(settings, httpx.MockTransport(mock))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            try:
                yield app, client, calls, sources
            finally:
                redis = app.state.store.redis
                keys = [key async for key in redis.scan_iter(f'{settings.redis_key_prefix}:*')]
                if keys:
                    await redis.delete(*keys)


async def test_rag_chat_and_session(rag_api):
    app, client, calls, sources = rag_api
    session_id = str(uuid4())
    question = 'LAB-AP1、ファームウェア 2.x の Wi-Fi の準備完了ランプは何色ですか？'
    expect('RAG health', (await client.get('/health')).status_code, 200)
    response = await client.post('/chat', json={'session_id': session_id, 'message': question, 'new_chat': True}, headers=HEADERS)
    expect('Existing API shape', response.json(), {'answer': '青です。'})
    expect('Embed then generate', [path for path, _ in calls], ['/api/embed', '/api/chat'])
    prompt = calls[1][1]['messages'][-1]['content']
    expect('Correct source supplied', sources[1] in prompt, True)
    expect('Wrong firmware excluded in mock similarity search', sources[0] not in prompt, True)
    expect('Only real dialogue in Redis', await app.state.store.load(session_id), [
        {'role': 'user', 'content': question}, {'role': 'assistant', 'content': '青です。'}])
    followup = await client.post('/chat', json={'session_id': session_id, 'message': 'その色は？'}, headers=HEADERS)
    expect('Follow-up status', followup.status_code, 200)
    expect('Previous user question used for search', question in calls[2][1]['input'][0], True)
    expect('TTL renewed', 0 < await app.state.store.redis.ttl(app.state.store.key(session_id, 'history')) <= 60, True)
    expired = await client.post('/chat', json={'session_id': str(uuid4()), 'message': 'expired'}, headers=HEADERS)
    expect('Expired before retrieval', expired.status_code, 410)
    expect('No extra Ollama calls', len(calls), 4)


async def test_rag_no_hits_and_failure(rag_api, monkeypatch):
    app, client, calls, _ = rag_api
    session_id = str(uuid4())
    response = await client.post('/chat', json={'session_id': session_id, 'message': 'unrelated', 'new_chat': True}, headers=HEADERS)
    expect('No hits handled', response.json(), {'answer': '資料では確認できません。'})
    expect('Empty reference list', 'records (JSON):\n[]' in calls[-1][1]['messages'][-1]['content'], True)

    async def broken(*args, **kwargs):
        raise psycopg.OperationalError('test')
    monkeypatch.setattr(app.state.rag.repository, 'search', broken)
    failed_id = str(uuid4())
    failed = await client.post('/chat', json={'session_id': failed_id, 'message': 'question', 'new_chat': True}, headers=HEADERS)
    expect('Configured RAG failure', failed.status_code, 503)
    expect('No history saved on failure', await app.state.store.redis.exists(app.state.store.key(failed_id, 'history')), 0)
    expect('No generation after retrieval fails', calls[-1][0], '/api/embed')
