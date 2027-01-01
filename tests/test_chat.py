"""Integration tests: real local Redis, synthetic Ollama responses, no model load."""
import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from redis.asyncio import Redis

from config import Settings
from main import create_app

TEST_TOKEN = 'test-token-not-a-real-secret-1234567890'
HEADERS = {'Authorization': f'Bearer {TEST_TOKEN}'}


def expect(label, actual, expected):
    print(f'\n  {label}\n    Expected: {expected!r}\n    Result:   {actual!r}')
    assert actual == expected, label


@pytest.fixture
async def api():
    settings = Settings(
        _env_file=None,
        rag_database_url=None,
        chat_backend_api_token=TEST_TOKEN,
        redis_url='redis://127.0.0.1:6379/0',
        redis_key_prefix=f'chatbot-test-{uuid4()}',
        session_ttl_seconds=60,
        max_history_turns=2,
        max_message_chars=100,
        ollama_timeout=0.2,
        ollama_system_prompt='Be concise and helpful.',
    )
    calls = []

    async def ollama(request):
        if request.url.path == '/api/version':
            return httpx.Response(200, json={'version': 'test'})
        payload = json.loads(request.content)
        calls.append(payload)
        message = payload['messages'][-1]['content']
        if message == 'simulate error':
            return httpx.Response(500, json={'error': 'test failure'})
        if message == 'simulate invalid':
            return httpx.Response(200, json={'message': {'content': ''}})
        if message == 'simulate timeout':
            await asyncio.sleep(0.5)
        return httpx.Response(200, json={'message': {'content': f'Answer: {message}'}})

    app = create_app(settings, httpx.MockTransport(ollama))
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            try:
                yield client, app.state.store, calls, settings
            finally:
                # Delete only this individual test's temporary keys.
                keys = [key async for key in redis.scan_iter(f'{settings.redis_key_prefix}:*')]
                if keys:
                    await redis.delete(*keys)
                await redis.aclose()


async def send(client, session_id, message, headers=HEADERS, *, new_chat=True):
    return await client.post('/chat', json={'session_id': session_id, 'message': message, 'new_chat': new_chat}, headers=headers)


@pytest.mark.asyncio
async def test_health(api):
    client, _, _, _ = api
    response = await client.get('/health')
    expect('Health status', response.status_code, 200)
    expect('Health body', response.json(), {'status': 'ok'})


@pytest.mark.asyncio
async def test_new_and_follow_up(api):
    client, store, calls, settings = api
    session_id = str(uuid4())
    first = await send(client, session_id, 'Hello')
    expect('New chat status', first.status_code, 200)
    expect('Response shape', first.json(), {'answer': 'Answer: Hello'})
    expect('First Ollama messages', calls[0]['messages'], [{'role': 'system', 'content': settings.ollama_system_prompt},
        {'role': 'user', 'content': 'Hello'}])
    expect('Model selection', calls[0]['model'], settings.ollama_model)
    expect('Streaming disabled', calls[0]['stream'], False)
    second = await send(client, session_id, 'Follow-up', new_chat=False)
    expect('Follow-up HTTP status', second.status_code, 200)
    expect('Ollama receives system prompt and conversation history', calls[1]['messages'], [
        {'role': 'system', 'content': settings.ollama_system_prompt},
        {'role': 'user', 'content': 'Hello'},
        {'role': 'assistant', 'content': 'Answer: Hello'},
        {'role': 'user', 'content': 'Follow-up'},
    ])
    expect('Redis history length', len(await store.load(session_id)), 4)
    expect('System prompt stays out of Redis history', [m['role'] for m in await store.load(session_id)], ['user', 'assistant', 'user', 'assistant'])
    expect('No persistent marker required', await store.redis.exists(store.key(session_id, 'seen')), 0)
    expect('Context TTL refreshed', 0 < await store.redis.ttl(store.key(session_id, 'history')) <= 60, True)


@pytest.mark.asyncio
async def test_expired_session(api):
    client, store, calls, _ = api
    session_id = str(uuid4())
    expect('Initial chat status', (await send(client, session_id, 'Hello')).status_code, 200)
    # Expire only the history key, exactly as Redis does when its TTL ends.
    history_key = store.key(session_id, 'history')
    expect('Expiry scheduled', await store.redis.expire(history_key, 1), True)
    # Wait for actual Redis expiry within a bounded deadline, rather than
    # assuming exact wall-clock timing on a busy CI runner or VM.
    deadline = asyncio.get_running_loop().time() + 6
    while await store.redis.exists(history_key):
        if asyncio.get_running_loop().time() >= deadline:
            break
        await asyncio.sleep(0.1)
    expect('History key removed', await store.redis.exists(history_key), 0)
    expect('No persistent marker required', await store.redis.exists(store.key(session_id, 'seen')), 0)
    response = await send(client, session_id, 'Next', new_chat=False)
    expect('Expired session HTTP status', response.status_code, 410)
    expect('No additional LLM call', len(calls), 1)
    expect('New ID succeeds', (await send(client, str(uuid4()), 'New chat')).status_code, 200)


@pytest.mark.parametrize('headers', [{}, {'Authorization': 'Bearer incorrect'}], ids=['missing-token', 'wrong-token'])
@pytest.mark.asyncio
async def test_unauthorized(api, headers):
    client, _, calls, _ = api
    expect('Unauthorized status', (await send(client, str(uuid4()), 'Hello', headers)).status_code, 401)
    expect('LLM calls', calls, [])


@pytest.mark.parametrize('session_id, message', [
    ('not-a-uuid', 'Hello'), (str(uuid4()), '  '), (str(uuid4()), 'x' * 101),
], ids=['invalid-id', 'blank-message', 'long-message'])
@pytest.mark.asyncio
async def test_invalid_request(api, session_id, message):
    client, _, calls, _ = api
    expect('Validation status', (await send(client, session_id, message)).status_code, 422)
    expect('LLM calls', calls, [])


@pytest.mark.parametrize('message, expected', [('simulate error', 502), ('simulate invalid', 502), ('simulate timeout', 504)])
@pytest.mark.asyncio
async def test_ollama_failure(api, message, expected):
    client, store, _, _ = api
    session_id = str(uuid4())
    response = await send(client, session_id, message)
    expect('Upstream failure status', response.status_code, expected)
    expect('No history saved on error', await store.redis.exists(store.key(session_id, 'history')), 0)
    expect('No marker saved on error', await store.redis.exists(store.key(session_id, 'seen')), 0)


@pytest.mark.asyncio
async def test_history_isolated(api):
    client, _, calls, settings = api
    await send(client, str(uuid4()), 'First user')
    await send(client, str(uuid4()), 'Second user')
    expect('Independent context', calls[-1]['messages'], [{'role': 'system', 'content': settings.ollama_system_prompt},
        {'role': 'user', 'content': 'Second user'}])


@pytest.mark.asyncio
async def test_history_limit(api):
    client, store, _, _ = api
    session_id = str(uuid4())
    for index, message in enumerate(('one', 'two', 'three')):
        expect(f'Status for message {message}', (await send(client, session_id, message, new_chat=index == 0)).status_code, 200)
    expect('Only two most recent turns retained', await store.load(session_id), [
        {'role': 'user', 'content': 'two'}, {'role': 'assistant', 'content': 'Answer: two'},
        {'role': 'user', 'content': 'three'}, {'role': 'assistant', 'content': 'Answer: three'},
    ])


@pytest.mark.asyncio
async def test_concurrent_session_is_rejected(api):
    client, store, calls, _ = api
    session_id = str(uuid4())
    async with store.lock(session_id):
        expect('Concurrent same-session request', (await send(client, session_id, 'Hello')).status_code, 409)
        expect('No LLM call while locked', calls, [])


@pytest.mark.asyncio
async def test_unknown_followup_is_expired(api):
    client, store, calls, _ = api
    session_id = str(uuid4())
    response = await send(client, session_id, 'Hello', new_chat=False)
    expect('Missing context for follow-up', response.status_code, 410)
    expect('No LLM call', len(calls), 0)
    expect('No Redis history created', await store.redis.exists(store.key(session_id, 'history')), 0)


@pytest.mark.asyncio
async def test_duplicate_new_chat_does_not_overwrite_history(api):
    client, store, calls, _ = api
    session_id = str(uuid4())
    expect('Initial new chat', (await send(client, session_id, 'Hello')).status_code, 200)
    old_history = await store.load(session_id)
    duplicate = await send(client, session_id, 'Duplicate', new_chat=True)
    expect('Duplicate new_chat status', duplicate.status_code, 409)
    expect('Existing history preserved', await store.load(session_id), old_history)
    expect('No duplicate LLM call', len(calls), 1)


@pytest.mark.asyncio
async def test_new_chat_rejects_non_boolean(api):
    client, _, calls, _ = api
    response = await client.post('/chat', json={'session_id': str(uuid4()), 'message': 'Hello', 'new_chat': 'true'}, headers=HEADERS)
    expect('Invalid new_chat status', response.status_code, 422)
    expect('No LLM calls', calls, [])


@pytest.mark.parametrize('optional_flag', [{}, {'new_chat': None}], ids=['omitted', 'null'])
@pytest.mark.asyncio
async def test_optional_new_chat_is_followup(api, optional_flag):
    client, _, calls, _ = api
    session_id = str(uuid4())
    payload = {'session_id': session_id, 'message': 'Hello', **optional_flag}
    missing = await client.post('/chat', json=payload, headers=HEADERS)
    expect('Missing history returns expired', missing.status_code, 410)
    expect('No LLM calls before explicit new chat', calls, [])
    expect('Explicit new chat succeeds', (await send(client, session_id, 'First', new_chat=True)).status_code, 200)
    followup = await client.post('/chat', json=payload, headers=HEADERS)
    expect('Optional new_chat continues active session', followup.status_code, 200)
    expect('Second request includes prior messages', calls[-1]['messages'][-3:], [
        {'role': 'user', 'content': 'First'}, {'role': 'assistant', 'content': 'Answer: First'},
        {'role': 'user', 'content': 'Hello'},
    ])
