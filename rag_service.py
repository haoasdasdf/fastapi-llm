"""Optional public knowledge retrieval. PostgreSQL owns knowledge; Redis owns chat."""
import asyncio
import json
import logging
import math
from dataclasses import dataclass

import httpx
import psycopg

from config import Settings
from ollama_client import OllamaClient


logger = logging.getLogger(__name__)


class RagUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int | None
    product: str
    firmware: str
    text: str
    score: float


def vector_literal(values: list[float]) -> str:
    if len(values) != 1024 or any(not math.isfinite(v) for v in values) or not any(values):
        raise ValueError('Expected a finite nonzero 1024-dimensional embedding')
    return json.dumps(values, allow_nan=False, separators=(',', ':'))


SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_documents (
    source TEXT PRIMARY KEY,
    product TEXT NOT NULL DEFAULT '',
    firmware TEXT NOT NULL DEFAULT '',
    embedding_model TEXT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS rag_chunks (
    source TEXT NOT NULL REFERENCES rag_documents(source) ON DELETE CASCADE,
    chunk_no INTEGER NOT NULL,
    page INTEGER,
    content TEXT NOT NULL,
    embedding vector(1024) NOT NULL,
    PRIMARY KEY (source, chunk_no)
);
"""


class RagRepository:
    def __init__(self, url: str):
        self.url = url

    async def connect(self):
        return await psycopg.AsyncConnection.connect(
            self.url, connect_timeout=3,
            options='-c statement_timeout=5000',
        )

    async def initialize(self):
        # Run only via explicit admin CLI, not on an API request.
        async with await self.connect() as conn:
            await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
            await conn.execute(SCHEMA)

    async def check(self):
        async with await self.connect() as conn:
            await conn.execute('SELECT d.embedding_model, c.embedding FROM rag_documents d JOIN rag_chunks c USING (source) LIMIT 0')

    async def ingest(self, source, product, firmware, model, chunks, *, replace=False):
        # One transaction; never leave a partially indexed document.
        async with await self.connect() as conn:
            if replace:
                await conn.execute('DELETE FROM rag_documents WHERE source = %s', (source,))
            await conn.execute(
                'INSERT INTO rag_documents (source, product, firmware, embedding_model) VALUES (%s, %s, %s, %s)',
                (source, product, firmware, model),
            )
            async with conn.cursor() as cursor:
                await cursor.executemany(
                    'INSERT INTO rag_chunks (source, chunk_no, page, content, embedding) VALUES (%s, %s, %s, %s, %s::vector)',
                    [(source, i, page, text, vector_literal(vector)) for i, (page, text, vector) in enumerate(chunks)],
                )

    async def search(self, vector, model, top_k, min_score, *, product=None, firmware=None):
        # Explicit metadata filters; exact cosine search for the initial corpus.
        literal = vector_literal(vector)
        sql = """
            SELECT d.source, c.page, d.product, d.firmware, c.content,
                   1 - (c.embedding <=> %s::vector) AS score
            FROM rag_chunks c JOIN rag_documents d USING (source)
            WHERE d.embedding_model = %s
        """
        params = [literal, model]
        if product is not None:
            sql += ' AND d.product = %s'
            params.append(product)
        if firmware is not None:
            sql += ' AND d.firmware = %s'
            params.append(firmware)
        sql += ' AND 1 - (c.embedding <=> %s::vector) >= %s ORDER BY c.embedding <=> %s::vector, d.source, c.chunk_no LIMIT %s'
        params.extend([literal, min_score, literal, top_k])
        async with await self.connect() as conn:
            cursor = await conn.execute(sql, params)
            return [Chunk(*row) for row in await cursor.fetchall()]


class RagService:
    def __init__(self, repository: RagRepository, ollama: OllamaClient, settings: Settings):
        self.repository = repository
        self.ollama = ollama
        self.settings = settings

    async def check(self):
        try:
            async with asyncio.timeout(self.settings.rag_timeout):
                await self.repository.check()
        except (psycopg.Error, TimeoutError, ValueError) as exc:
            logger.warning("RAG health check failed: %s", type(exc).__name__)
            raise RagUnavailable from None

    async def retrieve(self, messages):
        # Include the previous user question for short follow-ups; do not
        # search using the prior assistant's possibly unsupported claims.
        prior = [m['content'] for m in messages[:-1] if m['role'] == 'user']
        query = messages[-1]['content']
        if prior:
            query = prior[-1][:500] + '\nFollow-up: ' + query
        if self.settings.embedding_model.startswith('qwen3-embedding'):
            query = 'Instruct: Retrieve relevant document passages that answer the question.\nQuery: ' + query
        try:
            async with asyncio.timeout(self.settings.rag_timeout):
                vectors = await self.ollama.embed([query])
                return await self.repository.search(
                    vectors[0], self.settings.embedding_model, self.settings.rag_top_k,
                    self.settings.rag_min_score,
                )
        except (psycopg.Error, httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError, IndexError) as exc:
            logger.warning("RAG retrieval failed: %s", type(exc).__name__)
            raise RagUnavailable from None

    def context(self, hits):
        # Limit retrieved text (metadata and JSON overhead are additional).
        remaining = self.settings.rag_max_context_chars
        records = []
        for hit in hits:
            if remaining <= 0:
                break
            text = hit.text[:remaining]
            remaining -= len(text)
            records.append({'source': hit.source, 'page': hit.page,
                            'product': hit.product, 'firmware': hit.firmware, 'text': text})
        return json.dumps(records, ensure_ascii=False)
