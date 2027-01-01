"""Operator-only import tool. All indexed documents are public-chat visible."""
import argparse
import asyncio
from pathlib import Path

import httpx
import psycopg

from config import Settings
from ollama_client import OllamaClient
from rag_service import RagRepository


def split_text(text: str, size=600, overlap=80):
    text = text.strip()
    if not 0 <= overlap < size:
        raise ValueError('Invalid chunk overlap')
    for start in range(0, len(text), size - overlap):
        chunk = text[start:start + size].strip()
        if chunk:
            yield chunk
        if start + size >= len(text):
            break


def extract(path: Path):
    if path.suffix.lower() in ('.txt', '.md'):
        return [(None, path.read_text(encoding='utf-8'))]
    if path.suffix.lower() == '.pdf':
        from pypdf import PdfReader
        return [(i, page.extract_text() or '') for i, page in enumerate(PdfReader(path).pages, 1)]
    raise ValueError('Supported files: .txt, .md, .pdf (text PDF, no OCR)')


async def run(args):
    settings = Settings()
    if not settings.rag_database_url:
        raise ValueError('Set RAG_DATABASE_URL first')
    repo = RagRepository(settings.rag_database_url.get_secret_value())
    if args.command == 'init':
        await repo.initialize()
        print('RAG database initialized')
        return
    if not args.public:
        raise ValueError('Only public/approved-for-public-chat data is allowed; use --public to confirm')
    source = args.source or args.file.name
    if len(source) > 200 or any(ord(c) < 32 for c in source):
        raise ValueError('Invalid source identifier')
    chunks = [(page, part) for page, text in extract(args.file) for part in split_text(text)]
    if not chunks:
        raise ValueError('No text found. Scanned PDF needs OCR first.')
    records = []
    async with httpx.AsyncClient(base_url=settings.ollama_base_url.rstrip('/'),
                                 timeout=settings.ollama_timeout) as http:
        ollama = OllamaClient(http, settings)
        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            vectors = await ollama.embed([text for _, text in batch])
            records.extend((page, text, vector) for (page, text), vector in zip(batch, vectors, strict=True))
    await repo.ingest(source, args.product, args.firmware, settings.embedding_model, records, replace=args.replace)
    print(f'Imported {len(records)} chunks from {source}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('init')
    ingest = sub.add_parser('add')
    ingest.add_argument('file', type=Path)
    ingest.add_argument('--public', action='store_true', help='Confirm this data may be returned to public chat users')
    ingest.add_argument('--source', help='Stable source ID, defaults to filename')
    ingest.add_argument('--product', default='')
    ingest.add_argument('--firmware', default='')
    ingest.add_argument('--replace', action='store_true', help='Replace only the named source atomically')
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except psycopg.errors.UniqueViolation:
        parser.exit(1, 'Source already exists; use --replace to replace that source.\n')
    except (psycopg.Error, httpx.HTTPError):
        parser.exit(1, 'Knowledge database or Ollama unavailable. Check private configuration.\n')
    except (ValueError, OSError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
