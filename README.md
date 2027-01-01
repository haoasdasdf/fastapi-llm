# fastapi-llm
local language model in FastAPI

Local backend for the Django chatbot: FastAPI accepts a Django-issued session ID,
Redis stores the conversation context, and Ollama generates a response.

## Debian gateway deployment (Docker Compose)

The gateway uses a single `compose.yml` for FastAPI and Redis together.
Existing cloudflared and Nginx remain independent infrastructure projects. The tunnel connects
directly to FastAPI on the existing `web_web` Docker network; Nginx is not
involved. Redis uses a separate private backend network. Neither service
publishes host ports.

On the Debian gateway, create a private `.env` if needed:

```sh
test -e .env || (umask 077; cp .env.example .env)
```

Set the following in `.env`:

- `CHAT_BACKEND_API_TOKEN`: same private token as Django.
- `OLLAMA_BASE_URL`: the reachable Mac API, e.g. `http://192.168.1.138:11434`.
- `OLLAMA_MODEL`: the installed model, currently `gemma4:jpq6`.

Compose overrides `REDIS_URL` to `redis://redis:6379/0` for FastAPI.
The existing cloudflared connector stays on `web_web`; its tunnel credentials
remain in its own project, not here. Restrict the Mac's Ollama listener to the
gateway using a suitable firewall or authenticated proxy before enabling LAN
access; Ollama's local API is not authenticated. Never route Ollama or Redis
directly through Cloudflare Tunnel.

Configure a Cloudflare Access service-token policy for the public hostname,
then set the tunnel's published application route to `http://fastapi:8001`.
Set Django `CHAT_BACKEND_URL` to `https://<your-hostname>/chat`. Keep both the
Access service credentials and the existing FastAPI Bearer token in Django.
No Nginx changes or new cloudflared container are required.

```sh
docker compose config --quiet
docker compose up -d --build
docker compose ps
docker compose exec redis redis-cli ping
```

`/health` reports unavailable when Ollama is offline; the containers do not
require Ollama to start. The named Redis volume on the gateway is separate
from the former Mac development volume; existing conversations are not
migrated or deleted. Use `docker compose stop` to stop without
deleting data or affecting cloudflared.

## API contract

`POST /chat` takes a UUID v4 issued by Django, a user message, and an optional, nullable `new_chat` boolean. Send an
`Authorization: Bearer <CHAT_BACKEND_API_TOKEN>` header.

```json
{"session_id":"47f419d8-22d2-4820-9c31-042c5cecd125","message":"Hello","new_chat":true}
```

Successful response: `200 {"answer":"..."}`.
The backend returns 410 if Redis context has expired, 401 for invalid or missing
authentication, 422 for invalid requests, 409 for a concurrent request in the
same conversation, 503 when busy or Redis is unavailable, 502 for upstream
failure, and 504 for an Ollama timeout. `GET /health` checks Redis and Ollama.

## Context management

Django sets `new_chat=true` only when it generates a new conversation UUID. A new
ID with `new_chat=true` starts a conversation; an already active ID marked new
returns 409 to avoid resetting its history. With `new_chat=false`, `null` or omitted, Redis must
have the context, otherwise FastAPI returns 410. Redis uses
`chatbot:history:<id>` with a sliding TTL (default 24 hours). No persistent seen
marker is needed anymore; legacy seen-marker keys are ignored and not deleted.
Redis persists context using AOF. Expired data can remain in persistence files
until compaction; expiry is not guaranteed secure erasure.

The model receives recent complete turns and the new message, subject to
configurable history limits. Ollama's token window also limits the prompt;
character limits are approximate rather than exact token counts. Inference is
limited to one request at a time in the single default Uvicorn worker.

## Local development and tests (optional)

For local Python development or automated tests on the Mac, install the
requirements in a virtual environment. Use a temporary standalone Redis
container rather than a second Compose configuration. This uses no existing
Redis volume; port 6379 must be free.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
colima start
docker run --rm -d --name fastapi-llm-test-redis -p 127.0.0.1:6379:6379 redis:8-alpine
docker exec fastapi-llm-test-redis redis-cli ping
python -m pytest
docker stop fastapi-llm-test-redis
```

Tests use real Redis with temporary key prefixes and simulate Ollama. No LLM
is required. For manual local development, keep the temporary Redis running,
use a private `.env` with the local Ollama and Redis URLs, and run
`uvicorn main:app --reload --host 127.0.0.1 --port 8001`. Point Django to
`http://127.0.0.1:8001/chat` and stop the test container when finished.
Never commit `.env`.

## CI and manual deployment

GitHub Actions runs on pushes to `main`. It starts a temporary Redis service,
installs Python dependencies, prints pytest's expected and actual results,
and builds the FastAPI Docker image. Ollama is mocked in the tests, so the
Mac does not need to be online. Only a successful run can fast-forward the
`prod` branch to the tested commit, and outdated runs skip promotion. The
workflow never force-pushes or deploys to the gateway. Keep `prod` dedicated
to tested releases; a divergent branch or restrictive branch protection
must be resolved before promotion can succeed.

After CI succeeds, manually update a dedicated Debian checkout on `prod`:

```sh
git pull --ff-only origin prod
docker compose up -d --build
docker compose ps
```

Keep `.env` on the gateway, outside Git. Check the actual FastAPI-to-Ollama
connection and Redis session behavior before considering deployment complete.

## System prompt

Set `OLLAMA_SYSTEM_PROMPT` in `.env` to control the chatbot's behavior and answer
length. The system message is prepended to every Ollama request (including new
sessions and follow-ups), since Ollama is stateless. It is not stored in Redis
conversation history. An empty setting disables the ordinary system prompt; RAG still adds its
reference-data instructions when enabled. Restart
FastAPI after editing `.env`.

## Optional RAG (PostgreSQL + pgvector)

The existing Django request/response and Redis TTL stay unchanged. Missing or
blank `RAG_DATABASE_URL` disables RAG (no PostgreSQL connection or embedding
request). A configured but unavailable knowledge store returns 503 rather than
silently skipping retrieval. Set `EMBEDDING_MODEL=qwen3-embedding:0.6b` (1024
dimensions). Use the same model and version for ingestion and query; re-index
when changing models. `RAG_TOP_K=3`, `RAG_MIN_SCORE=0.45` (tune against your
test questions), `RAG_MAX_CONTEXT_CHARS=1000` and `RAG_TIMEOUT=8` control
retrieval. The total latency includes retrieval plus generation; verify within
Django/Heroku timeouts before enabling hosted RAG.

**Only import material approved for public chatbot users.** There is no
document-level user authorization yet; do not import internal email or customer
records. No upload or management HTTP endpoint is exposed. Retrieved document
text is treated as untrusted reference data, not stored in Redis dialogue.
Model/firmware metadata is retained and exact filter support is available in
`RagRepository.search`; automatically determining the right product/firmware
from conversations is a future step. Similarity alone is not proof of relevance.
Citations are prompted, not independently guaranteed by the model.

### Enable only when ready (gateway)

1. On the Mac, run `ollama pull qwen3-embedding:0.6b` (no change to Gemma).
2. In the gateway private .env, set a strong `RAG_POSTGRES_PASSWORD` and
   `RAG_DATABASE_URL=postgresql://rag:<URL-encoded-password>@postgres:5432/rag`.
   Keep both secret. For an external PostgreSQL server instead, set its URL and
   skip the local database container. Use a restricted runtime role in production.
3. Initialize the optional service and schema:

```sh
docker compose --profile rag up -d --wait postgres
docker compose --profile rag build fastapi
docker compose --profile rag run --rm --no-deps fastapi python -m scripts.ingest init
```

4. Import a **public** text/Markdown/text PDF from a host directory mounted
   read-only for the one-off process (read access for container user required):

```sh
docker compose --profile rag run --rm --no-deps -v "$PWD/import:/import:ro" fastapi \
  python -m scripts.ingest add /import/manual.pdf --public --source manual-v2.pdf \
  --product LAB-AP1 --firmware 2.x
docker compose --profile rag up -d --build fastapi
```

PostgreSQL is private within the backend network, with persistent `rag-data`
volume. If you want to disable retrieval later, clear the URL and recreate
FastAPI; do not delete the database volume. The import CLI also works locally
using the local PostgreSQL URL and `.venv/bin/python -m scripts.ingest`. Scanned
PDFs require OCR first. For updated documents use the same stable source ID and
explicit `--replace`; replacement is atomic. The CLI refuses duplicate source IDs
by default. Never commit private documents or database credentials.

### Verification

Synthetic documents in `tests/fixtures/rag` are fictional, not real device
specifications. Tests use Redis and a disposable pgvector database with mocked
Ollama embeddings and answers. Set `TEST_RAG_DATABASE_URL` to the disposable test
database (not production), then run pytest. CI provides both databases
automatically.
