import asyncio
import secrets
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, StrictBool, UUID4, field_validator
from redis.asyncio import Redis
from redis.exceptions import LockError, RedisError

from config import Settings
from ollama_client import OllamaClient
from rag_service import RagRepository, RagService, RagUnavailable
from session_store import ExpiredSession, SessionConflict, SessionStore


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    session_id: UUID4
    message: str
    new_chat: StrictBool | None = None

    @field_validator('message')
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError('Message must not be blank')
        return value


class ChatResponse(BaseModel):
    answer: str


bearer = HTTPBearer(auto_error=False)


def create_app(config: Settings | None = None, ollama_transport=None) -> FastAPI:
    settings = config or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        redis = Redis.from_url(settings.redis_url, decode_responses=True,
                               socket_connect_timeout=2, socket_timeout=2)
        async with httpx.AsyncClient(
            base_url=settings.ollama_base_url.rstrip('/'),
            timeout=settings.ollama_timeout,
            transport=ollama_transport,
        ) as http:
            app.state.store = SessionStore(redis, settings)
            app.state.ollama = OllamaClient(http, settings)
            app.state.inference = asyncio.Semaphore(1)
            app.state.rag = (
                RagService(RagRepository(settings.rag_database_url.get_secret_value()), app.state.ollama, settings)
                if settings.rag_database_url else None
            )
            try:
                yield
            finally:
                await redis.aclose()

    app = FastAPI(title='Local chatbot backend', lifespan=lifespan)

    def require_token(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if credentials is None or not secrets.compare_digest(
            credentials.credentials.encode(), settings.chat_backend_api_token.get_secret_value().encode()
        ):
            raise HTTPException(status_code=401, detail='Unauthorized', headers={'WWW-Authenticate': 'Bearer'})

    @app.get('/health')
    async def health(request: Request):
        try:
            await request.app.state.store.redis.ping()
            response = await request.app.state.ollama.client.get('/api/version', timeout=2)
            response.raise_for_status()
            if request.app.state.rag is not None:
                await request.app.state.rag.check()
        except (RedisError, httpx.HTTPError, RagUnavailable):
            raise HTTPException(status_code=503, detail='Backend unavailable') from None
        return {'status': 'ok'}

    @app.post('/chat', response_model=ChatResponse, dependencies=[Depends(require_token)])
    async def chat(body: ChatRequest, request: Request):
        if len(body.message) > settings.max_message_chars:
            raise HTTPException(status_code=422, detail='Message too long')
        session_id = str(body.session_id)
        store = request.app.state.store
        inference = request.app.state.inference
        try:
            async with store.lock(session_id) as lock:
                history = await store.load(session_id, new_chat=body.new_chat is True)
                user_message = {'role': 'user', 'content': body.message}
                messages = [*store.trim(history), user_message]
                try:
                    await asyncio.wait_for(inference.acquire(), timeout=0.5)
                except TimeoutError:
                    raise HTTPException(status_code=503, detail='LLM busy; please retry') from None
                try:
                    rag = request.app.state.rag
                    if rag is not None:
                        hits = await rag.retrieve(messages)
                        answer = await request.app.state.ollama.chat(messages, rag_context=rag.context(hits))
                    else:
                        answer = await request.app.state.ollama.chat(messages)
                except RagUnavailable:
                    raise HTTPException(status_code=503, detail='Knowledge store unavailable') from None
                except (TimeoutError, httpx.TimeoutException):
                    raise HTTPException(status_code=504, detail='LLM timeout') from None
                except (httpx.HTTPError, ValueError, KeyError, TypeError):
                    raise HTTPException(status_code=502, detail='Invalid or unavailable LLM response') from None
                finally:
                    inference.release()
                await store.save(session_id, [*messages, {'role': 'assistant', 'content': answer}], lock)
        except ExpiredSession:
            raise HTTPException(status_code=410, detail='Conversation expired') from None
        except SessionConflict:
            raise HTTPException(status_code=409, detail='Conversation ID already exists') from None
        except LockError:
            raise HTTPException(status_code=409, detail='Conversation busy; please retry') from None
        except RedisError:
            raise HTTPException(status_code=503, detail='Session store unavailable') from None
        return ChatResponse(answer=answer)

    return app


app = create_app()
