import json

from redis.asyncio import Redis
from redis.exceptions import LockError

from config import Settings


class ExpiredSession(Exception):
    pass


class SessionConflict(Exception):
    pass


class SessionStore:
    def __init__(self, redis: Redis, settings: Settings):
        self.redis = redis
        self.settings = settings

    def key(self, session_id: str, kind: str) -> str:
        return f'{self.settings.redis_key_prefix}:{kind}:{session_id}'

    def lock(self, session_id: str):
        return self.redis.lock(
            self.key(session_id, 'lock'),
            timeout=max(60, self.settings.ollama_timeout + (self.settings.rag_timeout if self.settings.rag_database_url else 0) + 15),
            blocking=False,
        )

    async def load(self, session_id: str, *, new_chat: bool = False) -> list[dict[str, str]]:
        history = await self.redis.get(self.key(session_id, 'history'))
        if new_chat:
            if history is not None:
                raise SessionConflict
            return []
        if history is None:
            raise ExpiredSession
        return json.loads(history)

    def trim(self, history: list[dict[str, str]]) -> list[dict[str, str]]:
        # Keep complete user/assistant turns, newest first when trimming.
        history = history[-2 * self.settings.max_history_turns:]
        while len(history) > 2 and sum(len(m['content']) for m in history) > self.settings.max_history_chars:
            history = history[2:]
        return history

    async def save(self, session_id: str, history: list[dict[str, str]], lock) -> None:
        # Django's explicit new_chat flag removes the need for persistent seen markers.
        if not await lock.owned():
            raise LockError('Session lock lost')
        await self.redis.set(
            self.key(session_id, 'history'),
            json.dumps(self.trim(history), ensure_ascii=False),
            ex=self.settings.session_ttl_seconds,
        )
