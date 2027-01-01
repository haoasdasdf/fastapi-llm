from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent / '.env',
        extra='ignore',
        hide_input_in_errors=True,
    )

    chat_backend_api_token: SecretStr = Field(min_length=32)
    redis_url: str = 'redis://127.0.0.1:6379/0'
    redis_key_prefix: str = 'chatbot'
    session_ttl_seconds: int = Field(default=86400, ge=1)
    max_history_turns: int = Field(default=8, ge=1, le=50)
    max_history_chars: int = Field(default=2800, ge=100)
    max_message_chars: int = Field(default=1000, ge=1, le=10000)

    ollama_base_url: str = 'http://127.0.0.1:11434'
    ollama_model: str = 'gemma4:e4b'
    ollama_timeout: float = Field(default=20, gt=0, le=120)
    ollama_num_ctx: int = Field(default=4096, ge=512)
    ollama_num_predict: int = Field(default=256, ge=1)
    ollama_keep_alive: str = '5m'
    ollama_temperature: float = Field(default=0.3, ge=0, le=2)
    ollama_system_prompt: str = "You are a helpful chatbot. Answer in the user's language. Be concise and direct. Give the answer first, use at most 2–4 short sentences or brief bullet points, and avoid unnecessary detail unless asked."

    # Empty URL disables RAG entirely.
    rag_database_url: SecretStr | None = None
    embedding_model: str = 'qwen3-embedding:0.6b'
    rag_top_k: int = Field(default=3, ge=1, le=10)
    rag_min_score: float = Field(default=0.45, ge=0, le=1)
    rag_max_context_chars: int = Field(default=1000, ge=100, le=6000)
    rag_timeout: float = Field(default=8, gt=0, le=60)
    embedding_keep_alive: str = '5m'

    @field_validator('rag_database_url', mode='before')
    @classmethod
    def normalize_rag_url(cls, value):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            if not value.startswith(('postgresql://', 'postgres://')):
                raise ValueError('RAG_DATABASE_URL must be a PostgreSQL connection URL')
        return value
