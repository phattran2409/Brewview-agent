from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Agent's own database. Never the Brewview core database.
    database_url: str = "postgresql+asyncpg://brewview_agent:brewview_agent@localhost:5434/brewview_agent"

    core_base_url: str = "http://localhost:8000"
    core_auth_check_path: str = "/api/auth/me"
    core_timeout_seconds: float = 10.0

    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_temperature: float = 0.3
    llm_timeout_seconds: float = 60.0

    # Embeddings for semantic ("vibe") search. Empty base URL / key reuse the LLM ones (same Gemini key).
    # The vector size is fixed at 768 by migration 0004 (app.db.types.VECTOR_DIMENSIONS).
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    embedding_batch_size: int = 50
    embedding_batch_delay_seconds: float = 35.0  # Gemini free tier: 100 texts/minute, each text counts
    rag_sync_max_cafes: int = 5000

    agent_max_steps: int = 6
    agent_history_messages: int = 12
    chat_rate_limit_per_minute: int = 10
    # Copilot and admin AI tasks (one model call each, or a short tool loop for analytics).
    task_rate_limit_per_minute: int = 20
    moderation_score_batch_max: int = 20
    auth_cache_seconds: int = 60

    # When set, every request must carry X-Agent-Service-Key (Core gateway mode).
    agent_service_key: str = ""
    cors_origins: list[str] = []


@lru_cache
def get_settings() -> Settings:
    return Settings()
