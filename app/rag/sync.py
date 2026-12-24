"""Full sync of public cafe data into the semantic index.

    uv run python -m app.rag.sync

Reads CORE_BASE_URL, DATABASE_URL and EMBEDDING_* (falling back to LLM_*) from .env. Only public Core endpoints
are read, so no token is needed. Safe to re-run: unchanged documents are not re-embedded. Run it after changing
data in Core (or on a schedule); the agent also re-checks each search hit with Core.
"""

import asyncio
import json
import sys

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import get_settings
from app.core_client import CoreClient
from app.llm import LlmRateLimited
from app.rag.embeddings import OpenAICompatibleEmbedder
from app.rag.service import RagService


def build_embedder(settings) -> OpenAICompatibleEmbedder:
    return OpenAICompatibleEmbedder(settings.embedding_base_url or settings.llm_base_url,
                                    settings.embedding_api_key or settings.llm_api_key,
                                    settings.embedding_model, settings.llm_timeout_seconds)


async def main() -> int:
    settings = get_settings()
    embedder = build_embedder(settings)
    if not embedder.enabled:
        print("EMBEDDING_MODEL is not set in .env (e.g. gemini-embedding-001).", file=sys.stderr)
        return 2
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    core = CoreClient(settings.core_base_url, settings.core_timeout_seconds)
    rag = RagService(embedder, async_sessionmaker(engine, expire_on_commit=False), engine.dialect.name,
                     settings.embedding_batch_size, settings.embedding_batch_delay_seconds, settings.rag_sync_max_cafes)
    try:
        print(json.dumps(await rag.sync(core), ensure_ascii=False, indent=2))
        return 0
    except LlmRateLimited:
        print("Embedding quota reached. Finished batches are saved; re-run later to continue.", file=sys.stderr)
        return 1
    finally:
        await core.aclose()
        await embedder.aclose()
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
