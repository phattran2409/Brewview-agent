from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.agent.analytics_tools import build_analytics_registry
from app.agent.tools import build_registry
from app.api.admin import router as admin_router
from app.api.chat import router as chat_router
from app.api.copilot import router as copilot_router
from app.auth import TokenVerifier
from app.config import Settings, get_settings
from app.core_client import CoreClient
from app.errors import install_error_handlers
from app.llm import ChatModel, OpenAICompatibleModel
from app.rag.embeddings import Embedder
from app.rag.service import RagService
from app.rag.sync import build_embedder
from app.rate_limit import SlidingWindowLimiter


def create_app(
    settings: Settings | None = None,
    model: ChatModel | None = None,
    core_transport: httpx.AsyncBaseTransport | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    core = CoreClient(settings.core_base_url, settings.core_timeout_seconds, transport=core_transport)
    model = model or OpenAICompatibleModel(settings.llm_base_url, settings.llm_api_key, settings.llm_model,
                                           settings.llm_temperature, settings.llm_timeout_seconds)
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    embedder = embedder or build_embedder(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await core.aclose()
        if hasattr(model, "aclose"):
            await model.aclose()
        if hasattr(embedder, "aclose"):
            await embedder.aclose()
        await engine.dispose()

    app = FastAPI(title="Brewview Agent", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.core = core
    app.state.model = model
    app.state.engine = engine
    app.state.sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    app.state.verifier = TokenVerifier(core, settings.core_auth_check_path, settings.auth_cache_seconds)
    app.state.limiter = SlidingWindowLimiter(settings.chat_rate_limit_per_minute)
    app.state.registry = build_registry()
    app.state.task_limiter = SlidingWindowLimiter(settings.task_rate_limit_per_minute)
    app.state.analytics_registry = build_analytics_registry()
    app.state.rag = RagService(embedder, app.state.sessionmaker, engine.dialect.name, settings.embedding_batch_size,
                               settings.embedding_batch_delay_seconds, settings.rag_sync_max_cafes)

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST"],
                           allow_headers=["Authorization", "Content-Type"])
    install_error_handlers(app)
    app.include_router(chat_router)
    app.include_router(copilot_router)
    app.include_router(admin_router)

    @app.get("/health", tags=["ops"])
    async def health() -> dict:
        return {"status": "ok", "llmConfigured": bool(settings.llm_model), "semanticSearchConfigured": embedder.enabled}

    return app


def __getattr__(name: str):
    # Lazily build `app` so importing this module (e.g. in tests) does not read .env.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
