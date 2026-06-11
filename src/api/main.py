from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import router
from rag.config import Settings, build_components
from rag.graph import RAGPipeline
from rag.observability import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        settings = Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        components = build_components(settings)
        components.store.ensure_index(components.embedder.dimension)
        app.state.settings = settings
        app.state.components = components
        app.state.pipeline = RAGPipeline(components, settings)
        yield

    app = FastAPI(title="Ask My Docs", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
