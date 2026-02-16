"""FastAPI app factory, lifespan handler, CORS, and setup-gate middleware."""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request

from .. import __version__
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from .config_manager import ConfigManager
from .engine_manager import EngineManager
from .log_capture import LogBroadcaster
from .routes_setup import router as setup_router
from .routes_characters import router as characters_router
from .routes_chat import router as chat_router, ws_router
from .routes_observe import router as observe_router, ws_router as observe_ws_router
from .routes_status import router as status_router

log = structlog.get_logger()

# Paths that bypass the setup gate
_SETUP_BYPASS = {"/health", "/setup/status", "/setup/complete", "/status", "/docs", "/redoc", "/openapi.json"}


class SetupGateMiddleware(BaseHTTPMiddleware):
    """Block most endpoints until initial setup is complete."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        # Always allow setup-bypass paths
        if any(path == bp or path.startswith(bp + "/") for bp in _SETUP_BYPASS):
            return await call_next(request)
        # Always allow WebSocket upgrades to be handled by the WS endpoint itself
        if path.startswith("/ws/"):
            return await call_next(request)
        # Allow config endpoints during setup (needed to configure providers)
        if path.startswith("/config"):
            return await call_next(request)
        # Check setup state
        cm = request.app.state.config_manager
        if cm.needs_setup():
            return JSONResponse(
                status_code=503,
                content={"detail": "Setup required", "setup_url": "/setup/status"},
            )
        return await call_next(request)


def create_app(settings_path: str = "config/settings.yaml") -> FastAPI:
    """Create and configure the FastAPI application."""
    config_manager = ConfigManager(settings_path)
    config_manager.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("api_starting", settings_path=settings_path)
        yield
        # Shutdown: unload all engines
        log.info("api_shutting_down")
        await app.state.engine_manager.shutdown()

    app = FastAPI(
        title="Lettuce Engine API",
        description="Hyperrealistic AI character engine — REST + WebSocket API",
        version=__version__,
        lifespan=lifespan,
    )

    # Store managers on app state
    app.state.config_manager = config_manager
    app.state.engine_manager = EngineManager(
        config_manager,
        characters_dir=config_manager.get("engine.characters_dir", "config/characters"),
    )
    app.state.log_broadcaster = LogBroadcaster()

    # CORS — permissive for local dev, tighten via config in production
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Setup gate
    app.add_middleware(SetupGateMiddleware)

    # Routes
    app.include_router(setup_router)
    app.include_router(characters_router)
    app.include_router(chat_router)
    app.include_router(ws_router)
    app.include_router(observe_router)
    app.include_router(observe_ws_router)
    app.include_router(status_router)

    return app
