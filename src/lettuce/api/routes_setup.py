"""Setup flow + runtime configuration endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from .auth import require_auth
from .schemas import (
    BackgroundConfig,
    DefaultBackend,
    EngineConfig,
    LLMProviderConfig,
    MemoryConfig,
    ResearchConfig,
    SafetyConfig,
    SetupStatus,
)

router = APIRouter()

VALID_PROVIDERS = {"anthropic", "openai", "openrouter", "ollama"}


# ── Setup ──────────────────────────────────────────────────────────

@router.get("/setup/status", response_model=SetupStatus)
async def setup_status(request: Request):
    cm = request.app.state.config_manager
    return SetupStatus(
        needs_setup=cm.needs_setup(),
        configured_providers=cm.configured_providers(),
        has_api_key=cm.has_api_key(),
    )


@router.post("/setup/complete")
async def setup_complete(request: Request):
    cm = request.app.state.config_manager
    if cm.needs_setup():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one LLM provider must be configured before completing setup",
        )
    return {"status": "ok"}


# ── Configuration ──────────────────────────────────────────────────

@router.get("/config")
async def get_config(request: Request, _: str | None = Depends(require_auth)):
    cm = request.app.state.config_manager
    return cm.get_config_response()


@router.put("/config/llm/default")
async def set_default_backend(
    body: DefaultBackend, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    if body.provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown provider '{body.provider}'. Valid: {sorted(VALID_PROVIDERS)}",
        )
    configured = cm.configured_providers()
    if body.provider not in configured:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Provider '{body.provider}' is not configured. Configure it first.",
        )
    cm.set("engine.default_backend", body.provider)
    em = request.app.state.engine_manager
    await em.rebuild_backends()
    return {"default_backend": body.provider}


@router.put("/config/llm/{provider}")
async def set_llm_provider(
    provider: str, body: LLMProviderConfig, request: Request,
    _: str | None = Depends(require_auth),
):
    if provider not in VALID_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown provider '{provider}'. Valid: {sorted(VALID_PROVIDERS)}",
        )
    cm = request.app.state.config_manager
    config = body.model_dump(exclude_none=True)
    for key, value in config.items():
        cm.set(f"llm.{provider}.{key}", value)
    em = request.app.state.engine_manager
    await em.rebuild_backends(provider=provider)
    return cm.get(f"llm.{provider}")


@router.delete("/config/llm/{provider}")
async def delete_llm_provider(
    provider: str, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    if not cm.delete(f"llm.{provider}"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Provider not found")
    return {"status": "deleted", "provider": provider}


@router.put("/config/engine")
async def update_engine_config(
    body: EngineConfig, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    for key, value in body.model_dump().items():
        cm.set(f"engine.{key}", value)
    return cm.get("engine")


@router.put("/config/memory")
async def update_memory_config(
    body: MemoryConfig, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    for key, value in body.model_dump().items():
        cm.set(f"memory.{key}", value)
    return cm.get("memory")


@router.put("/config/background")
async def update_background_config(
    body: BackgroundConfig, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    for key, value in body.model_dump().items():
        cm.set(f"background.{key}", value)
    return cm.get("background")


@router.put("/config/safety")
async def update_safety_config(
    body: SafetyConfig, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    for key, value in body.model_dump().items():
        cm.set(f"safety.{key}", value)
    return cm.get("safety")


@router.put("/config/research")
async def update_research_config(
    body: ResearchConfig, request: Request, _: str | None = Depends(require_auth)
):
    cm = request.app.state.config_manager
    for key, value in body.model_dump().items():
        cm.set(f"research.{key}", value)
    return cm.get("research")
