"""Health check + system status dashboard."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from .. import __version__
from .auth import require_auth
from .schemas import (
    BackgroundConfig,
    CharacterStats,
    CharacterStatus,
    DeleteUserDataResponse,
    GlobalUsageResponse,
    HealthResponse,
    ModelUsage,
    SourceUsage,
    SystemStatus,
    UsageResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(status="ok", version=__version__)


@router.get("/status", response_model=SystemStatus)
async def system_status(request: Request, _: str | None = Depends(require_auth)):
    cm = request.app.state.config_manager
    em = request.app.state.engine_manager

    characters_data = em.list_available()
    characters = []
    for c in characters_data:
        slug = c["slug"]
        stats = None
        if em.is_loaded(slug):
            engine = em._engines[slug]
            raw_stats = await engine.get_stats()
            stats = CharacterStats(
                backend=raw_stats.get("backend", ""),
                memories_vector=raw_stats.get("memories_vector", 0),
                memories_sqlite=raw_stats.get("memories_sqlite", 0),
                total_turns=raw_stats.get("total_turns", 0),
                graph_nodes=raw_stats.get("graph_nodes", 0),
                graph_edges=raw_stats.get("graph_edges", 0),
                emotion=raw_stats.get("emotion", "neutral"),
                emotion_intensity=raw_stats.get("emotion_intensity", 0.0),
                background_loops=raw_stats.get("background_loops", False),
                research_enabled=raw_stats.get("research_enabled", True),
                drift_rate=raw_stats.get("drift_rate", 0.0),
            )
        characters.append(CharacterStatus(
            slug=slug,
            name=c["name"],
            loaded=c["loaded"],
            stats=stats,
        ))

    bg = cm.get("background", {})
    background = BackgroundConfig(
        synthesis_interval_minutes=bg.get("synthesis_interval_minutes", 10),
        consolidation_interval_minutes=bg.get("consolidation_interval_minutes", 60),
        bm25_rebuild_interval_minutes=bg.get("bm25_rebuild_interval_minutes", 15),
        drip_research_interval_minutes=bg.get("drip_research_interval_minutes", 60),
    )

    return SystemStatus(
        version=__version__,
        needs_setup=cm.needs_setup(),
        default_backend=cm.get("engine.default_backend", ""),
        configured_providers=cm.configured_providers(),
        characters=characters,
        background=background,
    )


@router.get("/usage", response_model=GlobalUsageResponse, dependencies=[Depends(require_auth)])
async def global_usage(request: Request):
    """Aggregate token usage across all loaded characters."""
    em = request.app.state.engine_manager
    characters = []
    grand_calls = 0
    grand_input = 0
    grand_output = 0

    for slug, engine in em._engines.items():
        data = await engine.get_usage()
        characters.append(UsageResponse(
            character=engine.character.name,
            total_calls=data["total_calls"],
            total_input_tokens=data["total_input_tokens"],
            total_output_tokens=data["total_output_tokens"],
            total_tokens=data["total_tokens"],
            by_model=[ModelUsage(**m) for m in data["by_model"]],
            by_source=[SourceUsage(**s) for s in data["by_source"]],
        ))
        grand_calls += data["total_calls"]
        grand_input += data["total_input_tokens"]
        grand_output += data["total_output_tokens"]

    return GlobalUsageResponse(
        characters=characters,
        total_calls=grand_calls,
        total_input_tokens=grand_input,
        total_output_tokens=grand_output,
        total_tokens=grand_input + grand_output,
    )


@router.delete(
    "/characters/{slug}/users/{user_id}",
    response_model=DeleteUserDataResponse,
    dependencies=[Depends(require_auth)],
)
async def delete_user_data(slug: str, user_id: str, request: Request):
    em = request.app.state.engine_manager
    if not em.is_loaded(slug):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Character must be loaded to delete user data",
        )
    engine = em._engines[slug]
    result = await engine.delete_user_data(user_id)
    return DeleteUserDataResponse(status="deleted", details=result)
