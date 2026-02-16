"""Observability endpoints — memory, emotions, relationships, knowledge, research, activity, logs."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, status

from .auth import require_auth
from .schemas import (
    BackgroundActivity,
    EmotionStateResponse,
    EmotionVector,
    KnowledgeStats,
    MemoryBreakdown,
    MemoryEntry,
    RelationshipDetail,
    RelationshipList,
    ResearchStatus,
)

log = structlog.get_logger()

router = APIRouter(dependencies=[Depends(require_auth)])
ws_router = APIRouter()


async def _get_engine(slug: str, request: Request):
    em = request.app.state.engine_manager
    try:
        return await em.get_engine(slug)
    except KeyError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Character not found"
        )


# ── Memory ────────────────────────────────────────────────────────

@router.get("/characters/{slug}/memory", response_model=MemoryBreakdown)
async def memory_breakdown(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    data = await engine.get_memory_breakdown()
    return MemoryBreakdown(
        total_sqlite=data["total_sqlite"],
        total_vector=data["total_vector"],
        by_type=data["by_type"],
        by_source=data["by_source"],
        recent=[MemoryEntry(**m) for m in data["recent"]],
    )


# ── Emotions ──────────────────────────────────────────────────────

@router.get("/characters/{slug}/emotions", response_model=EmotionStateResponse)
async def emotion_state(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    data = engine.get_emotion_state()
    return EmotionStateResponse(
        current=EmotionVector(**data["current"]),
        baseline=EmotionVector(**data["baseline"]),
        primary_emotion=data["primary_emotion"],
        secondary_emotion=data["secondary_emotion"],
        intensity=data["intensity"],
        valence=data["valence"],
        description=data["description"],
    )


# ── Relationships ─────────────────────────────────────────────────

@router.get("/characters/{slug}/relationships", response_model=RelationshipList)
async def relationships(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    rels = await engine.get_relationships()
    return RelationshipList(
        character=engine.character.name,
        relationships=[RelationshipDetail(**r) for r in rels],
    )


@router.get(
    "/characters/{slug}/relationships/{user_id}",
    response_model=RelationshipDetail,
)
async def relationship_detail(slug: str, user_id: str, request: Request):
    engine = await _get_engine(slug, request)
    data = await engine.get_relationship(user_id)
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Relationship not found"
        )
    return RelationshipDetail(**data)


# ── Knowledge ─────────────────────────────────────────────────────

@router.get("/characters/{slug}/knowledge", response_model=KnowledgeStats)
async def knowledge_stats(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    data = engine.get_knowledge_stats()
    return KnowledgeStats(**data)


# ── Research ──────────────────────────────────────────────────────

@router.get("/characters/{slug}/research/status", response_model=ResearchStatus)
async def research_status(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    data = await engine.get_research_status()
    return ResearchStatus(**data)


# ── Activity ──────────────────────────────────────────────────────

@router.get("/characters/{slug}/activity", response_model=BackgroundActivity)
async def background_activity(slug: str, request: Request):
    engine = await _get_engine(slug, request)
    data = engine.get_activity_status()
    return BackgroundActivity(**data)


# ── Live Logs (WebSocket) ─────────────────────────────────────────

@ws_router.websocket("/ws/logs/{slug}")
async def websocket_logs(websocket: WebSocket, slug: str):
    # Auth via query param
    token = websocket.query_params.get("token", "")
    cm = websocket.app.state.config_manager
    api_key = cm.get_api_key()
    if api_key and token != api_key:
        await websocket.close(code=1008, reason="Invalid API key")
        return

    if cm.needs_setup():
        await websocket.close(code=1008, reason="Setup required")
        return

    broadcaster = getattr(websocket.app.state, "log_broadcaster", None)
    if broadcaster is None:
        await websocket.close(code=1011, reason="Log broadcaster not available")
        return

    await websocket.accept()
    queue = broadcaster.subscribe(slug)

    try:
        # Send log events as they arrive, also listen for client disconnect
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                await websocket.send_json(event)
            except asyncio.TimeoutError:
                # Send keepalive ping
                await websocket.send_json({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "level": "DEBUG",
                    "event": "keepalive",
                    "data": {},
                })
    except Exception:
        pass
    finally:
        broadcaster.unsubscribe(slug, queue)
