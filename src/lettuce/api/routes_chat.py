"""REST chat + WebSocket streaming endpoints."""

from __future__ import annotations

import json

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, WebSocket, WebSocketDisconnect, status

from .auth import require_auth
from .schemas import ChatRequest, ChatResponse, ConversationTurnResponse

log = structlog.get_logger()

router = APIRouter(dependencies=[Depends(require_auth)])


@router.post("/characters/{slug}/chat", response_model=ChatResponse)
async def chat(slug: str, body: ChatRequest, request: Request):
    em = request.app.state.engine_manager
    try:
        engine = await em.get_engine(slug)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")

    try:
        response_text = await engine.respond(
            body.message,
            user_id=body.user_id,
            user_name=body.user_name,
            user_description=body.user_description,
        )
    except Exception as e:
        log.error("chat_error", slug=slug, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Engine error: {e}",
        )

    emotion = engine._current_emotion
    return ChatResponse(
        response=response_text,
        character=engine.character.name,
        emotion=emotion.primary_emotion,
        emotion_intensity=round(emotion.intensity, 2),
    )


@router.get(
    "/characters/{slug}/history/{user_id}",
    response_model=list[ConversationTurnResponse],
)
async def get_history(slug: str, user_id: str, request: Request, limit: int = 50):
    em = request.app.state.engine_manager
    try:
        engine = await em.get_engine(slug)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")

    turns = await engine._sqlite_store.get_recent_turns(user_id, limit=limit)
    return [
        ConversationTurnResponse(
            id=t.id,
            user_id=t.user_id,
            user_name=t.user_name,
            role=t.role,
            content=t.content,
            timestamp=t.timestamp.isoformat(),
            entities_mentioned=t.entities_mentioned,
        )
        for t in turns
    ]


# ── WebSocket ──────────────────────────────────────────────────────

ws_router = APIRouter()


@ws_router.websocket("/ws/chat/{slug}")
async def websocket_chat(websocket: WebSocket, slug: str):
    # Auth via query param
    token = websocket.query_params.get("token", "")
    cm = websocket.app.state.config_manager
    api_key = cm.get_api_key()
    if api_key and token != api_key:
        await websocket.close(code=1008, reason="Invalid API key")
        return

    # Check setup gate
    if cm.needs_setup():
        await websocket.close(code=1008, reason="Setup required")
        return

    await websocket.accept()

    em = websocket.app.state.engine_manager
    try:
        engine = await em.get_engine(slug)
    except KeyError:
        await websocket.send_json({"type": "error", "message": f"Character '{slug}' not found"})
        await websocket.close(code=1008, reason="Character not found")
        return

    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON"})
                continue

            msg_type = data.get("type", "")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type != "message":
                await websocket.send_json({"type": "error", "message": f"Unknown type: {msg_type}"})
                continue

            content = data.get("content", "").strip()
            if not content:
                await websocket.send_json({"type": "error", "message": "Empty message"})
                continue

            user_id = data.get("user_id", "ws_user")
            user_name = data.get("user_name", "someone")
            user_description = data.get("user_description")

            await websocket.send_json({
                "type": "stream_start",
                "character": engine.character.name,
            })

            try:
                full_text = ""
                async for chunk in engine.respond_stream(
                    content,
                    user_id=user_id,
                    user_name=user_name,
                    user_description=user_description,
                ):
                    full_text += chunk
                    await websocket.send_json({"type": "stream_chunk", "content": chunk})

                emotion = engine._current_emotion
                await websocket.send_json({
                    "type": "stream_end",
                    "content": full_text,
                    "emotion": emotion.primary_emotion,
                    "emotion_intensity": round(emotion.intensity, 2),
                })
            except Exception as e:
                log.error("ws_chat_error", slug=slug, error=str(e))
                await websocket.send_json({"type": "error", "message": str(e)})

    except WebSocketDisconnect:
        log.info("ws_disconnected", slug=slug)
