"""Character listing, info, load/unload endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from .auth import require_auth
from .schemas import CharacterDetail, CharacterSummary, ResearchToggle

router = APIRouter(prefix="/characters", dependencies=[Depends(require_auth)])


@router.get("", response_model=list[CharacterSummary])
async def list_characters(request: Request):
    em = request.app.state.engine_manager
    characters = em.list_available()
    return [
        CharacterSummary(slug=c["slug"], name=c["name"], loaded=c["loaded"])
        for c in characters
    ]


@router.get("/{slug}", response_model=CharacterDetail)
async def get_character(slug: str, request: Request):
    em = request.app.state.engine_manager
    characters = em.list_available()
    for c in characters:
        if c["slug"] == slug:
            return CharacterDetail(
                slug=c["slug"],
                name=c["name"],
                era=c["era"],
                role=c["role"],
                personality_traits=c["personality_traits"],
                loaded=c["loaded"],
            )
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")


@router.post("/{slug}/load")
async def load_character(slug: str, request: Request):
    em = request.app.state.engine_manager
    try:
        await em.get_engine(slug)
    except KeyError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")
    return {"status": "loaded", "slug": slug}


@router.post("/{slug}/unload")
async def unload_character(slug: str, request: Request):
    em = request.app.state.engine_manager
    if not em.is_loaded(slug):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Character not loaded"
        )
    await em.unload(slug)
    return {"status": "unloaded", "slug": slug}


@router.put("/{slug}/research")
async def toggle_research(slug: str, body: ResearchToggle, request: Request):
    em = request.app.state.engine_manager
    if not em.is_loaded(slug):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Character must be loaded to change research settings",
        )
    engine = em._engines[slug]
    engine.character.research_enabled = body.enabled
    return {
        "slug": slug,
        "research_enabled": engine.character.research_enabled,
    }
