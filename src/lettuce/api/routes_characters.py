"""Character listing, info, load/unload, CRUD, boost, and usage endpoints."""

from __future__ import annotations

from pathlib import Path

import structlog
import yaml
from fastapi import APIRouter, Depends, HTTPException, Request, status

from ..identity.character import Character
from .auth import require_auth
from .schemas import (
    CharacterBoostRequest,
    CharacterBoostResponse,
    CharacterCreateRequest,
    CharacterDetail,
    CharacterFullResponse,
    CharacterSummary,
    CharacterTemplateResponse,
    GlobalUsageResponse,
    ModelUsage,
    ResearchToggle,
    SourceUsage,
    SpeechPatternsInput,
    TimeBehaviorsInput,
    BaselineEmotionsInput,
    UsageResponse,
)

log = structlog.get_logger()

router = APIRouter(prefix="/characters", dependencies=[Depends(require_auth)])


# ── List & Detail ─────────────────────────────────────────────────

@router.get("", response_model=list[CharacterSummary])
async def list_characters(request: Request):
    em = request.app.state.engine_manager
    characters = em.list_available()
    return [
        CharacterSummary(slug=c["slug"], name=c["name"], loaded=c["loaded"])
        for c in characters
    ]


@router.get("/template", response_model=CharacterTemplateResponse)
async def get_template(request: Request):
    """Return the character template schema and raw YAML for the UI."""
    em = request.app.state.engine_manager
    template_path = em._characters_dir / "original_template.yaml"
    template_yaml = ""
    if template_path.exists():
        template_yaml = template_path.read_text()

    fields = {
        "name": {"type": "string", "required": True, "description": "Character's full name"},
        "era": {"type": "string", "default": "modern", "description": "Time period: modern, Victorian, medieval, etc."},
        "setting": {"type": "text", "default": "", "description": "First-person description of where the character is right now"},
        "role": {"type": "string", "default": "", "description": "What they do — occupation or position"},
        "core_identity": {"type": "text", "default": "", "description": "First-person identity paragraph (3-5 sentences)"},
        "backstory": {"type": "text", "default": "", "description": "First-person backstory"},
        "personality_traits": {"type": "list[string]", "default": [], "description": "4-6 personality traits"},
        "speech_patterns": {"type": "object", "description": "Speech style configuration", "fields": {
            "formality": {"type": "enum", "options": ["formal", "casual", "texting"]},
            "verbosity": {"type": "enum", "options": ["terse", "medium", "verbose"]},
            "text_style": {"type": "enum", "options": ["formal", "casual", "texting"]},
            "dialect": {"type": "string", "description": "e.g. Southern US, Cockney"},
            "catchphrases": {"type": "list[string]"},
            "vocabulary_preferences": {"type": "list[string]"},
            "vocabulary_avoidances": {"type": "list[string]"},
            "filler_words": {"type": "list[string]"},
            "example_quotes": {"type": "list[string]"},
        }},
        "knowledge_domains": {"type": "list[string]", "description": "Topics they know deeply"},
        "knowledge_boundaries": {"type": "list[string]", "description": "Things they would NOT know"},
        "research_seeds": {"type": "list[string]", "description": "Search terms or URLs for research loop"},
        "physical_description": {"type": "text", "description": "What they look like"},
        "physical_habits": {"type": "list[string]", "description": "Physical mannerisms"},
        "idle_behaviors": {"type": "list[string]", "description": "What they do when idle"},
        "time_behaviors": {"type": "object", "description": "What they do at different times of day", "fields": {
            "early_morning": {"type": "string", "description": "0000-0600"},
            "morning": {"type": "string", "description": "0600-1200"},
            "afternoon": {"type": "string", "description": "1200-1800"},
            "evening": {"type": "string", "description": "1800-2200"},
            "night": {"type": "string", "description": "2200-0000"},
        }},
        "baseline_emotions": {"type": "object", "description": "Plutchik 8-dimension baseline (0-1)", "fields": {
            "joy": {"type": "float", "default": 0.3},
            "trust": {"type": "float", "default": 0.3},
            "fear": {"type": "float", "default": 0.2},
            "surprise": {"type": "float", "default": 0.2},
            "sadness": {"type": "float", "default": 0.2},
            "disgust": {"type": "float", "default": 0.2},
            "anger": {"type": "float", "default": 0.2},
            "anticipation": {"type": "float", "default": 0.3},
        }},
        "research_enabled": {"type": "boolean", "default": True, "description": "Enable research loops"},
        "backend": {"type": "string", "default": "", "description": "LLM backend override"},
        "model": {"type": "string", "default": "", "description": "Model override"},
        "temperature": {"type": "float", "default": None, "description": "Temperature override"},
    }

    return CharacterTemplateResponse(fields=fields, template_yaml=template_yaml)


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


@router.get("/{slug}/full", response_model=CharacterFullResponse)
async def get_character_full(slug: str, request: Request):
    """Return the complete character definition including all fields."""
    em = request.app.state.engine_manager
    path = em._find_character_file(slug)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")

    character = Character.from_yaml(path)
    d = character.to_dict()
    sp = d.get("speech_patterns", {})
    tb = d.get("time_behaviors", {})
    be = d.get("baseline_emotions", {})

    return CharacterFullResponse(
        slug=character.slug(),
        name=d["name"],
        era=d.get("era", "modern"),
        setting=d.get("setting", ""),
        role=d.get("role", ""),
        core_identity=d.get("core_identity", ""),
        backstory=d.get("backstory", ""),
        personality_traits=d.get("personality_traits", []),
        speech_patterns=SpeechPatternsInput(**sp),
        knowledge_domains=d.get("knowledge_domains", []),
        knowledge_boundaries=d.get("knowledge_boundaries", []),
        research_seeds=d.get("research_seeds", []),
        physical_description=d.get("physical_description", ""),
        physical_habits=d.get("physical_habits", []),
        idle_behaviors=d.get("idle_behaviors", []),
        time_behaviors=TimeBehaviorsInput(**tb),
        baseline_emotions=BaselineEmotionsInput(**be),
        research_enabled=d.get("research_enabled", True),
        backend=d.get("backend", ""),
        model=d.get("model", ""),
        temperature=d.get("temperature"),
        loaded=em.is_loaded(slug),
    )


# ── Create / Update / Delete ─────────────────────────────────────

@router.post("", response_model=CharacterFullResponse, status_code=status.HTTP_201_CREATED)
async def create_character(body: CharacterCreateRequest, request: Request):
    """Create a new character from JSON data. Writes YAML to disk."""
    em = request.app.state.engine_manager
    if not body.name.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Name is required"
        )

    # Check for duplicate
    slug = body.name.lower().replace(" ", "_").replace(".", "")
    existing = em._find_character_file(slug)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Character '{body.name}' already exists",
        )

    # Build YAML data
    char_data = body.model_dump()
    char_data["speech_patterns"] = body.speech_patterns.model_dump()
    char_data["time_behaviors"] = body.time_behaviors.model_dump()
    char_data["baseline_emotions"] = body.baseline_emotions.model_dump()

    # Write YAML file
    characters_dir = em._characters_dir
    characters_dir.mkdir(parents=True, exist_ok=True)
    file_path = characters_dir / f"{slug}.yaml"
    with file_path.open("w") as f:
        yaml.dump(char_data, f, default_flow_style=False, sort_keys=False)

    log.info("character_created", slug=slug, name=body.name)

    sp = body.speech_patterns.model_dump()
    tb = body.time_behaviors.model_dump()
    be = body.baseline_emotions.model_dump()

    return CharacterFullResponse(
        slug=slug,
        name=body.name,
        era=body.era,
        setting=body.setting,
        role=body.role,
        core_identity=body.core_identity,
        backstory=body.backstory,
        personality_traits=body.personality_traits,
        speech_patterns=SpeechPatternsInput(**sp),
        knowledge_domains=body.knowledge_domains,
        knowledge_boundaries=body.knowledge_boundaries,
        research_seeds=body.research_seeds,
        physical_description=body.physical_description,
        physical_habits=body.physical_habits,
        idle_behaviors=body.idle_behaviors,
        time_behaviors=TimeBehaviorsInput(**tb),
        baseline_emotions=BaselineEmotionsInput(**be),
        research_enabled=body.research_enabled,
        backend=body.backend,
        model=body.model,
        temperature=body.temperature,
        loaded=False,
    )


@router.put("/{slug}", response_model=CharacterFullResponse)
async def update_character(slug: str, body: CharacterCreateRequest, request: Request):
    """Update an existing character definition. Rewrites YAML and reloads if loaded."""
    em = request.app.state.engine_manager
    path = em._find_character_file(slug)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")

    # Build YAML data
    char_data = body.model_dump()
    char_data["speech_patterns"] = body.speech_patterns.model_dump()
    char_data["time_behaviors"] = body.time_behaviors.model_dump()
    char_data["baseline_emotions"] = body.baseline_emotions.model_dump()

    # Write YAML
    with path.open("w") as f:
        yaml.dump(char_data, f, default_flow_style=False, sort_keys=False)

    # If loaded, unload so next access picks up changes
    if em.is_loaded(slug):
        await em.unload(slug)

    log.info("character_updated", slug=slug, name=body.name)

    sp = body.speech_patterns.model_dump()
    tb = body.time_behaviors.model_dump()
    be = body.baseline_emotions.model_dump()

    return CharacterFullResponse(
        slug=slug,
        name=body.name,
        era=body.era,
        setting=body.setting,
        role=body.role,
        core_identity=body.core_identity,
        backstory=body.backstory,
        personality_traits=body.personality_traits,
        speech_patterns=SpeechPatternsInput(**sp),
        knowledge_domains=body.knowledge_domains,
        knowledge_boundaries=body.knowledge_boundaries,
        research_seeds=body.research_seeds,
        physical_description=body.physical_description,
        physical_habits=body.physical_habits,
        idle_behaviors=body.idle_behaviors,
        time_behaviors=TimeBehaviorsInput(**tb),
        baseline_emotions=BaselineEmotionsInput(**be),
        research_enabled=body.research_enabled,
        backend=body.backend,
        model=body.model,
        temperature=body.temperature,
        loaded=False,
    )


@router.delete("/{slug}")
async def delete_character(slug: str, request: Request):
    """Delete a character YAML file. Unloads engine if loaded."""
    em = request.app.state.engine_manager
    path = em._find_character_file(slug)
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Character not found")

    if em.is_loaded(slug):
        await em.unload(slug)

    path.unlink()
    log.info("character_deleted", slug=slug)
    return {"status": "deleted", "slug": slug}


# ── Load / Unload ────────────────────────────────────────────────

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


# ── Research Toggle ──────────────────────────────────────────────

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


# ── AI Boost ─────────────────────────────────────────────────────

@router.post("/boost", response_model=CharacterBoostResponse)
async def boost_character(body: CharacterBoostRequest, request: Request):
    """AI-generate a full character definition from a brief seed.

    Returns the generated character for user review — does NOT save automatically.
    The client should display this for approval, then POST to /characters to save.
    """
    from ..identity.character_booster import CharacterBooster
    from ..llm.router import create_backend

    cm = request.app.state.config_manager
    providers = cm.configured_providers()
    if not providers:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No LLM provider configured. Complete setup first.",
        )

    # Use the default backend for boosting
    default_backend = cm.get("engine.default_backend", providers[0])
    backend_config = dict(cm.get(f"llm.{default_backend}", {}))

    filtered = {}
    if "model" in backend_config:
        filtered["model"] = backend_config["model"]
    if "max_tokens" in backend_config:
        filtered["max_tokens"] = backend_config["max_tokens"]
    if default_backend == "ollama" and "base_url" in backend_config:
        filtered["base_url"] = backend_config["base_url"]
    if default_backend == "openrouter" and "api_key" in backend_config:
        filtered["api_key"] = backend_config["api_key"]

    backend = create_backend(default_backend, filtered)
    booster = CharacterBooster(backend)

    try:
        result = await booster.boost(name=body.name, seed=body.seed, era=body.era)
    except Exception as e:
        log.error("boost_error", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Boost failed: {e}",
        )

    # Normalize into CharacterCreateRequest shape
    character = CharacterCreateRequest(**{
        k: v for k, v in result.items()
        if k in CharacterCreateRequest.model_fields
    })

    return CharacterBoostResponse(character=character)


# ── Usage ─────────────────────────────────────────────────────────

@router.get("/{slug}/usage", response_model=UsageResponse)
async def character_usage(slug: str, request: Request):
    """Token usage stats for a single character."""
    em = request.app.state.engine_manager
    if not em.is_loaded(slug):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Character must be loaded to view usage",
        )
    engine = em._engines[slug]
    data = await engine.get_usage()
    return UsageResponse(
        character=engine.character.name,
        total_calls=data["total_calls"],
        total_input_tokens=data["total_input_tokens"],
        total_output_tokens=data["total_output_tokens"],
        total_tokens=data["total_tokens"],
        by_model=[ModelUsage(**m) for m in data["by_model"]],
        by_source=[SourceUsage(**s) for s in data["by_source"]],
    )
