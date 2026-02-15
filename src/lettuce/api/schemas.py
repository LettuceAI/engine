"""Pydantic request/response models for all API endpoints."""

from __future__ import annotations

from pydantic import BaseModel


# ── Setup & Configuration ──────────────────────────────────────────

class SetupStatus(BaseModel):
    needs_setup: bool
    configured_providers: list[str]
    has_api_key: bool


class LLMProviderConfig(BaseModel):
    model: str
    api_key: str | None = None
    max_tokens: int = 1024
    temperature: float = 0.9
    base_url: str | None = None  # ollama only


class DefaultBackend(BaseModel):
    provider: str


class EngineConfig(BaseModel):
    data_dir: str = "./data"
    log_level: str = "INFO"
    max_history: int = 40


class MemoryConfig(BaseModel):
    embedding_model: str = "all-MiniLM-L6-v2"
    max_retrieval_results: int = 15
    dense_weight: float = 0.5
    bm25_weight: float = 0.3
    graph_weight: float = 0.2
    recency_boost_hours: float = 2.0
    random_surface_probability: float = 0.05


class BackgroundConfig(BaseModel):
    synthesis_interval_minutes: int = 10
    consolidation_interval_minutes: int = 60
    bm25_rebuild_interval_minutes: int = 15
    drip_research_interval_minutes: int = 60


class SafetyConfig(BaseModel):
    honesty_section: bool = True
    user_data_deletion: bool = True


class ResearchConfig(BaseModel):
    initial_scrape_on_boot: bool = True
    periodic_interval_hours: int = 6


# ── Characters ─────────────────────────────────────────────────────

class CharacterSummary(BaseModel):
    slug: str
    name: str
    loaded: bool


class CharacterDetail(BaseModel):
    slug: str
    name: str
    era: str
    role: str
    personality_traits: list[str]
    loaded: bool


class CharacterStats(BaseModel):
    backend: str
    memories_vector: int
    memories_sqlite: int
    total_turns: int
    graph_nodes: int
    graph_edges: int
    emotion: str
    emotion_intensity: float
    background_loops: bool
    research_enabled: bool = True
    drift_rate: float = 0.0


class ResearchToggle(BaseModel):
    enabled: bool


class CharacterStatus(BaseModel):
    slug: str
    name: str
    loaded: bool
    stats: CharacterStats | None = None


# ── Chat ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    user_id: str = "api_user"
    user_name: str = "someone"


class ChatResponse(BaseModel):
    response: str
    character: str
    emotion: str
    emotion_intensity: float


class ConversationTurnResponse(BaseModel):
    id: str
    user_id: str
    user_name: str
    role: str
    content: str
    timestamp: str
    entities_mentioned: list[str]


# ── System Status ──────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    version: str


class SystemStatus(BaseModel):
    version: str
    needs_setup: bool
    default_backend: str
    configured_providers: list[str]
    characters: list[CharacterStatus]
    background: BackgroundConfig


# ── User data ──────────────────────────────────────────────────────

class DeleteUserDataResponse(BaseModel):
    status: str
    details: dict
