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


# ── Character CRUD ────────────────────────────────────────────────

class SpeechPatternsInput(BaseModel):
    formality: str = "casual"
    verbosity: str = "medium"
    text_style: str = "casual"
    dialect: str = ""
    catchphrases: list[str] = []
    vocabulary_preferences: list[str] = []
    vocabulary_avoidances: list[str] = []
    filler_words: list[str] = []
    example_quotes: list[str] = []


class TimeBehaviorsInput(BaseModel):
    early_morning: str = ""
    morning: str = ""
    afternoon: str = ""
    evening: str = ""
    night: str = ""


class BaselineEmotionsInput(BaseModel):
    joy: float = 0.3
    trust: float = 0.3
    fear: float = 0.2
    surprise: float = 0.2
    sadness: float = 0.2
    disgust: float = 0.2
    anger: float = 0.2
    anticipation: float = 0.3


class CharacterCreateRequest(BaseModel):
    name: str
    era: str = "modern"
    setting: str = ""
    role: str = ""
    core_identity: str = ""
    backstory: str = ""
    personality_traits: list[str] = []
    speech_patterns: SpeechPatternsInput = SpeechPatternsInput()
    knowledge_domains: list[str] = []
    knowledge_boundaries: list[str] = []
    research_seeds: list[str] = []
    physical_description: str = ""
    physical_habits: list[str] = []
    idle_behaviors: list[str] = []
    time_behaviors: TimeBehaviorsInput = TimeBehaviorsInput()
    baseline_emotions: BaselineEmotionsInput = BaselineEmotionsInput()
    research_enabled: bool = True
    backend: str = ""
    model: str = ""
    temperature: float | None = None
    is_seed: bool = False
    seed_prompt: str = ""


class CharacterFullResponse(BaseModel):
    slug: str
    name: str
    era: str
    setting: str
    role: str
    core_identity: str
    backstory: str
    personality_traits: list[str]
    speech_patterns: SpeechPatternsInput
    knowledge_domains: list[str]
    knowledge_boundaries: list[str]
    research_seeds: list[str]
    physical_description: str
    physical_habits: list[str]
    idle_behaviors: list[str]
    time_behaviors: TimeBehaviorsInput
    baseline_emotions: BaselineEmotionsInput
    research_enabled: bool
    backend: str
    model: str
    temperature: float | None
    loaded: bool


class CharacterBoostRequest(BaseModel):
    name: str = ""
    seed: str           # e.g. "jazz pianist, 1950s Harlem"
    era: str = "modern"


class CharacterBoostResponse(BaseModel):
    character: CharacterCreateRequest
    status: str = "generated"


class CharacterTemplateResponse(BaseModel):
    fields: dict         # field name → {type, default, description}
    template_yaml: str   # the raw YAML template


# ── Usage ─────────────────────────────────────────────────────────

class ModelUsage(BaseModel):
    model: str
    backend: str
    calls: int
    input_tokens: int
    output_tokens: int


class SourceUsage(BaseModel):
    source: str
    calls: int
    input_tokens: int
    output_tokens: int


class UsageResponse(BaseModel):
    character: str
    total_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int
    by_model: list[ModelUsage]
    by_source: list[SourceUsage]


class GlobalUsageResponse(BaseModel):
    characters: list[UsageResponse]
    total_calls: int
    total_input_tokens: int
    total_output_tokens: int
    total_tokens: int


# ── Chat ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    user_id: str = "api_user"
    user_name: str = "someone"
    user_description: str | None = None  # persona description from mobile app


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


# ── Observability ─────────────────────────────────────────────────

class MemoryEntry(BaseModel):
    id: str
    content: str
    type: str          # EPISODIC, SEMANTIC, EMOTIONAL, CONVERSATION
    source: str        # GENERATED, CANONICAL, CONVERSATION, CONSOLIDATED, RESEARCH
    importance: float
    created_at: str
    access_count: int
    tags: list[str]


class MemoryBreakdown(BaseModel):
    total_sqlite: int
    total_vector: int
    by_type: dict[str, int]
    by_source: dict[str, int]
    recent: list[MemoryEntry]


class EmotionVector(BaseModel):
    joy: float
    trust: float
    fear: float
    surprise: float
    sadness: float
    disgust: float
    anger: float
    anticipation: float


class EmotionStateResponse(BaseModel):
    current: EmotionVector
    baseline: EmotionVector
    primary_emotion: str
    secondary_emotion: str
    intensity: float
    valence: float
    description: str


class RelationshipDetail(BaseModel):
    user_id: str
    user_name: str
    familiarity: float
    trust: float
    affection: float
    respect: float
    interaction_count: int
    character_notes: str
    topics_discussed: list[str]
    first_interaction: str | None
    last_interaction: str | None


class RelationshipList(BaseModel):
    character: str
    relationships: list[RelationshipDetail]


class KnowledgeStats(BaseModel):
    node_count: int
    edge_count: int
    entities_by_type: dict[str, int]
    fact_count: int
    recent_entities: list[str]


class ResearchStatus(BaseModel):
    enabled: bool
    seeds_total: int
    seeds_researched: int
    seeds_pending: int
    sources_scraped: int
    total_facts_extracted: int
    total_memories_generated: int
    recent_sources: list[dict]


class BackgroundActivity(BaseModel):
    loops_running: bool
    synthesis: dict
    consolidation: dict
    bm25_rebuild: dict
    drip_research: dict


class LogEntry(BaseModel):
    timestamp: str
    level: str
    event: str
    data: dict
