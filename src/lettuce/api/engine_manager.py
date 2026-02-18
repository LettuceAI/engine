"""Multi-character engine cache with lazy-loading."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import structlog
import yaml

from ..engine import LettuceEngine
from ..identity.character import Character
from .config_manager import ConfigManager

log = structlog.get_logger()


class EngineManager:
    def __init__(self, config_manager: ConfigManager, characters_dir: str = "config/characters"):
        self._config = config_manager
        self._characters_dir = Path(characters_dir)
        self._engines: dict[str, LettuceEngine] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def list_available(self) -> list[dict[str, Any]]:
        """List all character YAML files with their loaded status."""
        characters = []
        if not self._characters_dir.exists():
            return characters
        for path in sorted(self._characters_dir.glob("*.yaml")):
            try:
                with path.open() as f:
                    data = yaml.safe_load(f) or {}
                slug = data.get("name", path.stem).lower().replace(" ", "_").replace(".", "")
                characters.append({
                    "slug": slug,
                    "name": data.get("name", path.stem),
                    "era": data.get("era", "modern"),
                    "role": data.get("role", ""),
                    "personality_traits": data.get("personality_traits", []),
                    "loaded": slug in self._engines,
                })
            except Exception as e:
                log.warning("character_list_error", path=str(path), error=str(e))
        return characters

    def _find_character_file(self, slug: str) -> Path | None:
        """Find a character YAML by slug."""
        for path in self._characters_dir.glob("*.yaml"):
            try:
                with path.open() as f:
                    data = yaml.safe_load(f) or {}
                name = data.get("name", path.stem)
                file_slug = name.lower().replace(" ", "_").replace(".", "")
                if file_slug == slug or path.stem == slug:
                    return path
            except Exception:
                continue
        return None

    async def get_engine(self, slug: str) -> LettuceEngine:
        """Get or lazy-load an engine for a character slug."""
        if slug in self._engines:
            return self._engines[slug]

        # Per-slug lock to avoid double-loading
        if slug not in self._locks:
            self._locks[slug] = asyncio.Lock()

        async with self._locks[slug]:
            # Double-check after acquiring lock
            if slug in self._engines:
                return self._engines[slug]

            path = self._find_character_file(slug)
            if path is None:
                raise KeyError(f"Character '{slug}' not found")

            character = Character.from_yaml(path)
            settings = self._config.settings
            engine = LettuceEngine(character, settings)
            await engine.setup()
            await engine.start_background_loops()
            self._engines[slug] = engine
            log.info("engine_loaded", slug=slug, character=character.name)
            return engine

    def is_loaded(self, slug: str) -> bool:
        return slug in self._engines

    async def unload(self, slug: str) -> None:
        """Unload an engine, freeing resources."""
        engine = self._engines.pop(slug, None)
        if engine:
            await engine.stop_background_loops()
            log.info("engine_unloaded", slug=slug)

    async def rebuild_backends(self, provider: str | None = None) -> None:
        """Hot-swap backends on loaded engines after an LLM config change."""
        for slug, engine in self._engines.items():
            if provider is None:
                # Default backend changed — swap engines that don't override
                if not engine.character.backend:
                    engine.swap_backend()
            else:
                # Specific provider config changed — swap engines using it
                if engine._backend.name == provider:
                    engine.swap_backend()

    async def shutdown(self) -> None:
        """Unload all engines."""
        slugs = list(self._engines.keys())
        for slug in slugs:
            await self.unload(slug)
