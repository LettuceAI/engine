"""Read/write access to config/settings.yaml with dotpath helpers."""

from __future__ import annotations

import os
from pathlib import Path

import yaml


class ConfigManager:
    def __init__(self, settings_path: str = "config/settings.yaml"):
        self._path = Path(settings_path)
        self._settings: dict = {}

    def load(self) -> dict:
        """Read settings from YAML file."""
        if self._path.exists():
            with self._path.open() as f:
                self._settings = yaml.safe_load(f) or {}
        else:
            self._settings = {}
        return self._settings

    def save(self) -> None:
        """Write current settings back to YAML file."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w") as f:
            yaml.dump(self._settings, f, default_flow_style=False, sort_keys=False)

    def get(self, dotpath: str, default=None):
        """Get nested value: get('llm.openrouter.model')"""
        keys = dotpath.split(".")
        current = self._settings
        for key in keys:
            if not isinstance(current, dict):
                return default
            current = current.get(key)
            if current is None:
                return default
        return current

    def set(self, dotpath: str, value) -> None:
        """Set nested value and save."""
        keys = dotpath.split(".")
        current = self._settings
        for key in keys[:-1]:
            if key not in current or not isinstance(current[key], dict):
                current[key] = {}
            current = current[key]
        current[keys[-1]] = value
        self.save()

    def delete(self, dotpath: str) -> bool:
        """Delete a nested key. Returns True if it existed."""
        keys = dotpath.split(".")
        current = self._settings
        for key in keys[:-1]:
            if not isinstance(current, dict) or key not in current:
                return False
            current = current[key]
        if isinstance(current, dict) and keys[-1] in current:
            del current[keys[-1]]
            self.save()
            return True
        return False

    def needs_setup(self) -> bool:
        """True if no LLM provider has a model configured."""
        llm = self._settings.get("llm", {})
        if not isinstance(llm, dict):
            return True
        for provider, config in llm.items():
            if isinstance(config, dict) and config.get("model"):
                return False
        return True

    def configured_providers(self) -> list[str]:
        """List provider names that have a model set."""
        llm = self._settings.get("llm", {})
        if not isinstance(llm, dict):
            return []
        return [p for p, c in llm.items() if isinstance(c, dict) and c.get("model")]

    def has_api_key(self) -> bool:
        """Check if an API key is configured (env var or settings)."""
        if os.environ.get("LETTUCE_API_KEY"):
            return True
        return bool(self._settings.get("api", {}).get("api_key"))

    def get_api_key(self) -> str:
        """Get the configured API key (env var takes precedence)."""
        return os.environ.get("LETTUCE_API_KEY", "") or self._settings.get("api", {}).get(
            "api_key", ""
        )

    def redact_settings(self) -> dict:
        """Return settings with API keys redacted."""
        import copy

        redacted = copy.deepcopy(self._settings)
        llm = redacted.get("llm", {})
        for provider_config in llm.values():
            if isinstance(provider_config, dict) and "api_key" in provider_config:
                key = provider_config["api_key"]
                if key and len(key) > 8:
                    provider_config["api_key"] = f"{key[:3]}...{key[-4:]}"
                elif key:
                    provider_config["api_key"] = "***"
        api = redacted.get("api", {})
        if isinstance(api, dict) and "api_key" in api:
            key = api["api_key"]
            if key and len(key) > 8:
                api["api_key"] = f"{key[:3]}...{key[-4:]}"
            elif key:
                api["api_key"] = "***"
        return redacted

    @property
    def settings(self) -> dict:
        return self._settings
