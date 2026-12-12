"""Provider registry, selection and model management."""
from __future__ import annotations

import os

from config.settings import Settings, get_key
from .base import Provider, ProviderError
from .gemini import GeminiProvider
from .nvidia import NvidiaProvider

PROVIDER_CLASSES: dict[str, type[Provider]] = {
    "nvidia": NvidiaProvider,
    "gemini": GeminiProvider,
}


class ProviderManager:
    def __init__(self, settings: Settings, factory=None):
        self.settings = settings
        self._factory = factory  # test hook: (name) -> Provider
        self._cache: dict[str, Provider] = {}
        self._model_cache: dict[str, list[str]] = {}

    # ---- providers
    def names(self) -> list[str]:
        return list(PROVIDER_CLASSES)

    def get(self, name: str | None = None) -> Provider:
        name = name or self.current_name
        if name not in PROVIDER_CLASSES:
            raise ProviderError(f"Unknown provider '{name}'. Available: {', '.join(PROVIDER_CLASSES)}")
        if name not in self._cache:
            if self._factory:
                self._cache[name] = self._factory(name)
            else:
                cls = PROVIDER_CLASSES[name]
                kwargs = {}
                override = os.environ.get(f"{name.upper()}_BASE_URL", "").strip()
                if override:  # self-hosted NIM, proxies, or test servers
                    kwargs["base_url"] = override
                self._cache[name] = cls(get_key(cls.key_env), **kwargs)
        prov = self._cache[name]
        # Providers are cached for the whole app session, so read the setting on every access:
        # otherwise "Retries after failures" only took effect after a restart.
        prov.max_retries = max(0, self.settings.get_int("agent.max_retries", 3))
        return prov

    def refresh(self) -> None:
        """Drop cached providers (e.g. after keys change)."""
        self._cache.clear()

    @property
    def current_name(self) -> str:
        n = self.settings.get("provider")
        return n if n in PROVIDER_CLASSES else "nvidia"

    @property
    def current(self) -> Provider:
        return self.get(self.current_name)

    def set_provider(self, name: str) -> None:
        name = name.lower().strip()
        aliases = {"nim": "nvidia", "google": "gemini"}
        name = aliases.get(name, name)
        if name not in PROVIDER_CLASSES:
            raise ProviderError(f"Unknown provider '{name}'. Available: {', '.join(PROVIDER_CLASSES)}")
        self.settings.set("provider", name)

    # ---- models
    def current_model(self, name: str | None = None) -> str:
        name = name or self.current_name
        return self.settings.get(f"model.{name}") or PROVIDER_CLASSES[name].default_model

    def set_model(self, model_id: str, name: str | None = None) -> None:
        model_id = model_id.strip()
        if not model_id:
            raise ProviderError("Model ID cannot be empty.")
        self.settings.set(f"model.{name or self.current_name}", model_id)

    def discover_models(self, name: str | None = None, force: bool = False) -> tuple[list[str], str | None]:
        """Return (models, warning). Falls back to a built-in list when discovery fails."""
        name = name or self.current_name
        prov = self.get(name)
        if not force and name in self._model_cache:
            return self._model_cache[name], None
        try:
            models = prov.list_models()
            if models:
                self._model_cache[name] = models
                return models, None
            return list(prov.fallback_models), "Provider returned no models; showing suggested defaults."
        except ProviderError as e:
            return list(prov.fallback_models), f"Model discovery failed ({e}); showing suggested defaults."
        except Exception as e:  # network libs raise many types
            return list(prov.fallback_models), f"Model discovery failed ({e.__class__.__name__}); showing suggested defaults."
