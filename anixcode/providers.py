"""Known OpenAI-compatible providers, plus the user's own ones (stored in settings.json)."""
from __future__ import annotations
from .i18n import tr

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .settings import Settings


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    base_url: str
    needs_key: bool = True
    default_model: str = ""
    key_url: str = ""  # where to get a key
    hint: str = ""  # short plain-language note for beginners

    @property
    def is_user(self) -> bool:
        return self.id.startswith("user:")


PROVIDERS: tuple[Provider, ...] = (
    Provider("deepseek", "DeepSeek", "https://api.deepseek.com/v1", default_model="deepseek-chat",
             key_url="https://platform.deepseek.com/api_keys",
             hint=tr("Недорого и отлично подходит для старта с кодом")),
    Provider("openai", "OpenAI", "https://api.openai.com/v1", default_model="gpt-4.1",
             key_url="https://platform.openai.com/api-keys",
             hint=tr("GPT-4.1 / GPT-4o / o3 — стабильное качество и быстрые правки")),
    Provider("anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1/",
             default_model="claude-sonnet-4-20250514",
             key_url="https://console.anthropic.com/settings/keys",
             hint=tr("Нативный API с автоматическим кэшированием промптов (экономит токены)")),
    Provider("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
             default_model="gemini-2.5-flash",
             key_url="https://aistudio.google.com/apikey",
             hint=tr("Огромный контекст 1M токенов, есть бесплатный тариф в AI Studio")),
    Provider("groq", "Groq", "https://api.groq.com/openai/v1", default_model="llama-3.3-70b-versatile",
             key_url="https://console.groq.com/keys",
             hint=tr("Мгновенная скорость ответов, есть бесплатный лимит")),
    Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", default_model="anthropic/claude-sonnet-4",
             key_url="https://openrouter.ai/keys",
             hint=tr("Один ключ для сотен моделей (Claude, GPT, DeepSeek, бесплатные модели)")),
    Provider("xai", "xAI (Grok)", "https://api.x.ai/v1", default_model="grok-3",
             key_url="https://console.x.ai",
             hint=tr("Модели Grok с большим контекстом")),
    Provider("anix", tr("ANIX Router (локально)"), "http://localhost:3001/v1", needs_key=False,
             hint=tr("Локальный роутер ANIX — ключ не нужен")),
    Provider("zero-bill", tr("Zero-Bill Router (локально)"), "http://localhost:8787/v1", needs_key=False,
             hint=tr("Локальный роутер бесплатных API — ключ не нужен")),
    Provider("ollama", tr("Ollama (локально)"), "http://localhost:11434/v1", needs_key=False,
             default_model="qwen2.5-coder:7b",
             hint=tr("Бесплатно и офлайн на вашем ПК — нажмите «Список моделей»")),
    Provider("lmstudio", tr("LM Studio (локально)"), "http://localhost:1234/v1", needs_key=False,
             hint=tr("Локальные модели из LM Studio — ключ не нужен")),
    Provider("custom", tr("Свой сервер (OpenAI-совместимый)"), "", needs_key=False,
             hint=tr("Любой совместимый сервер или прокси с адресом /v1")),
)
BY_ID = {p.id: p for p in PROVIDERS}


def user_providers(settings: Settings | None) -> list[Provider]:
    if settings is None:
        return []
    return [Provider(d["id"], d["name"], d["base_url"], needs_key=False) for d in settings.custom_providers]


def all_providers(settings: Settings | None) -> list[Provider]:
    """The user's own providers first, then the built-in ones."""
    return [*user_providers(settings), *PROVIDERS]


def get(provider_id: str, settings: Settings | None = None) -> Provider:
    for p in user_providers(settings):
        if p.id == provider_id:
            return p
    return BY_ID.get(provider_id) or BY_ID["custom"]


def make_id(name: str, existing: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "provider"
    candidate, n = f"user:{slug}", 2
    while candidate in existing:
        candidate, n = f"user:{slug}-{n}", n + 1
    return candidate
