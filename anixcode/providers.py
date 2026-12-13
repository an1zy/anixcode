"""Known OpenAI-compatible providers, plus the user's own ones (stored in settings.json)."""
from __future__ import annotations
from .i18n import tr

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .settings import Credentials, Settings


@dataclass(frozen=True)
class Provider:
    id: str
    name: str
    base_url: str
    needs_key: bool = True
    default_model: str = ""
    key_url: str = ""  # where to get a key
    hint: str = ""  # short plain-language note for beginners
    env_vars: tuple[str, ...] = ()  # automatic env-var fallback when auth.json has no key

    @property
    def is_user(self) -> bool:
        return self.id.startswith("user:")


PROVIDERS: tuple[Provider, ...] = (
    Provider("deepseek", "DeepSeek", "https://api.deepseek.com/v1", default_model="deepseek-chat",
             key_url="https://platform.deepseek.com/api_keys",
             hint=tr("Недорого и отлично подходит для старта с кодом"),
             env_vars=("DEEPSEEK_API_KEY",)),
    Provider("openai", "OpenAI", "https://api.openai.com/v1", default_model="gpt-4.1",
             key_url="https://platform.openai.com/api-keys",
             hint=tr("GPT-4.1 / GPT-4o / o3 — стабильное качество и быстрые правки"),
             env_vars=("OPENAI_API_KEY",)),
    Provider("anthropic", "Anthropic (Claude)", "https://api.anthropic.com/v1/",
             default_model="claude-sonnet-4-20250514",
             key_url="https://console.anthropic.com/settings/keys",
             hint=tr("Нативный API с автоматическим кэшированием промптов (экономит токены)"),
             env_vars=("ANTHROPIC_API_KEY",)),
    Provider("gemini", "Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
             default_model="gemini-2.5-flash",
             key_url="https://aistudio.google.com/apikey",
             hint=tr("Огромный контекст 1M токенов, есть бесплатный тариф в AI Studio"),
             env_vars=("GEMINI_API_KEY", "GOOGLE_API_KEY")),
    Provider("github", "GitHub Models", "https://models.github.ai/inference",
             needs_key=False, default_model="openai/gpt-4.1",
             key_url="https://github.com/settings/tokens",
             hint=tr("Использует GITHUB_TOKEN или активную авторизацию GitHub CLI (gh auth token)"),
             env_vars=("GITHUB_TOKEN", "GH_TOKEN")),
    Provider("groq", "Groq", "https://api.groq.com/openai/v1", default_model="llama-3.3-70b-versatile",
             key_url="https://console.groq.com/keys",
             hint=tr("Мгновенная скорость ответов, есть бесплатный лимит"),
             env_vars=("GROQ_API_KEY",)),
    Provider("openrouter", "OpenRouter", "https://openrouter.ai/api/v1", default_model="anthropic/claude-sonnet-4",
             key_url="https://openrouter.ai/keys",
             hint=tr("Один ключ для сотен моделей (Claude, GPT, DeepSeek, бесплатные модели)"),
             env_vars=("OPENROUTER_API_KEY",)),
    Provider("xai", "xAI (Grok)", "https://api.x.ai/v1", default_model="grok-3",
             key_url="https://console.x.ai",
             hint=tr("Модели Grok с большим контекстом"),
             env_vars=("XAI_API_KEY",)),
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


def _gh_cli_token() -> str:
    gh = shutil.which("gh")
    if not gh:
        return ""
    extra = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        res = subprocess.run([gh, "auth", "token"], capture_output=True, text=True, timeout=2, check=False, **extra)
        return res.stdout.strip() if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def resolve_api_keys(provider_id: str, cred: Credentials | None = None,
                     settings: Settings | None = None) -> list[str]:
    """Return API keys from auth.json, falling back to provider env vars or `gh auth token`."""
    keys = cred.all_keys() if cred is not None else []
    if keys:
        return keys
    p = get(provider_id, settings)
    for var in p.env_vars:
        val = (os.environ.get(var) or "").strip()
        if val:
            return [val]
    if provider_id == "github":
        if tok := _gh_cli_token():
            return [tok]
    return []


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
