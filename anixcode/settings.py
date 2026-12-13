"""Settings (settings.json) and API keys (auth.json, readable only by you)."""
from __future__ import annotations

import dataclasses
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

APP = "anixcode"
PERMISSION_VALUES = ("ask", "allow", "deny")


def config_dir() -> Path:
    if env := os.environ.get("ANIXCODE_HOME"):
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / APP
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / APP


@dataclass
class Settings:
    provider: str = ""
    model: str = ""
    theme: str = "anix"
    animations: bool = True
    # "ask" | "allow" | "deny" for tools that change things. Reading is always allowed.
    permissions: dict[str, str] = field(default_factory=lambda: {"edit": "ask", "exec": "ask"})
    max_steps: int = 0  # 0 = unlimited (stop anytime with Esc)
    full_access: bool = False  # the agent edits and runs commands without asking
    confirm_dangerous: bool = False  # if true, dangerous shell commands still ask even in full_access
    protect_secrets: bool = True  # warn/ask before reading .env, private keys, credentials
    reasoning_effort: str = ""  # "" | "low" | "medium" | "high"
    small_model: str = ""  # cheaper/faster model for subagent, /compact, /btw, and model:fast commands
    fallback_models: list[str] = field(default_factory=list)  # auto-failover models on 429/402/5xx
    eco_mode: bool = True  # Token Saver mode (on by default): tighter tool caps, earlier pruning, compact prompt
    session_budget: float = 0.0  # optional USD cap per session (0 = unlimited)
    prune_at_tokens: int = 55_000  # cheap micro-pruning threshold in tokens (0 = only at 80% window)
    command_allow: list[str] = field(default_factory=list)  # shell patterns always allowed (e.g. "pytest*")
    command_deny: list[str] = field(default_factory=list)  # shell patterns always blocked (even in full_access)
    hooks: dict[str, str] = field(default_factory=dict)  # e.g. {"post_edit": "ruff check {path}"}
    auto_diagnostics: bool = True  # automatic LSP + syntax/linter feedback after edit/write
    goal_max_rounds: int = 8  # auto-continuation rounds for /goal
    language: str = ""  # "ru" | "en"; empty = system language (applied on restart)
    context_window: int = 0  # model context size in tokens; 0 = guess from the model name
    airpc: bool = True  # report activity to AI-RPC (Discord status) when it is running
    # Your own OpenAI-compatible providers: [{"id": "user:...", "name": ..., "base_url": ...}]
    custom_providers: list[dict[str, Any]] = field(default_factory=list)
    # MCP servers, same shape as "mcpServers" in Claude Desktop / Cursor (see anixcode/mcp.py)
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    recent_projects: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return bool(self.provider and self.model)


def _write_private(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        tmp.chmod(0o600)
    except OSError:
        pass
    os.replace(tmp, path)


def load_settings(base: Path | None = None) -> Settings:
    path = (base or config_dir()) / "settings.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    known = {f.name for f in dataclasses.fields(Settings)}
    if raw.get("theme") == "tokyo-night" and "animations" not in raw:
        raw["theme"] = "anix"  # 0.1.0 saved its old default theme; switch to the new default once
    if raw.get("theme") == "opencode":
        raw["theme"] = "noir"  # renamed in 0.8
    if raw.get("max_steps") == 50:
        raw["max_steps"] = 0  # old default cap removed; 0 = unlimited
    s = Settings(**{k: v for k, v in raw.items() if k in known})
    s.permissions = {k: v for k, v in dict(s.permissions).items() if v in PERMISSION_VALUES}
    s.custom_providers = [
        d for d in (s.custom_providers if isinstance(s.custom_providers, list) else [])
        if isinstance(d, dict) and str(d.get("id", "")).startswith("user:")
        and isinstance(d.get("name"), str) and isinstance(d.get("base_url"), str)
    ]
    s.recent_projects = [p for p in (s.recent_projects if isinstance(s.recent_projects, list) else [])
                         if isinstance(p, str)]
    s.mcp_servers = {str(k): v for k, v in (s.mcp_servers.items() if isinstance(s.mcp_servers, dict) else [])
                     if isinstance(v, dict)}
    s.command_allow = [str(x) for x in (s.command_allow if isinstance(s.command_allow, list) else []) if isinstance(x, str)]
    s.command_deny = [str(x) for x in (s.command_deny if isinstance(s.command_deny, list) else []) if isinstance(x, str)]
    s.fallback_models = [str(x).strip() for x in (s.fallback_models if isinstance(s.fallback_models, list) else [])
                         if isinstance(x, str) and str(x).strip()]
    s.small_model = str(s.small_model).strip() if isinstance(s.small_model, str) else ""
    s.eco_mode = bool(s.eco_mode)
    try:
        s.session_budget = max(0.0, float(s.session_budget or 0.0))
    except (TypeError, ValueError):
        s.session_budget = 0.0
    try:
        s.prune_at_tokens = max(0, int(s.prune_at_tokens))
    except (TypeError, ValueError):
        s.prune_at_tokens = 55_000
    s.hooks = {str(k): str(v) for k, v in (s.hooks.items() if isinstance(s.hooks, dict) else [])
               if isinstance(k, str) and isinstance(v, str)}
    s.auto_diagnostics = bool(s.auto_diagnostics)
    if s.reasoning_effort not in ("", "low", "medium", "high"):
        s.reasoning_effort = ""
    return s


def load_project_mcp(root: Path) -> dict[str, dict[str, Any]]:
    """Load project-local MCP server configs from .anixcode/mcp.json or .mcp.json."""
    merged: dict[str, dict[str, Any]] = {}
    for rel in (".mcp.json", ".anixcode/mcp.json", ".anixcode/settings.json"):
        p = root / rel
        if not p.is_file():
            continue
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        block = raw.get("mcpServers") if "mcpServers" in raw else raw.get("mcp_servers")
        if isinstance(block, dict):
            for k, v in block.items():
                if isinstance(v, dict):
                    merged[str(k)] = v
    return merged


def load_project_hooks(root: Path) -> dict[str, str]:
    """Load optional project hooks from .anixcode/settings.json."""
    p = root / ".anixcode" / "settings.json"
    if not p.is_file():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    hooks = raw.get("hooks") if isinstance(raw, dict) else None
    if not isinstance(hooks, dict):
        return {}
    return {str(k): str(v) for k, v in hooks.items() if isinstance(k, str) and isinstance(v, str)}


def save_settings(s: Settings, base: Path | None = None) -> None:
    _write_private((base or config_dir()) / "settings.json", dataclasses.asdict(s))


@dataclass
class Credentials:
    api_key: str = ""
    base_url: str = ""  # overrides the provider default (required for "custom")
    extra_keys: list[str] = field(default_factory=list)  # optional backup API keys for 429/402 rotation

    def all_keys(self) -> list[str]:
        keys: list[str] = []
        for raw in (self.api_key, *(self.extra_keys or ())):
            for part in str(raw or "").replace("\n", ",").split(","):
                k = part.strip()
                if k and k not in keys:
                    keys.append(k)
        return keys


def load_auth(base: Path | None = None) -> dict[str, Credentials]:
    path = (base or config_dir()) / "auth.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out: dict[str, Credentials] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        extra = v.get("extra_keys")
        extra_list = [str(x).strip() for x in extra if isinstance(x, str) and str(x).strip()] if isinstance(extra, list) else []
        out[k] = Credentials(
            api_key=str(v.get("api_key", "")),
            base_url=str(v.get("base_url", "")),
            extra_keys=extra_list,
        )
    return out


def save_auth(auth: dict[str, Credentials], base: Path | None = None) -> None:
    _write_private((base or config_dir()) / "auth.json", {k: dataclasses.asdict(v) for k, v in auth.items()})


def mask(key: str) -> str:
    return f"{key[:4]}…{key[-4:]}" if len(key) > 12 else "•" * len(key)
