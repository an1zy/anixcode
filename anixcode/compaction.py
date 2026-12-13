"""Keeping long sessions inside the model's context window.

1. prune: old, big tool outputs are replaced with a short note (cheap, no model call);
2. summarize: if that is not enough, everything except the last turns is summarized by the model.
"""
from __future__ import annotations
from .i18n import tr
from .images import IMAGE_TOKEN_ESTIMATE, content_image_count, content_text

import json
from typing import Any

# Rough context sizes by model name (first match wins). Override with settings.context_window.
CONTEXT_HINTS: tuple[tuple[str, int], ...] = (
    ("gemini", 1_000_000), ("gpt-4.1", 1_000_000), ("gpt-5", 400_000), ("claude", 200_000), ("o3", 200_000),
    ("o4", 200_000), ("grok-4", 256_000), ("grok-3", 131_072), ("qwen3", 131_072), ("gpt-4o", 128_000),
    ("deepseek", 128_000), ("qwen", 128_000), ("llama", 128_000), ("mistral", 128_000), ("kimi", 128_000),
    ("glm", 128_000), ("grok", 128_000),
)
DEFAULT_WINDOW = 64_000
COMPACT_AT = 0.8  # compact when the history reaches 80% of the window
PRUNED = "[old tool output removed to save context; run the tool again if you need it]"
SUPERSEDED_READ = "[earlier read of this file superseded by a newer read below]"
PRUNED_IMAGE = "[old image removed to save context]"
SUMMARY_PREFIX = "[Summary of the earlier conversation]"

SUMMARIZE_PROMPT = """You compress a coding session so the agent can continue it with less context.
Write a concise summary that keeps every specific detail needed to continue:
- the user's goal and requirements, and decisions made;
- files read or changed (exact paths) and what was changed;
- commands run and their important results or errors;
- the current state and what remains to be done.
Use short bullet points. Write in the language the user writes in."""


def context_window(model: str, override: int = 0) -> int:
    if override > 0:
        return override
    low = model.lower()
    return next((size for key, size in CONTEXT_HINTS if key in low), DEFAULT_WINDOW)


def _message_chars(m: dict[str, Any]) -> int:
    content = m.get("content")
    if isinstance(content, list):
        chars = 0
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                chars += IMAGE_TOKEN_ESTIMATE * 3
            else:
                chars += len(json.dumps(part, ensure_ascii=False))
        rest = {k: v for k, v in m.items() if k != "content"}
        return chars + len(json.dumps(rest, ensure_ascii=False))
    return len(json.dumps(m, ensure_ascii=False))


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """~3 characters per token: deliberately pessimistic (code and Cyrillic tokenize worse than English)."""
    return sum(_message_chars(m) for m in messages) // 3


_SYNTHETIC_USER_PREFIXES = (
    SUMMARY_PREFIX,
    "[The user undid ",
    "[The user re-applied ",
)


def _user_turn_starts(messages: list[dict[str, Any]]) -> list[int]:
    return [i for i, m in enumerate(messages)
            if m.get("role") == "user" and not content_text(m.get("content")).startswith(_SYNTHETIC_USER_PREFIXES)]


def _prune_images(content: list[Any]) -> tuple[list[Any], int]:
    new_parts: list[Any] = []
    saved = 0
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            saved += IMAGE_TOKEN_ESTIMATE * 3 - len(PRUNED_IMAGE)
            new_parts.append({"type": "text", "text": PRUNED_IMAGE})
        else:
            new_parts.append(part)
    return new_parts, saved


def prune(messages: list[dict[str, Any]], keep_turns: int = 2, min_chars: int = 1500) -> int:
    """Shrink big tool outputs and drop old images older than the last ``keep_turns`` turns. Returns characters saved."""
    starts = _user_turn_starts(messages)
    limit = starts[-keep_turns] if len(starts) >= keep_turns else 0
    saved = 0
    for m in messages[:limit]:
        content = m.get("content")
        if m.get("role") == "tool" and isinstance(content, str) and len(content) > min_chars:
            saved += len(content) - len(PRUNED)
            m["content"] = PRUNED
        elif m.get("role") == "user" and isinstance(content, list):
            new_parts, img_saved = _prune_images(content)
            if img_saved:
                saved += img_saved
                m["content"] = new_parts
    return saved


def split_point(messages: list[dict[str, Any]], keep_turns: int = 2) -> int:
    """Index where the kept tail starts (always at a user message, so tool calls stay paired)."""
    starts = _user_turn_starts(messages)
    if len(starts) <= keep_turns:
        return starts[-1] if len(starts) > 1 else 0
    return starts[-keep_turns]


def transcript(messages: list[dict[str, Any]], max_chars: int) -> str:
    lines: list[str] = []
    for m in messages:
        role, raw = m.get("role"), m.get("content")
        if role == "tool":
            lines.append(f"[tool result] {str(raw or '')[:600]}")
            continue
        text = content_text(raw)
        n_imgs = content_image_count(raw)
        if n_imgs:
            tag = f"[{n_imgs} image(s) attached]"
            text = f"{text} {tag}".strip()
        if text:
            lines.append(f"[{role}] {text}")
        for call in m.get("tool_calls") or []:
            fn = call.get("function", {})
            lines.append(f"[{role} calls {fn.get('name')}] {str(fn.get('arguments', ''))[:400]}")
    text = "\n".join(lines)
    return text if len(text) <= max_chars else "…(older part cut)…\n" + text[-max_chars:]


def dedupe_reads(messages: list[dict[str, Any]], min_chars: int = 800) -> int:
    """Replace older duplicate read() outputs for the same file slice with a tiny stub. Returns chars saved."""
    # Map tool_call_id -> (norm_path, offset, limit) for every 'read' call
    read_calls: dict[str, tuple[str, int, int]] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name") != "read":
                continue
            cid = tc.get("id")
            if not cid:
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError:
                continue
            if not isinstance(args, dict):
                continue
            raw_path = str(args.get("path") or "").strip().replace("\\", "/")
            if not raw_path:
                continue
            offset = int(args.get("offset") or 1)
            limit = int(args.get("limit") or 0)
            read_calls[cid] = (raw_path, offset, limit)

    # Walk backwards so the newest read of each (path, offset, limit) or full file wins
    seen_exact: set[tuple[str, int, int]] = set()
    seen_full: set[str] = set()
    saved = 0
    for m in reversed(messages):
        if m.get("role") != "tool":
            continue
        cid = m.get("tool_call_id")
        if not cid or cid not in read_calls:
            continue
        content = m.get("content")
        if not isinstance(content, str) or len(content) < min_chars or content in (PRUNED, SUPERSEDED_READ):
            continue
        key = read_calls[cid]
        path, offset, limit = key
        is_full = offset == 1 and limit == 0 and "(lines " not in content[-120:]
        if key in seen_exact or path in seen_full:
            saved += len(content) - len(SUPERSEDED_READ)
            m["content"] = SUPERSEDED_READ
        else:
            seen_exact.add(key)
            if is_full:
                seen_full.add(path)
    return saved


def context_breakdown(messages: list[dict[str, Any]], system_text: str = "",
                      rules_text: str = "", tool_schemas: list[dict[str, Any]] | None = None,
                      window: int = DEFAULT_WINDOW) -> dict[str, Any]:
    """Estimate token usage per category for /context diagnostics."""
    rules_tok = len(rules_text) // 3
    system_tok = max(0, len(system_text) // 3 - rules_tok)

    builtin_tools_tok = 0
    mcp_tools_tok = 0
    mcp_by_server: dict[str, int] = {}
    for schema in tool_schemas or []:
        toks = len(json.dumps(schema, ensure_ascii=False)) // 3
        name = str((schema.get("function") or {}).get("name") or "")
        if name.startswith("mcp__"):
            mcp_tools_tok += toks
            srv = name.split("__", 2)[1] if "__" in name[5:] else "mcp"
            mcp_by_server[srv] = mcp_by_server.get(srv, 0) + toks
        else:
            builtin_tools_tok += toks

    call_names: dict[str, str] = {}
    user_tok = 0
    assistant_tok = 0
    tool_tok = 0
    heavy_tools: list[tuple[int, str]] = []
    for m in messages:
        role = m.get("role")
        toks = _message_chars(m) // 3
        if role == "user":
            user_tok += toks
        elif role == "assistant":
            assistant_tok += toks
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                cid = tc.get("id")
                if cid:
                    arg_preview = str(fn.get("arguments") or "")[:40]
                    call_names[cid] = f"{fn.get('name', '?')} {arg_preview}".strip()
        elif role == "tool":
            tool_tok += toks
            label = call_names.get(str(m.get("tool_call_id") or ""), "tool")
            heavy_tools.append((toks, label))

    heavy_tools.sort(key=lambda x: x[0], reverse=True)
    total = system_tok + rules_tok + builtin_tools_tok + mcp_tools_tok + user_tok + assistant_tok + tool_tok
    return {
        "system": system_tok,
        "rules": rules_tok,
        "tools_builtin": builtin_tools_tok,
        "tools_mcp": mcp_tools_tok,
        "mcp_by_server": mcp_by_server,
        "user": user_tok,
        "assistant": assistant_tok,
        "tool_outputs": tool_tok,
        "top_tools": heavy_tools[:3],
        "total": total,
        "window": window,
    }


def rebuild(summary: str, tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary.strip()}"},
        {"role": "assistant", "content": tr("Понял контекст, продолжаю с того же места.")},
        *tail,
    ]
