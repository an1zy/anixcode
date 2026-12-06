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


def _user_turn_starts(messages: list[dict[str, Any]]) -> list[int]:
    return [i for i, m in enumerate(messages)
            if m.get("role") == "user" and not content_text(m.get("content")).startswith(SUMMARY_PREFIX)]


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


def rebuild(summary: str, tail: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{summary.strip()}"},
        {"role": "assistant", "content": tr("Понял контекст, продолжаю с того же места.")},
        *tail,
    ]
