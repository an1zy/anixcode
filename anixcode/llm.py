"""OpenAI-compatible chat client with streaming and tool calls."""
from __future__ import annotations
from .i18n import tr

import json
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


class LLMError(Exception):
    """A readable error for the user (bad key, no money, model not found, …)."""

    def __init__(self, message: str, status: int | None = None, raw: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.raw = raw


RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529})
MAX_ATTEMPTS = 5
_OVERFLOW_HINTS = ("context length", "context_length", "maximum context", "context window", "too many tokens",
                   "prompt is too long", "reduce the length", "token limit", "input is too long", "too long")


def retry_delay(attempt: int, retry_after: str | None = None) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based): honours Retry-After, else 1.5, 3, 6, 12 s."""
    if retry_after:
        try:
            return min(30.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
    return min(30.0, 1.5 * 2 ** attempt)


def is_context_overflow(error: LLMError) -> bool:
    text = f"{error} {error.raw}".lower()
    return error.status in (400, 413, 422) and any(h in text for h in _OVERFLOW_HINTS)


@dataclass
class Usage:
    prompt: int = 0
    completion: int = 0
    cached: int = 0
    cache_write: int = 0


@dataclass
class RateLimitInfo:
    remaining_requests: int | None = None
    limit_requests: int | None = None
    remaining_tokens: int | None = None
    limit_tokens: int | None = None
    reset_requests: str = ""
    reset_tokens: str = ""

    @property
    def has_data(self) -> bool:
        return any(v is not None for v in (
            self.remaining_requests, self.limit_requests, self.remaining_tokens, self.limit_tokens,
        ))


@dataclass
class BalanceInfo:
    provider: str
    summary: str
    remaining_usd: float | None = None
    used_usd: float | None = None
    currency: str = "USD"
    is_free_tier: bool = False


def _int_header(headers: Any, *names: str) -> int | None:
    for name in names:
        val = headers.get(name)
        if val is not None:
            try:
                return int(str(val).strip())
            except ValueError:
                pass
    return None


def parse_rate_limit_headers(headers: Any) -> RateLimitInfo | None:
    """Extract rate-limit headers from OpenAI, Anthropic, Groq, or OpenRouter responses."""
    info = RateLimitInfo(
        remaining_requests=_int_header(
            headers, "x-ratelimit-remaining-requests", "anthropic-ratelimit-requests-remaining",
        ),
        limit_requests=_int_header(
            headers, "x-ratelimit-limit-requests", "anthropic-ratelimit-requests-limit",
        ),
        remaining_tokens=_int_header(
            headers, "x-ratelimit-remaining-tokens", "anthropic-ratelimit-tokens-remaining",
            "anthropic-ratelimit-input-tokens-remaining",
        ),
        limit_tokens=_int_header(
            headers, "x-ratelimit-limit-tokens", "anthropic-ratelimit-tokens-limit",
            "anthropic-ratelimit-input-tokens-limit",
        ),
        reset_requests=str(
            headers.get("x-ratelimit-reset-requests") or headers.get("anthropic-ratelimit-requests-reset") or ""
        ).strip(),
        reset_tokens=str(
            headers.get("x-ratelimit-reset-tokens") or headers.get("anthropic-ratelimit-tokens-reset") or ""
        ).strip(),
    )
    return info if info.has_data else None


# Rough USD per 1M tokens: (model_substring, input_per_M, output_per_M, cached_per_M).
_PRICING: tuple[tuple[str, float, float, float], ...] = (
    ("claude-opus-4-5", 5.0, 25.0, 0.5),
    ("claude-opus-4", 15.0, 75.0, 1.5),
    ("claude-sonnet-4", 3.0, 15.0, 0.3),
    ("claude-3-7-sonnet", 3.0, 15.0, 0.3),
    ("claude-3-5-sonnet", 3.0, 15.0, 0.3),
    ("claude-haiku-4", 1.0, 5.0, 0.1),
    ("claude-3-5-haiku", 0.8, 4.0, 0.08),
    ("deepseek-reasoner", 0.55, 2.19, 0.14),
    ("deepseek", 0.27, 1.10, 0.07),
    ("gpt-4.1-mini", 0.4, 1.6, 0.1),
    ("gpt-4.1-nano", 0.1, 0.4, 0.025),
    ("gpt-4.1", 2.0, 8.0, 0.5),
    ("gpt-4o-mini", 0.15, 0.6, 0.075),
    ("gpt-4o", 2.5, 10.0, 1.25),
    ("gpt-5-mini", 0.25, 2.0, 0.025),
    ("gpt-5-nano", 0.05, 0.4, 0.005),
    ("gpt-5", 1.25, 10.0, 0.125),
    ("o3-mini", 1.1, 4.4, 0.55),
    ("o4-mini", 1.1, 4.4, 0.275),
    ("o3", 2.0, 8.0, 0.5),
    ("gemini-2.5-pro", 1.25, 10.0, 0.31),
    ("gemini-2.5-flash", 0.15, 0.6, 0.0375),
    ("gemini-3", 1.25, 10.0, 0.31),
    ("gemini", 0.3, 2.5, 0.075),
    ("grok-4", 3.0, 15.0, 0.75),
    ("grok-3-mini", 0.3, 0.5, 0.075),
    ("grok", 3.0, 15.0, 0.75),
    ("qwen3-coder", 0.3, 1.2, 0.075),
)


def estimate_cost(model: str, tokens_in: int, tokens_out: int, tokens_cached: int = 0,
                  tokens_cache_write: int = 0) -> float | None:
    """Rough USD estimate for the session, or None for unknown/local models."""
    low = model.lower()
    row = next((r for r in _PRICING if r[0] in low), None)
    if row is None:
        return None
    _, pin, pout, pcached = row
    uncached = max(0, tokens_in - tokens_cached - tokens_cache_write)
    pwrite = pin * 1.25  # Anthropic ephemeral prompt cache write surcharge (+25%)
    return (uncached * pin + tokens_cached * pcached + tokens_cache_write * pwrite + tokens_out * pout) / 1_000_000


def estimate_cache_savings(model: str, tokens_cached: int) -> float | None:
    """Estimated USD saved by prompt cache hits."""
    if tokens_cached <= 0:
        return None
    low = model.lower()
    row = next((r for r in _PRICING if r[0] in low), None)
    if row is None:
        return None
    _, pin, _, pcached = row
    diff = max(0.0, pin - pcached)
    return (tokens_cached * diff) / 1_000_000 if diff > 0 else None


def format_cost(cost: float | None) -> str:
    if cost is None or cost <= 0:
        return ""
    if cost < 0.005:
        return f"~${cost:.4f}"
    return f"~${cost:.2f}"


def _apply_openrouter_cache_control(model: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Add OpenRouter prompt cache_control breakpoints for Claude/Gemini models routed via OpenRouter."""
    low = model.lower()
    if not any(k in low for k in ("claude", "anthropic", "gemini")):
        return messages
    out: list[dict[str, Any]] = [dict(m) for m in messages]
    # Mark system prompt for caching
    for m in out:
        if m.get("role") == "system" and isinstance(m.get("content"), str) and m["content"].strip():
            m["content"] = [{"type": "text", "text": m["content"], "cache_control": {"type": "ephemeral"}}]
            break
    # Mark latest user message for multi-turn prefix caching
    for m in reversed(out):
        if m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                m["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            elif isinstance(content, list) and content:
                parts = [dict(p) if isinstance(p, dict) else p for p in content]
                if isinstance(parts[-1], dict):
                    parts[-1]["cache_control"] = {"type": "ephemeral"}
                m["content"] = parts
            break
    return out


@dataclass
class TextDelta:
    text: str


@dataclass
class ReasoningDelta:
    text: str


@dataclass
class Retrying:
    attempt: int
    max_attempts: int
    delay: float
    reason: str


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text as the model wrote it

    def parse_args(self) -> dict[str, Any]:
        if not self.arguments.strip():
            return {}
        data = json.loads(self.arguments)
        if not isinstance(data, dict):
            raise ValueError("arguments must be a JSON object")
        return data


@dataclass
class Completion:
    text: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Usage | None = None
    thinking_blocks: list[dict[str, Any]] = field(default_factory=list)


class ChatStreamParser:
    """Accumulates an SSE chat stream (OpenAI format, DeepSeek reasoning, split tool calls)."""

    def __init__(self) -> None:
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: dict[int, dict[str, str]] = {}
        self._finish: str | None = None
        self._usage: Usage | None = None

    def feed_line(self, line: str) -> list[TextDelta | ReasoningDelta]:
        line = line.strip()
        if not line.startswith("data:"):
            return []
        payload = line[5:].strip()
        if payload == "[DONE]":
            return []
        try:
            obj = json.loads(payload)
        except ValueError:
            return []
        if not isinstance(obj, dict):
            return []
        if obj.get("error"):
            err = obj["error"]
            msg = err.get("message", err) if isinstance(err, dict) else err
            raise LLMError(tr('Провайдер вернул ошибку: {0}', msg), raw=str(msg))
        usage = obj.get("usage")
        if isinstance(usage, dict):
            details = usage.get("prompt_tokens_details") or {}
            cached = int(details.get("cached_tokens") or usage.get("prompt_cache_hit_tokens") or 0)
            cache_write = int(details.get("cache_write_tokens") or usage.get("cache_creation_input_tokens") or 0)
            self._usage = Usage(
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                cached=cached,
                cache_write=cache_write,
            )
        events: list[TextDelta | ReasoningDelta] = []
        for choice in obj.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or {}
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                self._reasoning.append(reasoning)
                events.append(ReasoningDelta(reasoning))
            content = delta.get("content")
            if isinstance(content, str) and content:
                self._text.append(content)
                events.append(TextDelta(content))
            for tc in delta.get("tool_calls") or []:
                slot = self._calls.setdefault(int(tc.get("index", len(self._calls))), {"id": "", "name": "", "args": ""})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name") and not slot["name"]:
                    slot["name"] = fn["name"]
                args = fn.get("arguments")
                if isinstance(args, dict):
                    slot["args"] = json.dumps(args)
                elif isinstance(args, str):
                    slot["args"] += args
            if choice.get("finish_reason"):
                self._finish = choice["finish_reason"]
        return events

    def result(self) -> Completion:
        calls = [
            ToolCall(slot["id"] or f"call_{uuid.uuid4().hex[:12]}", slot["name"], slot["args"])
            for _, slot in sorted(self._calls.items())
            if slot["name"]
        ]
        return Completion("".join(self._text), "".join(self._reasoning), calls, self._finish, self._usage)


def friendly_error(status: int, body: str, base_url: str) -> str:
    detail = body.strip()
    try:
        data = json.loads(body)
        err = data.get("error", data) if isinstance(data, dict) else data
        detail = err.get("message", str(err)) if isinstance(err, dict) else str(err)
    except ValueError:
        pass
    detail = detail[:300]
    low = detail.lower()
    if status == 400 and any(k in low for k in ("image_url", "vision", "multimodal", "does not support image",
                                                 "image input", "unknown variant `image_url`")):
        head = tr("Запрос отклонён (400). Похоже, выбранная модель не поддерживает изображения (vision).")
        return f"{head}\n{detail}" if detail else head
    hints = {
        400: tr("Запрос отклонён (400). Возможно, модель не поддерживает инструменты."),
        401: tr("API-ключ не подходит (401). Поменяйте его: /connect"),
        402: tr("На балансе провайдера закончились деньги (402)."),
        403: tr("Нет доступа (403). Проверьте ключ и права на модель."),
        404: tr('Модель или адрес не найдены (404). Адрес: {0}', base_url),
        429: tr("Слишком много запросов или исчерпан лимит (429). Подождите немного."),
    }
    head = hints.get(status) or (tr('Сервер провайдера ответил ошибкой {0}.', status) if status >= 500 else tr('Ошибка {0}.', status))
    return f"{head}\n{detail}" if detail else head


class _BaseHTTPClient:
    """Shared httpx client lifecycle, API-key rotation, and /models listing."""

    _auth_header = "Authorization"
    _auth_prefix = "Bearer "
    _extra_headers: dict[str, str] = {}

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 300.0,
                 reasoning_effort: str = "", api_keys: list[str] | None = None) -> None:
        import httpx

        self._httpx = httpx
        self.base_url = base_url.rstrip("/") + "/"
        self.reasoning_effort = reasoning_effort
        self._keys: list[str] = [k for k in (api_keys or ([api_key] if api_key else [])) if k]
        self._key_idx = 0
        self.last_rate_limit: RateLimitInfo | None = None
        headers: dict[str, str] = {"User-Agent": "anixcode", **self._extra_headers}
        if self._keys:
            headers[self._auth_header] = f"{self._auth_prefix}{self._keys[0]}"
        self._http = httpx.AsyncClient(
            base_url=self.base_url, headers=headers,
            timeout=httpx.Timeout(connect=15.0, read=timeout, write=60.0, pool=15.0),
        )

    def _rotate_key(self) -> bool:
        """Switch to the next API key in the pool. Returns True if rotated."""
        if len(self._keys) <= 1:
            return False
        self._key_idx = (self._key_idx + 1) % len(self._keys)
        self._http.headers[self._auth_header] = f"{self._auth_prefix}{self._keys[self._key_idx]}"
        return True

    async def aclose(self) -> None:
        await self._http.aclose()

    async def fetch_balance(self, provider: str = "") -> BalanceInfo | None:
        return None

    async def list_models(self) -> list[str]:
        try:
            r = await self._http.get("models")
        except self._httpx.HTTPError as e:
            raise LLMError(tr('Не удаётся подключиться к {0}: {1}', self.base_url, e)) from e
        if r.status_code >= 400:
            raise LLMError(friendly_error(r.status_code, r.text, self.base_url))
        try:
            data = r.json().get("data", [])
        except (ValueError, AttributeError):
            return []
        return sorted({m["id"] for m in data if isinstance(m, dict) and m.get("id")})


class LLMClient(_BaseHTTPClient):
    """Talks to /chat/completions. Needs ``httpx``."""

    async def fetch_balance(self, provider: str = "") -> BalanceInfo | None:
        """Fetch live API account balance for providers that expose a balance endpoint (DeepSeek, OpenRouter)."""
        low = self.base_url.lower()
        try:
            if provider == "deepseek" or "deepseek.com" in low:
                # DeepSeek balance endpoint lives at https://api.deepseek.com/user/balance (without /v1/)
                url = self.base_url.rsplit("/v1/", 1)[0] + "/user/balance" if "/v1/" in low else "user/balance"
                r = await self._http.get(url, timeout=10.0)
                if r.status_code != 200:
                    return None
                data = r.json()
                infos = data.get("balance_infos") or []
                if not infos:
                    return None
                parts = []
                rem_usd: float | None = None
                currency = "USD"
                for info in infos:
                    cur = str(info.get("currency") or "USD")
                    tot = str(info.get("total_balance") or "0")
                    parts.append(f"{tot} {cur}")
                    if cur.upper() == "USD" and rem_usd is None:
                        try:
                            rem_usd = float(tot)
                            currency = cur
                        except ValueError:
                            pass
                return BalanceInfo("DeepSeek", ", ".join(parts), remaining_usd=rem_usd, currency=currency)
            if provider == "openrouter" or "openrouter.ai" in low:
                r = await self._http.get("auth/key", timeout=10.0)
                if r.status_code != 200:
                    return None
                data = (r.json() or {}).get("data") or {}
                usage = data.get("usage")
                limit_rem = data.get("limit_remaining")
                limit_tot = data.get("limit")
                is_free = bool(data.get("is_free_tier"))
                parts = []
                if limit_rem is not None:
                    parts.append(f"${float(limit_rem):.2f}" + (f" / ${float(limit_tot):.2f}" if limit_tot is not None else ""))
                elif is_free:
                    parts.append("free tier")
                if usage is not None:
                    parts.append(f"used ${float(usage):.4f}")
                if not parts:
                    return None
                return BalanceInfo(
                    "OpenRouter", " · ".join(parts),
                    remaining_usd=float(limit_rem) if limit_rem is not None else None,
                    used_usd=float(usage) if usage is not None else None,
                    is_free_tier=is_free,
                )
        except (self._httpx.HTTPError, ValueError, TypeError, KeyError):
            return None
        return None

    async def stream_chat(self, model: str, messages: list[dict[str, Any]],
                          tools: list[dict[str, Any]] | None = None
                          ) -> AsyncIterator[TextDelta | ReasoningDelta | Retrying | Completion]:
        """Stream one completion. Retries (with backoff) on rate limits, server errors and network
        failures, as long as nothing has been streamed yet."""
        import asyncio

        clean_messages = [
            {k: v for k, v in m.items() if k != "thinking_blocks"} if "thinking_blocks" in m else m
            for m in messages
        ]
        wire_messages = (
            _apply_openrouter_cache_control(model, clean_messages)
            if "openrouter.ai" in self.base_url.lower()
            else clean_messages
        )
        body: dict[str, Any] = {"model": model, "messages": wire_messages, "stream": True,
                                "stream_options": {"include_usage": True}}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = tools
        attempt = 0
        rotated_keys = 0
        while True:
            parser = ChatStreamParser()
            started = False
            retry: tuple[float, str] | None = None
            try:
                async with self._http.stream("POST", "chat/completions", json=body) as r:
                    if rl := parse_rate_limit_headers(r.headers):
                        self.last_rate_limit = rl
                    if r.status_code >= 400:
                        text = (await r.aread()).decode("utf-8", errors="replace")
                        if r.status_code == 400 and "stream_options" in text and "stream_options" in body:
                            body.pop("stream_options")  # some servers don't know this option
                            continue
                        if r.status_code == 400 and "reasoning_effort" in text and "reasoning_effort" in body:
                            body.pop("reasoning_effort")
                            continue
                        if r.status_code == 400 and "cache_control" in text and body["messages"] is not messages:
                            body["messages"] = messages
                            continue
                        if r.status_code in (402, 429) and rotated_keys < len(self._keys) - 1 and self._rotate_key():
                            rotated_keys += 1
                            yield Retrying(rotated_keys, len(self._keys) - 1, 0.2, tr("смена API-ключа"))
                            await asyncio.sleep(0.2)
                            continue
                        if r.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS - 1:
                            retry = (retry_delay(attempt, r.headers.get("retry-after")),
                                     tr("лимит запросов") if r.status_code == 429 else tr('ошибка сервера {0}', r.status_code))
                        else:
                            raise LLMError(friendly_error(r.status_code, text, self.base_url), r.status_code, text)
                    else:
                        async for line in r.aiter_lines():
                            for event in parser.feed_line(line):
                                started = True
                                yield event
            except self._httpx.HTTPError as e:
                timeout = isinstance(e, self._httpx.TimeoutException)
                if started:
                    raise LLMError(tr("Соединение оборвалось посреди ответа. Напишите «продолжай».")) from e
                if attempt >= MAX_ATTEMPTS - 1:
                    raise LLMError(tr("Провайдер слишком долго не отвечает (таймаут).") if timeout
                                   else tr('Не удаётся подключиться к {0}: {1}', self.base_url, e)) from e
                retry = (retry_delay(attempt), tr("таймаут") if timeout else tr("нет соединения"))
            if retry is not None:
                delay, reason = retry
                attempt += 1
                yield Retrying(attempt, MAX_ATTEMPTS - 1, delay, reason)
                await asyncio.sleep(delay)
                continue
            yield parser.result()
            return


# -- Native Anthropic Messages API with Prompt Caching ----------------------------

def _openai_to_anthropic_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert OpenAI-format messages into (system_blocks, anthropic_messages) with ephemeral cache markers."""
    system_parts: list[str] = []
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                system_parts.append(content)
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m.get("tool_call_id") or "",
                "content": str(content or ""),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            blocks: list[dict[str, Any]] = []
            for tb in m.get("thinking_blocks") or []:
                if not isinstance(tb, dict):
                    continue
                t_kind = tb.get("type")
                if t_kind == "thinking" and tb.get("signature"):
                    blocks.append({
                        "type": "thinking",
                        "thinking": str(tb.get("thinking") or ""),
                        "signature": str(tb["signature"]),
                    })
                elif t_kind == "redacted_thinking" and tb.get("data"):
                    blocks.append({"type": "redacted_thinking", "data": str(tb["data"])})
            if isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    if not isinstance(parsed, dict):
                        parsed = {}
                except ValueError:
                    parsed = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                    "name": fn.get("name") or "",
                    "input": parsed,
                })
            if not blocks:
                blocks.append({"type": "text", "text": ""})
            if out and out[-1]["role"] == "assistant":
                out[-1]["content"].extend(blocks)
            else:
                out.append({"role": "assistant", "content": blocks})
            continue
        # user message
        ublocks: list[dict[str, Any]] = []
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    ublocks.append({"type": "text", "text": str(part.get("text", ""))})
                elif part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url") or "")
                    if url.startswith("data:") and ";base64," in url:
                        header, b64 = url.split(";base64,", 1)
                        media_type = header[5:] or "image/png"
                        ublocks.append({
                            "type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": b64},
                        })
        else:
            ublocks.append({"type": "text", "text": str(content or "")})
        if not ublocks:
            ublocks.append({"type": "text", "text": ""})
        if out and out[-1]["role"] == "user":
            out[-1]["content"].extend(ublocks)
        else:
            out.append({"role": "user", "content": ublocks})

    system_blocks: list[dict[str, Any]] = []
    if system_parts:
        system_blocks.append({
            "type": "text",
            "text": "\n\n".join(system_parts),
            "cache_control": {"type": "ephemeral"},
        })
    # Add cache breakpoint on the latest user turn for multi-turn prompt caching
    for msg in reversed(out):
        if msg["role"] == "user" and isinstance(msg["content"], list) and msg["content"]:
            msg["content"][-1] = {**msg["content"][-1], "cache_control": {"type": "ephemeral"}}
            break
    return system_blocks, out


def _openai_to_anthropic_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if not tools:
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        fn = t.get("function") or {}
        out.append({
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        })
    if out:
        out[-1]["cache_control"] = {"type": "ephemeral"}
    return out


class AnthropicStreamParser:
    """Accumulates an Anthropic Messages API SSE stream (text, thinking, tool_use, cache usage)."""

    def __init__(self) -> None:
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._blocks: dict[int, dict[str, str]] = {}
        self._thinking_blocks: dict[int, dict[str, str]] = {}
        self._finish: str | None = None
        self._prompt = 0
        self._completion = 0
        self._cached = 0
        self._cache_write = 0
        self._has_usage = False

    def feed_line(self, line: str) -> list[TextDelta | ReasoningDelta]:
        line = line.strip()
        if not line.startswith("data:"):
            return []
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return []
        try:
            obj = json.loads(payload)
        except ValueError:
            return []
        if not isinstance(obj, dict):
            return []
        ev_type = obj.get("type")
        if ev_type == "error":
            err = obj.get("error") or {}
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise LLMError(tr('Провайдер вернул ошибку: {0}', msg), raw=msg)
        if ev_type == "message_start":
            usage = (obj.get("message") or {}).get("usage") or {}
            if isinstance(usage, dict):
                self._has_usage = True
                self._prompt = int(usage.get("input_tokens") or 0)
                self._cached = int(usage.get("cache_read_input_tokens") or 0)
                self._cache_write = int(usage.get("cache_creation_input_tokens") or 0)
                self._prompt += self._cached + self._cache_write
        elif ev_type == "message_delta":
            delta = obj.get("delta") or {}
            if delta.get("stop_reason"):
                self._finish = str(delta["stop_reason"])
            usage = obj.get("usage") or {}
            if isinstance(usage, dict) and usage.get("output_tokens") is not None:
                self._has_usage = True
                self._completion = int(usage.get("output_tokens") or 0)
        elif ev_type == "content_block_start":
            idx = int(obj.get("index", 0))
            block = obj.get("content_block") or {}
            btype = block.get("type")
            if btype == "tool_use":
                self._blocks[idx] = {
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    "name": str(block.get("name") or ""),
                    "args": "",
                }
            elif btype == "thinking":
                self._thinking_blocks[idx] = {
                    "type": "thinking",
                    "thinking": str(block.get("thinking") or ""),
                    "signature": str(block.get("signature") or ""),
                }
            elif btype == "redacted_thinking":
                self._thinking_blocks[idx] = {
                    "type": "redacted_thinking",
                    "data": str(block.get("data") or ""),
                }
        elif ev_type == "content_block_delta":
            idx = int(obj.get("index", 0))
            delta = obj.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                txt = delta.get("text")
                if isinstance(txt, str) and txt:
                    self._text.append(txt)
                    return [TextDelta(txt)]
            elif dtype == "thinking_delta":
                txt = delta.get("thinking")
                if isinstance(txt, str) and txt:
                    self._reasoning.append(txt)
                    tb = self._thinking_blocks.setdefault(idx, {"type": "thinking", "thinking": "", "signature": ""})
                    tb["thinking"] += txt
                    return [ReasoningDelta(txt)]
            elif dtype == "signature_delta":
                sig = delta.get("signature")
                if isinstance(sig, str) and sig:
                    tb = self._thinking_blocks.setdefault(idx, {"type": "thinking", "thinking": "", "signature": ""})
                    tb["signature"] += sig
            elif dtype == "input_json_delta":
                part = delta.get("partial_json")
                if isinstance(part, str) and idx in self._blocks:
                    self._blocks[idx]["args"] += part
        return []

    def result(self) -> Completion:
        calls = [
            ToolCall(slot["id"], slot["name"], slot["args"] or "{}")
            for _, slot in sorted(self._blocks.items())
            if slot["name"]
        ]
        tblocks = [
            b for _, b in sorted(self._thinking_blocks.items())
            if (b["type"] == "redacted_thinking" and b.get("data"))
            or (b["type"] == "thinking" and (b.get("thinking") or b.get("signature")))
        ]
        usage = Usage(self._prompt, self._completion, self._cached, self._cache_write) if self._has_usage else None
        return Completion("".join(self._text), "".join(self._reasoning), calls, self._finish, usage,
                          thinking_blocks=tblocks)


class AnthropicClient(_BaseHTTPClient):
    """Native Anthropic Messages API client with automatic Prompt Caching and thinking support."""

    _auth_header = "x-api-key"
    _auth_prefix = ""
    _extra_headers = {"anthropic-version": "2023-06-01"}

    async def stream_chat(self, model: str, messages: list[dict[str, Any]],
                          tools: list[dict[str, Any]] | None = None
                          ) -> AsyncIterator[TextDelta | ReasoningDelta | Retrying | Completion]:
        import asyncio

        system_blocks, anth_messages = _openai_to_anthropic_messages(messages)
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": 8192,
            "messages": anth_messages,
            "stream": True,
        }
        if system_blocks:
            body["system"] = system_blocks
        anth_tools = _openai_to_anthropic_tools(tools)
        if anth_tools:
            body["tools"] = anth_tools
        if self.reasoning_effort:
            budget = {"low": 2048, "medium": 6144, "high": 12288}.get(self.reasoning_effort, 4096)
            body["thinking"] = {"type": "enabled", "budget_tokens": budget}
            body["max_tokens"] = max(body["max_tokens"], budget + 4096)
        attempt = 0
        rotated_keys = 0
        while True:
            parser = AnthropicStreamParser()
            started = False
            retry: tuple[float, str] | None = None
            try:
                async with self._http.stream("POST", "messages", json=body) as r:
                    if rl := parse_rate_limit_headers(r.headers):
                        self.last_rate_limit = rl
                    if r.status_code >= 400:
                        text = (await r.aread()).decode("utf-8", errors="replace")
                        if r.status_code == 400 and "thinking" in text and "thinking" in body:
                            body.pop("thinking")
                            body["max_tokens"] = 8192
                            continue
                        if r.status_code in (402, 429) and rotated_keys < len(self._keys) - 1 and self._rotate_key():
                            rotated_keys += 1
                            yield Retrying(rotated_keys, len(self._keys) - 1, 0.2, tr("смена API-ключа"))
                            await asyncio.sleep(0.2)
                            continue
                        if r.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS - 1:
                            retry = (retry_delay(attempt, r.headers.get("retry-after")),
                                     tr("лимит запросов") if r.status_code == 429 else tr('ошибка сервера {0}', r.status_code))
                        else:
                            raise LLMError(friendly_error(r.status_code, text, self.base_url), r.status_code, text)
                    else:
                        async for line in r.aiter_lines():
                            for event in parser.feed_line(line):
                                started = True
                                yield event
            except self._httpx.HTTPError as e:
                timeout = isinstance(e, self._httpx.TimeoutException)
                if started:
                    raise LLMError(tr("Соединение оборвалось посреди ответа. Напишите «продолжай».")) from e
                if attempt >= MAX_ATTEMPTS - 1:
                    raise LLMError(tr("Провайдер слишком долго не отвечает (таймаут).") if timeout
                                   else tr('Не удаётся подключиться к {0}: {1}', self.base_url, e)) from e
                retry = (retry_delay(attempt), tr("таймаут") if timeout else tr("нет соединения"))
            if retry is not None:
                delay, reason = retry
                attempt += 1
                yield Retrying(attempt, MAX_ATTEMPTS - 1, delay, reason)
                await asyncio.sleep(delay)
                continue
            yield parser.result()
            return


def make_client(base_url: str, api_key: str = "", provider: str = "",
                reasoning_effort: str = "", api_keys: list[str] | None = None) -> LLMClient | AnthropicClient:
    """Create the right client: native Anthropic (with prompt caching) for api.anthropic.com, else OpenAI-compatible."""
    low = base_url.lower()
    if (provider == "anthropic" and "anthropic.com" in low) or ("api.anthropic.com" in low and "/openai" not in low):
        return AnthropicClient(base_url, api_key, reasoning_effort=reasoning_effort, api_keys=api_keys)
    return LLMClient(base_url, api_key, reasoning_effort=reasoning_effort, api_keys=api_keys)
