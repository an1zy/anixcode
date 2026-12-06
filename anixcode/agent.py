"""The agent loop: model -> tool calls -> results -> model … until it answers."""
from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from . import compaction
from .airpc import AirpcReporter
from .checkpoints import Checkpoints
from .danger import check_command, match_command_pattern, sensitive_file_reason
from .i18n import tr
from .images import MAX_IMAGES_PER_MESSAGE, ImageAttachment, build_user_content
from .llm import Completion, LLMError, ReasoningDelta, Retrying, TextDelta, ToolCall, is_context_overflow
from .mentions import expand_image_mentions, expand_mentions
from .prompts import BTW_PROMPT, system_prompt
from .settings import Settings, load_project_hooks
from .storage import Session
from .tools import Tool, ToolContext, ToolError, ToolResult, default_tools
from .tools.base import truncate

Decision = Literal["once", "always", "deny"]


class ChatClient(Protocol):
    def stream_chat(self, model: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
                    ) -> AsyncIterator[TextDelta | ReasoningDelta | Completion]: ...


@dataclass
class PermissionRequest:
    tool: str
    kind: str
    title: str
    preview: str | None  # diff or command
    danger: list[str] = field(default_factory=list)  # destructive: highlighted in red
    warnings: list[str] = field(default_factory=list)
    call_id: str = ""
    feedback: str = ""  # what the user typed instead of approving (sent to the model)

    @property
    def dangerous(self) -> bool:
        return bool(self.danger)


@dataclass
class ToolStarted:
    call_id: str
    tool: str
    title: str
    kind: str
    dangerous: bool = False


@dataclass
class ToolOutputDelta:
    call_id: str
    tool: str
    chunk: str


@dataclass
class Attached:
    paths: list[str]
    images: list[str] = field(default_factory=list)


@dataclass
class ToolFinished:
    call_id: str
    tool: str
    result: ToolResult


@dataclass
class TodosUpdated:
    items: list[dict[str, str]]


@dataclass
class GoalProgress:
    round: int
    max_rounds: int
    goal: str
    status: Literal["running", "complete", "blocked", "limit"] = "running"


@dataclass
class StepFinished:
    tokens_in: int
    tokens_out: int


@dataclass
class Done:
    pass


@dataclass
class AgentError:
    message: str


@dataclass
class Compacting:
    pass


@dataclass
class Compacted:
    before: int  # estimated tokens
    after: int
    summarized: bool


@dataclass
class UndoResult:
    restored: list[str]
    deleted: list[str]


AgentEvent = (
    Attached | TextDelta | ReasoningDelta | Retrying | ToolStarted | ToolOutputDelta | ToolFinished
    | TodosUpdated | GoalProgress | StepFinished | Done | AgentError | Compacting | Compacted
)
AskPermission = Callable[[PermissionRequest], Awaitable[Decision]]


async def _deny_all(_req: PermissionRequest) -> Decision:
    return "deny"


class SubagentTool(Tool):
    """Delegate read-only codebase research/analysis to an isolated subagent with its own context."""

    name = "subagent"
    kind = "read"
    description = (
        "Launch an isolated read-only subagent to research the codebase or analyze a topic without "
        "filling the main conversation context. Returns only the subagent's concise final summary."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "Clear, specific research or analysis task for the subagent"},
        },
        "required": ["task"],
    }

    def __init__(self, parent: Agent) -> None:
        self._parent = parent

    def title(self, args: dict[str, Any]) -> str:
        task = " ".join(str(args.get("task") or "").split())
        return f"subagent {task[:70]}" if task else "subagent"

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task = str(args.get("task") or "").strip()
        if not task:
            raise ToolError("Parameter 'task' is required.")
        read_tools = {k: v for k, v in self._parent.tools.items() if v.kind == "read" and k != "subagent"}
        sub_settings = Settings(
            provider=self._parent.settings.provider,
            model=self._parent.settings.model,
            max_steps=15 if self._parent.settings.max_steps <= 0 else min(15, self._parent.settings.max_steps),
            context_window=self._parent.settings.context_window,
            protect_secrets=self._parent.settings.protect_secrets,
            full_access=self._parent.settings.full_access,
        )
        sub_agent = Agent(
            self._parent.client, self._parent.model, ctx.root, sub_settings,
            ask=self._parent.ask, tools=read_tools, provider=self._parent.provider,
            is_subagent=True,
        )
        sub_agent.mode = "plan"
        sub_agent.ctx.browser = ctx.browser
        sub_session = Session(id="subagent", cwd=str(ctx.root), model=self._parent.model)
        chunks: list[str] = []
        steps = 0
        error_msg = ""
        async for ev in sub_agent.run(sub_session, task):
            if isinstance(ev, TextDelta):
                chunks.append(ev.text)
            elif isinstance(ev, ToolStarted):
                steps += 1
            elif isinstance(ev, AgentError):
                error_msg = ev.message
        if sub_agent.ctx.browser is not None and ctx.browser is None:
            ctx.browser = sub_agent.ctx.browser
        if error_msg and not chunks:
            return ToolResult(f"Subagent error: {error_msg}", title=tr("ошибка"), error=True)
        out = "".join(chunks).strip() or "(subagent returned no text)"
        return ToolResult(truncate(out, limit=18_000), title=tr("{0} шагов", steps))


class Agent:
    def __init__(self, client: ChatClient, model: str, root: Path, settings: Settings | None = None,
                 ask: AskPermission | None = None, tools: dict[str, Tool] | None = None,
                 reporter: AirpcReporter | None = None, provider: str = "",
                 is_subagent: bool = False) -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.settings = settings or Settings()
        self.ask = ask or _deny_all
        self.is_subagent = is_subagent
        base_tools = dict(tools) if tools is not None else default_tools()
        if not is_subagent and "subagent" not in base_tools:
            base_tools["subagent"] = SubagentTool(self)
        self.tools = base_tools
        self.ctx = ToolContext(root.resolve())
        self.mode: Literal["build", "plan"] = "build"
        self._always: set[str] = set()  # kinds or sensitive paths approved for this session
        self.reporter = reporter or AirpcReporter(enabled=False)
        self._checkpoints: dict[str, Checkpoints] = {}
        self.last_args: dict[str, Any] = {}  # arguments of the tool call being started (for the UI)
        self.active_goal: str = ""
        self._prompt_msg_count: int = 0  # len(session.messages) when last_prompt_tokens was measured

    # -- context window --------------------------------------------------------------
    @property
    def window(self) -> int:
        return compaction.context_window(self.model, self.settings.context_window)

    def context_tokens(self, session: Session) -> int:
        """Best estimate of current context tokens (real API usage when available + delta)."""
        if session.last_prompt_tokens > 0 and self._prompt_msg_count <= len(session.messages):
            delta = compaction.estimate_tokens(session.messages[self._prompt_msg_count:])
            return session.last_prompt_tokens + delta
        return compaction.estimate_tokens(session.messages)

    def context_usage(self, session: Session) -> float:
        """0..1: how full the context is."""
        return min(1.0, self.context_tokens(session) / self.window)

    async def compact(self, session: Session, force: bool = False) -> Compacted | None:
        """Prune old tool outputs; summarize old turns if still too big (or if forced)."""
        before = compaction.estimate_tokens(session.messages)
        compaction.prune(session.messages)
        after = compaction.estimate_tokens(session.messages)
        summarized = False
        if force or after > self.window * compaction.COMPACT_AT * 0.75:
            cut = compaction.split_point(session.messages)
            if cut > 0:
                head, tail = session.messages[:cut], session.messages[cut:]
                summary = await self._summarize(head)
                session.messages[:] = compaction.rebuild(summary, tail)
                summarized = True
                after = compaction.estimate_tokens(session.messages)
        if after == before:
            return None
        session.last_prompt_tokens = 0
        self._prompt_msg_count = 0
        if session.store:
            session.store.replace_messages(session)
        return Compacted(before, after, summarized)

    async def _summarize(self, head: list[dict[str, Any]]) -> str:
        text = compaction.transcript(head, max_chars=int(self.window * 3 * 0.6))
        messages = [{"role": "system", "content": compaction.SUMMARIZE_PROMPT},
                    {"role": "user", "content": f"Conversation to summarize:\n\n{text}"}]
        result = ""
        async for ev in self.client.stream_chat(self.model, messages, None):
            if isinstance(ev, Completion):
                result = ev.text
        if not result.strip():
            raise LLMError(tr("Не удалось сжать историю: модель вернула пустую сводку."))
        return result

    def redo(self, session: Session) -> UndoResult | None:
        done = self.checkpoints(session).redo_last()
        if done is None:
            return None
        restored, deleted = done
        for p in (*restored, *deleted):
            self.ctx.read_files.pop(p, None)
        rel = [self.ctx.rel(p) for p in restored], [self.ctx.rel(p) for p in deleted]
        session.add({"role": "user", "content": "[The user re-applied the file changes they had undone: "
                                                f"{', '.join(rel[0] + rel[1])}. Re-read them before editing.]"})
        return UndoResult(*rel)

    # -- undo ------------------------------------------------------------------------
    def checkpoints(self, session: Session) -> Checkpoints:
        if session.id not in self._checkpoints:
            self._checkpoints[session.id] = Checkpoints(session)
        return self._checkpoints[session.id]

    def undo(self, session: Session) -> UndoResult | None:
        """Put back the files changed by the latest agent turn that changed files."""
        done = self.checkpoints(session).undo_last()
        if done is None:
            return None
        restored, deleted = done
        for p in (*restored, *deleted):
            self.ctx.read_files.pop(p, None)  # force a fresh read before the next edit
        rel = [self.ctx.rel(p) for p in restored], [self.ctx.rel(p) for p in deleted]
        note = ("[The user undid the file changes from your previous turn. These files are back to their "
                f"earlier state: {', '.join(rel[0] + rel[1])}. Re-read them before editing again.]")
        session.add({"role": "user", "content": note})
        return UndoResult(*rel)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self.tools.values() if self.mode == "build" or t.kind == "read"]

    # -- /btw ephemeral side-question ------------------------------------------------
    async def ask_btw(self, session: Session, question: str) -> AsyncIterator[AgentEvent]:
        """Answer a quick side question using current context without modifying session history or running tools."""
        snapshot = [dict(m) for m in session.messages]
        # Strip trailing incomplete assistant/tool_calls if main agent is mid-turn so the API accepts it cleanly
        while snapshot and snapshot[-1].get("role") == "assistant" and snapshot[-1].get("tool_calls"):
            snapshot.pop()
        messages = [
            {"role": "system", "content": BTW_PROMPT},
            *snapshot,
            {"role": "user", "content": f"[Side question /btw]: {question}"},
        ]
        try:
            async for ev in self.client.stream_chat(self.model, messages, None):
                if isinstance(ev, Completion):
                    yield Done()
                    return
                yield ev
        except LLMError as e:
            yield AgentError(str(e))

    # -- /goal autonomous mode -------------------------------------------------------
    async def run_goal(self, session: Session, goal: str,
                       images: list[ImageAttachment] | None = None) -> AsyncIterator[AgentEvent]:
        """Run autonomously across continuation rounds until [GOAL_COMPLETE] or [GOAL_BLOCKED]."""
        max_rounds = max(1, int(self.settings.goal_max_rounds or 8))
        self.active_goal = goal
        try:
            for rnd in range(1, max_rounds + 1):
                yield GoalProgress(rnd, max_rounds, goal, "running")
                prompt = goal if rnd == 1 else (
                    f"[Goal continuation round {rnd}/{max_rounds}] Keep working toward the goal: {goal}\n"
                    "Check what remains, verify with tests or the headless browser, and include "
                    "`[GOAL_COMPLETE]` at the end once 100% done (or `[GOAL_BLOCKED]` if truly blocked)."
                )
                round_text: list[str] = []
                had_error = False
                async for ev in self.run(session, prompt, images=images if rnd == 1 else None):
                    if isinstance(ev, TextDelta):
                        round_text.append(ev.text)
                    elif isinstance(ev, AgentError):
                        had_error = True
                    yield ev
                if had_error:
                    return
                final_txt = "".join(round_text)
                if "[GOAL_COMPLETE]" in final_txt:
                    yield GoalProgress(rnd, max_rounds, goal, "complete")
                    return
                if "[GOAL_BLOCKED]" in final_txt:
                    yield GoalProgress(rnd, max_rounds, goal, "blocked")
                    return
            yield GoalProgress(max_rounds, max_rounds, goal, "limit")
        finally:
            self.active_goal = ""

    # -- normal turn -----------------------------------------------------------------
    async def run(self, session: Session, user_text: str,
                  images: list[ImageAttachment] | None = None) -> AsyncIterator[AgentEvent]:
        content_str, attached = expand_mentions(user_text, self.ctx)
        mentioned_imgs, mentioned_img_names = expand_image_mentions(user_text, self.ctx)
        all_images: list[ImageAttachment] = []
        seen_paths: set[str] = set()
        for img in (*(images or ()), *mentioned_imgs):
            if img.path and img.path in seen_paths:
                continue
            if img.path:
                seen_paths.add(img.path)
            all_images.append(img)
            if len(all_images) >= MAX_IMAGES_PER_MESSAGE:
                break
        session.add({"role": "user", "content": build_user_content(content_str, all_images)})
        if attached or mentioned_img_names:
            yield Attached(attached, mentioned_img_names)
        cps = self.checkpoints(session)
        turn = cps.new_turn()
        self.ctx.before_write = lambda p: cps.snapshot(turn, p)
        self.reporter.send("start", model=self.model, provider=self.provider)
        try:
            async for event in self._loop(session):
                yield event
        finally:
            self.reporter.send("end", model=self.model, tokens=session.tokens_out or None)

    async def _loop(self, session: Session) -> AsyncIterator[AgentEvent]:
        system = {"role": "system", "content": system_prompt(self.ctx.root, self.mode, goal=self.active_goal)}
        overflow_retried = False
        gave_up = False  # compaction could not shrink the history: don't retry every step
        step = 0
        while self.settings.max_steps <= 0 or step < self.settings.max_steps:
            step += 1
            limit = self.window * compaction.COMPACT_AT
            try:
                gave_up, compact_events = await self._maybe_compact(session, limit, gave_up)
            except LLMError as e:
                yield Compacting()
                yield AgentError(str(e))
                return
            for cev in compact_events:
                yield cev
            messages = [system, *session.messages]
            completion: Completion | None = None
            text_so_far: list[str] = []
            last_report = 0.0
            try:
                async for ev in self.client.stream_chat(self.model, messages, self.tool_schemas()):
                    if isinstance(ev, Completion):
                        completion = ev
                        continue
                    if isinstance(ev, TextDelta):
                        text_so_far.append(ev.text)
                    if time.monotonic() - last_report > 2:
                        last_report = time.monotonic()
                        approx = sum(map(len, text_so_far)) // 4
                        self.reporter.send("progress", model=self.model, tokens=session.tokens_out + approx)
                    yield ev
            except LLMError as e:
                if is_context_overflow(e) and not overflow_retried and not text_so_far:
                    overflow_retried = True  # the window guess was too big: compact hard and retry once
                    yield Compacting()
                    try:
                        result = await self.compact(session, force=True)
                    except LLMError as e2:
                        yield AgentError(str(e2))
                        return
                    if result:
                        yield result
                        continue
                yield AgentError(str(e))
                return
            except asyncio.CancelledError:
                if text_so_far:
                    session.add({"role": "assistant", "content": "".join(text_so_far) + "\n\n[interrupted]"})
                raise
            if completion is None:
                yield AgentError(tr("Модель ничего не ответила."))
                return
            if completion.usage:
                session.tokens_in += completion.usage.prompt
                session.tokens_out += completion.usage.completion
                session.tokens_cached += completion.usage.cached
                if completion.usage.prompt > 0:
                    session.last_prompt_tokens = completion.usage.prompt
                    self._prompt_msg_count = len(session.messages)
            message: dict[str, Any] = {"role": "assistant", "content": completion.text or None}
            if completion.tool_calls:
                if completion.reasoning:
                    message["reasoning_content"] = completion.reasoning
                message["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments or "{}"}}
                    for c in completion.tool_calls
                ]
            elif not completion.text:
                message["content"] = ""
            session.add(message)
            if session.store:
                session.store.touch(session)
            yield StepFinished(session.tokens_in, session.tokens_out)
            if not completion.tool_calls:
                yield Done()
                return

            pending = [c.id for c in completion.tool_calls]
            try:
                async for ev, done_id in self._execute_batch(completion.tool_calls, session):
                    if ev is not None:
                        yield ev
                    if done_id is not None and done_id in pending:
                        pending.remove(done_id)
            finally:
                # Every tool call needs an answer, or the next request is rejected by the API.
                for call_id in pending:
                    session.add({"role": "tool", "tool_call_id": call_id, "content": "Cancelled by the user."})
        yield AgentError(tr('Агент сделал {0} шагов и остановился. Напишите «продолжай».', self.settings.max_steps))

    async def _maybe_compact(self, session: Session, limit: float, gave_up: bool) -> tuple[bool, list[AgentEvent]]:
        if gave_up or self.context_tokens(session) <= limit:
            return gave_up, []
        events: list[AgentEvent] = [Compacting()]
        result = await self.compact(session)
        if result:
            events.append(result)
        if result is None or result.after > limit:
            gave_up = True
        return gave_up, events

    def _can_run_parallel(self, call: ToolCall) -> bool:
        tool = self.tools.get(call.name)
        if tool is None or tool.kind != "read":
            return False
        if call.name in ("todo", "browser"):
            return False  # stateful tools keep strict order
        if call.name == "read" and self.settings.protect_secrets and not self.settings.full_access:
            try:
                args = call.parse_args()
                p = self.ctx.resolve(str(args.get("path") or ""))
                if sensitive_file_reason(p):
                    return False
            except Exception:
                return False
        return True

    async def _execute_batch(self, calls: list[ToolCall], session: Session
                             ) -> AsyncIterator[tuple[AgentEvent | None, str | None]]:
        """Execute consecutive read-only tool calls in parallel; run stateful/write tools sequentially."""
        i = 0
        while i < len(calls):
            if len(calls) > 1 and self._can_run_parallel(calls[i]):
                j = i
                while j < len(calls) and self._can_run_parallel(calls[j]):
                    j += 1
                group = calls[i:j]
                if len(group) > 1:
                    parsed: list[tuple[ToolCall, Tool | None, dict[str, Any], str]] = []
                    for c in group:
                        tool = self.tools.get(c.name)
                        try:
                            args = c.parse_args()
                            bad = ""
                        except (ValueError, json.JSONDecodeError) as e:
                            args, bad = {}, str(e)
                        title = tool.title(args) if tool else c.name
                        self.last_args = args
                        yield ToolStarted(c.id, c.name, title, tool.kind if tool else "read", False), None
                        if tool is not None:
                            self.reporter.send("tool", model=self.model)
                        parsed.append((c, tool, args, bad))
                    results = await asyncio.gather(*(self._run_tool(t, c, a, b) for c, t, a, b in parsed))
                    for (c, _t, _a, _b), res in zip(parsed, results, strict=True):
                        session.add({"role": "tool", "tool_call_id": c.id, "content": res.output})
                        yield ToolFinished(c.id, c.name, res), c.id
                    i = j
                    continue
            async for ev in self._execute(calls[i], session):
                yield ev, None
            yield None, calls[i].id
            i += 1

    async def _execute(self, call: ToolCall, session: Session) -> AsyncIterator[AgentEvent]:
        tool = self.tools.get(call.name)
        try:
            args = call.parse_args()
        except (ValueError, json.JSONDecodeError) as e:
            args, bad_args = {}, str(e)
        else:
            bad_args = ""
        title = tool.title(args) if tool else call.name
        self.last_args = args
        risk = check_command(str(args.get("command", "")), self.ctx.root) if call.name == "bash" else None
        yield ToolStarted(call.id, call.name, title, tool.kind if tool else "read", bool(risk and risk.dangerous))
        if tool is not None:
            self.reporter.send("tool", model=self.model)

        # Stream live output chunks for bash
        if call.name == "bash" and tool is not None and not bad_args:
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            prev_cb = self.ctx.on_output
            self.ctx.on_output = queue.put_nowait

            async def _runner() -> ToolResult:
                try:
                    return await self._run_tool(tool, call, args, bad_args, risk)
                finally:
                    self.ctx.on_output = prev_cb
                    queue.put_nowait(None)

            task = asyncio.create_task(_runner())
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        break
                    yield ToolOutputDelta(call.id, call.name, chunk)
                result = await task
            except BaseException:
                task.cancel()
                raise
        else:
            result = await self._run_tool(tool, call, args, bad_args, risk)

        if call.name == "todo" and not result.error:
            yield TodosUpdated(list(self.ctx.todos))

        # Optional post_edit hook
        if call.name in ("edit", "write", "multi_edit") and not result.error:
            hook_out = await self._run_post_edit_hook(str(args.get("path") or ""))
            if hook_out:
                result = ToolResult(
                    f"{result.output}\n\n[post_edit hook]\n{hook_out}",
                    title=result.title, diff=result.diff, error=result.error,
                    added=result.added, removed=result.removed,
                )

        session.add({"role": "tool", "tool_call_id": call.id, "content": result.output})
        yield ToolFinished(call.id, call.name, result)

    async def _run_post_edit_hook(self, rel_path: str) -> str:
        hooks = {**self.settings.hooks, **load_project_hooks(self.ctx.root)}
        cmd_tpl = hooks.get("post_edit", "").strip()
        if not cmd_tpl:
            return ""
        safe_path = shlex.quote(rel_path) if sys.platform != "win32" else f'"{rel_path}"'
        cmd = cmd_tpl.replace("{path}", safe_path)
        try:
            if sys.platform == "win32":
                proc = await asyncio.create_subprocess_exec(
                    "powershell", "-NoProfile", "-NonInteractive", "-Command", cmd,
                    cwd=self.ctx.root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
            else:
                proc = await asyncio.create_subprocess_exec(
                    "/bin/sh", "-c", cmd,
                    cwd=self.ctx.root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
                )
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
            text = out.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0 or text:
                return truncate(text or f"exit code {proc.returncode}", limit=4000)
        except Exception as e:
            return f"hook failed: {e}"
        return ""

    async def _check_sensitive_read(self, tool: Tool, call: ToolCall, args: dict[str, Any]) -> ToolResult | None:
        if not self.settings.protect_secrets or self.settings.full_access:
            return None
        try:
            p = self.ctx.resolve(str(args.get("path") or ""), must_exist=True)
        except ToolError:
            return None
        reason = sensitive_file_reason(p)
        if not reason:
            return None
        key = f"secret:{p}"
        if key in self._always:
            return None
        req = PermissionRequest(
            tool.name, "read", tool.title(args), self.ctx.rel(p),
            warnings=[reason], call_id=call.id,
        )
        decision = await self.ask(req)
        if decision == "deny":
            if req.feedback:
                return ToolResult(f"The user denied reading this sensitive file and said: {req.feedback}", error=True)
            return ToolResult("The user denied reading this sensitive file (may contain secrets).", error=True)
        if decision == "always":
            self._always.add(key)
        return None

    async def _check_permission(self, tool: Tool, call: ToolCall, args: dict[str, Any],
                                risk: Any) -> ToolResult | None:
        if self.mode == "plan":
            return ToolResult("Not allowed in Plan mode. Describe the change instead; the user will switch "
                              "to Build mode.", error=True)
        if call.name == "bash":
            cmd_str = str(args.get("command", ""))
            denied_pat = match_command_pattern(cmd_str, self.settings.command_deny)
            if denied_pat:
                return ToolResult(f"Command blocked by command_deny rule '{denied_pat}'.", error=True)
            if not (risk and risk.dangerous) and match_command_pattern(cmd_str, self.settings.command_allow):
                return None

        must_confirm_danger = bool(self.settings.confirm_dangerous and risk and risk.dangerous)
        policy = "allow" if (self.settings.full_access and not must_confirm_danger) else self.settings.permissions.get(tool.kind, "ask")
        if policy == "deny":
            return ToolResult("This action is disabled in the settings.", error=True)
        key = tool.name if tool.kind == "mcp" else tool.kind  # MCP: approve one tool, not every server
        if (policy != "ask" or key in self._always) and not must_confirm_danger:
            return None
        try:
            preview = tool.preview(args, self.ctx)
        except Exception:
            preview = None
        req = PermissionRequest(tool.name, tool.kind, tool.title(args), preview,
                                danger=list(risk.danger) if risk else [],
                                warnings=list(risk.warnings) if risk else [], call_id=call.id)
        decision = await self.ask(req)
        if decision == "deny":
            if req.feedback:
                return ToolResult(f"The user denied this action and said: {req.feedback}", error=True)
            return ToolResult("The user denied this action. Ask what they want instead.", error=True)
        if decision == "always":
            self._always.add(key)
        return None

    async def _run_tool(self, tool: Tool | None, call: ToolCall, args: dict[str, Any], bad_args: str,
                        risk: Any = None) -> ToolResult:
        if tool is None:
            return ToolResult(f"Unknown tool '{call.name}'. Available: {', '.join(self.tools)}", error=True)
        if bad_args:
            return ToolResult(f"Invalid JSON arguments: {bad_args}", error=True)
        if tool.kind == "read" and call.name == "read":
            denied = await self._check_sensitive_read(tool, call, args)
            if denied is not None:
                return denied
        elif tool.kind != "read":
            denied = await self._check_permission(tool, call, args, risk)
            if denied is not None:
                return denied
        try:
            return await tool.run(args, self.ctx)
        except ToolError as e:
            return ToolResult(f"Error: {e}", title=tool.title(args), error=True)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a bug in a tool must not kill the session
            return ToolResult(f"Error: {type(e).__name__}: {e}", title=tool.title(args), error=True)
