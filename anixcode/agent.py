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
from .diagnostics import DiagnosticsManager
from .i18n import tr
from .images import MAX_IMAGES_PER_MESSAGE, ImageAttachment, build_user_content
from .llm import (
    Completion, LLMError, ReasoningDelta, Retrying, TextDelta, ToolCall, Usage, estimate_cost, format_cost,
    is_context_overflow,
)
from .mentions import expand_image_mentions, expand_mentions
from .prompts import BTW_PROMPT, project_rules, skills_section, system_prompt
from .settings import Settings, load_project_hooks
from .storage import Session
from .subagents import BUILTIN_AGENTS, AgentProfile, IsolatedWorktree, get_agent_profile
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


@dataclass
class RewindResult:
    turns_reverted: int
    messages_removed: int
    restored: list[str]
    deleted: list[str]


@dataclass
class ModelSwitched:
    old_model: str
    new_model: str
    reason: str


FAILOVER_STATUSES = frozenset({402, 429, 500, 502, 503, 504, 529})

AgentEvent = (
    Attached | TextDelta | ReasoningDelta | Retrying | ModelSwitched | ToolStarted | ToolOutputDelta | ToolFinished
    | TodosUpdated | GoalProgress | StepFinished | Done | AgentError | Compacting | Compacted
)
AskPermission = Callable[[PermissionRequest], Awaitable[Decision]]


async def _deny_all(_req: PermissionRequest) -> Decision:
    return "deny"


class SubagentTool(Tool):
    """Delegate research, code review, or isolated git-worktree coding to a specialized subagent."""

    name = "subagent"
    kind = "read"
    description = (
        "Launch an isolated subagent with its own context window (multiple calls run in parallel). "
        "Supports built-in profiles ('research' [read-only, default], 'reviewer' [read-only], "
        "'coder' [isolated git worktree with edit/test access returning a verified diff]) as well as "
        "custom profiles from .anixcode/agents/*.md."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {"type": "string", "description": "Clear, specific task for the subagent"},
            "agent": {"type": "string", "description": "Optional profile name: research, reviewer, coder, or custom"},
            "worktree": {"type": "boolean", "description": "Run in an isolated temporary git worktree (enables edits)"},
        },
        "required": ["task"],
    }

    def __init__(self, parent: Agent) -> None:
        self._parent = parent

    def title(self, args: dict[str, Any]) -> str:
        role = str(args.get("agent") or "").strip()
        task = " ".join(str(args.get("task") or "").split())
        prefix = f"subagent:{role}" if role else "subagent"
        return f"{prefix} {task[:65]}" if task else prefix

    def _resolve_profile(self, args: dict[str, Any], root: Path) -> AgentProfile:
        req_name = str(args.get("agent") or "").strip()
        if req_name:
            prof = get_agent_profile(req_name, root)
            if prof is None:
                raise ToolError(f"Unknown subagent profile '{req_name}'.")
            return prof
        if args.get("worktree"):
            return next(p for p in BUILTIN_AGENTS if p.name == "coder")
        return BUILTIN_AGENTS[0]  # research (read-only, fast model)

    def _resolve_model(self, profile: AgentProfile) -> str:
        spec = profile.model.strip()
        if not spec or spec.lower() in ("fast", "small"):
            return self._parent.fast_model
        if spec.lower() == "main":
            return self._parent.model
        return spec

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        task = str(args.get("task") or "").strip()
        if not task:
            raise ToolError("Parameter 'task' is required.")
        profile = self._resolve_profile(args, ctx.root)
        use_worktree = bool(args.get("worktree")) or profile.worktree or profile.mode == "write"
        if use_worktree and self._parent.mode == "plan":
            raise ToolError("Write/worktree subagents are not allowed in Plan mode.")

        sub_model = self._resolve_model(profile)
        step_cap = profile.max_steps
        if self._parent.settings.max_steps > 0:
            step_cap = min(step_cap, self._parent.settings.max_steps)

        if use_worktree:
            base_tools = {k: v for k, v in default_tools().items() if k != "subagent"}
        else:
            base_tools = {k: v for k, v in self._parent.tools.items() if v.kind == "read" and k != "subagent"}
        if profile.tools:
            allowed = set(profile.tools)
            base_tools = {k: v for k, v in base_tools.items() if k in allowed}

        sub_settings = Settings(
            provider=self._parent.settings.provider,
            model=sub_model,
            small_model=self._parent.settings.small_model,
            eco_mode=self._parent.settings.eco_mode,
            max_steps=step_cap,
            context_window=self._parent.settings.context_window,
            protect_secrets=self._parent.settings.protect_secrets,
            # Inside a disposable worktree, file edits do not touch the main repo; still guard dangerous shell cmds
            full_access=True if use_worktree else self._parent.settings.full_access,
            confirm_dangerous=True if use_worktree else self._parent.settings.confirm_dangerous,
            command_allow=list(self._parent.settings.command_allow),
            command_deny=list(self._parent.settings.command_deny),
            auto_diagnostics=self._parent.settings.auto_diagnostics,
        )

        emit = ctx.on_output

        async def _execute_in(work_root: Path) -> tuple[list[str], int, str, Session]:
            sub_agent = Agent(
                self._parent.client, sub_model, work_root, sub_settings,
                ask=self._parent.ask, tools=base_tools, provider=self._parent.provider,
                is_subagent=True, extra_directive=profile.instructions,
            )
            sub_agent.mode = "build" if use_worktree else "plan"
            sub_agent.ctx.browser = ctx.browser
            sub_session = Session(id=f"subagent-{profile.name}", cwd=str(work_root), model=sub_model)
            chunks: list[str] = []
            steps = 0
            error_msg = ""
            try:
                async for ev in sub_agent.run(sub_session, task):
                    if isinstance(ev, TextDelta):
                        chunks.append(ev.text)
                    elif isinstance(ev, ToolStarted):
                        steps += 1
                        if emit is not None:
                            emit(f"[{profile.name} · {steps}] {ev.title}\n")
                    elif isinstance(ev, ToolFinished) and ev.result.error and emit is not None:
                        first_ln = ev.result.output.splitlines()[0][:120] if ev.result.output else "error"
                        emit(f"  ✗ {first_ln}\n")
                    elif isinstance(ev, AgentError):
                        error_msg = ev.message
            finally:
                if sub_agent.ctx.browser is not None and ctx.browser is None:
                    ctx.browser = sub_agent.ctx.browser
                await sub_agent.diagnostics.close() if sub_agent.diagnostics is not None else None
            return chunks, steps, error_msg, sub_session

        diff_text = ""
        added = removed = 0
        changed_files: list[str] = []
        if use_worktree:
            try:
                wt = IsolatedWorktree(ctx.root)
                async with wt as wt_root:
                    if emit is not None:
                        emit(f"[{profile.name}] isolated git worktree ready\n")
                    chunks, steps, error_msg, sub_session = await _execute_in(wt_root)
                    diff_text, added, removed, changed_files = await wt.collect_diff()
            except RuntimeError as e:
                raise ToolError(str(e)) from None
        else:
            chunks, steps, error_msg, sub_session = await _execute_in(ctx.root)

        # Fold subagent token/cost usage into parent session so /cost and /budget stay accurate
        parent_session = self._parent._active_session
        if parent_session is not None:
            parent_session.tokens_in += sub_session.tokens_in
            parent_session.tokens_out += sub_session.tokens_out
            parent_session.tokens_cached += sub_session.tokens_cached
            parent_session.tokens_cache_write += sub_session.tokens_cache_write
            parent_session.cost_usd += sub_session.cost_usd
        if error_msg and not chunks:
            return ToolResult(f"Subagent error: {error_msg}", title=tr("ошибка"), error=True)
        out = "".join(chunks).strip() or "(subagent returned no text)"
        if diff_text:
            file_list = ", ".join(changed_files)
            out += f"\n\n[worktree diff: {file_list} (+{added} -{removed})]\n```diff\n{diff_text}\n```"
        limit = 12_000 if self._parent.settings.eco_mode else 22_000
        badge = tr("{0} · {1} шагов", profile.name, steps) if profile.name != "research" else tr("{0} шагов", steps)
        return ToolResult(
            truncate(out, limit=limit), title=badge,
            diff=diff_text or None, added=added, removed=removed,
        )


class Agent:
    def __init__(self, client: ChatClient, model: str, root: Path, settings: Settings | None = None,
                 ask: AskPermission | None = None, tools: dict[str, Tool] | None = None,
                 reporter: AirpcReporter | None = None, provider: str = "",
                 is_subagent: bool = False, extra_directive: str = "") -> None:
        self.client = client
        self.model = model
        self.provider = provider
        self.settings = settings or Settings()
        self.ask = ask or _deny_all
        self.is_subagent = is_subagent
        self.extra_directive = extra_directive
        base_tools = dict(tools) if tools is not None else default_tools()
        if not is_subagent and "subagent" not in base_tools:
            base_tools["subagent"] = SubagentTool(self)
        self.tools = base_tools
        self.ctx = ToolContext(root.resolve())
        self.mode: Literal["build", "plan"] = "build"
        self._always: set[str] = set()  # kinds or sensitive paths approved for this session
        self.reporter = reporter or AirpcReporter(enabled=False)
        self._checkpoints: dict[str, Checkpoints] = {}
        self._turn_history: dict[str, list[tuple[int, int]]] = {}  # session_id -> [(user_msg_idx, checkpoint_turn)]
        self._active_session: Session | None = None
        self.last_args: dict[str, Any] = {}  # arguments of the tool call being started (for the UI)
        self.active_goal: str = ""
        self._prompt_msg_count: int = 0  # len(session.messages) when last_prompt_tokens was measured
        self.diagnostics: DiagnosticsManager | None = None if is_subagent else DiagnosticsManager(self.ctx.root)

    async def aclose(self) -> None:
        """Clean up background resources (LSP servers, headless browser)."""
        if self.diagnostics is not None:
            await self.diagnostics.close()
        if self.ctx.browser is not None:
            await self.ctx.browser.close()

    @property
    def fast_model(self) -> str:
        """Cheaper/faster helper model when configured, otherwise the main model."""
        return self.settings.small_model.strip() or self.model

    @staticmethod
    def _record_usage(session: Session, model: str, usage: Usage | None) -> None:
        if usage is None:
            return
        session.tokens_in += usage.prompt
        session.tokens_out += usage.completion
        session.tokens_cached += usage.cached
        session.tokens_cache_write += usage.cache_write
        step_cost = estimate_cost(model, usage.prompt, usage.completion, usage.cached, usage.cache_write)
        if step_cost is not None:
            session.cost_usd += step_cost

    def context_report(self, session: Session) -> dict[str, Any]:
        """Detailed token breakdown by category for /context."""
        sys_txt = system_prompt(self.ctx.root, self.mode, goal=self.active_goal, eco=self.settings.eco_mode)
        rules_txt = project_rules(self.ctx.root) + skills_section(self.ctx.root)
        return compaction.context_breakdown(
            session.messages, system_text=sys_txt, rules_text=rules_txt,
            tool_schemas=self.tool_schemas(), window=self.window,
        )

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
        compaction.dedupe_reads(session.messages)
        min_chars = 1000 if self.settings.eco_mode else 1500
        compaction.prune(session.messages, keep_turns=2, min_chars=min_chars)
        after = compaction.estimate_tokens(session.messages)
        summarized = False
        if force or after > self.window * compaction.COMPACT_AT * 0.75:
            cut = compaction.split_point(session.messages, keep_turns=2)
            if cut > 0:
                head, tail = session.messages[:cut], session.messages[cut:]
                summary = await self._summarize(head, session=session)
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

    async def _summarize(self, head: list[dict[str, Any]], session: Session | None = None) -> str:
        text = compaction.transcript(head, max_chars=int(self.window * 3 * 0.6))
        messages = [{"role": "system", "content": compaction.SUMMARIZE_PROMPT},
                    {"role": "user", "content": f"Conversation to summarize:\n\n{text}"}]
        helper_model = self.fast_model
        result = ""
        async for ev in self.client.stream_chat(helper_model, messages, None):
            if isinstance(ev, Completion):
                result = ev.text
                if session is not None:
                    self._record_usage(session, helper_model, ev.usage)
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

    # -- undo / rewind ---------------------------------------------------------------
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

    def rewind(self, session: Session, turns_back: int = 1) -> RewindResult | None:
        """Revert the last ``turns_back`` user turns from conversation history AND undo their file edits."""
        starts = compaction._user_turn_starts(session.messages)
        if not starts or turns_back < 1:
            return None
        actual = min(turns_back, len(starts))
        cut = starts[-actual]
        removed = len(session.messages) - cut
        del session.messages[cut:]
        session.last_prompt_tokens = 0
        self._prompt_msg_count = 0
        if session.store:
            session.store.replace_messages(session)

        restored_paths: list[Path] = []
        deleted_paths: list[Path] = []
        if session.store is not None:
            history = session.store.turn_links(session.id)
        else:
            history = self._turn_history.get(session.id, [])
        affected = [turn_id for msg_idx, turn_id in history if msg_idx >= cut]
        if affected:
            min_turn = min(affected)
            restored_paths, deleted_paths = self.checkpoints(session).undo_since(min_turn)
            self._turn_history[session.id] = [(mi, tid) for mi, tid in history if mi < cut]
        if session.store is not None:
            session.store.drop_turn_links_from(session.id, cut)
        for p in (*restored_paths, *deleted_paths):
            self.ctx.read_files.pop(p, None)
        return RewindResult(
            turns_reverted=actual,
            messages_removed=removed,
            restored=[self.ctx.rel(p) for p in restored_paths],
            deleted=[self.ctx.rel(p) for p in deleted_paths],
        )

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
        helper_model = self.fast_model
        try:
            async for ev in self.client.stream_chat(helper_model, messages, None):
                if isinstance(ev, Completion):
                    self._record_usage(session, helper_model, ev.usage)
                    if session.store:
                        session.store.touch(session)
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
                  images: list[ImageAttachment] | None = None,
                  model_override: str = "") -> AsyncIterator[AgentEvent]:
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
        user_msg_idx = len(session.messages)
        session.add({"role": "user", "content": build_user_content(content_str, all_images)})
        if attached or mentioned_img_names:
            yield Attached(attached, mentioned_img_names)
        cps = self.checkpoints(session)
        turn = cps.new_turn()
        self._turn_history.setdefault(session.id, []).append((user_msg_idx, turn))
        if session.store is not None:
            session.store.add_turn_link(session.id, user_msg_idx, turn)
        self.ctx.before_write = lambda p: cps.snapshot(turn, p)
        self.ctx.eco_mode = self.settings.eco_mode
        active_model = self.model
        if model_override:
            ov = model_override.strip()
            active_model = self.fast_model if ov.lower() in ("fast", "small") else ov
        prev_session = self._active_session
        self._active_session = session
        self.reporter.send("start", model=active_model, provider=self.provider)
        try:
            async for event in self._loop(session, active_model=active_model):
                yield event
        finally:
            self._active_session = prev_session
            self.reporter.send("end", model=active_model, tokens=session.tokens_out or None)

    async def _loop(self, session: Session, active_model: str = "") -> AsyncIterator[AgentEvent]:
        self.ctx.eco_mode = self.settings.eco_mode
        cur_model = active_model or self.model
        tried_models: set[str] = {cur_model}
        system = {"role": "system", "content": system_prompt(
            self.ctx.root, self.mode, goal=self.active_goal, eco=self.settings.eco_mode,
            is_subagent=self.is_subagent, extra_directive=self.extra_directive,
        )}
        overflow_retried = False
        gave_up = False  # compaction could not shrink the history: don't retry every step
        step = 0
        while self.settings.max_steps <= 0 or step < self.settings.max_steps:
            step += 1
            # Hard session USD budget guard
            budget = float(self.settings.session_budget or 0.0)
            if budget > 0 and session.cost_usd >= budget:
                yield AgentError(tr(
                    "Достигнут бюджет сессии: {0} из {1}. Увеличьте: /budget <сумма> или /budget off",
                    format_cost(session.cost_usd) or f"${session.cost_usd:.4f}",
                    f"${budget:.2f}",
                ))
                return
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
                async for ev in self.client.stream_chat(cur_model, messages, self.tool_schemas()):
                    if isinstance(ev, Completion):
                        completion = ev
                        continue
                    if isinstance(ev, TextDelta):
                        text_so_far.append(ev.text)
                    if time.monotonic() - last_report > 2:
                        last_report = time.monotonic()
                        approx = sum(map(len, text_so_far)) // 4
                        self.reporter.send("progress", model=cur_model, tokens=session.tokens_out + approx)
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
                # Automatic model failover on 402/429/5xx if fallback_models are configured
                if e.status in FAILOVER_STATUSES and not text_so_far:
                    nxt = next((m for m in self.settings.fallback_models if m and m not in tried_models), None)
                    if nxt is not None:
                        old_m = cur_model
                        cur_model = nxt
                        tried_models.add(nxt)
                        reason = tr("лимит (429)") if e.status == 429 else (
                            tr("баланс (402)") if e.status == 402 else tr("ошибка {0}", e.status)
                        )
                        yield ModelSwitched(old_m, cur_model, reason)
                        step -= 1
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
                self._record_usage(session, cur_model, completion.usage)
                if completion.usage.prompt > 0:
                    session.last_prompt_tokens = completion.usage.prompt
                    self._prompt_msg_count = len(session.messages)
            message: dict[str, Any] = {"role": "assistant", "content": completion.text or None}
            if completion.thinking_blocks:
                message["thinking_blocks"] = completion.thinking_blocks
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
        # Never mutate older messages on normal steps: prefix mutations invalidate KV/prompt caches
        # on Anthropic, OpenAI, DeepSeek, and Gemini. Only batch dedupe + prune when crossing a cap.
        prune_cap = int(self.settings.prune_at_tokens or 0)
        cur_toks = self.context_tokens(session)
        if prune_cap > 0 and cur_toks > prune_cap and cur_toks <= limit:
            before = compaction.estimate_tokens(session.messages)
            min_chars = 1000 if self.settings.eco_mode else 1500
            saved = compaction.dedupe_reads(session.messages)
            saved += compaction.prune(session.messages, keep_turns=2, min_chars=min_chars)
            if saved > 0:
                after = compaction.estimate_tokens(session.messages)
                session.last_prompt_tokens = 0
                self._prompt_msg_count = 0
                if session.store:
                    session.store.replace_messages(session)
                return gave_up, [Compacted(before, after, summarized=False)]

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
                    if any(c.name == "subagent" for c, _, _, _ in parsed):
                        # Run parallel batch with live per-call streaming queue so parallel subagents show real-time progress
                        q: asyncio.Queue[tuple[str, str, str] | None] = asyncio.Queue()

                        async def _run_one(c: ToolCall, t: Tool | None, a: dict[str, Any], b: str) -> ToolResult:
                            if c.name == "subagent" and t is not None and not b:
                                local_ctx = ToolContext(
                                    self.ctx.root, read_files=self.ctx.read_files,
                                    before_write=self.ctx.before_write,
                                    on_output=lambda chunk, cid=c.id, nm=c.name: q.put_nowait((cid, nm, chunk)),
                                    browser=self.ctx.browser, eco_mode=self.ctx.eco_mode,
                                )
                                try:
                                    res = await t.run(a, local_ctx)
                                    if local_ctx.browser is not None and self.ctx.browser is None:
                                        self.ctx.browser = local_ctx.browser
                                    return res
                                except ToolError as e:
                                    return ToolResult(f"Error: {e}", title=t.title(a), error=True)
                                except Exception as e:
                                    return ToolResult(f"Error: {type(e).__name__}: {e}", title=t.title(a), error=True)
                            return await self._run_tool(t, c, a, b)

                        async def _gather_all() -> list[ToolResult]:
                            try:
                                return list(await asyncio.gather(*(_run_one(c, t, a, b) for c, t, a, b in parsed)))
                            finally:
                                q.put_nowait(None)

                        task = asyncio.create_task(_gather_all())
                        try:
                            while True:
                                item = await q.get()
                                if item is None:
                                    break
                                cid, nm, chunk = item
                                yield ToolOutputDelta(cid, nm, chunk), None
                            results = await task
                        except BaseException:
                            task.cancel()
                            raise
                    else:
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

        # Stream live output chunks for bash and subagent
        if call.name in ("bash", "subagent") and tool is not None and not bad_args:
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

        # Automatic LSP + syntax/linter diagnostics + optional post_edit hook
        if call.name in ("edit", "write", "multi_edit") and not result.error:
            rel_path = str(args.get("path") or "")
            extras: list[str] = []
            if self.settings.auto_diagnostics and self.diagnostics is not None and rel_path:
                try:
                    edited_path = self.ctx.resolve(rel_path)
                    diag_out = await self.diagnostics.check_file(edited_path)
                    if diag_out:
                        extras.append(f"[diagnostics]\n{diag_out}")
                except Exception:
                    pass
            hook_out = await self._run_post_edit_hook(rel_path)
            if hook_out:
                extras.append(f"[post_edit hook]\n{hook_out}")
            if extras:
                result = ToolResult(
                    f"{result.output}\n\n" + "\n\n".join(extras),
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
