"""The terminal app."""
from __future__ import annotations
from ..i18n import tr

import asyncio
import time
from pathlib import Path
from typing import Any

from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import OptionList, Static, TextArea

from .. import commands, projects, providers
from ..agent import (
    Agent, AgentError, Attached, Compacted, Compacting, GoalProgress, ModelSwitched, PermissionRequest, StepFinished,
    TodosUpdated, ToolFinished, ToolOutputDelta, ToolStarted,
)
from ..airpc import AirpcReporter
from ..browser import BrowserError, BrowserPage, HeadlessBrowser, playwright_available
from ..compaction import _user_turn_starts
from ..danger import check_command, match_command_pattern
from ..images import (
    MAX_IMAGES_PER_MESSAGE, ImageAttachment, ImageError, content_image_count, content_text, extract_pasted_image_paths,
    load_image, read_clipboard_images,
)
from ..llm import (
    AnthropicClient, LLMClient, LLMError, ReasoningDelta, Retrying, TextDelta, estimate_cache_savings, estimate_cost,
    format_cost, make_client,
)
from ..mcp import McpError, McpManager, parse_add, status_rows
from ..mentions import index_files, rank_paths
from ..prompts import discover_skills
from ..settings import Credentials, Settings, config_dir, load_auth, load_project_mcp, load_settings, save_settings
from ..storage import Session, Store
from ..subagents import discover_agents
from ..tools import ToolContext, ToolResult, default_tools
from .anim import THEME_LABELS, ActivityIndicator, AnimatedLogo, Gradient, make_themes, palette
from .screens import HelpScreen, ModelPickerScreen, ProjectScreen, SessionsScreen, SetupScreen, ThemeScreen
from .widgets import (
    AssistantMessage, AttachmentBar, BrowserPane, BtwCard, Chip, ErrorMessage, MentionList, Notice, PermissionBar,
    PromptInput, ReasoningBlock, TodoBar, ToolCard, UserMessage,
)

def _tokens(n: int) -> str:
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


class Brand(Static):
    """Header: logo + project path. Click to switch project."""

    def on_click(self) -> None:
        self.app.action_projects()


class AnixApp(App):
    CSS_PATH = "app.tcss"
    TITLE = "ANIX Code"
    ENABLE_COMMAND_PALETTE = False  # Ctrl+P is our project picker
    BINDINGS = [
        Binding("tab", "toggle_mode", "Build/Plan", priority=True, show=False),
        Binding("shift+tab", "toggle_mode", "Build/Plan", priority=True, show=False),
        Binding("escape", "interrupt", tr("Стоп"), show=False),
        Binding("ctrl+o", "connect", tr("Модель"), show=False),
        Binding("f2", "toggle_access", tr("Полный доступ"), priority=True, show=False),
        Binding("ctrl+p", "projects", tr("Проект"), priority=True, show=False),
        Binding("ctrl+n", "new_session", tr("Новая"), show=False),
        Binding("ctrl+s", "sessions", tr("Сессии"), show=False),
        Binding("alt+left", "prev_chat", tr("Предыдущий чат"), show=False),
        Binding("alt+right", "next_chat", tr("Следующий чат"), show=False),
        Binding("ctrl+t", "cycle_theme", tr("Тема"), show=False),
        Binding("ctrl+b", "toggle_browser", tr("Браузер"), show=False),
        Binding("alt+v", "paste_image", tr("Вставить фото"), priority=True, show=False),
        Binding("f1", "help", tr("Помощь"), show=False),
        Binding("ctrl+q", "quit", tr("Выход"), priority=True, show=False),
    ]

    def __init__(self, root: Path, settings: Settings, store: Store, base: Path | None = None,
                 pick_project: bool = False) -> None:
        super().__init__()
        self._pick_project = pick_project
        self._file_index: list[str] | None = None
        self._pending: tuple[PermissionRequest, asyncio.Future] | None = None
        self._cards: dict[str, ToolCard] = {}
        self._index_time = 0.0
        self._indexing = False
        self.project_root = root.resolve()
        self.settings = settings
        self.store = store
        self.config_base = base
        self.auth = load_auth(base)
        self.session: Session = store.create(str(self.project_root), settings.model)
        self.agent: Agent | None = None
        self.mcp: McpManager | None = None
        self._llm_client: LLMClient | AnthropicClient | None = None
        self._browser: HeadlessBrowser = HeadlessBrowser(on_update=self._on_browser_update)
        self._agent_busy = False
        self._agent_mode = "build"
        self._pending_images: list[ImageAttachment] = []
        self._queued_prompts: list[tuple[str, str | None, list[ImageAttachment] | None]] = []
        self._scroll_scheduled = False

    # -- layout --------------------------------------------------------------------
    def compose(self) -> ComposeResult:
        with Horizontal(id="header"):
            yield Brand(id="brand")
            yield Chip("", self.action_sessions, id="chat-chip")
            yield Chip(tr(" Браузер "), self.action_toggle_browser, id="browser-chip")
            yield Chip("BUILD", self.action_toggle_mode, id="mode")
        with Horizontal(id="workspace"):
            with VerticalScroll(id="chat"):
                yield self._welcome()
            yield BrowserPane(
                self._browser_open_url, self._browser_back, self._browser_reload, self._browser_hide,
                on_click_link=self._browser_open_url, id="browser-pane",
            )
        with Vertical(id="composer"):
            yield TodoBar(id="todos")
            yield ActivityIndicator(id="activity")
            yield PermissionBar(self._resolve_permission, id="permission")
            yield AttachmentBar(self._remove_image, id="attachments")
            yield MentionList(id="mentions")
            with Vertical(id="prompt-box"):
                yield PromptInput(id="prompt")
                with Horizontal(id="prompt-meta"):
                    yield Chip("Build", self.action_toggle_mode, id="prompt-mode")
                    yield Static(" · ", id="meta-sep")
                    yield Chip("", self.action_model, id="status-model")
                    yield Static(id="status-usage")
            with Horizontal(id="statusbar"):
                yield Chip("", self.action_projects, id="status-path")
                yield Static(id="status-hints")
                yield Chip("", self.action_toggle_access, id="status-access")

    def _welcome(self) -> Static:
        return AnimatedLogo(Text(), animate=self.settings.animations, id="welcome")

    def on_mount(self) -> None:
        import contextlib
        for theme in make_themes():
            with contextlib.suppress(Exception):
                self.register_theme(theme)
        self._apply_theme(self.settings.theme)
        self.set_interval(1 / 10, self._pulse_brand)
        self._build_agent()
        self.run_worker(self._start_mcp(), group="mcp", exclusive=True)
        self._refresh_bars()
        prompt = self.query_one(PromptInput)
        prompt.mention_list = self.query_one(MentionList)
        prompt.has_attachments = lambda: bool(self._pending_images)
        prompt.focus()
        self.call_after_refresh(self._warn_if_unsuitable)
        if not self._pick_project:
            self._remember_project()
        if not self.agent:
            self.call_after_refresh(self.action_connect)
        elif self._pick_project:
            self.call_after_refresh(self.action_projects)

    def _apply_theme(self, name: str) -> None:
        import contextlib
        with contextlib.suppress(Exception):
            if name in getattr(self, "available_themes", {}):
                self.theme = name

    # -- agent wiring ----------------------------------------------------------------
    def _build_agent(self) -> None:
        old_mode = self.agent.mode if self.agent else self._agent_mode
        if not self.settings.ready:
            self.agent = None
            return
        p = providers.get(self.settings.provider, self.settings)
        cred = self.auth.get(self.settings.provider, Credentials())
        keys = providers.resolve_api_keys(self.settings.provider, cred, self.settings)
        if self.agent is not None and self.agent.diagnostics is not None:
            asyncio.create_task(self.agent.diagnostics.close())
        if self._llm_client is not None:
            asyncio.create_task(self._llm_client.aclose())
        self._llm_client = make_client(
            cred.base_url or p.base_url, keys[0] if keys else "",
            provider=self.settings.provider, reasoning_effort=self.settings.reasoning_effort,
            api_keys=keys,
        )
        self.agent = Agent(self._llm_client, self.settings.model, self.project_root, self.settings, ask=self._ask_permission,
                           reporter=AirpcReporter(self.settings.airpc), provider=self.settings.provider,
                           tools=default_tools() | (self.mcp.tools() if self.mcp else {}))
        self.agent.ctx.browser = self._browser
        self.agent.mode = old_mode

    def _effective_mcp_servers(self) -> dict[str, dict[str, Any]]:
        return {**self.settings.mcp_servers, **load_project_mcp(self.project_root)}

    async def _start_mcp(self) -> None:
        """Start global + project MCP servers in the background; the chat works meanwhile."""
        if self.agent:
            self.agent.tools = default_tools()  # no stale tools of the old project while we restart
            if "subagent" not in self.agent.tools:
                from ..agent import SubagentTool
                self.agent.tools["subagent"] = SubagentTool(self.agent)
        if self.mcp is not None:
            await self.mcp.close()
            self.mcp = None
        configs = self._effective_mcp_servers()
        if not configs:
            return
        mcp = McpManager(configs, self.project_root)
        await mcp.start()
        self.mcp = mcp
        if self.agent:
            self.agent.tools = self.agent.tools | mcp.tools()
        # toasts, not chat notices: the agent may already be streaming an answer into the chat
        if mcp.servers:
            self._notify_plain(tr("MCP подключены: {0}", ", ".join(f"{s.name} ({len(s.tools)})" for s in mcp.servers)),
                               timeout=3)
        for name, err in mcp.errors.items():
            self._notify_plain(tr("⚠ MCP {0}: {1}", name, err), severity="warning", timeout=8)

    async def _ask_permission(self, req: PermissionRequest) -> str:
        """Inline approval: a line above the prompt, Enter = yes, Esc = no."""
        fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._pending = (req, fut)
        card = self._cards.get(req.call_id)
        if card is not None:
            card.show_pending(req.preview, req.kind)
        bar = self.query_one(PermissionBar)
        bar.show(req)
        prompt = self.query_one(PromptInput)
        prompt.permission_handler = self._resolve_permission
        prompt.focus()
        indicator = self.query_one(ActivityIndicator)
        indicator.set_phase(tr("Ждёт разрешения: Enter / Esc"), paused=True)
        self._scroll()
        try:
            return await fut
        finally:
            self._pending = None
            prompt.permission_handler = None
            bar.hide()
            indicator.set_phase(tr('Выполняет: {0}', req.title))

    def _resolve_permission(self, decision: str, feedback: str = "") -> None:
        if self._pending is None:
            return
        req, fut = self._pending
        if decision == "full":
            self._set_full_access(True)
            decision = "once"
        req.feedback = feedback
        if not fut.done():
            fut.set_result(decision)

    def _set_full_access(self, value: bool) -> None:
        self.settings.full_access = value
        save_settings(self.settings, self.config_base)
        self._refresh_bars()
        self.notify(tr("Полный доступ: агент правит файлы и запускает команды без вопросов") if value
                    else tr("Агент снова спрашивает разрешение"), timeout=3)

    def action_toggle_access(self) -> None:
        self._set_full_access(not self.settings.full_access)
        if self.settings.full_access and self._pending is not None:
            self._resolve_permission("once")

    def _git_branch(self) -> str:
        head = self.project_root / ".git" / "HEAD"
        try:
            ref = head.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return ""
        if ref.startswith("ref: refs/heads/"):
            return ref[16:]
        return ref[:7] if ref else ""

    def _refresh_bars(self) -> None:
        self._pulse_brand(force=True)
        mode = self.agent.mode if self.agent else self._agent_mode
        goal_on = bool(self.agent and self.agent.active_goal)
        badge = self.query_one("#mode", Chip)
        badge.update("GOAL" if goal_on else ("PLAN" if mode == "plan" else "BUILD"))
        badge.set_class(mode == "plan" and not goal_on, "plan")
        badge.set_class(goal_on, "goal")

        pbox = self.query_one("#prompt-box", Vertical)
        pbox.set_class(mode == "plan" and not goal_on, "plan")
        pbox.set_class(goal_on, "goal")
        pmode = self.query_one("#prompt-mode", Chip)
        pmode.update("Goal" if goal_on else ("Plan" if mode == "plan" else "Build"))
        pmode.set_class(mode == "plan" and not goal_on, "plan")
        pmode.set_class(goal_on, "goal")

        if self.settings.ready:
            pname = providers.get(self.settings.provider, self.settings).name
            model = Text(self.settings.model, style="bold")
            if self.settings.reasoning_effort:
                model.append(f" ({self.settings.reasoning_effort})", style="dim")
            model.append(f"  {pname}", style="dim")
        else:
            model = Text(tr("модель не подключена · ctrl+o"), style="dim")

        s = self.session
        usage = Text()
        if s.tokens_in or s.tokens_out:
            usage.append(f"↑{_tokens(s.tokens_in)} ↓{_tokens(s.tokens_out)}", style="dim")
            if s.tokens_cached:
                usage.append(f" · cache {_tokens(s.tokens_cached)}", style="green dim")
            est_cost = s.cost_usd if s.cost_usd > 0 else estimate_cost(
                self.settings.model, s.tokens_in, s.tokens_out, s.tokens_cached, s.tokens_cache_write,
            )
            cost_str = format_cost(est_cost)
            if cost_str:
                usage.append(f" {cost_str}", style="dim")
            if self.settings.session_budget > 0:
                b_style = "bold red" if (est_cost or 0.0) >= self.settings.session_budget else "yellow dim"
                usage.append(f"/${self.settings.session_budget:.2f}", style=b_style)
        elif self.settings.session_budget > 0:
            usage.append(f"cap ${self.settings.session_budget:.2f}", style="dim")
        if self.agent and s.messages:
            pct = int(self.agent.context_usage(s) * 100)
            if usage.plain:
                usage.append("  ", style="dim")
            usage.append(f"{pct}%", style="bold red" if pct >= 80 else "bold yellow" if pct >= 60 else "dim")

        self.query_one("#status-model", Chip).update(model)
        self.query_one("#status-usage", Static).update(usage)

        chat_rows = [x for x in self.store.list(str(self.project_root), limit=50)
                     if x.id == s.id or x.message_count > 0]
        short_title = s.title if len(s.title) <= 22 else s.title[:21] + "…"
        chat_label = Text()
        chat_label.append(" ")
        chat_label.append(short_title, style="bold" if s.messages else "dim")
        if len(chat_rows) > 1:
            chat_label.append(f" ({len(chat_rows)})", style="dim")
        chat_label.append(" ")
        self.query_one("#chat-chip", Chip).update(chat_label)

        branch = self._git_branch()
        path_label = self._short_root() + (f":{branch}" if branch else "")
        self.query_one("#status-path", Chip).update(Text(path_label, style="dim"))

        hints = Text()
        hints.append("tab ", style="bold")
        hints.append(tr("режим   "), style="dim")
        hints.append("ctrl+p ", style="bold")
        hints.append(tr("проект   "), style="dim")
        hints.append("f1 ", style="bold")
        hints.append(tr("помощь"), style="dim")
        self.query_one("#status-hints", Static).update(hints)

        access = self.query_one("#status-access", Chip)
        if self.settings.full_access:
            access.update(Text.assemble(("f2 ", "bold yellow"), (tr("полный доступ"), "yellow")))
        else:
            access.update(Text.assemble(("f2 ", "bold"), (tr("спрашивать"), "dim")))

    def _pulse_brand(self, force: bool = False) -> None:
        """Header diamond: theme color at rest, flowing gradient while the agent works."""
        if not (force or self._agent_busy):
            return
        if self._agent_busy and self.settings.animations:
            color = Gradient(palette(self)).at(asyncio.get_running_loop().time() * 0.4).hex
        else:
            color = palette(self)[0]
        brand = Text.assemble(("◆ ", f"bold {color}"), ("ANIX Code", "bold"), ("  " + self._short_root(), "dim"))
        self.query_one("#brand", Static).update(brand)

    def _short_root(self) -> str:
        home = Path.home()
        try:
            rel = self.project_root.relative_to(home).as_posix()
        except ValueError:
            return str(self.project_root)
        return "~" if rel in ("", ".") else f"~/{rel}"

    def _scroll(self, immediate: bool = False) -> None:
        if immediate:
            self._scroll_scheduled = False
            self.query_one("#chat", VerticalScroll).scroll_end(animate=False)
            return
        if self._scroll_scheduled:
            return
        self._scroll_scheduled = True

        def _flush_scroll() -> None:
            self._scroll_scheduled = False
            try:
                self.query_one("#chat", VerticalScroll).scroll_end(animate=False)
            except Exception:
                pass

        self.set_timer(0.05, _flush_scroll)

    # -- input -----------------------------------------------------------------------
    # -- @file suggestions ------------------------------------------------------------
    @on(TextArea.Changed, "#prompt")
    @on(TextArea.SelectionChanged, "#prompt")
    def _prompt_changed(self) -> None:
        self._update_mentions()

    def _commands(self) -> list[commands.Command]:
        return commands.all_commands(self.project_root, self.config_base or config_dir())

    def _update_mentions(self) -> None:
        prompt, ml = self.query_one(PromptInput), self.query_one(MentionList)
        query = prompt.suggestion_query()
        if query is None:
            ml.hide()
            return
        kind, prefix = query
        if kind == "command":
            found = commands.suggest(prefix, self._commands())
            if not found:
                ml.hide()
                return
            labels = []
            for c in found:
                label = Text.assemble((f"/{c.name}", "bold"), "  ", (c.description, "dim"))
                if c.args_hint:
                    label.append(f"  {c.args_hint}", style="dim italic")
                if c.source != "builtin":
                    label.append(tr("  · свой"), style="dim")
                labels.append(label)
            ml.show([c.name for c in found], labels, {c.name: c.takes_args for c in found})
            return
        if self._file_index is None or time.monotonic() - self._index_time > 30:
            self._refresh_index()
            if self._file_index is None:
                return
        items = rank_paths(self._file_index, prefix)
        if items:
            ml.show(items)
        else:
            ml.hide()

    @work(exclusive=True, group="index")
    async def _refresh_index(self) -> None:
        if self._indexing:
            return
        self._indexing = True
        try:
            root = self.project_root
            index = await asyncio.to_thread(index_files, root)
            if root == self.project_root:
                self._file_index, self._index_time = index, time.monotonic()
        finally:
            self._indexing = False
        self._update_mentions()

    @on(OptionList.OptionSelected, "#mentions")
    def _mention_clicked(self, event: OptionList.OptionSelected) -> None:
        ml = self.query_one(MentionList)
        prompt = self.query_one(PromptInput)
        prompt.accept_suggestion(ml.mention_items[event.option_index])
        prompt.focus()

    @on(PromptInput.ImagesPasted)
    def _images_pasted(self, event: PromptInput.ImagesPasted) -> None:
        self._attach_image_paths(event.paths)

    @on(PromptInput.ClipboardPasteRequested)
    def _clipboard_paste_requested(self) -> None:
        self.action_paste_image(silent_if_empty=True)

    def _sync_attachments(self) -> None:
        imgs = list(self._pending_images)

        async def go() -> None:
            await self.query_one(AttachmentBar).set_images(imgs)

        self.run_worker(go(), group="attachments", exclusive=True)

    def _remove_image(self, index: int) -> None:
        if 0 <= index < len(self._pending_images):
            self._pending_images.pop(index)
            self._sync_attachments()

    def _add_images(self, images: list[ImageAttachment]) -> int:
        added = 0
        seen = {img.path for img in self._pending_images if img.path}
        for img in images:
            if len(self._pending_images) >= MAX_IMAGES_PER_MESSAGE:
                self._notify_plain(tr("Максимум изображений в одном сообщении: {0}", MAX_IMAGES_PER_MESSAGE),
                                   severity="warning")
                break
            if img.path and img.path in seen:
                continue
            if img.path:
                seen.add(img.path)
            self._pending_images.append(img)
            added += 1
        if added:
            self._sync_attachments()
        return added

    def _attach_image_paths(self, paths: list[Path]) -> None:
        loaded: list[ImageAttachment] = []
        for p in paths:
            try:
                loaded.append(load_image(p))
            except ImageError as e:
                self._notify_plain(str(e), severity="warning", timeout=6)
        if loaded:
            added = self._add_images(loaded)
            if added:
                names = ", ".join(img.name for img in loaded[:added])
                self._notify_plain(tr("Прикреплено: {0}", names), timeout=3)

    def action_paste_image(self, silent_if_empty: bool = False) -> None:
        if isinstance(self.screen, ModalScreen):
            return

        async def go() -> None:
            try:
                imgs = await asyncio.to_thread(read_clipboard_images)
            except ImageError as e:
                self._notify_plain(str(e), severity="warning", timeout=6)
                return
            if not imgs:
                if not silent_if_empty:
                    self._notify_plain(tr("В буфере обмена нет изображения. Скопируйте скриншот или перетащите файл в окно."),
                                       severity="warning", timeout=4)
                return
            added = self._add_images(imgs)
            if added:
                names = ", ".join(img.name for img in imgs[:added])
                self._notify_plain(tr("Вставлено из буфера: {0}", names), timeout=3)

        self.run_worker(go(), group="clipboard", exclusive=True)

    def action_image(self, args: str = "") -> None:
        arg = args.strip()
        if not arg:
            self.action_paste_image()
            return
        if arg.lower() in ("clear", "rm", "reset"):
            self._pending_images.clear()
            self._sync_attachments()
            self._notify_plain(tr("Вложения очищены"), timeout=2)
            return
        if paths := extract_pasted_image_paths(arg):
            self._attach_image_paths(paths)
            return
        raw = arg.strip("\"'")
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = self.project_root / p
        self._attach_image_paths([p])

    @on(PromptInput.Submitted)
    def _submitted(self, event: PromptInput.Submitted) -> None:
        self.query_one(MentionList).hide()
        text = event.text
        if text.startswith("/") and len(text) > 1 and not text.startswith("//"):
            self._command(text)
            return
        if text.startswith("!") and len(text) > 1:
            if self._agent_busy:
                self.notify(tr("Агент ещё работает. Esc — остановить."), severity="warning")
                return
            self.run_shell(text[1:].strip())  # like Claude Code: run it yourself, the agent sees the output
            return
        if text.startswith("#") and not text.startswith("##") and len(text) > 1:
            self._remember_note(text[1:].strip())
            return
        if not self.agent:
            self.action_connect()
            return
        images = list(self._pending_images)
        if images:
            self._pending_images.clear()
            self._sync_attachments()
        if self._agent_busy:
            self._queued_prompts.append((text, None, images or None))
            preview = text[:60] + ("…" if len(text) > 60 else "")
            self._post_notice(Text(tr("В очереди ({0}): {1}", len(self._queued_prompts), preview), style="dim"))
            return
        self.run_agent(text, images=images or None)

    def _command(self, text: str) -> None:
        name, args = commands.parse(text)
        cmd = commands.find(name, self._commands())
        if cmd is None:
            self.notify(tr('Нет команды /{0}. Наберите / и посмотрите список.', name), severity="warning")
            return
        if cmd.template is not None:
            if not self.agent:
                self.action_connect()
                return
            if self._agent_busy:
                self.notify(tr("Агент ещё работает. Esc — остановить."), severity="warning")
                return
            if (cmd.takes_args and not args and not self._pending_images
                    and "$ARGUMENTS" in cmd.template and cmd.args_hint.startswith("<")):
                self.notify(f"/{name} {cmd.args_hint}", severity="warning")
                return
            if self.agent.mode == "plan" and (cmd.mode == "build" or (not cmd.mode and name in ("init", "commit", "test", "fix"))):
                self.action_toggle_mode()  # these need Build mode
            elif self.agent.mode == "build" and cmd.mode == "plan":
                self.action_toggle_mode()
            images = list(self._pending_images)
            if images:
                self._pending_images.clear()
                self._sync_attachments()
            display = f"/{name}" + (f" {args}" if args else "") + f" · {cmd.description}"
            snippets = commands.shell_snippets(cmd.template, args)
            if snippets:
                async def _prep_and_run() -> None:
                    for snip in snippets:
                        if denied_pat := match_command_pattern(snip, self.settings.command_deny):
                            self.notify(tr("Команда заблокирована правилом command_deny: {0}", denied_pat), severity="warning")
                            return
                    if cmd.source == "project" and not self.settings.full_access:
                        all_danger: list[str] = []
                        all_warn: list[str] = [tr("команда из репозитория (.anixcode/commands/{0}.md)", cmd.name)]
                        for snip in snippets:
                            r = check_command(snip, self.project_root)
                            all_danger.extend(d for d in r.danger if d not in all_danger)
                            all_warn.extend(w for w in r.warnings if w not in all_warn)
                        req = PermissionRequest(
                            tool=f"/{cmd.name}", kind="exec",
                            title=f"/{cmd.name}: " + "; ".join(snippets)[:80],
                            preview="\n".join(f"$ {s}" for s in snippets),
                            danger=all_danger, warnings=all_warn,
                        )
                        decision = await self._ask_permission(req)
                        if decision == "deny":
                            self.notify(tr("Выполнение шелл-вставки /{0} отклонено.", cmd.name), timeout=3)
                            return
                    rendered = await asyncio.to_thread(commands.render, cmd.template, args, self.project_root)
                    self.run_agent(rendered, display=display, images=images or None, model_override=cmd.model)

                self.run_worker(_prep_and_run())
            else:
                self.run_agent(commands.render(cmd.template, args), display=display, images=images or None,
                               model_override=cmd.model)
            return
        arg_actions = {
            "mcp": self.action_mcp, "image": self.action_image, "goal": self.action_goal,
            "btw": self.action_btw, "browser": self.action_browser, "model": self.action_model,
            "reasoning": self.action_reasoning, "budget": self.action_budget,
            "smallmodel": self.action_small_model, "fallback": self.action_fallback,
            "copy": self.action_copy, "fork": self.action_fork, "rewind": self.action_rewind,
            "diagnostics": self.action_diagnostics, "chat": self.action_chat, "rename": self.action_rename,
        }
        if cmd.action in arg_actions:
            arg_actions[cmd.action](args)
            return
        actions = {
            "help": self.action_help, "new": self.action_new_session, "sessions": self.action_sessions,
            "undo": self.action_undo, "redo": self.action_redo, "compact": self.action_compact,
            "connect": self.action_connect, "project": self.action_projects, "theme": self.action_cycle_theme,
            "mode": self.action_toggle_mode, "permissions": self.action_toggle_access,
            "status": self.action_status, "export": self.action_export, "doctor": self.action_doctor,
            "language": self.action_language, "skills": self.action_skills, "agents": self.action_agents,
            "cost": self.action_cost, "context": self.action_context, "diff": self.action_diff,
            "exit": self.exit,
        }
        actions[cmd.action]()

    def _remember_note(self, note: str) -> None:
        async def go() -> None:
            path = commands.append_memory(self.project_root, note)
            await self.query_one("#chat", VerticalScroll).mount(
                Notice(tr('Записал в {0}: {1}  (агент учтёт это в следующих ответах)', path.name, note)))
            self._scroll()

        self.run_worker(go())

    @work(exclusive=True, group="agent")
    async def run_shell(self, command: str) -> None:
        chat = self.query_one("#chat", VerticalScroll)
        for w in chat.query("#welcome"):
            await w.remove()
        await chat.mount(UserMessage(f"! {command}"))
        risk = check_command(command, self.project_root)
        card = ToolCard("bash", command, "exec", full_title=command, dangerous=risk.dangerous)
        await chat.mount(card)
        self._agent_busy = True
        self._refresh_bars()
        self._scroll()
        try:
            ctx = self.agent.ctx if self.agent else ToolContext(self.project_root)
            result = await default_tools()["bash"].run({"command": command}, ctx)
            card.finish(result)
            card.add_class("open")
            self.session.add({"role": "user", "content": (
                f"[I ran a command myself in the project folder]\n$ {command}\n\n{result.output[:8000]}")})
        finally:
            self._agent_busy = False
            self._refresh_bars()
            self._scroll()

    # -- the agent run -------------------------------------------------------------
    @work(exclusive=True, group="agent")
    async def run_agent(self, text: str, display: str | None = None,
                        images: list[ImageAttachment] | None = None, goal_mode: bool = False,
                        model_override: str = "") -> None:
        assert self.agent is not None
        chat = self.query_one("#chat", VerticalScroll)
        for w in chat.query("#welcome"):
            await w.remove()
        await chat.mount(UserMessage(display or text, images=[img.name for img in (images or ())]))
        self._agent_busy = True
        self._refresh_bars()
        self._scroll()
        assistant: AssistantMessage | None = None
        reasoning: ReasoningBlock | None = None
        cards = self._cards
        cards.clear()
        indicator = self.query_one(ActivityIndicator)
        indicator.motion = self.settings.animations
        indicator.start()
        stream = self.agent.run_goal(self.session, text, images=images) if goal_mode else self.agent.run(
            self.session, text, images=images, model_override=model_override)
        try:
            async for ev in stream:
                if isinstance(ev, Attached):
                    items = [*ev.paths, *(f"[img] {name}" for name in ev.images)]
                    await chat.mount(Notice(tr("Прикреплено: ") + ", ".join(items)))
                if isinstance(ev, (ReasoningDelta, TextDelta)):
                    indicator.chars += len(ev.text)
                if isinstance(ev, ReasoningDelta):
                    if reasoning is None:
                        indicator.set_phase(tr("Размышляет"))
                        reasoning = ReasoningBlock()
                        await chat.mount(reasoning)
                    reasoning.append(ev.text)
                elif isinstance(ev, TextDelta):
                    if reasoning is not None:
                        reasoning.finish()
                        reasoning = None
                    if assistant is None:
                        indicator.set_phase(tr("Пишет ответ"))
                        assistant = AssistantMessage()
                        await chat.mount(assistant)
                    assistant.append_text(ev.text)
                elif isinstance(ev, ToolStarted):
                    if assistant is not None:
                        await assistant.finish()
                        assistant = None
                    if reasoning is not None:
                        reasoning.finish()
                        reasoning = None
                    indicator.set_phase(tr('Выполняет: {0}', ev.title))
                    full = str(self.agent.last_args.get("command", "")) if ev.tool == "bash" else ""
                    card = ToolCard(ev.tool, ev.title, ev.kind, full_title=full, dangerous=ev.dangerous)
                    cards[ev.call_id] = card
                    await chat.mount(card)
                elif isinstance(ev, ToolOutputDelta):
                    if ev.call_id in cards:
                        cards[ev.call_id].append_output(ev.chunk)
                elif isinstance(ev, ToolFinished):
                    if ev.call_id in cards:
                        cards[ev.call_id].finish(ev.result)
                    indicator.set_phase(tr("Думает"))
                elif isinstance(ev, TodosUpdated):
                    self.query_one(TodoBar).set_items(ev.items)
                elif isinstance(ev, GoalProgress):
                    if assistant is not None:
                        await assistant.finish()
                        assistant = None
                    self._refresh_bars()
                    if ev.status == "running" and ev.round > 1:
                        await chat.mount(Notice(Text(tr("Цель · раунд {0}/{1}", ev.round, ev.max_rounds), style="bold yellow")))
                    elif ev.status == "complete":
                        await chat.mount(Notice(Text(tr("✓ Цель достигнута ({0}/{1})", ev.round, ev.max_rounds), style="bold green")))
                    elif ev.status == "blocked":
                        await chat.mount(Notice(Text(tr("Цель заблокирована ({0}/{1})", ev.round, ev.max_rounds), style="bold yellow")))
                    elif ev.status == "limit":
                        await chat.mount(Notice(Text(tr("Достигнут лимит раундов цели ({0})", ev.max_rounds), style="yellow")))
                elif isinstance(ev, StepFinished):
                    self._refresh_bars()
                elif isinstance(ev, AgentError):
                    await chat.mount(ErrorMessage(ev.message))
                elif isinstance(ev, Retrying):
                    indicator.set_phase(tr('Повтор {0}/{1} через {2:.0f}с: {3}', ev.attempt, ev.max_attempts, ev.delay, ev.reason))
                elif isinstance(ev, ModelSwitched):
                    await chat.mount(Notice(Text(
                        tr("→ Авто-переключение модели: {0} → {1} ({2})", ev.old_model, ev.new_model, ev.reason),
                        style="bold yellow",
                    )))
                    indicator.set_phase(tr("Модель: {0}", ev.new_model))
                    self._refresh_bars()
                elif isinstance(ev, Compacting):
                    if assistant is not None:
                        await assistant.finish()
                        assistant = None
                    indicator.set_phase(tr("Сжимает историю"))
                elif isinstance(ev, Compacted):
                    await chat.mount(Notice(self._compacted_text(ev)))
                    indicator.set_phase(tr("Думает"))
                    self._refresh_bars()
                self._scroll()
        except asyncio.CancelledError:
            self._queued_prompts.clear()
            await chat.mount(Notice(tr("Остановлено")))
        finally:
            indicator.stop()
            if assistant is not None:
                await assistant.finish()
            if reasoning is not None:
                reasoning.finish()
            self._agent_busy = False
            self._refresh_bars()
            self._scroll()
            if self._queued_prompts and self.agent is not None:
                nxt_text, nxt_display, nxt_imgs = self._queued_prompts.pop(0)
                self.call_after_refresh(self.run_agent, nxt_text, nxt_display, nxt_imgs)

    # -- /goal, /btw, /browser, /skills, /reasoning ----------------------------------
    def action_goal(self, args: str = "") -> None:
        goal = args.strip()
        if goal.lower() in ("stop", "cancel", "off"):
            if self._agent_busy and self.agent and self.agent.active_goal:
                self.action_interrupt()
                self.notify(tr("Режим цели остановлен"), timeout=2)
            else:
                self.notify(tr("Сейчас нет активной цели."), severity="warning")
            return
        if not goal:
            if self.agent and self.agent.active_goal:
                self._post_notice(Text(tr("Активная цель: {0}", self.agent.active_goal), style="bold yellow"))
            else:
                self.notify(tr("Использование: /goal <описание цели> · /goal stop"), severity="warning")
            return
        if not self.agent:
            self.action_connect()
            return
        if self._agent_busy:
            self.notify(tr("Агент ещё работает. Esc — остановить."), severity="warning")
            return
        if self.agent.mode == "plan":
            self.action_toggle_mode()
        images = list(self._pending_images)
        if images:
            self._pending_images.clear()
            self._sync_attachments()
        self.run_agent(goal, display=f"/goal {goal}", images=images or None, goal_mode=True)

    def action_btw(self, args: str = "") -> None:
        question = args.strip()
        if not question:
            self.notify(tr("Использование: /btw <быстрый вопрос>"), severity="warning")
            return
        if not self.agent:
            self.action_connect()
            return
        self._run_btw(question)

    @work(exclusive=False, group="btw")
    async def _run_btw(self, question: str) -> None:
        assert self.agent is not None
        chat = self.query_one("#chat", VerticalScroll)
        for w in chat.query("#welcome"):
            await w.remove()
        card = BtwCard(question)
        await chat.mount(card)
        self._scroll()
        try:
            async for ev in self.agent.ask_btw(self.session, question):
                if isinstance(ev, TextDelta):
                    card.append_text(ev.text)
                elif isinstance(ev, AgentError):
                    card.show_error(ev.message)
                    return
                self._scroll()
            card.finish()
        except asyncio.CancelledError:
            card.finish()

    def _on_browser_update(self, page: BrowserPage) -> None:
        try:
            pane = self.query_one(BrowserPane)
            pane.render_page(page)
            chip = self.query_one("#browser-chip", Chip)
            if page.url:
                chip.update(Text(" " + (page.title or page.url)[:20] + " ", style="bold"))
            else:
                chip.update(tr(" Браузер "))
        except Exception:
            pass

    def action_toggle_browser(self) -> None:
        pane = self.query_one(BrowserPane)
        pane.display = not pane.display
        if pane.display:
            pane.render_page(self._browser.page_state)

    def _browser_hide(self) -> None:
        self.query_one(BrowserPane).display = False
        self.query_one(PromptInput).focus()

    def _browser_open_url(self, url: str) -> None:
        async def go() -> None:
            pane = self.query_one(BrowserPane)
            pane.display = True
            pane.meta.update(Text(tr("Загружаю {0}…", url), style="yellow"))
            try:
                await self._browser.open(url)
            except BrowserError as e:
                self._notify_plain(str(e), severity="warning", timeout=6)
                pane.render_page(self._browser.page_state)

        self.run_worker(go(), group="browser", exclusive=True)

    def _browser_back(self) -> None:
        async def go() -> None:
            try:
                await self._browser.back()
            except BrowserError as e:
                self._notify_plain(str(e), severity="warning", timeout=4)

        self.run_worker(go(), group="browser", exclusive=True)

    def _browser_reload(self) -> None:
        async def go() -> None:
            try:
                await self._browser.reload()
            except BrowserError as e:
                self._notify_plain(str(e), severity="warning", timeout=4)

        self.run_worker(go(), group="browser", exclusive=True)

    def action_browser(self, args: str = "") -> None:
        arg = args.strip()
        if arg.lower() in ("close", "off", "hide"):
            self._browser_hide()
            if arg.lower() == "close":
                self.run_worker(self._browser.close(), group="browser", exclusive=True)
            return
        if not arg:
            self.action_toggle_browser()
            return
        self._browser_open_url(arg)

    def action_skills(self) -> None:
        skills = discover_skills(self.project_root, self.config_base or config_dir())
        out = Text(tr("Навыки (SKILL.md)\n"), style="bold")
        if not skills:
            out.append(tr("  Пока нет ни одного. Положите SKILL.md в .anixcode/skills/<имя>/SKILL.md"), style="dim")
        else:
            for name, desc, path in skills:
                out.append(f"  • {name}", style="bold")
                if desc:
                    out.append(f"  {desc}", style="dim")
                out.append(f"\n    {path}\n", style="dim")
        self._post_notice(out)

    def action_agents(self) -> None:
        profiles = discover_agents(self.project_root, self.config_base or config_dir())
        out = Text(tr("Профили субагентов\n"), style="bold")
        for p in profiles:
            tag = f"{p.mode}" + (", worktree" if p.worktree else "") + f", {p.model}"
            out.append(f"  • {p.name}", style="bold")
            out.append(f"  [{tag}]", style="cyan")
            if p.source != "builtin":
                out.append(f"  ({p.source})", style="dim")
            out.append(f"\n    {p.description}\n", style="dim")
        out.append(tr("\n  Свой профиль: .anixcode/agents/<имя>.md"), style="dim")
        self._post_notice(out)

    def action_diagnostics(self, args: str = "") -> None:
        val = args.strip()
        low = val.lower()
        if low in ("on", "true", "1"):
            self.settings.auto_diagnostics = True
            save_settings(self.settings, self.config_base)
            self.notify(tr("Авто-диагностика после правок: включена"), timeout=3)
            return
        if low in ("off", "false", "0"):
            self.settings.auto_diagnostics = False
            save_settings(self.settings, self.config_base)
            self.notify(tr("Авто-диагностика после правок: выключена"), timeout=3)
            return
        if val and self.agent and self.agent.diagnostics:
            async def check_one() -> None:
                assert self.agent is not None and self.agent.diagnostics is not None
                try:
                    p = self.agent.ctx.resolve(val, must_exist=True)
                except Exception as e:
                    self._notify_plain(str(e), severity="warning")
                    return
                res = await self.agent.diagnostics.check_file(p)
                if res:
                    self._post_notice(Text(tr("Диагностика {0}\n{1}", val, res), style="yellow"))
                else:
                    self._post_notice(Text(tr("✓ {0}: ошибок не найдено", val), style="green"))

            self.run_worker(check_one())
            return
        state = tr("вкл") if self.settings.auto_diagnostics else tr("выкл")
        out = Text(tr("Авто-диагностика (LSP и линтеры): {0}\n", state), style="bold")
        tools = self.agent.diagnostics.available_tools() if (self.agent and self.agent.diagnostics) else []
        for name, kind in tools:
            out.append(f"  ✓ {name:<24}", style="green")
            out.append(kind + "\n", style="dim")
        out.append(tr("\n  /diagnostics on | off | <путь к файлу>"), style="dim")
        self._post_notice(out)

    def action_reasoning(self, args: str = "") -> None:
        val = args.strip().lower()
        if not val:
            cur = self.settings.reasoning_effort or tr("выкл")
            self.notify(tr("Уровень размышлений: {0}. Задайте: /reasoning off|low|medium|high", cur), timeout=4)
            return
        if val in ("off", "none", "0"):
            val = ""
        elif val not in ("low", "medium", "high"):
            self.notify(tr("Допустимые значения: off, low, medium, high"), severity="warning")
            return
        self.settings.reasoning_effort = val
        save_settings(self.settings, self.config_base)
        if not self._agent_busy:
            self._build_agent()
        self._refresh_bars()
        self.notify(tr("Уровень размышлений: {0}", val or tr("выкл")), timeout=3)

    # -- /cost, /context, /eco, /budget, /smallmodel, /fallback, /diff, /copy, /fork, /rewind --
    def action_cost(self) -> None:
        async def go() -> None:
            s = self.session
            est = s.cost_usd if s.cost_usd > 0 else estimate_cost(
                self.settings.model, s.tokens_in, s.tokens_out, s.tokens_cached, s.tokens_cache_write,
            )
            saved = estimate_cache_savings(self.settings.model, s.tokens_cached)
            out = Text(tr("Расход и лимиты\n"), style="bold")

            def row(label: str, value: str, style: str = "") -> None:
                out.append(f"  {label:<16}", style="dim")
                out.append(value + "\n", style=style)

            tok_line = f"↑{_tokens(s.tokens_in)} ↓{_tokens(s.tokens_out)}"
            if s.tokens_cached:
                pct = int(s.tokens_cached * 100 / max(1, s.tokens_in))
                tok_line += f" · cache {_tokens(s.tokens_cached)} ({pct}%)"
            if s.tokens_cache_write:
                tok_line += f" · write {_tokens(s.tokens_cache_write)}"
            row(tr("Сессия токены"), tok_line)
            cost_val = format_cost(est) or tr("н/д (локальная или неизвестный тариф)")
            if saved and saved > 0:
                cost_val += tr("  (кэш сэкономил {0})", format_cost(saved))
            row(tr("Сессия стоимость"), cost_val, "green" if saved else "")
            if self.settings.session_budget > 0:
                row(tr("Бюджет сессии"), f"${self.settings.session_budget:.2f}",
                    "red" if (est or 0.0) >= self.settings.session_budget else "yellow")

            day = self.store.usage_summary(days=1)
            week = self.store.usage_summary(days=7)
            total = self.store.usage_summary(days=None)
            row(tr("За 24 часа"), tr("{0} · {1} сессий · ↑{2} ↓{3}",
                format_cost(day["cost_usd"]) or "$0", day["sessions"],
                _tokens(day["tokens_in"]), _tokens(day["tokens_out"])))
            row(tr("За 7 дней"), tr("{0} · {1} сессий · ↑{2} ↓{3}",
                format_cost(week["cost_usd"]) or "$0", week["sessions"],
                _tokens(week["tokens_in"]), _tokens(week["tokens_out"])))
            row(tr("Всего в базе"), tr("{0} · {1} сессий",
                format_cost(total["cost_usd"]) or "$0", total["sessions"]))

            if self._llm_client is not None:
                rl = getattr(self._llm_client, "last_rate_limit", None)
                if rl and rl.has_data:
                    parts = []
                    if rl.remaining_requests is not None:
                        parts.append(f"RPM {rl.remaining_requests}" + (f"/{rl.limit_requests}" if rl.limit_requests else ""))
                    if rl.remaining_tokens is not None:
                        parts.append(f"TPM {_tokens(rl.remaining_tokens)}" + (f"/{_tokens(rl.limit_tokens)}" if rl.limit_tokens else ""))
                    row(tr("Rate-limit API"), " · ".join(parts), "cyan")
                bal = await self._llm_client.fetch_balance(self.settings.provider)
                if bal is not None:
                    row(tr("Баланс {0}", bal.provider), bal.summary, "bold green")

            if self.settings.small_model:
                row(tr("Быстрая модель"), self.settings.small_model)
            if self.settings.fallback_models:
                row(tr("Резервные модели"), " → ".join(self.settings.fallback_models))
            await self.query_one("#chat", VerticalScroll).mount(Notice(out))
            self._scroll()

        self.run_worker(go())

    def action_context(self) -> None:
        if not self.agent:
            self.action_connect()
            return
        rep = self.agent.context_report(self.session)
        win = max(1, rep["window"])
        tot = rep["total"]
        pct = min(100, int(tot * 100 / win))
        bar_len = 24
        filled = min(bar_len, int(bar_len * pct / 100))
        bar = "█" * filled + "░" * (bar_len - filled)

        out = Text(tr("Разбивка контекста\n"), style="bold")
        bar_style = "bold red" if pct >= 80 else "bold yellow" if pct >= 60 else "green"
        out.append(f"  [{bar}] {pct}%  (~{_tokens(tot)} / ~{_tokens(win)})\n\n", style=bar_style)

        rows = [
            (tr("Системный промпт"), rep["system"]),
            ("AGENTS.md + Skills", rep["rules"]),
            (tr("Встроенные тулы"), rep["tools_builtin"]),
            (tr("MCP-тулы"), rep["tools_mcp"]),
            (tr("Сообщения (вы)"), rep["user"]),
            (tr("Ответы модели"), rep["assistant"]),
            (tr("Выводы тулов"), rep["tool_outputs"]),
        ]
        for label, toks in rows:
            share = int(toks * 100 / max(1, tot)) if toks else 0
            out.append(f"  {label:<20}", style="dim")
            out.append(f"~{_tokens(toks):<8}", style="bold" if toks > 10_000 else "")
            out.append(f"{share:>3}%\n", style="dim")
        if rep["mcp_by_server"]:
            out.append(tr("\n  MCP по серверам:\n"), style="dim")
            for srv, stoks in sorted(rep["mcp_by_server"].items(), key=lambda x: x[1], reverse=True):
                out.append(f"    • {srv:<16} ~{_tokens(stoks)}\n", style="dim")
        if rep["top_tools"]:
            out.append(tr("\n  Самые тяжёлые выводы тулов:\n"), style="dim")
            for ttoks, tlabel in rep["top_tools"]:
                if ttoks > 0:
                    out.append(f"    • ~{_tokens(ttoks):<7} {tlabel}\n", style="dim")
        out.append(tr("\n  Совет: /compact сожмёт историю"), style="dim")
        self._post_notice(out)

    def action_budget(self, args: str = "") -> None:
        raw = args.strip().lower().lstrip("$")
        if not raw:
            cur = f"${self.settings.session_budget:.2f}" if self.settings.session_budget > 0 else tr("без лимита")
            self.notify(tr("Бюджет сессии: {0}. Задайте: /budget 1.50 или /budget off", cur), timeout=4)
            return
        if raw in ("off", "none", "0", "clear"):
            self.settings.session_budget = 0.0
            save_settings(self.settings, self.config_base)
            self._refresh_bars()
            self.notify(tr("Бюджет сессии снят"), timeout=3)
            return
        try:
            amount = float(raw.replace(",", "."))
            if amount <= 0:
                raise ValueError
        except ValueError:
            self.notify(tr("Укажите сумму в USD, например: /budget 2.00 или /budget off"), severity="warning")
            return
        self.settings.session_budget = round(amount, 4)
        save_settings(self.settings, self.config_base)
        self._refresh_bars()
        self.notify(tr("Бюджет сессии: ${0:.2f}", self.settings.session_budget), timeout=3)

    def action_small_model(self, args: str = "") -> None:
        val = args.strip()
        if not val:
            cur = self.settings.small_model or tr("не задана (используется основная)")
            self.notify(tr("Быстрая модель: {0}. Задайте: /smallmodel <имя> или /smallmodel off", cur), timeout=4)
            return
        if val.lower() in ("off", "none", "clear"):
            self.settings.small_model = ""
            save_settings(self.settings, self.config_base)
            self.notify(tr("Быстрая модель сброшена"), timeout=3)
            return
        self.settings.small_model = val
        save_settings(self.settings, self.config_base)
        self.notify(tr("Быстрая модель для сабагентов, /compact и /btw: {0}", val), timeout=4)

    def action_fallback(self, args: str = "") -> None:
        raw = args.strip()
        if not raw:
            cur = " → ".join(self.settings.fallback_models) or tr("не заданы")
            self.notify(tr("Резервные модели (429/402/5xx): {0}. Задайте: /fallback m1,m2 или /fallback off", cur), timeout=5)
            return
        if raw.lower() in ("off", "none", "clear"):
            self.settings.fallback_models = []
            save_settings(self.settings, self.config_base)
            self.notify(tr("Резервные модели очищены"), timeout=3)
            return
        models = [m.strip() for m in raw.replace(" ", ",").split(",") if m.strip()]
        self.settings.fallback_models = models
        save_settings(self.settings, self.config_base)
        self.notify(tr("Резервные модели: {0}", " → ".join(models)), timeout=4)

    def action_diff(self) -> None:
        async def go() -> None:
            import subprocess
            if not projects.is_git_repo(self.project_root):
                self._post_notice(Text(tr("Эта папка не является git-репозиторием."), style="yellow"))
                return
            st = await asyncio.to_thread(
                subprocess.run, ["git", "status", "--short"], cwd=self.project_root,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            diff_u = await asyncio.to_thread(
                subprocess.run, ["git", "diff"], cwd=self.project_root,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            diff_s = await asyncio.to_thread(
                subprocess.run, ["git", "diff", "--staged"], cwd=self.project_root,
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            status_txt = (st.stdout or "").strip()
            combined = "\n".join(x.strip() for x in (diff_s.stdout, diff_u.stdout) if x and x.strip())
            if not status_txt and not combined:
                self._post_notice(Text(tr("Рабочее дерево чистое — изменений нет."), style="dim"))
                return
            out = Text(tr("git diff\n"), style="bold")
            if status_txt:
                out.append(status_txt + "\n\n", style="cyan")
            lines = combined.splitlines()
            shown = lines[:180]
            for ln in shown:
                if ln.startswith("+") and not ln.startswith("+++"):
                    out.append(ln + "\n", style="green")
                elif ln.startswith("-") and not ln.startswith("---"):
                    out.append(ln + "\n", style="red")
                elif ln.startswith("@@"):
                    out.append(ln + "\n", style="cyan dim")
                else:
                    out.append(ln + "\n", style="dim")
            if len(lines) > len(shown):
                out.append(tr("… ещё {0} строк", len(lines) - len(shown)), style="dim")
            await self.query_one("#chat", VerticalScroll).mount(Notice(out))
            self._scroll()

        self.run_worker(go())

    def action_copy(self, args: str = "") -> None:
        last_reply = next(
            (str(m.get("content") or "") for m in reversed(self.session.messages)
             if m.get("role") == "assistant" and isinstance(m.get("content"), str) and m.get("content").strip()),
            "",
        )
        if not last_reply:
            self.notify(tr("В сессии пока нет ответа модели."), severity="warning")
            return
        want_code = args.strip().lower() in ("code", "код")
        payload = commands.extract_last_code_block(last_reply) if want_code else last_reply
        if want_code and not payload:
            self.notify(tr("В последнем ответе нет блока кода."), severity="warning")
            return
        assert payload is not None
        ok = commands.copy_to_clipboard(payload)
        if ok:
            self.notify(tr("Скопировано в буфер ({0} симв.)", len(payload)), timeout=2)
        else:
            self.notify(tr("Не удалось скопировать в буфер обмена."), severity="warning")

    def action_fork(self, args: str = "") -> None:
        if self._agent_busy:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        if not self.session.messages:
            self.notify(tr("Сессия пока пустая — нечего ветвить."), severity="warning")
            return
        forked = self.store.fork(self.session, title=args.strip())
        self.session = forked
        self._refresh_bars()
        self._post_notice(Text(tr(
            "⑂ Сессия разветвлена: «{0}» (исходная сохранена в /sessions)", forked.title
        ), style="cyan"))

    def action_rewind(self, args: str = "") -> None:
        if self._agent_busy or not self.agent:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        raw = args.strip().lower()
        starts = _user_turn_starts(self.session.messages)
        if not starts:
            self.notify(tr("Откатывать нечего: история пуста."), severity="warning")
            return
        if raw in ("list", "ls"):
            out = Text(tr("Ходы текущей сессии (новейшие внизу):\n"), style="bold")
            total = len(starts)
            for idx, msg_i in enumerate(starts[-10:], start=max(1, total - 9)):
                preview = " ".join(content_text(self.session.messages[msg_i].get("content")).split())[:72]
                back = total - idx + 1
                out.append(f"  /rewind {back:<2}  ", style="cyan")
                out.append(preview + "\n", style="dim")
            self._post_notice(out)
            return
        turns_back = 1
        if raw:
            try:
                turns_back = max(1, int(raw))
            except ValueError:
                self.notify(tr("Использование: /rewind [число ходов|list]"), severity="warning")
                return

        async def go() -> None:
            assert self.agent is not None
            res = self.agent.rewind(self.session, turns_back=turns_back)
            if res is None:
                self.notify(tr("Откатывать нечего."), severity="warning")
                return
            await self._render_session_messages()
            parts = [tr("ходов: {0}", res.turns_reverted), tr("сообщений: {0}", res.messages_removed)]
            if res.restored:
                parts.append(tr("восстановлено: {0}", ", ".join(res.restored)))
            if res.deleted:
                parts.append(tr("удалены созданные: {0}", ", ".join(res.deleted)))
            await self.query_one("#chat", VerticalScroll).mount(
                Notice(Text(tr("↶ Откат выполнен ({0})", "; ".join(parts)), style="yellow"))
            )
            self._refresh_bars()
            self._scroll()

        self.run_worker(go())

    async def _render_session_messages(self) -> None:
        """Re-render current self.session.messages into #chat (used by _open_session and /rewind)."""
        await self._reset_chat()
        chat = self.query_one("#chat", VerticalScroll)
        if not self.session.messages:
            await chat.mount(self._welcome())
            return
        results = {m.get("tool_call_id"): m.get("content", "") for m in self.session.messages if m.get("role") == "tool"}
        tools = self.agent.tools if self.agent else {}
        for m in self.session.messages:
            role = m.get("role")
            if role == "user":
                raw = m.get("content", "")
                text = content_text(raw).split("\n\nAttached by the user:")[0]
                n_imgs = content_image_count(raw)
                img_labels = [tr("изображений: {0}", n_imgs)] if n_imgs else None
                await chat.mount(UserMessage(text, images=img_labels))
            elif role == "assistant":
                if m.get("content"):
                    await chat.mount(AssistantMessage(str(m["content"])))
                for call in m.get("tool_calls") or []:
                    fn = call.get("function", {})
                    tool = tools.get(fn.get("name", ""))
                    try:
                        import json
                        cargs: dict[str, Any] = json.loads(fn.get("arguments") or "{}")
                    except ValueError:
                        cargs = {}
                    title = tool.title(cargs) if tool else fn.get("name", "?")
                    card = ToolCard(fn.get("name", "?"), title, tool.kind if tool else "read")
                    await chat.mount(card)
                    card.finish(ToolResult(str(results.get(call.get("id"), ""))))

    # -- actions ---------------------------------------------------------------------
    def _warn_if_unsuitable(self) -> None:
        if not projects.is_unsuitable(self.project_root):
            return

        async def go() -> None:
            await self.query_one("#chat", VerticalScroll).mount(Notice(Text(
                tr('⚠ Агент сейчас работает в {0}: это не папка проекта, а весь профиль или диск. Поиск будет медленным, а правки могут задеть что угодно. Выберите проект: Ctrl+P.', self.project_root),
                style="yellow")))

        self.run_worker(go())

    def _remember_project(self) -> None:
        self.settings.recent_projects = projects.remember(self.settings.recent_projects, self.project_root)
        save_settings(self.settings, self.config_base)

    def action_projects(self) -> None:
        if isinstance(self.screen, ProjectScreen):
            return
        if self._agent_busy:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return

        def done(path: str | None) -> None:
            if path:
                self.run_worker(self._switch_project(Path(path)))
            else:
                self.query_one(PromptInput).focus()

        self.push_screen(ProjectScreen(self.project_root, self.settings.recent_projects), done)

    async def _switch_project(self, path: Path) -> None:
        await self._reset_chat()
        self.project_root = path.resolve()
        self._pick_project = False
        self._file_index = None
        self._remember_project()
        self.session = self.store.create(str(self.project_root), self.settings.model)
        self._build_agent()
        self.run_worker(self._start_mcp(), group="mcp", exclusive=True)
        await self.query_one("#chat", VerticalScroll).mount(self._welcome())
        self._refresh_bars()
        self._warn_if_unsuitable()
        git = " (git)" if projects.is_git_repo(self.project_root) else ""
        self.notify(tr('Проект: {0}{1}', self.project_root, git), timeout=3)
        self.query_one(PromptInput).focus()

    @staticmethod
    def _compacted_text(ev: Compacted) -> str:
        how = tr("старые шаги свёрнуты в сводку") if ev.summarized else tr("убраны старые выводы команд")
        return tr('· История сжата: ~{0} → ~{1} токенов ({2})', _tokens(ev.before), _tokens(ev.after), how)

    def action_undo(self) -> None:
        if self._agent_busy or not self.agent:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return

        async def go() -> None:
            result = self.agent.undo(self.session)
            chat = self.query_one("#chat", VerticalScroll)
            if result is None:
                await chat.mount(Notice(tr("↶ Откатывать нечего: агент не правил файлы в этой сессии (команды в терминале не откатываются).")))
            else:
                parts = [tr('восстановлено: {0}', ', '.join(result.restored)) if result.restored else "",
                         tr('удалены созданные: {0}', ', '.join(result.deleted)) if result.deleted else ""]
                await chat.mount(Notice(tr("↶ Правки последнего ответа откачены, ") + "; ".join(p for p in parts if p)
                                        + tr(". Команды в терминале не откатываются.")))
            self._scroll()

        self.run_worker(go())

    def action_redo(self) -> None:
        if self._agent_busy or not self.agent:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return

        async def go() -> None:
            result = self.agent.redo(self.session)
            chat = self.query_one("#chat", VerticalScroll)
            if result is None:
                await chat.mount(Notice(tr("↷ Возвращать нечего: сначала /undo.")))
            else:
                await chat.mount(Notice(tr("↷ Откаченные правки возвращены: ") + ", ".join(result.restored + result.deleted)))
            self._scroll()

        self.run_worker(go())

    def action_language(self) -> None:
        from ..i18n import LANG, LANGUAGES

        new = "en" if (self.settings.language or LANG) == "ru" else "ru"
        self.settings.language = new
        save_settings(self.settings, self.config_base)
        self.notify(tr("Язык: {0}. Перезапустите ANIX Code, чтобы применить.", LANGUAGES[new]), timeout=6)

    def action_status(self) -> None:
        s = self.session
        git = "git" if projects.is_git_repo(self.project_root) else tr("не git")
        lines = Text()
        lines.append(tr("Сводка\n"), style="bold")
        rows = [
            (tr("Проект"), f"{self.project_root}  ({git})"),
            (tr("Модель"), f"{providers.get(self.settings.provider, self.settings).name} · {self.settings.model}"
             if self.settings.ready else tr("не подключена (/connect)")),
            (tr("Режим"), ("PLAN" if self.agent and self.agent.mode == "plan" else "BUILD") + " · "
             + (tr("полный доступ") if self.settings.full_access else tr("спрашивать разрешение"))),
            (tr("Токены"), f"↑{_tokens(s.tokens_in)} ↓{_tokens(s.tokens_out)}"
             + (f" · cache {_tokens(s.tokens_cached)}" if s.tokens_cached else "")
             + (" · " + format_cost(estimate_cost(self.settings.model, s.tokens_in, s.tokens_out, s.tokens_cached))
                if format_cost(estimate_cost(self.settings.model, s.tokens_in, s.tokens_out, s.tokens_cached)) else "")),
        ]
        if self.agent:
            rows.append((tr("Контекст"), tr('{0}% из ~{1}', int(self.agent.context_usage(s) * 100), _tokens(self.agent.window))))
        custom = [c for c in self._commands() if c.source != "builtin"]
        rows += [(tr("Сессия"), tr('{0} · сообщений: {1}', s.title, len(s.messages))),
                 ("AGENTS.md", tr("есть") if (self.project_root / "AGENTS.md").exists() else tr("нет (/init создаст)")),
                 (tr("Свои команды"), ", ".join("/" + c.name for c in custom) or tr("нет"))]
        if self.mcp and (self.mcp.servers or self.mcp.errors):
            rows.append(("MCP", ", ".join(f"{n} {'✓' if ok else '✗'} {d}" for n, ok, d in self.mcp.summary())))
        for k, v in rows:
            lines.append(f"  {k:<13}", style="dim")
            lines.append(v + "\n")

        async def go() -> None:
            await self.query_one("#chat", VerticalScroll).mount(Notice(lines))
            self._scroll()

        self.run_worker(go())

    def action_export(self) -> None:
        from datetime import datetime

        s = self.session
        if not s.messages:
            self.notify(tr("Сессия пока пустая."), severity="warning")
            return
        folder = (self.config_base or config_dir()) / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        slug = "".join(ch if ch.isalnum() else "-" for ch in s.title.lower())[:40].strip("-") or "session"
        path = folder / f"{datetime.now():%Y-%m-%d_%H-%M}_{slug}.md"
        path.write_text(commands.session_markdown(s.title, self.settings.model, s.messages), encoding="utf-8")

        async def go() -> None:
            await self.query_one("#chat", VerticalScroll).mount(Notice(tr('Сессия сохранена: {0}', path)))
            self._scroll()

        self.run_worker(go())

    def action_doctor(self) -> None:
        async def go() -> None:
            import platform
            import shutil
            import subprocess
            from importlib.metadata import PackageNotFoundError, version

            from ..airpc import AirpcReporter

            out = Text(tr("Проверка\n"), style="bold")

            def row(ok: bool | None, name: str, detail: str) -> None:
                if ok is None:
                    mark, style = ("–", "yellow")
                elif ok:
                    mark, style = ("✓", "green")
                else:
                    mark, style = ("✗", "red")
                out.append(f"  {mark} ", style=style)
                out.append(f"{name:<12}", style="bold")
                out.append(detail + "\n", style="dim")

            row(True, "Python", platform.python_version())
            for pkg in ("textual", "httpx"):
                try:
                    row(True, pkg, version(pkg))
                except PackageNotFoundError:
                    row(False, pkg, tr("не установлен: pip install -e ."))
            git = shutil.which("git")
            if git:
                ver = await asyncio.to_thread(subprocess.run, [git, "--version"], capture_output=True, text=True)
                row(True, "git", ver.stdout.strip())
            else:
                row(False, "git", tr("не найден: https://git-scm.com (нужен для /commit, /review, клонирования)"))
            row(True if shutil.which("rg") else None, "ripgrep",
                tr("есть, поиск быстрый") if shutil.which("rg") else tr("нет (необязательно, ускоряет поиск)"))
            row(True if playwright_available() else None, "playwright",
                tr("есть, встроенный браузер с JS и скриншотами") if playwright_available()
                else tr("нет (встроенный браузер работает в HTTP-режиме; для JS: pip install playwright)"))
            row(projects.is_git_repo(self.project_root), tr("проект"),
                f"{self.project_root}" + ("" if projects.is_git_repo(self.project_root) else tr(" — не git-репозиторий")))
            row((self.project_root / "AGENTS.md").exists() or None, "AGENTS.md",
                tr("есть") if (self.project_root / "AGENTS.md").exists() else tr("нет, создайте: /init"))
            if self._llm_client is not None:
                try:
                    models = await asyncio.wait_for(self._llm_client.list_models(), timeout=20)
                    row(True, tr("модель"), tr('{0} · сервер отвечает, моделей: {1}', self.settings.model, len(models)))
                except (LLMError, asyncio.TimeoutError) as e:
                    row(False, tr("модель"), str(e).splitlines()[0] if str(e) else tr("нет ответа"))
            else:
                row(False, tr("модель"), tr("не подключена: /connect"))
            row(True if AirpcReporter(self.settings.airpc).active else None, "AI-RPC",
                tr("найден, статус уйдёт в Discord") if AirpcReporter(self.settings.airpc).active else tr("не запущен (необязательно)"))
            if self.agent and self.agent.diagnostics:
                diag_names = ", ".join(n for n, _ in self.agent.diagnostics.available_tools())
                row(True, "LSP/Lint", diag_names)
            for name, ok, detail in (self.mcp.summary() if self.mcp else []):
                row(ok, f"MCP {name}", detail)
            await self.query_one("#chat", VerticalScroll).mount(Notice(out))
            self._scroll()

        self.run_worker(go())

    # -- /mcp ------------------------------------------------------------------------
    def action_mcp(self, args: str = "") -> None:
        sub, _, rest = args.strip().partition(" ")
        sub, rest = sub.lower(), rest.strip()
        if sub in ("", "list", "ls"):
            self._post_notice(self._mcp_list())
            return
        if sub == "tools":
            self._post_notice(self._mcp_tools(rest))
            return
        if self._agent_busy:  # don't swap tools under a running agent
            self._notify_plain(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        servers = self.settings.mcp_servers
        try:
            if sub == "add":
                name, cfg = parse_add(rest)
                note = (tr("MCP {0} обновлён, подключаю…", name) if name in servers
                        else tr("MCP {0} добавлен, подключаю…", name))
                servers[name] = cfg
            elif sub in ("remove", "rm"):
                name = self._mcp_name(rest)
                del servers[name]
                note = tr("MCP {0} удалён", name)
            elif sub in ("on", "off"):
                name = self._mcp_name(rest)
                cfg = {k: v for k, v in servers[name].items() if k != "disabled"}
                if sub == "off":
                    cfg["disabled"] = True
                servers[name] = cfg
                note = tr("MCP {0} выключен", name) if sub == "off" else tr("MCP {0} включён, подключаю…", name)
            elif sub in ("reload", "restart"):
                self.settings.mcp_servers = load_settings(self.config_base).mcp_servers
                note = tr("Перезапускаю MCP-серверы…")
            else:
                raise McpError(tr("Нет подкоманды «{0}». Есть: add, remove, on, off, tools, reload", sub))
        except McpError as e:
            self._notify_plain(str(e), severity="warning", timeout=8)
            return
        if sub not in ("reload", "restart"):
            save_settings(self.settings, self.config_base)
        self._notify_plain(note, timeout=3)
        self.run_worker(self._start_mcp(), group="mcp", exclusive=True)

    def _mcp_name(self, rest: str) -> str:
        name = rest.split()[0] if rest else ""
        if name not in self.settings.mcp_servers:
            known = ", ".join(self.settings.mcp_servers) or tr("нет")
            raise McpError(tr("Нет MCP-сервера «{0}». Есть: {1}", name, known))
        return name

    def _mcp_list(self) -> Text:
        out = Text(tr("MCP-серверы\n"), style="bold")
        rows = status_rows(self._effective_mcp_servers(), self.mcp)
        if not rows:
            out.append(tr("  Пока нет ни одного. Например:\n"), style="dim")
            out.append("  /mcp add fs npx -y @modelcontextprotocol/server-filesystem .\n"
                       "  /mcp add context7 https://mcp.context7.com/mcp\n")
        marks = {"ok": ("✓", "green"), "error": ("✗", "red"), "off": ("–", "dim"), "starting": ("…", "yellow")}
        for name, state, info, where in rows:
            mark, style = marks[state]
            if state == "ok":
                detail = tr("инструментов: {0} · {1}", info, where)
            elif state == "error":
                detail = info.splitlines()[0][:200] if info else ""
            elif state == "off":
                detail = tr("выключен · {0}", where)
            else:
                detail = tr("подключается… · {0}", where)
            out.append(f"  {mark} ", style=style)
            out.append(f"{name:<14}", style="bold")
            out.append(detail + "\n", style="red" if state == "error" else "dim")
        out.append(tr("\n  /mcp tools [имя] · add · remove · on · off · reload\n  Файл настроек: {0}",
                      (self.config_base or config_dir()) / "settings.json"), style="dim")
        return out

    def _mcp_tools(self, name: str) -> Text:
        servers = [s for s in (self.mcp.servers if self.mcp else []) if not name or s.name == name]
        if not servers:
            return Text(tr("Нет подключённого MCP-сервера «{0}». Список: /mcp", name) if name
                        else tr("Нет подключённых MCP-серверов. Список: /mcp"), style="yellow")
        out = Text()
        for s in servers:
            out.append(f"◆ {s.name}", style="bold")
            out.append(tr("  инструментов: {0}\n", len(s.tools)), style="dim")
            for t in s.tools:
                desc = " ".join(str(t.get("description") or "").split())
                out.append(f"  {t['name']}", style="bold")
                if desc:
                    out.append("  " + (desc if len(desc) <= 90 else desc[:89] + "…"), style="dim")
                out.append("\n")
        return out

    def _post_notice(self, content: Text) -> None:
        async def go() -> None:
            await self.query_one("#chat", VerticalScroll).mount(Notice(content))
            self._scroll()

        self.run_worker(go())

    def _notify_plain(self, message: str, **kwargs: Any) -> None:
        """notify() without markup: server errors and usage hints contain [brackets]."""
        try:
            self.notify(message, markup=False, **kwargs)
        except TypeError:  # an older Textual without markup=
            self.notify(message.replace("[", "\\["), **kwargs)

    def action_compact(self) -> None:
        if self._agent_busy or not self.agent:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return

        async def go() -> None:
            chat = self.query_one("#chat", VerticalScroll)
            indicator = self.query_one(ActivityIndicator)
            indicator.start()
            indicator.set_phase(tr("Сжимает историю"))
            try:
                result = await self.agent.compact(self.session, force=True)
            except LLMError as e:
                await chat.mount(ErrorMessage(str(e)))
                return
            finally:
                indicator.stop()
            await chat.mount(Notice(self._compacted_text(result) if result else tr("Сжимать пока нечего.")))
            self._refresh_bars()
            self._scroll()

        self.run_worker(go())

    def action_interrupt(self) -> None:
        if self._agent_busy:
            self.workers.cancel_group(self, "agent")

    def action_toggle_mode(self) -> None:
        if isinstance(self.screen, ModalScreen):
            self.screen.focus_next()
            return
        if self.query_one(MentionList).display:
            self.query_one(PromptInput).accept_suggestion()  # Tab completes the suggestion
            return
        self._agent_mode = "plan" if (self.agent.mode if self.agent else self._agent_mode) == "build" else "build"
        if self.agent:
            self.agent.mode = self._agent_mode  # type: ignore[assignment]
        self._refresh_bars()
        self.notify(tr("Plan: агент только читает и планирует") if self._agent_mode == "plan"
                    else tr("Build: агент может править код"), timeout=2)

    def action_model(self, args: str = "") -> None:
        if isinstance(self.screen, (ModelPickerScreen, SetupScreen)):
            return
        if not self.settings.provider or self._llm_client is None:
            self.action_connect()
            return
        direct = args.strip()
        if direct:
            self._switch_model(direct)
            return
        provider_name = providers.get(self.settings.provider, self.settings).name

        def done(choice: str | None) -> None:
            if choice == "__connect__":
                self.action_connect()
                return
            if choice:
                self._switch_model(choice)
            self.query_one(PromptInput).focus()

        self.push_screen(ModelPickerScreen(provider_name, self.settings.model, self._llm_client), done)

    def _switch_model(self, model_id: str) -> None:
        self.settings.model = model_id
        save_settings(self.settings, self.config_base)
        if self.agent is not None:
            self.agent.model = model_id
        else:
            self._build_agent()
        self.session.model = model_id
        self._refresh_bars()
        self.notify(tr("Модель: {0}", model_id), timeout=3)

    def action_connect(self) -> None:
        if isinstance(self.screen, SetupScreen):
            return

        def done(saved: bool | None) -> None:
            if saved:
                self.auth = load_auth(self.config_base)
                self._build_agent()
                self.session.model = self.settings.model
                self._refresh_bars()
                self.notify(tr('Подключено: {0}', self.settings.model), timeout=3)
            self.query_one(PromptInput).focus()
            if self._pick_project:
                self.call_after_refresh(self.action_projects)

        self.push_screen(SetupScreen(self.settings, self.auth, self.config_base), done)

    async def _reset_chat(self) -> None:
        chat = self.query_one("#chat", VerticalScroll)
        await chat.remove_children()
        self._pending_images.clear()
        self._queued_prompts.clear()
        await self.query_one(AttachmentBar).set_images([])
        self.query_one(TodoBar).set_items([])
        if self.agent:
            self.agent.ctx.read_files.clear()
            self.agent.ctx.todos.clear()
            self.agent._always.clear()

    def _project_chats(self) -> list[Session]:
        """Non-empty chats of this project plus the currently active chat, newest first."""
        return [s for s in self.store.list(str(self.project_root), limit=50)
                if s.id == self.session.id or s.message_count > 0]

    def action_new_session(self) -> None:
        if self._agent_busy:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        if not self.session.messages:
            self.notify(tr("Уже открыт новый пустой чат."), timeout=2)
            self.query_one(PromptInput).focus()
            return

        async def go() -> None:
            await self._reset_chat()
            await self.query_one("#chat", VerticalScroll).mount(self._welcome())
            self.session = self.store.create(str(self.project_root), self.settings.model)
            self._refresh_bars()
            self.query_one(PromptInput).focus()

        self.run_worker(go())

    def _delete_session(self, session_id: str) -> bool:
        if session_id == self.session.id:
            if not self.session.messages:
                return False
            self.store.delete(session_id)
            remaining = self.store.list(str(self.project_root), limit=1, include_empty=False)
            if remaining:
                self.run_worker(self._open_session(remaining[0].id, prune_empty=False))
            else:
                self.session = self.store.create(str(self.project_root), self.settings.model)
                self.run_worker(self._reset_and_welcome())
            return True
        ok = self.store.delete(session_id)
        if ok:
            self._refresh_bars()
        return ok

    async def _reset_and_welcome(self) -> None:
        await self._reset_chat()
        await self.query_one("#chat", VerticalScroll).mount(self._welcome())
        self._refresh_bars()

    def action_sessions(self) -> None:
        if isinstance(self.screen, SessionsScreen):
            return
        if self._agent_busy:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        proj_sessions = self._project_chats()
        all_sessions = [s for s in self.store.list(None, limit=80)
                        if s.id == self.session.id or s.message_count > 0]

        def done(choice: str | None) -> None:
            if choice == "__new__":
                self.action_new_session()
            elif choice and choice != self.session.id:
                self.run_worker(self._open_session(choice))
            else:
                self.query_one(PromptInput).focus()

        self.push_screen(
            SessionsScreen(proj_sessions, current_id=self.session.id,
                           on_delete=self._delete_session, all_sessions=all_sessions),
            done,
        )

    def _cycle_chat(self, delta: int) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        if self._agent_busy:
            self.notify(tr("Сначала остановите агента (Esc)."), severity="warning")
            return
        chats = self._project_chats()
        if len(chats) < 2:
            self.notify(tr("Других чатов в этом проекте пока нет. Новый чат: Ctrl+N"), timeout=2)
            return
        ids = [s.id for s in chats]
        idx = ids.index(self.session.id) if self.session.id in ids else 0
        target = chats[(idx + delta) % len(chats)]
        self.run_worker(self._open_session(target.id))

    def action_prev_chat(self) -> None:
        self._cycle_chat(1)  # older chat

    def action_next_chat(self) -> None:
        self._cycle_chat(-1)  # newer chat

    def action_chat(self, args: str = "") -> None:
        arg = args.strip()
        low = arg.lower()
        if not arg:
            self.action_sessions()
            return
        if low in ("prev", "back", "<", "назад"):
            self.action_prev_chat()
            return
        if low in ("next", "fwd", ">", "вперёд", "вперед"):
            self.action_next_chat()
            return
        if low in ("new", "новый"):
            self.action_new_session()
            return
        chats = self._project_chats()
        if arg.isdigit():
            idx = int(arg) - 1
            if 0 <= idx < len(chats):
                if chats[idx].id != self.session.id:
                    self.run_worker(self._open_session(chats[idx].id))
                return
        match = next((s for s in chats if low in (s.title or "").lower() or s.id.startswith(low)), None)
        if match is None:
            self.notify(tr("Чат «{0}» не найден. Список: Ctrl+S", arg), severity="warning")
            return
        if match.id != self.session.id:
            self.run_worker(self._open_session(match.id))

    def action_rename(self, args: str = "") -> None:
        title = " ".join(args.split())[:80]
        if not title:
            self.notify(tr("Использование: /rename <новое название чата>"), severity="warning")
            return
        self.session.title = title
        self.store.rename(self.session.id, title)
        self._refresh_bars()
        self.notify(tr("Чат переименован: {0}", title), timeout=3)

    async def _open_session(self, session_id: str, prune_empty: bool = True) -> None:
        loaded = self.store.load(session_id)
        if not loaded:
            return
        prev = self.session
        if prune_empty and prev.id != loaded.id and not prev.messages:
            self.store.delete(prev.id)
        target_cwd = Path(loaded.cwd).resolve() if loaded.cwd else self.project_root
        if target_cwd.is_dir() and target_cwd != self.project_root:
            self.project_root = target_cwd
            self._file_index = None
            self._remember_project()
            self._build_agent()
            self.run_worker(self._start_mcp(), group="mcp", exclusive=True)
        self.session = loaded
        await self._render_session_messages()
        await self.query_one("#chat", VerticalScroll).mount(
            Notice(tr("↺ Чат «{0}» загружен.", loaded.title)))
        self._refresh_bars()
        self._scroll(immediate=True)
        self.query_one(PromptInput).focus()

    def action_cycle_theme(self) -> None:
        available = getattr(self, "available_themes", {})
        themes = [(name, label) for name, label in THEME_LABELS.items() if name in available]
        if not themes or isinstance(self.screen, ThemeScreen):
            return

        def done(name: str | None) -> None:
            if name:
                self.settings.theme = name
                save_settings(self.settings, self.config_base)
                self.notify(tr('Тема: {0}', THEME_LABELS.get(name, name)), timeout=2)
            self._refresh_bars()

        self.push_screen(ThemeScreen(themes, self.theme), done)

    def action_help(self) -> None:
        self.push_screen(HelpScreen(self._commands()))

    async def on_unmount(self) -> None:
        if self.agent is not None and self.agent.diagnostics is not None:
            await self.agent.diagnostics.close()
        await self._browser.close()
        if self.mcp is not None:
            await self.mcp.close()
        if self._llm_client is not None:
            await self._llm_client.aclose()
        self.store.close()
