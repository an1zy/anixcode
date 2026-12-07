"""anixcode [folder] | anixcode run "task" | anixcode connect | anixcode models"""
from __future__ import annotations
from .i18n import tr

import argparse
import asyncio
import getpass
import json
import sys
from pathlib import Path

from . import __version__, providers
from .agent import (
    Agent, AgentError, Compacted, Done, GoalProgress, ModelSwitched, PermissionRequest, ToolFinished, ToolStarted,
)
from .airpc import AirpcReporter
from .images import ImageAttachment, ImageError, load_image
from .llm import AnthropicClient, LLMClient, LLMError, ReasoningDelta, Retrying, TextDelta, make_client
from .mcp import McpManager
from .settings import (
    Credentials, config_dir, load_auth, load_project_mcp, load_settings, save_auth, save_settings,
)
from .storage import Store
from .tools import default_tools

COMMANDS = {"run", "connect", "models"}


def _client(settings, auth) -> LLMClient | AnthropicClient:
    p = providers.get(settings.provider, settings)
    cred = auth.get(settings.provider, Credentials())
    return make_client(cred.base_url or p.base_url, cred.api_key,
                       provider=settings.provider, reasoning_effort=settings.reasoning_effort,
                       api_keys=cred.all_keys())


def cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui.app import AnixApp
    except ImportError as e:
        print(tr('Не хватает библиотеки {0}. Установите: pip install -e .', e.name), file=sys.stderr)
        return 1
    from .projects import is_unsuitable

    root = Path(args.folder or ".").resolve()
    if not root.is_dir():
        print(tr('Нет такой папки: {0}', root), file=sys.stderr)
        return 2
    # Started from home, a drive root or C:\Windows\System32 (a fresh cmd window)? Ask which project.
    pick = args.folder is None and is_unsuitable(root)
    AnixApp(root, load_settings(), Store(config_dir() / "sessions.db"), pick_project=pick).run()
    return 0


def cmd_connect(_args: argparse.Namespace) -> int:
    settings, auth = load_settings(), load_auth()
    print(tr("Провайдеры:"))
    for i, p in enumerate(providers.PROVIDERS, 1):
        print(f"  {i}. {p.name}")
    choice = input(tr("Номер: ")).strip()
    try:
        p = providers.PROVIDERS[int(choice) - 1]
    except (ValueError, IndexError):
        print(tr("Неверный номер."))
        return 2
    cred = auth.get(p.id, Credentials())
    base = input(tr('Адрес сервера [{0}]: ', cred.base_url or p.base_url)).strip() or cred.base_url or p.base_url
    if p.key_url:
        print(tr('Ключ можно взять здесь: {0}', p.key_url))
    key = getpass.getpass(tr("API-ключ (Enter — оставить прежний): ")).strip()
    if key:
        cred.api_key = key
    cred.base_url = "" if base == p.base_url else base
    model = input(tr('Модель [{0}]: ', p.default_model or settings.model)).strip() or p.default_model or settings.model
    if not model:
        print(tr("Нужно указать модель. Список: anixcode models"))
    auth[p.id] = cred
    settings.provider, settings.model = p.id, model
    save_auth(auth)
    save_settings(settings)
    print(tr('Сохранено: {0} · {1}', p.name, model))
    return 0


def cmd_models(_args: argparse.Namespace) -> int:
    settings, auth = load_settings(), load_auth()
    if not settings.provider:
        print(tr("Сначала: anixcode connect"), file=sys.stderr)
        return 2

    async def go() -> list[str]:
        client = _client(settings, auth)
        try:
            return await client.list_models()
        finally:
            await client.aclose()

    try:
        for m in asyncio.run(go()):
            print(m)
    except LLMError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    settings, auth = load_settings(), load_auth()
    if getattr(args, "provider", None):
        settings.provider = args.provider
    if getattr(args, "model", None):
        settings.model = args.model
    if getattr(args, "small_model", None):
        settings.small_model = args.small_model
    if getattr(args, "eco", False):
        settings.eco_mode = True
    if getattr(args, "no_eco", False):
        settings.eco_mode = False
    if getattr(args, "budget", None):
        settings.session_budget = max(0.0, float(args.budget))
    if not settings.ready:
        print(tr("Сначала подключите модель: anixcode connect"), file=sys.stderr)
        return 2
    root = Path(args.folder or ".").resolve()
    images: list[ImageAttachment] = []
    for raw_img in getattr(args, "image", None) or []:
        p = Path(raw_img).expanduser()
        if not p.is_absolute():
            p = root / p
        try:
            images.append(load_image(p))
        except ImageError as e:
            print(f"✗ {e}", file=sys.stderr)
            return 2
    prompt = args.prompt
    if not sys.stdin.isatty():
        piped = sys.stdin.read()
        if piped.strip():
            prompt = f"{prompt}\n\n<stdin>\n{piped[:30_000]}\n</stdin>"
    cmd_model_override = ""
    if prompt.startswith("/"):  # ready-made and own prompt commands work here too: anixcode run "/review"
        from . import commands

        name, rest = commands.parse(prompt)
        cmd = commands.find(name, commands.all_commands(root, config_dir()))
        if cmd is None or cmd.template is None:
            print(tr('Команда /{0} работает только в интерфейсе или не существует.', name), file=sys.stderr)
            return 2
        prompt = commands.render(cmd.template, rest, root=root)
        cmd_model_override = cmd.model

    as_json = bool(getattr(args, "json", False))
    goal_mode = bool(getattr(args, "goal", False))

    def emit_json(kind: str, **payload) -> None:
        print(json.dumps({"type": kind, **payload}, ensure_ascii=False), flush=True)

    async def ask(req: PermissionRequest) -> str:
        if args.yes:
            return "once"
        if not sys.stdin.isatty():
            return "deny"
        for why in req.danger:
            print(f"\n\033[91m⚠ {why}\033[0m", file=sys.stderr)
        for why in req.warnings:
            print(f"\033[93m! {why}\033[0m", file=sys.stderr)
        print(f"\n? {req.title}", file=sys.stderr)
        if req.preview:
            print(req.preview, file=sys.stderr)
        answer = (await asyncio.to_thread(input, tr("Разрешить? [y]es / [a]lways / [n]o: "))).strip().lower()
        return {"y": "once", "a": "always"}.get(answer[:1], "deny")

    async def go() -> int:
        client = _client(settings, auth)
        store = Store(config_dir() / "sessions.db")
        mcp_cfg = {**settings.mcp_servers, **load_project_mcp(root)}
        mcp = McpManager(mcp_cfg, root)
        await mcp.start()
        for name, err in mcp.errors.items():
            print(tr("MCP {0}: не подключился: {1}", name, err), file=sys.stderr)
        resume_id = getattr(args, "resume", None)
        session = store.load(resume_id) if resume_id else None
        if session is None:
            session = store.create(str(root), settings.model)
        agent = Agent(client, settings.model, root, settings, ask=ask, reporter=AirpcReporter(settings.airpc),
                      provider=settings.provider, tools=default_tools() | mcp.tools())
        agent.mode = "plan" if args.plan else "build"
        code = 0
        stream = agent.run_goal(session, prompt, images=images or None) if goal_mode else agent.run(
            session, prompt, images=images or None, model_override=cmd_model_override)
        try:
            async for ev in stream:
                if as_json:
                    if isinstance(ev, TextDelta):
                        emit_json("text", text=ev.text)
                    elif isinstance(ev, ToolStarted):
                        emit_json("tool_start", id=ev.call_id, tool=ev.tool, title=ev.title)
                    elif isinstance(ev, ToolFinished):
                        emit_json("tool_end", id=ev.call_id, tool=ev.tool, error=ev.result.error,
                                  title=ev.result.title)
                    elif isinstance(ev, GoalProgress):
                        emit_json("goal", round=ev.round, max_rounds=ev.max_rounds, status=ev.status)
                    elif isinstance(ev, ModelSwitched):
                        emit_json("model_switched", old=ev.old_model, new=ev.new_model, reason=ev.reason)
                    elif isinstance(ev, AgentError):
                        emit_json("error", message=ev.message)
                        code = 1
                    elif isinstance(ev, Done):
                        emit_json("done", session_id=session.id, tokens_in=session.tokens_in,
                                  tokens_out=session.tokens_out, tokens_cached=session.tokens_cached,
                                  cost_usd=round(session.cost_usd, 6))
                    continue
                if isinstance(ev, TextDelta):
                    print(ev.text, end="", flush=True)
                elif isinstance(ev, ReasoningDelta) and args.verbose:
                    print(ev.text, end="", file=sys.stderr, flush=True)
                elif isinstance(ev, ToolStarted):
                    print(f"\n· {ev.title}", file=sys.stderr, flush=True)
                elif isinstance(ev, ToolFinished) and ev.result.error:
                    print(f"  ✗ {ev.result.output.splitlines()[0] if ev.result.output else ''}", file=sys.stderr)
                elif isinstance(ev, GoalProgress):
                    print(f"\n· goal: {ev.status} ({ev.round}/{ev.max_rounds})", file=sys.stderr, flush=True)
                elif isinstance(ev, ModelSwitched):
                    print(tr("\n⚡ модель переключена: {0} → {1} ({2})", ev.old_model, ev.new_model, ev.reason), file=sys.stderr)
                elif isinstance(ev, AgentError):
                    print(f"\n✗ {ev.message}", file=sys.stderr)
                    code = 1
                elif isinstance(ev, Retrying):
                    print(tr('\n… повтор {0}/{1} через {2:.0f}с ({3})', ev.attempt, ev.max_attempts, ev.delay, ev.reason), file=sys.stderr)
                elif isinstance(ev, Compacted):
                    print(tr('\n🗜 история сжата: ~{0} → ~{1} токенов', ev.before, ev.after), file=sys.stderr)
        finally:
            if agent.ctx.browser is not None:
                await agent.ctx.browser.close()
            await mcp.close()
            await client.aclose()
            store.close()
        if not as_json:
            print()
        return code

    try:
        return asyncio.run(go())
    except KeyboardInterrupt:
        return 130


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-V", "--version"):
        print(f"anixcode {__version__}")
        return 0
    parser = argparse.ArgumentParser(prog="anixcode", description=tr("ИИ-агент для кода в терминале"))
    if argv and argv[0] in COMMANDS:
        sub = parser.add_subparsers(dest="command", required=True)
        p = sub.add_parser("run", help=tr("выполнить задачу без интерфейса"))
        p.add_argument("prompt")
        p.add_argument("folder", nargs="?")
        p.add_argument("--plan", action="store_true", help=tr("только читать и планировать"))
        p.add_argument("--goal", action="store_true", help=tr("автономный режим /goal до полной проверки"))
        p.add_argument("-y", "--yes", action="store_true", help=tr("разрешать все действия без вопросов"))
        p.add_argument("-v", "--verbose", action="store_true", help=tr("показывать размышления модели"))
        p.add_argument("--json", action="store_true", help=tr("выводить события в формате NDJSON (для скриптов/CI)"))
        p.add_argument("--model", default="", help=tr("переопределить модель для этого запуска"))
        p.add_argument("--small-model", default="", help=tr("дешёвая модель для сабагентов и сжатия"))
        p.add_argument("--eco", action="store_true", help=tr("режим экономии токенов (ECO)"))
        p.add_argument("--no-eco", action="store_true", help=tr("отключить режим экономии токенов (ECO)"))
        p.add_argument("--budget", type=float, default=0.0, help=tr("лимит трат на запуск в USD"))
        p.add_argument("--provider", default="", help=tr("переопределить провайдера для этого запуска"))
        p.add_argument("--resume", default="", help=tr("продолжить сессию по её ID"))
        p.add_argument("-i", "--image", action="append", default=[], help=tr("прикрепить изображение (можно несколько)"))
        p.set_defaults(func=cmd_run)
        sub.add_parser("connect", help=tr("подключить модель и API-ключ")).set_defaults(func=cmd_connect)
        sub.add_parser("models", help=tr("список моделей провайдера")).set_defaults(func=cmd_models)
    else:
        parser.add_argument("folder", nargs="?", help=tr("папка проекта (по умолчанию текущая)"))
        parser.set_defaults(func=cmd_tui)
    args = parser.parse_args(argv)
    return args.func(args)
