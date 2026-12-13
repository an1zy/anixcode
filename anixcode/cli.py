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

COMMANDS = {"run", "connect", "models", "serve", "attach"}


def _client(settings, auth) -> LLMClient | AnthropicClient:
    p = providers.get(settings.provider, settings)
    cred = auth.get(settings.provider, Credentials())
    keys = providers.resolve_api_keys(settings.provider, cred, settings)
    return make_client(cred.base_url or p.base_url, keys[0] if keys else "",
                       provider=settings.provider, reasoning_effort=settings.reasoning_effort,
                       api_keys=keys)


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
        from .danger import check_command, match_command_pattern

        name, rest = commands.parse(prompt)
        cmd = commands.find(name, commands.all_commands(root, config_dir()))
        if cmd is None or cmd.template is None:
            print(tr('Команда /{0} работает только в интерфейсе или не существует.', name), file=sys.stderr)
            return 2
        snippets = commands.shell_snippets(cmd.template, rest)
        if snippets:
            for snip in snippets:
                if denied_pat := match_command_pattern(snip, settings.command_deny):
                    print(tr("Команда заблокирована правилом command_deny: {0}", denied_pat), file=sys.stderr)
                    return 2
            if cmd.source == "project" and not args.yes and not settings.full_access:
                if not sys.stdin.isatty():
                    print(tr("Проектная команда /{0} содержит !`shell`-вставку; передайте -y чтобы разрешить.", name),
                          file=sys.stderr)
                    return 2
                for snip in snippets:
                    risk = check_command(snip, root)
                    for why in risk.danger:
                        print(f"\n\033[91m⚠ {why}\033[0m", file=sys.stderr)
                    for why in risk.warnings:
                        print(f"\033[93m! {why}\033[0m", file=sys.stderr)
                    print(f"$ {snip}", file=sys.stderr)
                ans = input(tr("Выполнить шелл-вставки из проектной команды /{0}? [y/N]: ", name)).strip().lower()
                if not ans.startswith("y"):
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
                    print(tr("\n→ модель переключена: {0} → {1} ({2})", ev.old_model, ev.new_model, ev.reason), file=sys.stderr)
                elif isinstance(ev, AgentError):
                    print(f"\n✗ {ev.message}", file=sys.stderr)
                    code = 1
                elif isinstance(ev, Retrying):
                    print(tr('\n… повтор {0}/{1} через {2:.0f}с ({3})', ev.attempt, ev.max_attempts, ev.delay, ev.reason), file=sys.stderr)
                elif isinstance(ev, Compacted):
                    print(tr('\n· история сжата: ~{0} → ~{1} токенов', ev.before, ev.after), file=sys.stderr)
        finally:
            await agent.aclose()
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


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import AnixServer

    settings, auth = load_settings(), load_auth()
    if getattr(args, "provider", None):
        settings.provider = args.provider
    if getattr(args, "model", None):
        settings.model = args.model
    if not settings.ready:
        print(tr("Сначала подключите модель: anixcode connect"), file=sys.stderr)
        return 2
    root = Path(args.folder or ".").resolve()
    if not root.is_dir():
        print(tr('Нет такой папки: {0}', root), file=sys.stderr)
        return 2

    async def go() -> int:
        client = _client(settings, auth)
        store = Store(config_dir() / "sessions.db")
        mcp_cfg = {**settings.mcp_servers, **load_project_mcp(root)}
        mcp = McpManager(mcp_cfg, root)
        await mcp.start()
        agent = Agent(client, settings.model, root, settings, reporter=AirpcReporter(settings.airpc),
                      provider=settings.provider, tools=default_tools() | mcp.tools())
        server = AnixServer(agent, store, host=args.host, port=args.port, token=args.token or "",
                            mcp_summary=mcp.summary())
        await server.start()
        print(tr("ANIX Code сервер запущен: {0}", server.url), flush=True)
        print(f"  Web UI:  {server.url}/", flush=True)
        print(f"  OpenAPI: {server.url}/openapi.json", flush=True)
        if server.token:
            print(f"  Token:   {server.token}", flush=True)
        try:
            await server.serve_forever()
        finally:
            await server.close()
            await agent.aclose()
            await mcp.close()
            await client.aclose()
            store.close()
        return 0

    try:
        return asyncio.run(go())
    except KeyboardInterrupt:
        return 0


def cmd_attach(args: argparse.Namespace) -> int:
    from .server import RemoteAnixClient

    async def go() -> int:
        client = RemoteAnixClient(args.url, token=args.token or "")
        try:
            health = await client.health()
        except Exception as e:
            print(tr("Не удаётся подключиться к серверу {0}: {1}", args.url, e), file=sys.stderr)
            await client.aclose()
            return 1
        print(tr("Подключено к ANIX Code {0} · {1} ({2})", health.get("version", ""),
                 health.get("model", ""), health.get("root", "")), flush=True)
        session = await client.create_session()
        sid = session["id"]
        if args.prompt:
            await _attach_turn(client, sid, args.prompt, auto_yes=args.yes)
            await client.aclose()
            return 0
        print(tr("Введите задачу (/chats, /chat <n>, /new, /undo, /redo, /mode, /exit):"), flush=True)
        mode = str(health.get("mode") or "build")
        try:
            while True:
                try:
                    line = (await asyncio.to_thread(input, f"\n[{mode}] > ")).strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line in ("/exit", "/quit"):
                    break
                if line in ("/chats", "/sessions"):
                    rows = await client.list_sessions()
                    for i, row in enumerate(rows, 1):
                        mark = "●" if row["id"] == sid else " "
                        print(f"  {mark} {i}. {row['title']} ({row.get('message_count', 0)} msg)")
                    continue
                if line == "/new":
                    session = await client.create_session()
                    sid = session["id"]
                    print(tr("Новый чат: {0}", sid[:8]))
                    continue
                if line.startswith("/chat "):
                    sel = line[6:].strip()
                    rows = await client.list_sessions()
                    target = None
                    if sel.isdigit() and 1 <= int(sel) <= len(rows):
                        target = rows[int(sel) - 1]
                    else:
                        target = next((r for r in rows if sel.lower() in r["title"].lower() or r["id"].startswith(sel)), None)
                    if target:
                        sid = target["id"]
                        print(tr("Переключено на чат: {0}", target["title"]))
                    else:
                        print(tr("Чат «{0}» не найден.", sel))
                    continue
                if line == "/undo":
                    r = await client.undo(sid)
                    print(r)
                    continue
                if line == "/redo":
                    r = await client.redo(sid)
                    print(r)
                    continue
                if line == "/mode":
                    mode = "plan" if mode == "build" else "build"
                    await client.set_mode(sid, mode)
                    print(f"mode: {mode}")
                    continue
                await _attach_turn(client, sid, line, auto_yes=args.yes)
        finally:
            await client.aclose()
        return 0

    try:
        return asyncio.run(go())
    except KeyboardInterrupt:
        return 130


async def _attach_turn(client: Any, sid: str, prompt: str, auto_yes: bool = False) -> None:
    try:
        async for ev, payload in client.stream_message(sid, prompt):
            if ev == "text":
                print(payload.get("text", ""), end="", flush=True)
            elif ev == "tool_start":
                print(f"\n· {payload.get('title', '')}", file=sys.stderr, flush=True)
            elif ev == "tool_output":
                print(payload.get("chunk", ""), end="", file=sys.stderr, flush=True)
            elif ev == "tool_end" and payload.get("error"):
                print(f"  ✗ {str(payload.get('output', '')).splitlines()[0]}", file=sys.stderr)
            elif ev == "permission":
                req_id = payload["request_id"]
                if auto_yes:
                    await client.resolve_permission(req_id, "once")
                    continue
                print(f"\n? {payload.get('title', '')}", file=sys.stderr)
                if payload.get("preview"):
                    print(payload["preview"], file=sys.stderr)
                ans = (await asyncio.to_thread(input, tr("Разрешить? [y]es / [a]lways / [n]o: "))).strip().lower()
                dec = {"y": "once", "a": "always"}.get(ans[:1], "deny")
                await client.resolve_permission(req_id, dec)
            elif ev == "error":
                print(f"\n✗ {payload.get('message', '')}", file=sys.stderr)
        print()
    except KeyboardInterrupt:
        await client.abort(sid)
        print(tr("\n[остановлено]"), file=sys.stderr)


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
        p.add_argument("--budget", type=float, default=0.0, help=tr("лимит трат на запуск в USD"))
        p.add_argument("--provider", default="", help=tr("переопределить провайдера для этого запуска"))
        p.add_argument("--resume", default="", help=tr("продолжить сессию по её ID"))
        p.add_argument("-i", "--image", action="append", default=[], help=tr("прикрепить изображение (можно несколько)"))
        p.set_defaults(func=cmd_run)
        ps = sub.add_parser("serve", help=tr("запустить локальный HTTP/SSE сервер с Web UI и OpenAPI"))
        ps.add_argument("folder", nargs="?", help=tr("папка проекта (по умолчанию текущая)"))
        ps.add_argument("--host", default="127.0.0.1", help=tr("адрес (по умолчанию 127.0.0.1)"))
        ps.add_argument("--port", type=int, default=4096, help=tr("порт (по умолчанию 4096)"))
        ps.add_argument("--token", default="", help=tr("Bearer-токен доступа"))
        ps.add_argument("--provider", default="", help=tr("переопределить провайдера"))
        ps.add_argument("--model", default="", help=tr("переопределить модель"))
        ps.set_defaults(func=cmd_serve)
        pa = sub.add_parser("attach", help=tr("подключиться к запущенному серверу anixcode serve"))
        pa.add_argument("url", nargs="?", default="http://127.0.0.1:4096", help=tr("URL сервера"))
        pa.add_argument("prompt", nargs="?", default="", help=tr("одноразовый запрос (иначе интерактивный режим)"))
        pa.add_argument("--token", default="", help=tr("Bearer-токен доступа"))
        pa.add_argument("-y", "--yes", action="store_true", help=tr("разрешать все действия без вопросов"))
        pa.set_defaults(func=cmd_attach)
        sub.add_parser("connect", help=tr("подключить модель и API-ключ")).set_defaults(func=cmd_connect)
        sub.add_parser("models", help=tr("список моделей провайдера")).set_defaults(func=cmd_models)
    else:
        parser.add_argument("folder", nargs="?", help=tr("папка проекта (по умолчанию текущая)"))
        parser.set_defaults(func=cmd_tui)
    args = parser.parse_args(argv)
    return args.func(args)
