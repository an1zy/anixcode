"""Slash commands: built-in actions, ready-made prompt commands, and your own from Markdown files.

Own commands (like Claude Code / OpenCode): put a Markdown file into
  <project>/.anixcode/commands/<name>.md   (only this project)
  <config dir>/commands/<name>.md          (every project)
Optional front matter:  ---\\ndescription: what it does\\n---
In the text, $ARGUMENTS is replaced with everything after the command, $1..$9 with single words.
"""
from __future__ import annotations
from .i18n import tr

import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .images import content_image_count, content_text
from .tools.base import clean_shell_output, read_text, truncate

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")
_SHELL_INJECT_RE = re.compile(r"!`([^`\n]+)`")


@dataclass(frozen=True)
class Command:
    name: str
    description: str
    action: str | None = None  # handled by the app
    template: str | None = None  # sent to the agent
    args_hint: str = ""
    source: str = "builtin"  # builtin | project | user
    model: str = ""  # optional frontmatter override: "fast" | "small" | explicit model id
    mode: str = ""  # optional frontmatter override: "plan" | "build"

    @property
    def takes_args(self) -> bool:
        return bool(self.args_hint)


INIT_PROMPT = """Study this project and write an AGENTS.md file in its root folder: instructions for AI coding
agents working here. Include: what the project is; a short map of the folder structure; exact commands to
install dependencies, run, build and test; code style and conventions you actually observe in the code;
anything risky or important (generated files, secrets, slow tests). Be concise and practical (under 120 lines).
If AGENTS.md already exists, improve it and keep the user's own rules. Write it in the language of the existing
docs (README), or in English if there are none. Start by exploring with ls, glob, grep and read."""

PROMPTS: tuple[Command, ...] = (
    Command("init", tr("изучить проект и написать AGENTS.md"), template=INIT_PROMPT),
    Command("review", tr("ревью незакоммиченных изменений: баги, риски"), args_hint=tr("[на что смотреть]"), template=(
        "Review the current uncommitted changes: run `git status`, `git diff` and `git diff --staged`. If there are "
        "no changes, review the last commit (`git show --stat` then `git show`). Look for bugs, security problems, "
        "missed edge cases, broken behaviour and unclear code. Do not edit files. Report findings ordered by "
        "severity, each with file:line and a concrete suggestion, then a one-line verdict.\nFocus: $ARGUMENTS")),
    Command("commit", tr("закоммитить изменения с хорошим сообщением"), args_hint=tr("[уточнения]"), template=(
        "Commit the current changes. Run `git status`, `git diff`, `git diff --staged` and `git log -5 --oneline`. "
        "Stage the relevant files (never secrets, .env files or build artifacts). Write a concise commit message in "
        "the style and language of the recent commits (Conventional Commits if the project uses them): a summary "
        "line, then a short body explaining why, if useful. Run `git commit`. Do not push.\nExtra: $ARGUMENTS")),
    Command("test", tr("найти и запустить тесты, починить падающие"), args_hint=tr("[что тестировать]"), template=(
        "Find out how tests are run in this project (AGENTS.md, README, package/config files) and run them. If "
        "something fails, find the cause, fix it with minimal changes and run the tests again, until they pass or "
        "you can clearly explain what blocks you.\nScope: $ARGUMENTS")),
    Command("fix", tr("починить ошибку: вставьте текст ошибки или опишите баг"), args_hint=tr("<ошибка или описание>"),
            template=("Fix this problem: $ARGUMENTS\n\nFirst locate the cause (read the code, reproduce it if you "
                      "can), then make a minimal fix and verify it (run the tests or the failing command).")),
    Command("explain", tr("объяснить код: файл, функцию или весь проект"), args_hint=tr("<@файл или что объяснить>"),
            template=("Explain $ARGUMENTS: what it does, how it works, the important parts and how it connects to the "
                      "rest of the project. Read the relevant code first. Do not edit files. Be clear and concrete.")),
    Command("pr", tr("описание pull request для текущей ветки"), args_hint=tr("[уточнения]"), template=(
        "Write a pull request description for the current branch. Find the default branch (main or master), then "
        "look at `git log <default>..HEAD --oneline` and `git diff <default>...HEAD --stat` and the diff itself. "
        "Output a title, a short summary, a list of changes and how to test them. Do not push or create anything."
        "\nExtra: $ARGUMENTS")),
)

ACTIONS: tuple[Command, ...] = (
    Command("help", tr("все команды и клавиши"), action="help"),
    Command("new", tr("новая сессия"), action="new"),
    Command("clear", tr("новая сессия (то же, что /new)"), action="new"),
    Command("sessions", tr("переключение между чатами и сессиями (Ctrl+S)"), action="sessions"),
    Command("chats", tr("переключение между чатами (то же, что /sessions)"), action="sessions"),
    Command("chat", tr("быстро переключить чат: /chat [prev|next|поиск]"), action="chat",
            args_hint=tr("[prev|next|поиск]")),
    Command("rename", tr("переименовать текущий чат"), action="rename", args_hint=tr("<название>")),
    Command("resume", tr("продолжить прошлую сессию"), action="sessions"),
    Command("undo", tr("откатить правки файлов из последнего ответа"), action="undo"),
    Command("redo", tr("вернуть то, что откатили /undo"), action="redo"),
    Command("rewind", tr("откатить последние ходы: историю диалога и правки файлов"), action="rewind",
            args_hint=tr("[n|list]")),
    Command("fork", tr("разветвить текущую сессию в новую с сохранением контекста"), action="fork",
            args_hint=tr("[название]")),
    Command("diff", tr("показать незакоммиченный git diff без вызова модели"), action="diff"),
    Command("copy", tr("скопировать последний ответ агента (или блок кода) в буфер"), action="copy",
            args_hint="[code]"),
    Command("compact", tr("сжать историю, чтобы освободить контекст"), action="compact"),
    Command("context", tr("разбивка контекста: промпт, AGENTS.md, MCP, тулы, чат"), action="context"),
    Command("cost", tr("расход токенов и $, экономия кэша, баланс API и лимиты"), action="cost"),
    Command("usage", tr("то же, что /cost"), action="cost"),
    Command("budget", tr("лимит трат на сессию в USD (защита баланса)"), action="budget",
            args_hint=tr("[сумма|off]")),
    Command("smallmodel", tr("дешёвая модель для сабагентов, /compact и /btw"), action="smallmodel",
            args_hint=tr("[имя|off]")),
    Command("fast", tr("то же, что /smallmodel"), action="smallmodel", args_hint=tr("[имя|off]")),
    Command("fallback", tr("резервные модели при 429/402/5xx"), action="fallback",
            args_hint=tr("[m1,m2|off]")),
    Command("model", tr("быстро переключить модель текущего провайдера"), action="model", args_hint=tr("[имя]")),
    Command("connect", tr("подключить провайдера и API-ключ"), action="connect"),
    Command("project", tr("выбрать проект или склонировать репозиторий"), action="project"),
    Command("theme", tr("выбрать тему"), action="theme"),
    Command("themes", tr("выбрать тему"), action="theme"),
    Command("mode", tr("переключить Build / Plan"), action="mode"),
    Command("permissions", tr("полный доступ вкл/выкл"), action="permissions"),
    Command("status", tr("сводка: проект, модель, токены, контекст"), action="status"),
    Command("export", tr("сохранить сессию в Markdown"), action="export"),
    Command("language", tr("язык интерфейса: русский / English"), action="language"),
    Command("doctor", tr("проверить git, ripgrep, подключение к модели"), action="doctor"),
    Command("mcp", tr("MCP-серверы: список, добавить, удалить, вкл/выкл"), action="mcp",
            args_hint=tr("[add|remove|on|off|tools|reload]")),
    Command("image", tr("прикрепить фото (файл или из буфера)"), action="image", args_hint=tr("[путь|clear]")),
    Command("img", tr("прикрепить фото (то же, что /image)"), action="image", args_hint=tr("[путь|clear]")),
    Command("goal", tr("автономная работа до полного выполнения и проверки цели"), action="goal",
            args_hint=tr("<цель|stop>")),
    Command("btw", tr("быстрый побочный вопрос без изменения контекста сессии"), action="btw",
            args_hint=tr("<вопрос>")),
    Command("browser", tr("встроенный headless-браузер внутри окна ANIX Code"), action="browser",
            args_hint=tr("[url|close]")),
    Command("skills", tr("найденные навыки проекта и системы (SKILL.md)"), action="skills"),
    Command("agents", tr("профили субагентов (.anixcode/agents/*.md и встроенные)"), action="agents"),
    Command("diagnostics", tr("авто-диагностика LSP/линтеров после правок: on / off / файл"), action="diagnostics",
            args_hint=tr("[on|off|файл]")),
    Command("reasoning", tr("уровень размышлений модели: off / low / medium / high"), action="reasoning",
            args_hint="[off|low|medium|high]"),
    Command("exit", tr("выход"), action="exit"),
    Command("quit", tr("выход"), action="exit"),
)


def _parse_file(path: Path, source: str) -> Command | None:
    name = path.stem.lower()
    if not NAME.match(name):
        return None
    try:
        text = read_text(path).replace("\r\n", "\n")  # UTF-8, UTF-8 with BOM or cp1251 (old Notepad)
    except OSError:
        return None
    description = ""
    model = ""
    mode = ""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.DOTALL)
    if m:
        for line in m.group(1).splitlines():
            key, _, value = line.partition(":")
            kl = key.strip().lower()
            val = value.strip().strip("\"'")
            if kl == "description":
                description = val
            elif kl == "model":
                model = val
            elif kl == "mode" and val.lower() in ("plan", "build"):
                mode = val.lower()
        text = text[m.end():]
    text = text.strip()
    if not text:
        return None
    if not description:
        first = next((ln.strip("# ").strip() for ln in text.splitlines() if ln.strip()), "")
        description = first[:70]
    hint = tr("[аргументы]") if "$ARGUMENTS" in text or re.search(r"\$[1-9]", text) else ""
    return Command(name, description, template=text, args_hint=hint, source=source, model=model, mode=mode)


def custom_commands(root: Path | None, config_dir: Path | None) -> list[Command]:
    out: dict[str, Command] = {}
    for folder, source in ((config_dir / "commands" if config_dir else None, "user"),
                           (root / ".anixcode" / "commands" if root else None, "project")):
        if not (folder and folder.is_dir()):
            continue
        for f in sorted(folder.glob("*.md")):
            cmd = _parse_file(f, source)
            if cmd:
                out[cmd.name] = cmd  # project commands override user ones
    return list(out.values())


def all_commands(root: Path | None = None, config_dir: Path | None = None) -> list[Command]:
    """Actions can't be overridden; your own files override the ready-made prompt commands."""
    action_names = {c.name for c in ACTIONS}
    merged: dict[str, Command] = {c.name: c for c in PROMPTS}
    for c in custom_commands(root, config_dir):
        if c.name not in action_names:
            merged[c.name] = c
    return [*ACTIONS, *sorted(merged.values(), key=lambda c: c.name)]


def find(name: str, commands: list[Command]) -> Command | None:
    target = "model" if name.lower() == "models" else name.lower()
    return next((c for c in commands if c.name == target), None)


def parse(text: str) -> tuple[str, str]:
    """'/review src/api.py' -> ('review', 'src/api.py')"""
    body = text[1:] if text.startswith("/") else text
    name, _, args = body.strip().partition(" ")
    return name.lower(), args.strip()


def _run_shell_snippet(cmd: str, root: Path, timeout: float = 10.0) -> str:
    """Run a !`command` template injection locally before calling the LLM."""
    try:
        if sys.platform == "win32":
            exe = shutil.which("pwsh") or "powershell"
            prefix = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
            argv = [exe, "-NoProfile", "-NonInteractive", "-Command", prefix + cmd]
            extra = {"creationflags": subprocess.CREATE_NO_WINDOW}
        else:
            argv = [shutil.which("bash") or "/bin/sh", "-c", cmd]
            extra = {}
        res = subprocess.run(argv, cwd=root, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=timeout, **extra)
        out = clean_shell_output((res.stdout or "") + (res.stderr or "")).strip()
        return truncate(out or "(no output)", limit=12_000)
    except subprocess.TimeoutExpired:
        return f"(command timed out after {int(timeout)}s: {cmd})"
    except OSError as e:
        return f"(command failed: {e})"


def _substitute_args(template: str, args: str) -> str:
    try:
        words = shlex.split(args, posix=True) if args else []
    except ValueError:
        words = args.split()
    out = template.replace("$ARGUMENTS", args)
    for i in range(1, 10):
        out = out.replace(f"${i}", words[i - 1] if i <= len(words) else "")
    return out


def shell_snippets(template: str, args: str = "") -> list[str]:
    """Return shell commands embedded via !`...` in a command template (after arg substitution)."""
    if "!`" not in template:
        return []
    substituted = _substitute_args(template, args)
    return [m.group(1).strip() for m in _SHELL_INJECT_RE.finditer(substituted) if m.group(1).strip()]


def render(template: str, args: str, root: Path | None = None, allow_shell: bool = True) -> str:
    out = _substitute_args(template, args)
    if allow_shell and root is not None and "!`" in out:
        out = _SHELL_INJECT_RE.sub(lambda m: _run_shell_snippet(m.group(1).strip(), root), out)
    if args and "$ARGUMENTS" not in template and not re.search(r"\$[1-9]", template):
        out += f"\n\n{args}"
    return re.sub(r"\n(Focus|Extra|Scope):[ \t]*$", "", out.rstrip(), flags=re.MULTILINE).rstrip()


def extract_last_code_block(text: str) -> str | None:
    """Return the contents of the last fenced markdown code block, or None."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    return blocks[-1].rstrip("\n") if blocks else None


def copy_to_clipboard(text: str) -> bool:
    """Copy plain text to the OS clipboard using standard system utilities (no extra deps)."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command",
                 "[Console]::InputEncoding=[System.Text.Encoding]::UTF8; Set-Clipboard -Value ([Console]::In.ReadToEnd())"],
                input=text.encode("utf-8"), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            return True
        except (OSError, subprocess.SubprocessError):
            try:
                subprocess.run(["clip"], input=text.encode("utf-16-le"), check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
                return True
            except (OSError, subprocess.SubprocessError):
                return False
    if sys.platform == "darwin":
        try:
            subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
    for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]):
        if shutil.which(cmd[0]):
            try:
                subprocess.run(cmd, input=text.encode("utf-8"), check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            except (OSError, subprocess.SubprocessError):
                continue
    return False


def suggest(prefix: str, commands: list[Command], limit: int = 10) -> list[Command]:
    p = prefix.lower()
    seen, starts, contains = set(), [], []
    for c in commands:
        if c.name in seen:
            continue
        if c.name.startswith(p):
            starts.append(c)
            seen.add(c.name)
        elif p and (p in c.name or (len(p) >= 3 and p in c.description.lower())):
            contains.append(c)
            seen.add(c.name)
    return (starts + contains)[:limit]


def append_memory(root: Path, note: str) -> Path:
    """'# use pnpm, not npm' -> a line in AGENTS.md (like Claude Code's # memory)."""
    path = root / "AGENTS.md"
    note = note.strip()
    if path.exists():
        text = path.read_text(encoding="utf-8")
        if tr("## Заметки") not in text and "## Notes" not in text:
            text = text.rstrip() + tr("\n\n## Заметки\n")
        elif not text.endswith("\n"):
            text += "\n"
        text += f"- {note}\n"
    else:
        text = tr('# Правила для агента\n\n## Заметки\n- {0}\n', note)
    path.write_text(text, encoding="utf-8")
    return path


def session_markdown(title: str, model: str, messages: list[dict]) -> str:
    lines = [f"# {title}", "", tr('_Модель: {0}_', model), ""]
    for m in messages:
        role, content = m.get("role"), m.get("content") or ""
        if role == "user":
            text = content_text(content).split("\n\nAttached by the user:")[0]
            n_imgs = content_image_count(content)
            if n_imgs:
                badge = tr("*[изображений: {0}]*", n_imgs)
                text = f"{text}\n\n{badge}".strip()
            lines += [tr("## Вы"), "", text, ""]
        elif role == "assistant":
            if content:
                lines += ["## ◆ ANIX Code", "", str(content), ""]
            for call in m.get("tool_calls") or []:
                fn = call.get("function", {})
                lines += [f"> `{fn.get('name')}` `{str(fn.get('arguments', ''))[:300]}`", ""]
        elif role == "tool":
            out = str(content)
            lines += [tr("<details><summary>результат</summary>"), "", "```", out[:3000], "```", "", "</details>", ""]
    return "\n".join(lines)
