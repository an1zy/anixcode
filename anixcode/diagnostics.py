"""Zero-dependency LSP client and instant post-edit diagnostics feedback loop.

After edit/write/multi_edit, ANIX Code checks the modified file and appends concise errors/warnings
directly to the tool result so the model can self-correct on the next turn without spending a bash step:
1. Instant 0ms stdlib syntax checks (.py via ast, .json via json, .toml via tomllib).
2. Lazy stdlib JSON-RPC 2.0 LSP client (pyright/basedpyright, typescript-language-server, gopls, rust-analyzer, clangd).
3. Fast CLI checker fallback (ruff, node --check, tsc, go vet) when no LSP server is installed.
"""
from __future__ import annotations

import ast
import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import unquote, urlparse

from .tools.base import read_text, truncate

Severity = Literal["error", "warning", "info"]

LSP_SEVERITY: dict[int, Severity] = {1: "error", 2: "warning", 3: "info", 4: "info"}

EXT_TO_LANG: dict[str, str] = {
    ".py": "python", ".pyi": "python",
    ".ts": "typescript", ".tsx": "typescriptreact",
    ".js": "javascript", ".jsx": "javascriptreact", ".mjs": "javascript", ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
}

# Language family -> candidate LSP server commands (checked in order, including local .venv / node_modules)
LSP_SPECS: dict[str, tuple[tuple[str, ...], ...]] = {
    "python": (
        ("basedpyright-langserver", "--stdio"),
        ("pyright-langserver", "--stdio"),
        ("pylsp",),
    ),
    "typescript": (
        ("typescript-language-server", "--stdio"),
    ),
    "go": (("gopls",),),
    "rust": (("rust-analyzer",),),
    "c": (("clangd",),),
}


def _lang_family(ext: str) -> str | None:
    lang = EXT_TO_LANG.get(ext.lower())
    if lang in ("typescript", "typescriptreact", "javascript", "javascriptreact"):
        return "typescript"
    if lang in ("c", "cpp"):
        return "c"
    return lang


@dataclass
class Diagnostic:
    line: int
    col: int
    severity: Severity
    message: str
    source: str = ""


def _find_exe(name: str, root: Path) -> str | None:
    """Locate an executable in project .venv / node_modules/.bin first, then system PATH."""
    candidates: list[Path] = []
    if sys.platform == "win32":
        suffixes = (".exe", ".cmd", ".bat", "")
        venv_dirs = (root / ".venv" / "Scripts", root / "venv" / "Scripts", root / "node_modules" / ".bin")
    else:
        suffixes = ("",)
        venv_dirs = (root / ".venv" / "bin", root / "venv" / "bin", root / "node_modules" / ".bin")
    for folder in venv_dirs:
        if not folder.is_dir():
            continue
        for suf in suffixes:
            p = folder / f"{name}{suf}"
            if p.is_file():
                candidates.append(p)
    if candidates:
        return str(candidates[0])
    return shutil.which(name)


def _path_to_uri(path: Path) -> str:
    return path.resolve().as_uri()


def _uri_to_path(uri: str) -> Path:
    parsed = urlparse(uri)
    raw = unquote(parsed.path)
    if sys.platform == "win32" and len(raw) >= 3 and raw[0] == "/" and raw[2] == ":":
        raw = raw[1:]
    return Path(raw).resolve()


def _kill_proc(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


def instant_syntax_check(path: Path) -> list[Diagnostic]:
    """Zero-latency stdlib syntax validation for Python, JSON, and TOML files."""
    ext = path.suffix.lower()
    if ext not in (".py", ".pyi", ".json", ".toml"):
        return []
    try:
        text = read_text(path)
    except OSError:
        return []
    if ext in (".py", ".pyi"):
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as e:
            return [Diagnostic(
                line=int(e.lineno or 1),
                col=int(e.offset or 1),
                severity="error",
                message=str(e.msg or "syntax error"),
                source="python-ast",
            )]
    elif ext == ".json":
        try:
            json.loads(text)
        except json.JSONDecodeError as e:
            return [Diagnostic(
                line=int(e.lineno or 1),
                col=int(e.colno or 1),
                severity="error",
                message=str(e.msg),
                source="json",
            )]
    elif ext == ".toml":
        try:
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            return [Diagnostic(line=1, col=1, severity="error", message=str(e), source="toml")]
    return []


def format_diagnostics(rel_path: str, items: list[Diagnostic], max_items: int = 20) -> str:
    if not items:
        return ""
    # Sort errors first, then by line number
    order = {"error": 0, "warning": 1, "info": 2}
    ranked = sorted(items, key=lambda d: (order.get(d.severity, 3), d.line, d.col))
    lines: list[str] = []
    for d in ranked[:max_items]:
        src = f" [{d.source}]" if d.source else ""
        lines.append(f"{rel_path}:{d.line}:{d.col} {d.severity}: {d.message}{src}")
    if len(ranked) > max_items:
        lines.append(f"… and {len(ranked) - max_items} more diagnostic(s)")
    return truncate("\n".join(lines), limit=2500)


class LspClient:
    """Minimal asyncio JSON-RPC 2.0 LSP client (Content-Length framing over stdio)."""

    def __init__(self, command: list[str], root: Path, name: str = "") -> None:
        self.command = command
        self.root = root.resolve()
        self.name = name or Path(command[0]).stem
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._diagnostics: dict[Path, list[Diagnostic]] = {}
        self._diag_events: dict[Path, asyncio.Event] = {}
        self._versions: dict[Path, int] = {}
        self._started = False
        self._failed = False
        self._lock = asyncio.Lock()

    @property
    def alive(self) -> bool:
        return self._started and self._proc is not None and self._proc.returncode is None

    async def start(self) -> bool:
        async with self._lock:
            if self._started:
                return self.alive
            if self._failed:
                return False
            extra: dict[str, Any] = (
                {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32"
                else {"start_new_session": True}
            )
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *self.command,
                    cwd=self.root,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    **extra,
                )
            except OSError:
                self._failed = True
                return False
            self._reader_task = asyncio.create_task(self._read_loop())
            try:
                await self._request("initialize", {
                    "processId": os.getpid(),
                    "rootUri": _path_to_uri(self.root),
                    "workspaceFolders": [{"uri": _path_to_uri(self.root), "name": self.root.name}],
                    "capabilities": {
                        "textDocument": {
                            "synchronization": {"didSave": True, "dynamicRegistration": False},
                            "publishDiagnostics": {"relatedInformation": False},
                        },
                    },
                }, timeout=8.0)
                await self._notify("initialized", {})
                self._started = True
                return True
            except Exception:
                self._failed = True
                await self.close()
                return False

    async def _send(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise OSError("LSP process not running")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        proc.stdin.write(header + body)
        await proc.stdin.drain()

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _request(self, method: str, params: dict[str, Any], timeout: float = 5.0) -> Any:
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        try:
            await self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(rid, None)

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stream = self._proc.stdout
        try:
            while True:
                content_length = 0
                while True:
                    line = await stream.readline()
                    if not line:
                        return
                    if line in (b"\r\n", b"\n"):
                        break
                    decoded = line.decode("ascii", errors="ignore").strip()
                    if decoded.lower().startswith("content-length:"):
                        try:
                            content_length = int(decoded.split(":", 1)[1].strip())
                        except ValueError:
                            content_length = 0
                if content_length <= 0:
                    continue
                body = await stream.readexactly(content_length)
                try:
                    msg = json.loads(body.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    await self._handle_message(msg)
        except (asyncio.IncompleteReadError, OSError, asyncio.CancelledError):
            pass
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(OSError("LSP server exited"))

    async def _handle_message(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        if method is None and "id" in msg:
            fut = self._pending.get(msg["id"])
            if fut and not fut.done():
                if "error" in msg:
                    fut.set_exception(RuntimeError(str(msg["error"])))
                else:
                    fut.set_result(msg.get("result"))
            return
        if method == "textDocument/publishDiagnostics":
            params = msg.get("params") or {}
            uri = str(params.get("uri") or "")
            if not uri:
                return
            try:
                p = _uri_to_path(uri)
            except Exception:
                return
            items: list[Diagnostic] = []
            for raw in params.get("diagnostics") or []:
                if not isinstance(raw, dict):
                    continue
                sev = LSP_SEVERITY.get(int(raw.get("severity") or 1), "warning")
                if sev == "info":
                    continue  # keep feedback concise: errors & warnings only
                rng = (raw.get("range") or {}).get("start") or {}
                items.append(Diagnostic(
                    line=int(rng.get("line", 0)) + 1,
                    col=int(rng.get("character", 0)) + 1,
                    severity=sev,
                    message=" ".join(str(raw.get("message") or "").split())[:220],
                    source=str(raw.get("source") or self.name),
                ))
            self._diagnostics[p] = items
            ev = self._diag_events.get(p)
            if ev is not None:
                ev.set()
            return
        # Answer server-initiated requests (workspace/configuration, registerCapability, etc.) politely
        if method is not None and "id" in msg:
            res: Any = [] if method == "workspace/configuration" else None
            try:
                await self._send({"jsonrpc": "2.0", "id": msg["id"], "result": res})
            except OSError:
                pass

    async def check_file(self, path: Path, wait_timeout: float = 1.6) -> list[Diagnostic]:
        if not await self.start():
            return []
        resolved = path.resolve()
        uri = _path_to_uri(resolved)
        lang_id = EXT_TO_LANG.get(resolved.suffix.lower(), "plaintext")
        try:
            text = read_text(resolved)
        except OSError:
            return []
        ev = asyncio.Event()
        self._diag_events[resolved] = ev
        ver = self._versions.get(resolved, 0) + 1
        self._versions[resolved] = ver
        try:
            if ver == 1:
                await self._notify("textDocument/didOpen", {
                    "textDocument": {"uri": uri, "languageId": lang_id, "version": ver, "text": text},
                })
            else:
                await self._notify("textDocument/didChange", {
                    "textDocument": {"uri": uri, "version": ver},
                    "contentChanges": [{"text": text}],
                })
            await self._notify("textDocument/didSave", {
                "textDocument": {"uri": uri},
                "text": text,
            })
            try:
                await asyncio.wait_for(ev.wait(), timeout=wait_timeout)
            except asyncio.TimeoutError:
                pass
        except OSError:
            return []
        return list(self._diagnostics.get(resolved, []))

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        self._started = False
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except OSError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.0)
            except asyncio.TimeoutError:
                _kill_proc(proc)
        if self._reader_task is not None:
            self._reader_task.cancel()
            self._reader_task = None


async def _run_cli_checker(path: Path, root: Path) -> list[Diagnostic]:
    """Fast single-file CLI checker fallback (ruff, node --check, tsc, go vet)."""
    ext = path.suffix.lower()
    cmd: list[str] | None = None
    source = ""
    timeout = 5.0
    if ext in (".py", ".pyi"):
        if ruff := _find_exe("ruff", root):
            cmd = [ruff, "check", "--output-format", "concise", "--no-fix", str(path)]
            source = "ruff"
    elif ext in (".js", ".mjs", ".cjs"):
        if node := _find_exe("node", root):
            cmd = [node, "--check", str(path)]
            source = "node"
    elif ext in (".ts", ".tsx"):
        if (root / "tsconfig.json").is_file() and (tsc := _find_exe("tsc", root)):
            cmd = [tsc, "--noEmit", "--pretty", "false"]
            source = "tsc"
            timeout = 8.0
    elif ext == ".go":
        if go := _find_exe("go", root):
            rel_dir = path.parent.resolve().relative_to(root.resolve()).as_posix()
            pkg = "./" if rel_dir in ("", ".") else f"./{rel_dir}"
            cmd = [go, "vet", pkg]
            source = "go-vet"
            timeout = 6.0
    if not cmd:
        return []
    extra: dict[str, Any] = (
        {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32"
        else {"start_new_session": True}
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, cwd=root, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, **extra,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except (OSError, asyncio.TimeoutError):
        return []
    if proc.returncode == 0:
        return []
    text = out.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    rel = path.resolve().relative_to(root.resolve()).as_posix()
    items: list[Diagnostic] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("Found ", "[*]", "help:")):
            continue
        # For project-wide tsc, keep only errors touching the edited file
        if source == "tsc" and path.name not in line and rel not in line:
            continue
        # Parse path:line:col: msg  or  path(line,col): error TS...: msg
        parsed = _parse_cli_line(line, source)
        if parsed is not None:
            items.append(parsed)
        elif len(items) < 5:
            items.append(Diagnostic(line=1, col=1, severity="error", message=line[:220], source=source))
    return items


def _parse_cli_line(line: str, source: str) -> Diagnostic | None:
    import re

    m = re.search(r":(\d+):(\d+):\s*(.+)$", line)
    if m:
        msg = m.group(3).strip()
        sev: Severity = "warning" if msg.lower().startswith("warning") else "error"
        return Diagnostic(int(m.group(1)), int(m.group(2)), sev, msg[:220], source=source)
    m2 = re.search(r"\((\d+),(\d+)\):\s*(error|warning)\s*(.+)$", line, re.IGNORECASE)
    if m2:
        sev2: Severity = "warning" if m2.group(3).lower() == "warning" else "error"
        return Diagnostic(int(m2.group(1)), int(m2.group(2)), sev2, m2.group(4).strip()[:220], source=source)
    return None


class DiagnosticsManager:
    """Coordinates instant syntax checks, lazy LSP servers, and fast CLI checkers for a project."""

    def __init__(self, root: Path, use_lsp: bool = True) -> None:
        self.root = root.resolve()
        self.use_lsp = use_lsp
        self._clients: dict[str, LspClient] = {}

    def _find_lsp_command(self, family: str) -> list[str] | None:
        for spec in LSP_SPECS.get(family, ()):
            exe = _find_exe(spec[0], self.root)
            if exe:
                return [exe, *spec[1:]]
        return None

    def available_tools(self) -> list[tuple[str, str]]:
        """Return detected (name, kind) diagnostics tools for /doctor and /diagnostics."""
        found: list[tuple[str, str]] = [("python-ast/json/toml", "builtin")]
        for family, specs in LSP_SPECS.items():
            for spec in specs:
                if _find_exe(spec[0], self.root):
                    found.append((spec[0], f"LSP ({family})"))
                    break
        for cli_name, lang in (("ruff", "python"), ("tsc", "typescript"), ("node", "javascript"), ("go", "go")):
            if _find_exe(cli_name, self.root):
                found.append((cli_name, f"checker ({lang})"))
        return found

    async def check_file(self, path: Path) -> str:
        """Run diagnostics on a single file and return formatted output (empty string if clean)."""
        resolved = path.resolve()
        if not resolved.is_file():
            return ""
        try:
            rel = resolved.relative_to(self.root).as_posix()
        except ValueError:
            rel = resolved.name

        # 1. Instant 0ms stdlib syntax check
        instant = instant_syntax_check(resolved)
        if instant:
            return format_diagnostics(rel, instant)

        # 2. Lazy LSP server (if available and enabled)
        family = _lang_family(resolved.suffix)
        items: list[Diagnostic] = []
        if self.use_lsp and family:
            client = self._clients.get(family)
            if client is None:
                cmd = self._find_lsp_command(family)
                if cmd:
                    client = LspClient(cmd, self.root, name=Path(cmd[0]).stem)
                    self._clients[family] = client
            if client is not None:
                items = await client.check_file(resolved)

        # 3. Fast CLI checker fallback (also complements LSP for style/lint errors like ruff)
        if not items:
            items = await _run_cli_checker(resolved, self.root)

        return format_diagnostics(rel, items)

    async def close(self) -> None:
        clients = list(self._clients.values())
        self._clients.clear()
        await asyncio.gather(*(c.close() for c in clients), return_exceptions=True)
