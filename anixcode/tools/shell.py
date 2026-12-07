"""bash: run a shell command in the project folder (PowerShell on Windows)."""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult, clean_shell_output, require, truncate


def shell_name() -> str:
    return "PowerShell" if sys.platform == "win32" else "bash"


def _command(cmd: str) -> list[str]:
    if sys.platform == "win32":
        exe = shutil.which("pwsh") or "powershell"
        prefix = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $ProgressPreference='SilentlyContinue'; "
        return [exe, "-NoProfile", "-NonInteractive", "-Command", prefix + cmd]
    return [shutil.which("bash") or "/bin/sh", "-c", cmd]


async def _kill(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5)
    except asyncio.TimeoutError:
        pass


class BashTool(Tool):
    name = "bash"
    kind = "exec"
    description = (
        f"Run a {shell_name()} command in the project folder and return its output (stdout+stderr). "
        "Use it for tests, builds, git, package managers. Do not use it to read or edit files: use the "
        "file tools. Interactive commands are not supported."
    )
    parameters = {"type": "object", "properties": {
        "command": {"type": "string"},
        "timeout": {"type": "integer", "description": "Seconds (default 120, max 600)"},
        "description": {"type": "string", "description": "5-10 words on what the command does"},
    }, "required": ["command"]}

    def title(self, args: dict[str, Any]) -> str:
        cmd = " ".join(str(args.get("command", "")).split())
        return cmd if len(cmd) <= 100 else cmd[:99] + "…"

    def preview(self, args: dict[str, Any], ctx: ToolContext) -> str | None:
        return str(args.get("command", ""))

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        cmd = require(args, "command")
        timeout = max(1, min(int(args.get("timeout") or 120), 600))
        extra = {"start_new_session": True} if sys.platform != "win32" else {
            "creationflags": subprocess.CREATE_NO_WINDOW}
        try:
            proc = await asyncio.create_subprocess_exec(
                *_command(cmd), cwd=ctx.root, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, **extra)
        except OSError as e:
            raise ToolError(f"Could not start the shell: {e}") from None
        try:
            chunks: list[bytes] = []
            deadline = asyncio.get_running_loop().time() + timeout
            assert proc.stdout is not None
            while True:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise asyncio.TimeoutError
                chunk = await asyncio.wait_for(proc.stdout.read(2048), timeout=remaining)
                if not chunk:
                    break
                chunks.append(chunk)
                if ctx.on_output is not None:
                    ctx.on_output(chunk.decode("utf-8", errors="replace").replace("\r\n", "\n"))
            remaining = max(0.1, deadline - asyncio.get_running_loop().time())
            await asyncio.wait_for(proc.wait(), timeout=remaining)
            out = b"".join(chunks)
        except asyncio.TimeoutError:
            await _kill(proc)
            out_limit = 10_000 if ctx.eco_mode else 30_000
            partial = truncate(clean_shell_output(b"".join(chunks).decode("utf-8", errors="replace")), limit=out_limit) if chunks else ""
            msg = f"Command timed out after {timeout}s and was stopped."
            if partial.strip():
                msg = partial.rstrip() + f"\n\n[{msg}]"
            return ToolResult(msg, title=f"timeout {timeout}s", error=True)
        except asyncio.CancelledError:
            await _kill(proc)
            raise
        out_limit = 10_000 if ctx.eco_mode else 30_000
        text = truncate(clean_shell_output(out.decode("utf-8", errors="replace")), limit=out_limit)
        code = proc.returncode
        body = (text.rstrip() or "(no output)") + f"\n\n[exit code {code}]"
        return ToolResult(body, title=f"→ {code}", error=code != 0)
