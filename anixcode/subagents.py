"""Custom subagent profiles (.anixcode/agents/*.md) and isolated git worktree execution."""
from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .settings import config_dir
from .tools.base import read_text, truncate

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


@dataclass(frozen=True)
class AgentProfile:
    name: str
    description: str
    mode: Literal["read", "write"] = "read"
    model: str = "fast"  # "fast" | "main" | explicit model id
    worktree: bool = False  # isolate edits in a temporary git worktree
    tools: tuple[str, ...] = ()  # empty = default tools for the mode
    max_steps: int = 18
    instructions: str = ""
    source: str = "builtin"  # builtin | user | project
    path: Path | None = None


BUILTIN_AGENTS: tuple[AgentProfile, ...] = (
    AgentProfile(
        name="research",
        description="Fast read-only codebase explorer for architecture, symbols, and file mapping.",
        mode="read",
        model="fast",
        max_steps=15,
        instructions=(
            "You are a focused read-only codebase researcher. Use ls, glob, grep, and read to find exact "
            "file paths, line numbers, symbols, and concrete facts. Return a tight, high-signal summary."
        ),
    ),
    AgentProfile(
        name="reviewer",
        description="Read-only code & security reviewer inspecting diffs, edge cases, and regressions.",
        mode="read",
        model="main",
        max_steps=15,
        instructions=(
            "You are a strict senior code reviewer. Inspect the requested code/diff for bugs, race conditions, "
            "security flaws, and edge cases. Report findings ordered by severity with exact file:line citations."
        ),
    ),
    AgentProfile(
        name="coder",
        description="Isolated worker running in a temporary git worktree to implement & test changes safely.",
        mode="write",
        model="main",
        worktree=True,
        max_steps=25,
        instructions=(
            "You are an autonomous coding subagent running inside an isolated git worktree. Implement the requested "
            "changes cleanly, run relevant tests to verify them, and summarize what you changed and test results."
        ),
    ),
)


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def _parse_agent_file(path: Path, source: str) -> AgentProfile | None:
    stem = path.stem.lower()
    if not _NAME_RE.match(stem):
        return None
    try:
        raw = read_text(path).replace("\r\n", "\n")
    except OSError:
        return None
    name = stem
    description = ""
    mode: Literal["read", "write"] = "read"
    model = "fast"
    worktree = False
    max_steps = 18
    tools: list[str] = []

    body = raw
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?", raw, re.DOTALL)
    if m:
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            kl = k.strip().lower()
            val = v.strip().strip("\"'")
            if not val:
                continue
            if kl == "name" and _NAME_RE.match(val.lower()):
                name = val.lower()
            elif kl == "description":
                description = val
            elif kl == "mode" and val.lower() in ("read", "write"):
                mode = val.lower()  # type: ignore[assignment]
            elif kl == "model":
                model = val
            elif kl == "worktree":
                worktree = _parse_bool(val)
            elif kl == "max_steps":
                try:
                    max_steps = max(1, min(60, int(val)))
                except ValueError:
                    pass
            elif kl == "tools":
                cleaned = val.strip("[]")
                tools = [t.strip().strip("\"'") for t in cleaned.split(",") if t.strip().strip("\"'")]
        body = raw[m.end():]
    body = body.strip()
    if not description:
        first = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
        description = first[:100] or f"Custom {mode} subagent"
    if mode == "write" and not worktree:
        worktree = True  # default write subagents to isolated worktrees for safety
    return AgentProfile(
        name=name,
        description=description,
        mode=mode,
        model=model,
        worktree=worktree,
        tools=tuple(tools),
        max_steps=max_steps,
        instructions=body,
        source=source,
        path=path,
    )


def discover_agents(root: Path, global_dir: Path | None = None) -> list[AgentProfile]:
    """Return built-in, user (<config>/agents/*.md), and project (.anixcode/agents/*.md) profiles."""
    gdir = global_dir if global_dir is not None else config_dir()
    found: dict[str, AgentProfile] = {p.name: p for p in BUILTIN_AGENTS}
    for folder, source in ((gdir / "agents", "user"), (root / ".anixcode" / "agents", "project")):
        if not folder.is_dir():
            continue
        for md in sorted(folder.glob("*.md")):
            prof = _parse_agent_file(md, source)
            if prof is not None:
                found[prof.name] = prof
    return list(found.values())


def get_agent_profile(name: str, root: Path, global_dir: Path | None = None) -> AgentProfile | None:
    low = name.strip().lower()
    if not low:
        return None
    for prof in discover_agents(root, global_dir):
        if prof.name == low:
            return prof
    return None


def agents_section(root: Path, global_dir: Path | None = None) -> str:
    """Compact system-prompt list of available subagent profiles."""
    profiles = discover_agents(root, global_dir)
    if not profiles:
        return ""
    lines = ["\n# Subagent Profiles (pass `agent` to the subagent tool)"]
    for p in profiles[:15]:
        tag = f"{p.mode}" + (", worktree" if p.worktree else "")
        lines.append(f"- {p.name} [{tag}]: {p.description}")
    return "\n".join(lines) + "\n"


async def _run_git(args: list[str], cwd: Path, timeout: float = 20.0) -> tuple[int, str, str]:
    extra: dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    try:
        proc = await asyncio.create_subprocess_exec(
            "git", *args, cwd=cwd,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, **extra,
        )
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode or 0, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")
    except (OSError, asyncio.TimeoutError) as e:
        return 1, "", str(e)


class IsolatedWorktree:
    """Async context manager that creates and cleans up a detached git worktree."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.path: Path | None = None
        self._tmp_parent: Path | None = None

    async def __aenter__(self) -> Path:
        code, top, err = await _run_git(["rev-parse", "--show-toplevel"], self.repo_root)
        if code != 0 or not top.strip():
            raise RuntimeError(f"Worktree isolation requires a git repository ({err.strip() or 'not a git repo'}).")
        self._tmp_parent = Path(tempfile.mkdtemp(prefix="anixcode-wt-"))
        wt_path = self._tmp_parent / "work"
        code, _out, err = await _run_git(["worktree", "add", "--detach", str(wt_path), "HEAD"], self.repo_root)
        if code != 0:
            shutil.rmtree(self._tmp_parent, ignore_errors=True)
            raise RuntimeError(f"Could not create git worktree: {err.strip()}")
        self.path = wt_path.resolve()
        return self.path

    async def collect_diff(self) -> tuple[str, int, int, list[str]]:
        """Return (unified_diff, added_lines, removed_lines, changed_files) from this worktree."""
        if self.path is None:
            return "", 0, 0, []
        # Stage all changes (including new untracked files) in the disposable worktree so `git diff --cached` captures everything
        await _run_git(["add", "-A"], self.path)
        _c, diff_text, _e = await _run_git(["diff", "--cached", "HEAD"], self.path)
        _c2, names_text, _e2 = await _run_git(["diff", "--cached", "--name-only", "HEAD"], self.path)
        files = [ln.strip() for ln in names_text.splitlines() if ln.strip()]
        added = sum(1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        removed = sum(1 for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        return truncate(diff_text, limit=25_000), added, removed, files

    async def __aexit__(self, *_exc: object) -> None:
        if self.path is not None:
            await _run_git(["worktree", "remove", "--force", str(self.path)], self.repo_root)
            self.path = None
        if self._tmp_parent is not None:
            shutil.rmtree(self._tmp_parent, ignore_errors=True)
            self._tmp_parent = None
