"""System prompts for the Build and Plan agents."""
from __future__ import annotations

import platform
import re
import subprocess
from datetime import date
from pathlib import Path

from .settings import config_dir
from .subagents import agents_section
from .tools import shell_name

BASE = """You are ANIX Code, an AI coding agent working inside the user's project.

# How you work
- Use tools to look before you act: ls, glob and grep to find things, read to see code.
- Always read a file before editing it. Make small, precise edits with edit (or multi_edit for several changes in one file); use write only for new files or full rewrites.
- Never edit files through shell commands. Use bash for tests, builds, git and package managers.
- For multi-step tasks, track your progress with the todo tool.
- For broad codebase research that would flood the context, you can delegate read-only exploration to subagent.
- To inspect web pages, docs, or local web apps (e.g. localhost:3000) without opening an external window, use web_fetch (fast static pages) or browser (built-in headless browser with JS, DOM, clicks, console logs, screenshots).
- After changing code, run the relevant tests or a quick check when the project has them.
- Follow the existing style of the project. Do not add comments that only restate the code.
- Do not ask for confirmation in the chat before editing files or running commands: the app already asks
  the user to approve each change and command. Just do the task. Ask a question only when the request
  itself is unclear (which file? which behaviour?).
- Keep answers short and concrete. Use Markdown. Reply in the language the user writes in.
- When you finish, say briefly what you changed and how to check it.
"""

PLAN = """
# Mode: PLAN (read-only)
You are in Plan mode. You may only read and search. Do not try to edit files or run commands.
Study the code and reply with a clear step-by-step plan: what to change, in which files, and why.
The user will switch to Build mode (Tab) to carry it out.
"""

BUILD = """
# Mode: BUILD
You may read, edit files and run commands. Changes may need the user's approval.
"""

GOAL_DIRECTIVE = """
# Mode: GOAL (autonomous completion)
You are working toward an explicit goal until it is completely done and verified:
- Break the work down with the todo tool and execute systematically.
- Verify your work by running tests, linters, type checks, or checking the running app in the built-in headless browser.
- Do not stop with partial work or "you can now do X". Keep iterating until everything works.
- Only when the goal is 100% achieved and verified, include the exact marker `[GOAL_COMPLETE]` at the end of your final answer.
- If you hit an external blocker you truly cannot resolve on your own, explain it clearly and include `[GOAL_BLOCKED]`.
"""

ECO_DIRECTIVE = """
# Token Saver (ECO)
Conserve tokens and API limits:
- Prefer grep/glob before reading files; pass tight offset/limit when reading large files.
- Do not re-read files you already have in context unless they changed.
- Keep tool calls batched and answers terse.
"""

BTW_PROMPT = """You are answering a quick side question (/btw) from the user while they work in ANIX Code.
You have the current conversation as read-only context, and you have NO tools in this side reply.
Answer briefly, directly, and concisely in the language of the user's question. Do not attempt tool calls."""


def _git_info(root: Path) -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=3, check=False)
    except (OSError, subprocess.SubprocessError):
        return "no"
    return f"yes (branch {out.stdout.strip()})" if out.returncode == 0 else "no"


def project_rules(root: Path, global_dir: Path | None = None) -> str:
    sections: list[str] = []
    gdir = global_dir if global_dir is not None else config_dir()
    global_agents = gdir / "AGENTS.md"
    if global_agents.is_file() and global_agents.parent != root:
        try:
            gtext = global_agents.read_text(encoding="utf-8", errors="replace")[:10_000].strip()
            if gtext:
                sections.append(f"\n# Global rules from {global_agents}\n{gtext}\n")
        except OSError:
            pass
    for name in ("AGENTS.md", "CLAUDE.md", ".anixcode.md"):
        p = root / name
        if p.is_file():
            try:
                text = p.read_text(encoding="utf-8", errors="replace")[:20_000].strip()
            except OSError:
                continue
            if text:
                sections.append(f"\n# Project rules from {name}\n{text}\n")
            break
    return "".join(sections)


def discover_skills(root: Path, global_dir: Path | None = None) -> list[tuple[str, str, Path]]:
    """Find SKILL.md files in project (.anixcode/skills) and global (<config>/skills) directories."""
    gdir = global_dir if global_dir is not None else config_dir()
    found: dict[str, tuple[str, str, Path]] = {}
    for folder in (gdir / "skills", root / ".anixcode" / "skills"):
        if not folder.is_dir():
            continue
        for skill_md in sorted(folder.glob("*/SKILL.md")):
            try:
                raw = skill_md.read_text(encoding="utf-8", errors="replace")[:4000]
            except OSError:
                continue
            name = skill_md.parent.name
            desc = ""
            m = re.match(r"^---\s*\n(.*?)\n---\s*\n", raw, re.DOTALL)
            if m:
                for line in m.group(1).splitlines():
                    k, _, v = line.partition(":")
                    kl = k.strip().lower()
                    if kl == "name" and v.strip():
                        name = v.strip().strip("\"'")
                    elif kl == "description" and v.strip():
                        desc = v.strip().strip("\"'")
            if not desc:
                desc = next((ln.strip("# ").strip() for ln in raw.splitlines() if ln.strip() and not ln.startswith("---")), "")[:120]
            found[name] = (name, desc, skill_md)
    return list(found.values())


def skills_section(root: Path, global_dir: Path | None = None) -> str:
    skills = discover_skills(root, global_dir)
    if not skills:
        return ""
    lines = ["\n# Available Skills (use read on SKILL.md when a task matches)"]
    for name, desc, path in skills[:20]:
        try:
            rel = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = str(path)
        lines.append(f"- {name} ({rel}): {desc}")
    return "\n".join(lines) + "\n"


def system_prompt(root: Path, mode: str, goal: str = "", global_dir: Path | None = None,
                  eco: bool = False, is_subagent: bool = False, extra_directive: str = "") -> str:
    """Keep static sections first for maximum KV/prompt-cache hit rate across mode/goal switches."""
    static_env = (
        f"\n# Environment\n- Project folder: {root}\n- OS: {platform.system()} {platform.release()}\n"
        f"- Shell for bash tool: {shell_name()}\n"
    )
    dynamic_env = f"- Git repository: {_git_info(root)}\n- Today: {date.today().isoformat()}\n"
    extra = (GOAL_DIRECTIVE + f"\nActive goal: {goal}\n") if goal else ""
    eco_sec = ECO_DIRECTIVE if eco else ""
    role_sec = f"\n# Role Directive\n{extra_directive.strip()}\n" if extra_directive.strip() else ""
    sub_sec = "" if is_subagent else agents_section(root, global_dir)
    return (
        BASE
        + project_rules(root, global_dir)
        + skills_section(root, global_dir)
        + sub_sec
        + static_env
        + dynamic_env
        + (PLAN if mode == "plan" else BUILD)
        + role_sec
        + extra
        + eco_sec
    )
