"""todo: structured task checklist tracked in the session and shown live in the TUI."""
from __future__ import annotations

from typing import Any

from ..i18n import tr
from .base import Tool, ToolContext, ToolError, ToolResult

_STATUSES = ("pending", "in_progress", "done")
_MARKS = {"pending": "○", "in_progress": "◐", "done": "✓"}


class TodoTool(Tool):
    name = "todo"
    kind = "read"
    description = (
        "Maintain a short task checklist for multi-step work. Pass the full updated list of items "
        "(id, content, status: pending | in_progress | done). Keep at most one item in_progress."
    )
    parameters = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "description": "Full updated checklist",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "content": {"type": "string"},
                        "status": {"type": "string", "enum": list(_STATUSES)},
                    },
                    "required": ["content", "status"],
                },
            }
        },
        "required": ["items"],
    }

    def title(self, args: dict[str, Any]) -> str:
        items = args.get("items")
        if isinstance(items, list):
            done = sum(1 for x in items if isinstance(x, dict) and x.get("status") == "done")
            return f"todo {done}/{len(items)}"
        return "todo"

    def run_sync(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw = args.get("items")
        if not isinstance(raw, list):
            raise ToolError("Parameter 'items' must be a list.")
        cleaned: list[dict[str, str]] = []
        for idx, item in enumerate(raw, 1):
            if not isinstance(item, dict):
                raise ToolError(f"Item #{idx} must be an object.")
            content = str(item.get("content") or "").strip()
            if not content:
                continue
            status = str(item.get("status") or "pending").strip().lower()
            if status not in _STATUSES:
                status = "pending"
            cleaned.append({
                "id": str(item.get("id") or idx),
                "content": content,
                "status": status,
            })
        ctx.todos = cleaned
        if ctx.on_todos is not None:
            ctx.on_todos(cleaned)
        done = sum(1 for x in cleaned if x["status"] == "done")
        lines = [f"{_MARKS[x['status']]} {x['content']}" for x in cleaned] or ["(empty checklist)"]
        return ToolResult("\n".join(lines), title=tr("{0}/{1} готово", done, len(cleaned)))
