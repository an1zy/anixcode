"""browser: built-in headless browser tool that runs inside ANIX Code without popping up a window."""
from __future__ import annotations

from typing import Any

from ..browser import BrowserError, HeadlessBrowser
from ..i18n import tr
from .base import Tool, ToolContext, ToolError, ToolResult, truncate


class BrowserTool(Tool):
    name = "browser"
    kind = "read"
    description = (
        "Operate ANIX Code's built-in headless browser (never opens a visible OS window; renders inside the app). "
        "Actions: open (url), click (target: CSS selector, link text, or link number), type (selector, text, submit?), "
        "scroll (direction: down|up), back, reload, eval (script), console, screenshot (save_path?), close."
    )
    parameters = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["open", "click", "type", "scroll", "back", "reload", "eval", "console", "screenshot", "close"],
                "description": "Browser action to perform",
            },
            "url": {"type": "string", "description": "URL for action='open'"},
            "target": {"type": "string", "description": "CSS selector, text, or link number for action='click'"},
            "selector": {"type": "string", "description": "CSS selector for action='type'"},
            "text": {"type": "string", "description": "Text to fill for action='type'"},
            "submit": {"type": "boolean", "description": "Press Enter after typing (default false)"},
            "direction": {"type": "string", "enum": ["down", "up"], "description": "Scroll direction"},
            "script": {"type": "string", "description": "JavaScript expression/function for action='eval'"},
            "save_path": {"type": "string", "description": "Optional relative path to save PNG screenshot"},
        },
        "required": ["action"],
    }

    def title(self, args: dict[str, Any]) -> str:
        act = str(args.get("action") or "open")
        detail = args.get("url") or args.get("target") or args.get("selector") or args.get("save_path") or ""
        label = f"browser {act}" + (f" {detail}" if detail else "")
        return label[:90]

    @staticmethod
    def _ensure(ctx: ToolContext) -> HeadlessBrowser:
        if ctx.browser is None:
            ctx.browser = HeadlessBrowser()
        return ctx.browser

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        action = str(args.get("action") or "").strip().lower()
        browser = self._ensure(ctx)
        try:
            if action == "open":
                url = str(args.get("url") or "").strip()
                if not url:
                    raise ToolError("Parameter 'url' is required for action='open'.")
                page = await browser.open(url)
                return ToolResult(truncate(page.summary()), title=tr("{0} · {1}", page.engine, page.title[:40] or page.url[:40]))
            if action == "click":
                target = str(args.get("target") or args.get("selector") or "").strip()
                if not target:
                    raise ToolError("Parameter 'target' is required for action='click'.")
                page = await browser.click(target)
                return ToolResult(truncate(page.summary()), title=page.title[:40] or page.url[:40])
            if action == "type":
                selector = str(args.get("selector") or args.get("target") or "").strip()
                text = str(args.get("text") or "")
                if not selector:
                    raise ToolError("Parameter 'selector' is required for action='type'.")
                page = await browser.type_text(selector, text, submit=bool(args.get("submit")))
                return ToolResult(truncate(page.summary()), title=page.title[:40] or page.url[:40])
            if action == "scroll":
                page = await browser.scroll(str(args.get("direction") or "down"))
                return ToolResult(truncate(page.summary()), title=page.title[:40] or page.url[:40])
            if action == "back":
                page = await browser.back()
                return ToolResult(truncate(page.summary()), title=page.title[:40] or page.url[:40])
            if action == "reload":
                page = await browser.reload()
                return ToolResult(truncate(page.summary()), title=page.title[:40] or page.url[:40])
            if action == "eval":
                script = str(args.get("script") or "").strip()
                if not script:
                    raise ToolError("Parameter 'script' is required for action='eval'.")
                out = await browser.eval_js(script)
                return ToolResult(truncate(out), title="js")
            if action == "console":
                logs = await browser.console_logs()
                body = "\n".join(logs) if logs else "(no console logs)"
                return ToolResult(truncate(body), title=tr("{0} записей", len(logs)))
            if action == "screenshot":
                png = await browser.screenshot()
                save_raw = str(args.get("save_path") or "").strip()
                if save_raw:
                    dest = ctx.resolve(save_raw)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(png)
                    return ToolResult(f"Saved headless browser screenshot ({len(png)} bytes) to {ctx.rel(dest)}.",
                                      title=ctx.rel(dest))
                return ToolResult(f"Captured headless browser screenshot ({len(png)} bytes) for {browser.page_state.url}. "
                                  "User can view it inside the app with /browser.",
                                  title=f"{len(png) // 1024} KB")
            if action == "close":
                await browser.close()
                return ToolResult("Headless browser closed.", title=tr("закрыт"))
            raise ToolError(f"Unknown browser action '{action}'.")
        except BrowserError as e:
            raise ToolError(str(e)) from None
