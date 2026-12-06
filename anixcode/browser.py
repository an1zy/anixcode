"""Built-in headless browser engine for ANIX Code.

Runs completely inside ANIX Code without ever popping up an external browser window:
1. Primary engine: Playwright Chromium in strict headless=True mode (full JS, DOM, clicks, forms, console, screenshots).
2. Zero-dependency fallback: httpx + HTML-to-Markdown reader with cookie jar, history, and link navigation.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .tools.web import html_to_readable


@dataclass
class BrowserPage:
    url: str = ""
    title: str = ""
    status: int = 0
    engine: Literal["playwright", "http"] = "http"
    text: str = ""
    links: list[tuple[str, str]] = field(default_factory=list)
    elements: list[str] = field(default_factory=list)
    console: list[str] = field(default_factory=list)
    screenshot: bytes | None = None

    def summary(self, max_chars: int = 14_000) -> str:
        lines = [f"URL: {self.url}", f"Engine: {self.engine}"]
        if self.status:
            lines.append(f"Status: {self.status}")
        if self.title:
            lines.append(f"Title: {self.title}")
        if self.console:
            errs = [c for c in self.console if c.startswith(("[error]", "[pageerror]"))]
            if errs:
                lines.append("Console errors:\n" + "\n".join(f"  {e}" for e in errs[-10:]))
        body = self.text.strip()
        if len(body) > max_chars:
            body = body[:max_chars] + "\n… [truncated]"
        lines.append("\n" + (body or "(empty page)"))
        if self.elements:
            lines.append("\nInteractive elements:\n" + "\n".join(f"  {el}" for el in self.elements[:25]))
        if self.links:
            link_rows = "\n".join(f"  [{i}] {lbl} -> {href}" for i, (lbl, href) in enumerate(self.links[:25], 1))
            lines.append("\nLinks:\n" + link_rows)
        return "\n".join(lines)


class BrowserError(Exception):
    """Expected browser failure shown cleanly to the user or model."""


def render_png_preview(png_bytes: bytes, max_width: int = 68, max_height: int = 20):
    """Render a PNG screenshot as a compact true-color Rich half-block preview (needs Pillow, optional)."""
    try:
        import io
        from PIL import Image
        from rich.style import Style
        from rich.text import Text
    except Exception:
        return None
    try:
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    except Exception:
        return None
    w, h = img.size
    if w <= 0 or h <= 0:
        return None
    # Each terminal cell holds 2 vertical pixels via '▀' (fg=top, bg=bottom)
    target_w = min(max_width, w)
    target_h = max(2, int(round(h * (target_w / w))))
    max_px_h = max_height * 2
    if target_h > max_px_h:
        target_h = max_px_h
        target_w = max(2, int(round(w * (target_h / h))))
    if target_h % 2 == 1:
        target_h += 1
    img = img.resize((target_w, target_h))
    px = img.load()
    out = Text()
    for y in range(0, target_h, 2):
        for x in range(target_w):
            r1, g1, b1 = px[x, y]
            r2, g2, b2 = px[x, y + 1]
            out.append("▀", style=Style(color=f"#{r1:02x}{g1:02x}{b1:02x}", bgcolor=f"#{r2:02x}{g2:02x}{b2:02x}"))
        if y + 2 < target_h:
            out.append("\n")
    return out


def playwright_available() -> bool:
    try:
        import playwright.async_api  # noqa: F401
        return True
    except ImportError:
        return False


class HeadlessBrowser:
    """Self-contained headless browser session (Playwright headless Chromium with httpx fallback)."""

    def __init__(self, on_update: Callable[[BrowserPage], None] | None = None, prefer_playwright: bool = True) -> None:
        self.on_update = on_update
        self._prefer_playwright = prefer_playwright
        self.page_state = BrowserPage()
        self._history: list[str] = []
        self._console: list[str] = []
        self._lock = asyncio.Lock()
        # Playwright objects (lazy)
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._pw_failed = False
        # HTTP fallback client (lazy)
        self._http: Any = None

    @property
    def engine(self) -> Literal["playwright", "http"]:
        return "playwright" if self._page is not None else "http"

    async def _ensure_playwright(self) -> bool:
        if self._page is not None:
            return True
        if not self._prefer_playwright or self._pw_failed:
            return False
        try:
            from playwright.async_api import async_playwright
        except ImportError:
            self._pw_failed = True
            return False
        try:
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True)
            self._context = await self._browser.new_context(viewport={"width": 1280, "height": 800})
            self._page = await self._context.new_page()
            self._page.on("console", lambda msg: self._push_console(f"[{msg.type}] {msg.text}"))
            self._page.on("pageerror", lambda err: self._push_console(f"[pageerror] {err}"))
            return True
        except Exception:
            await self._close_playwright()
            self._pw_failed = True
            return False

    def _push_console(self, entry: str) -> None:
        self._console.append(entry[:400])
        if len(self._console) > 100:
            self._console = self._console[-100:]

    async def _ensure_http(self):
        if self._http is None:
            import httpx
            self._http = httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(connect=10.0, read=25.0, write=10.0, pool=10.0),
                headers={"User-Agent": "anixcode/0.11 (embedded headless browser)"},
            )
        return self._http

    def _notify(self) -> BrowserPage:
        if self.on_update is not None:
            try:
                self.on_update(self.page_state)
            except Exception:
                pass
        return self.page_state

    async def _snapshot_playwright(self, status: int = 200, take_screenshot: bool = True) -> BrowserPage:
        page = self._page
        assert page is not None
        url = page.url
        try:
            title = await page.title()
        except Exception:
            title = ""
        try:
            html_body = await page.content()
        except Exception:
            html_body = ""
        _, readable, links = html_to_readable(html_body, url)
        # Also pull visible innerText if readable HTML is sparse (SPAs / Shadow DOM)
        try:
            inner = await page.evaluate("() => (document.body && document.body.innerText) ? document.body.innerText : ''")
        except Exception:
            inner = ""
        if len(inner.strip()) > len(readable.strip()) * 1.4 and len(readable.strip()) < 200:
            readable = inner.strip()
        try:
            elements = await page.evaluate("""() => {
                const els = Array.from(document.querySelectorAll('a,button,input,textarea,select,[role="button"]'));
                return els.slice(0, 30).map(el => {
                    const tag = el.tagName.toLowerCase();
                    const id = el.id ? '#' + el.id : '';
                    const name = el.getAttribute('name') ? `[name="${el.getAttribute('name')}"]` : '';
                    const txt = (el.innerText || el.getAttribute('placeholder') || el.getAttribute('aria-label') || '').trim().slice(0, 50);
                    return `<${tag}${id}${name}> ${txt}`.trim();
                }).filter(Boolean);
            }""")
        except Exception:
            elements = []
        shot: bytes | None = None
        if take_screenshot:
            try:
                shot = await page.screenshot(type="png")
            except Exception:
                shot = None
        self.page_state = BrowserPage(
            url=url, title=title, status=status, engine="playwright",
            text=readable, links=links, elements=list(elements or []),
            console=list(self._console), screenshot=shot,
        )
        return self._notify()

    async def open(self, url: str) -> BrowserPage:
        async with self._lock:
            target = url.strip()
            if not target:
                raise BrowserError("URL is required.")
            if not target.startswith(("http://", "https://", "file://", "about:")):
                target = "http://" + target if target.startswith(("localhost", "127.0.0.1")) else "https://" + target
            if self.page_state.url and self.page_state.url != target:
                self._history.append(self.page_state.url)

            if await self._ensure_playwright():
                self._console.clear()
                try:
                    resp = await self._page.goto(target, wait_until="domcontentloaded", timeout=25_000)
                    try:
                        await self._page.wait_for_load_state("networkidle", timeout=4_000)
                    except Exception:
                        pass
                except Exception as e:
                    raise BrowserError(f"Failed to open {target}: {e}") from None
                status = resp.status if resp is not None else 0
                return await self._snapshot_playwright(status=status)

            # Fallback: httpx + HTML reader
            client = await self._ensure_http()
            try:
                r = await client.get(target)
            except Exception as e:
                raise BrowserError(f"Failed to fetch {target}: {e}") from None
            final_url = str(r.url)
            ctype = (r.headers.get("content-type") or "").lower()
            if "html" in ctype or r.text.lstrip()[:20].lower().startswith(("<!doctype", "<html")):
                title, readable, links = html_to_readable(r.text, final_url)
            else:
                title, readable, links = final_url, r.text, []
            self.page_state = BrowserPage(
                url=final_url, title=title, status=r.status_code, engine="http",
                text=readable, links=links, elements=[], console=[], screenshot=None,
            )
            return self._notify()

    async def click(self, target: str) -> BrowserPage:
        async with self._lock:
            target = target.strip()
            if not target:
                raise BrowserError("Selector, text, or link index is required.")
            if self._page is not None:
                try:
                    # Link index shortcut like "1" or "#1"
                    if target.lstrip("#").isdigit():
                        idx = int(target.lstrip("#")) - 1
                        if 0 <= idx < len(self.page_state.links):
                            href = self.page_state.links[idx][1]
                            resp = await self._page.goto(href, wait_until="domcontentloaded", timeout=25_000)
                            return await self._snapshot_playwright(status=resp.status if resp else 200)
                    loc = self._page.locator(target).first
                    if await loc.count() > 0:
                        await loc.click(timeout=8_000)
                    else:
                        await self._page.get_by_text(target, exact=False).first.click(timeout=8_000)
                    try:
                        await self._page.wait_for_load_state("networkidle", timeout=3_000)
                    except Exception:
                        pass
                    return await self._snapshot_playwright()
                except Exception as e:
                    raise BrowserError(f"Click failed on '{target}': {e}") from None

            # HTTP mode: follow link by number or matching label
            href = None
            if target.lstrip("#").isdigit():
                idx = int(target.lstrip("#")) - 1
                if 0 <= idx < len(self.page_state.links):
                    href = self.page_state.links[idx][1]
            else:
                low = target.lower()
                for lbl, link in self.page_state.links:
                    if low in lbl.lower() or low in link.lower():
                        href = link
                        break
            if not href:
                raise BrowserError(
                    f"Link '{target}' not found in HTTP mode. Pass a link number (e.g. '1') or install playwright "
                    "for full JS clicking (`pip install playwright && playwright install chromium`)."
                )
        return await self.open(href)

    async def type_text(self, selector: str, text: str, submit: bool = False) -> BrowserPage:
        async with self._lock:
            if self._page is None:
                raise BrowserError("Typing into inputs requires Playwright headless Chromium (`pip install playwright`).")
            try:
                loc = self._page.locator(selector).first
                await loc.fill(text, timeout=8_000)
                if submit:
                    await loc.press("Enter")
                    try:
                        await self._page.wait_for_load_state("networkidle", timeout=3_000)
                    except Exception:
                        pass
                return await self._snapshot_playwright()
            except Exception as e:
                raise BrowserError(f"Type failed on '{selector}': {e}") from None

    async def scroll(self, direction: str = "down", amount: int = 600) -> BrowserPage:
        async with self._lock:
            if self._page is None:
                return self.page_state
            delta = -abs(amount) if direction.lower() == "up" else abs(amount)
            try:
                await self._page.evaluate(f"window.scrollBy(0, {delta})")
                return await self._snapshot_playwright()
            except Exception as e:
                raise BrowserError(f"Scroll failed: {e}") from None

    async def back(self) -> BrowserPage:
        if self._page is not None:
            async with self._lock:
                try:
                    await self._page.go_back(wait_until="domcontentloaded", timeout=15_000)
                    return await self._snapshot_playwright()
                except Exception as e:
                    raise BrowserError(f"Back navigation failed: {e}") from None
        if not self._history:
            raise BrowserError("No previous page in history.")
        prev = self._history.pop()
        return await self.open(prev)

    async def reload(self) -> BrowserPage:
        if not self.page_state.url:
            raise BrowserError("No page is open yet.")
        if self._page is not None:
            async with self._lock:
                try:
                    resp = await self._page.reload(wait_until="domcontentloaded", timeout=20_000)
                    return await self._snapshot_playwright(status=resp.status if resp else 200)
                except Exception as e:
                    raise BrowserError(f"Reload failed: {e}") from None
        return await self.open(self.page_state.url)

    async def eval_js(self, script: str) -> str:
        async with self._lock:
            if self._page is None:
                raise BrowserError("JavaScript evaluation requires Playwright (`pip install playwright`).")
            try:
                val = await self._page.evaluate(script)
            except Exception as e:
                raise BrowserError(f"JS evaluation error: {e}") from None
            try:
                return json.dumps(val, ensure_ascii=False, indent=2)
            except TypeError:
                return str(val)

    async def console_logs(self) -> list[str]:
        return list(self._console)

    async def screenshot(self) -> bytes:
        async with self._lock:
            if self._page is None:
                raise BrowserError("Screenshots require Playwright headless Chromium (`pip install playwright`).")
            try:
                shot = await self._page.screenshot(type="png")
            except Exception as e:
                raise BrowserError(f"Screenshot failed: {e}") from None
            self.page_state.screenshot = shot
            self._notify()
            return shot

    async def _close_playwright(self) -> None:
        for obj, meth in ((self._page, "close"), (self._context, "close"),
                          (self._browser, "close"), (self._pw, "stop")):
            if obj is not None:
                try:
                    await getattr(obj, meth)()
                except Exception:
                    pass
        self._page = self._context = self._browser = self._pw = None

    async def close(self) -> None:
        async with self._lock:
            await self._close_playwright()
            if self._http is not None:
                try:
                    await self._http.aclose()
                except Exception:
                    pass
                self._http = None
            self.page_state = BrowserPage()
            self._console.clear()
            self._history.clear()
