"""web_fetch: fast zero-dependency HTTP page reader with HTML-to-text/markdown extraction."""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

from ..i18n import tr
from .base import Tool, ToolContext, ToolError, ToolResult, require, truncate

_SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "template"})
_BLOCK_TAGS = frozenset({
    "p", "div", "section", "article", "main", "header", "footer", "aside", "nav",
    "li", "tr", "blockquote", "pre", "br", "hr", "h1", "h2", "h3", "h4", "h5", "h6",
})


class _ReadableHTMLParser(HTMLParser):
    """Minimal HTML -> readable text/markdown extractor with link & title collection."""

    def __init__(self, base_url: str = "") -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.title = ""
        self.links: list[tuple[str, str]] = []
        self._skip_depth = 0
        self._in_title = False
        self._in_pre = False
        self._link_href: str | None = None
        self._link_text: list[str] = []
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        if t in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = True
        elif t == "pre":
            self._in_pre = True
            self._chunks.append("\n```\n")
        elif t == "code" and not self._in_pre:
            self._chunks.append("`")
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self._chunks.append(f"\n\n{'#' * level} ")
        elif t == "li":
            self._chunks.append("\n- ")
        elif t == "br":
            self._chunks.append("\n")
        elif t == "hr":
            self._chunks.append("\n---\n")
        elif t in _BLOCK_TAGS:
            self._chunks.append("\n")
        elif t == "a":
            href = attr.get("href", "").strip()
            if href and not href.startswith(("javascript:", "#")):
                self._link_href = urljoin(self.base_url, href) if self.base_url else href
                self._link_text = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if t == "title":
            self._in_title = False
        elif t == "pre":
            self._in_pre = False
            self._chunks.append("\n```\n")
        elif t == "code" and not self._in_pre:
            self._chunks.append("`")
        elif t == "a" and self._link_href is not None:
            label = " ".join("".join(self._link_text).split())
            if label and len(self.links) < 60:
                self.links.append((label[:80], self._link_href))
            self._link_href = None
            self._link_text = []
        elif t in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._in_title:
            self.title += data
            return
        if self._link_href is not None:
            self._link_text.append(data)
        if self._in_pre:
            self._chunks.append(data)
        else:
            cleaned = re.sub(r"[ \t\r\n]+", " ", data)
            if cleaned.strip() or (self._chunks and not self._chunks[-1].endswith((" ", "\n"))):
                self._chunks.append(cleaned)

    def text(self) -> str:
        raw = html.unescape("".join(self._chunks))
        lines = [ln.rstrip() for ln in raw.splitlines()]
        out: list[str] = []
        blank = 0
        for ln in lines:
            if not ln.strip():
                blank += 1
                if blank <= 1:
                    out.append("")
            else:
                blank = 0
                out.append(ln)
        return "\n".join(out).strip()


def html_to_readable(body: str, base_url: str = "") -> tuple[str, str, list[tuple[str, str]]]:
    """Return (title, readable_markdown_text, links) from an HTML document."""
    parser = _ReadableHTMLParser(base_url)
    parser.feed(body)
    parser.close()
    return " ".join(parser.title.split()), parser.text(), parser.links


class WebFetchTool(Tool):
    name = "web_fetch"
    kind = "read"
    description = (
        "Fetch a web page or API endpoint over HTTP(S) and return readable Markdown/text. "
        "Fast and lightweight for docs and static pages; for interactive or JS-rendered apps use browser."
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "HTTP or HTTPS URL to fetch"},
            "max_chars": {"type": "integer", "description": "Max output characters (default 20000)"},
        },
        "required": ["url"],
    }

    def title(self, args: dict[str, Any]) -> str:
        url = str(args.get("url", ""))
        return f"web_fetch {url[:80]}"

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        import httpx

        url = require(args, "url").strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        limit = max(1000, min(int(args.get("max_chars") or 20_000), 60_000))
        try:
            async with httpx.AsyncClient(
                follow_redirects=True,
                timeout=httpx.Timeout(connect=10.0, read=25.0, write=10.0, pool=10.0),
                headers={"User-Agent": "anixcode/0.11 (terminal coding agent)"},
            ) as client:
                r = await client.get(url)
        except httpx.HTTPError as e:
            raise ToolError(f"Could not fetch {url}: {e}") from None

        ctype = (r.headers.get("content-type") or "").lower()
        final_url = str(r.url)
        if "html" in ctype or r.text.lstrip()[:20].lower().startswith(("<!doctype", "<html")):
            title, body, links = html_to_readable(r.text, final_url)
            header = f"URL: {final_url}\nStatus: {r.status_code}"
            if title:
                header += f"\nTitle: {title}"
            text = f"{header}\n\n{body}"
            if links:
                link_lines = "\n".join(f"- [{lbl}]({href})" for lbl, href in links[:20])
                text += f"\n\nLinks:\n{link_lines}"
        else:
            text = f"URL: {final_url}\nStatus: {r.status_code}\nContent-Type: {ctype}\n\n{r.text}"

        return ToolResult(truncate(text, limit=limit), title=tr("HTTP {0}", r.status_code), error=r.status_code >= 400)
