"""Image attachments: loading files, pasted/dropped paths, clipboard capture, and OpenAI content parts."""
from __future__ import annotations

import base64
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from .i18n import tr

IMAGE_MIMES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
IMAGE_EXTS = frozenset(IMAGE_MIMES)
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB per image
MAX_IMAGES_PER_MESSAGE = 10
IMAGE_TOKEN_ESTIMATE = 1200  # rough vision token cost so base64 never blows up context estimation


class ImageError(Exception):
    """Readable error when an image cannot be loaded or attached."""


@dataclass(frozen=True)
class ImageAttachment:
    name: str
    mime: str
    data_b64: str
    size: int
    path: str = ""

    def to_part(self) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": f"data:{self.mime};base64,{self.data_b64}"}}

    def label(self) -> str:
        return f"{self.name} ({format_size(self.size)})"


def format_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{max(1, round(size / 1024))} KB"
    return f"{size} B"


def is_image_path(path: Path | str) -> bool:
    return Path(path).suffix.lower() in IMAGE_EXTS


def sniff_mime(data: bytes, fallback: str = "") -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return fallback


def from_bytes(data: bytes, name: str = "clipboard.png", mime: str = "", path: str = "") -> ImageAttachment:
    if not data:
        raise ImageError(tr("Изображение пустое: {0}", name))
    if len(data) > MAX_IMAGE_BYTES:
        raise ImageError(tr("Изображение слишком большое ({0}, максимум 20 МБ): {1}", format_size(len(data)), name))
    detected = sniff_mime(data, mime or IMAGE_MIMES.get(Path(name).suffix.lower(), ""))
    if not detected:
        raise ImageError(tr("Неподдерживаемый формат изображения: {0} (нужен PNG, JPG, WEBP или GIF)", name))
    encoded = base64.b64encode(data).decode("ascii")
    return ImageAttachment(name=name, mime=detected, data_b64=encoded, size=len(data), path=path)


def load_image(path: Path) -> ImageAttachment:
    p = path.expanduser()
    if not p.exists():
        raise ImageError(tr("Файл не найден: {0}", p))
    if not p.is_file():
        raise ImageError(tr("Это не файл: {0}", p))
    try:
        size = p.stat().st_size
    except OSError as e:
        raise ImageError(tr("Не удалось прочитать {0}: {1}", p.name, e)) from e
    if size > MAX_IMAGE_BYTES:
        raise ImageError(tr("Изображение слишком большое ({0}, максимум 20 МБ): {1}", format_size(size), p.name))
    try:
        data = p.read_bytes()
    except OSError as e:
        raise ImageError(tr("Не удалось прочитать {0}: {1}", p.name, e)) from e
    return from_bytes(data, name=p.name, mime=IMAGE_MIMES.get(p.suffix.lower(), ""), path=str(p.resolve()))


def _clean_candidate(token: str) -> Path | None:
    s = token.strip()
    if not s:
        return None
    if s.startswith("& "):  # PowerShell drag-and-drop prefix: & 'C:\path\img.png'
        s = s[2:].strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1]
    if s.lower().startswith("file://"):
        parsed = urlparse(s)
        path_str = unquote(parsed.path)
        if sys.platform == "win32" and re.match(r"^/[A-Za-z]:", path_str):
            path_str = path_str[1:]
        s = path_str
    elif os.sep == "/":
        s = s.replace("\\ ", " ")
    if not s or not is_image_path(s):
        return None
    try:
        p = Path(s).expanduser()
        return p.resolve() if p.is_file() else None
    except OSError:
        return None


def _split_candidates(text: str) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []
    # First try the whole string (handles unquoted Windows paths with spaces like C:\My Folder\pic.png)
    if _clean_candidate(stripped) is not None:
        return [stripped]
    # Next try line-by-line (Explorer multi-file copy / terminal multi-line drop)
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) > 1 and all(_clean_candidate(ln) is not None for ln in lines):
        return lines
    # Finally try shell-style tokenization (handles multiple quoted paths on one line)
    try:
        tokens = shlex.split(stripped, posix=(sys.platform != "win32"))
    except ValueError:
        return []
    # Drop standalone '&' inserted by PowerShell drag-and-drop
    return [t for t in tokens if t != "&"]


def extract_pasted_image_paths(text: str) -> list[Path] | None:
    """If pasted text consists solely of existing image file path(s), return them; else None."""
    tokens = _split_candidates(text)
    if not tokens:
        return None
    paths: list[Path] = []
    seen: set[Path] = set()
    for tok in tokens:
        p = _clean_candidate(tok)
        if p is None:
            return None
        if p not in seen:
            seen.add(p)
            paths.append(p)
    return paths or None


# -- OS clipboard capture (zero extra dependencies) -----------------------------------------
def _load_drop_files(lines: list[str]) -> list[ImageAttachment]:
    out: list[ImageAttachment] = []
    for ln in lines:
        if not ln.startswith("FILE:"):
            continue
        p = Path(ln[5:])
        if p.is_file() and is_image_path(p):
            out.append(load_image(p))
            if len(out) >= MAX_IMAGES_PER_MESSAGE:
                break
    return out


def _read_clipboard_windows() -> list[ImageAttachment]:
    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return []
    fd, tmp_name = tempfile.mkstemp(prefix="anixcode_clip_", suffix=".png")
    os.close(fd)
    tmp = Path(tmp_name)
    tmp.unlink(missing_ok=True)
    escaped = str(tmp).replace("'", "''")
    script = (
        "[Console]::OutputEncoding = [Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "$img = [Windows.Forms.Clipboard]::GetImage(); "
        f"if ($img) {{ $img.Save('{escaped}', [Drawing.Imaging.ImageFormat]::Png); Write-Output 'IMAGE' }} "
        "else { "
        "$files = [Windows.Forms.Clipboard]::GetFileDropList(); "
        "if ($files) { foreach ($f in $files) { Write-Output ('FILE:' + $f) } } "
        "}"
    )
    try:
        res = subprocess.run(
            [shell, "-NoProfile", "-NonInteractive", "-STA", "-Command", script],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0:
            return []
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if "IMAGE" in lines and tmp.is_file():
            return [from_bytes(tmp.read_bytes(), name="clipboard.png", mime="image/png")]
        return _load_drop_files(lines)
    except (OSError, subprocess.SubprocessError):
        return []
    finally:
        tmp.unlink(missing_ok=True)


def _read_clipboard_macos() -> list[ImageAttachment]:
    fd, tmp_name = tempfile.mkstemp(prefix="anixcode_clip_", suffix=".png")
    os.close(fd)
    tmp = Path(tmp_name)
    tmp.unlink(missing_ok=True)
    try:
        if pngpaste := shutil.which("pngpaste"):
            res = subprocess.run([pngpaste, str(tmp)], capture_output=True, timeout=5)
            if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
                return [from_bytes(tmp.read_bytes(), name="clipboard.png", mime="image/png")]
        osascript = shutil.which("osascript")
        if not osascript:
            return []
        escaped = str(tmp).replace('"', '\\"')
        script = (
            f'set outFile to POSIX file "{escaped}"\n'
            'try\n'
            '  set imgData to the clipboard as «class PNGf»\n'
            '  set fh to open for access outFile with write permission\n'
            '  write imgData to fh\n'
            '  close access fh\n'
            '  return "IMAGE"\n'
            'on error\n'
            '  try\n'
            '    set f to POSIX path of (the clipboard as «class furl»)\n'
            '    return "FILE:" & f\n'
            '  on error\n'
            '    return ""\n'
            '  end try\n'
            'end try'
        )
        res = subprocess.run([osascript, "-e", script], capture_output=True, text=True, timeout=8)
        out_str = res.stdout.strip()
        if out_str == "IMAGE" and tmp.is_file() and tmp.stat().st_size > 0:
            return [from_bytes(tmp.read_bytes(), name="clipboard.png", mime="image/png")]
        if out_str.startswith("FILE:"):
            p = Path(out_str[5:].strip())
            if p.is_file() and is_image_path(p):
                return [load_image(p)]
        return []
    except (OSError, subprocess.SubprocessError):
        return []
    finally:
        tmp.unlink(missing_ok=True)


def _read_linux_tool(list_cmd: list[str], fetch_cmd: list[str]) -> list[ImageAttachment]:
    candidates = (("image/png", "clipboard.png"), ("image/jpeg", "clipboard.jpg"), ("image/webp", "clipboard.webp"))
    types = subprocess.run(list_cmd, capture_output=True, text=True, timeout=4).stdout.splitlines()
    for mime, name in candidates:
        if mime not in types:
            continue
        cmd = [part.replace("{mime}", mime) for part in fetch_cmd]
        res = subprocess.run(cmd, capture_output=True, timeout=6)
        if res.returncode == 0 and res.stdout:
            return [from_bytes(res.stdout, name=name, mime=mime)]
    return []


def _read_clipboard_linux() -> list[ImageAttachment]:
    try:
        if os.environ.get("WAYLAND_DISPLAY") and (wl := shutil.which("wl-paste")):
            imgs = _read_linux_tool([wl, "--list-types"], [wl, "--type", "{mime}"])
            if imgs:
                return imgs
        if xclip := shutil.which("xclip"):
            return _read_linux_tool(
                [xclip, "-selection", "clipboard", "-t", "TARGETS", "-o"],
                [xclip, "-selection", "clipboard", "-t", "{mime}", "-o"],
            )
    except (OSError, subprocess.SubprocessError):
        return []
    return []


def read_clipboard_images() -> list[ImageAttachment]:
    """Read screenshot or copied image file(s) from the OS clipboard."""
    if sys.platform == "win32":
        return _read_clipboard_windows()
    if sys.platform == "darwin":
        return _read_clipboard_macos()
    return _read_clipboard_linux()


# -- Multimodal message content helpers -----------------------------------------------------
def content_text(content: Any) -> str:
    """Extract readable text from either a plain string or OpenAI multimodal content list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(p for p in parts if p)
    return str(content)


def content_image_count(content: Any) -> int:
    if not isinstance(content, list):
        return 0
    return sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")


def build_user_content(text: str, images: list[ImageAttachment]) -> str | list[dict[str, Any]]:
    """Keep plain strings for text-only turns; use OpenAI multimodal parts when images are attached."""
    if not images:
        return text
    parts: list[dict[str, Any]] = []
    if text:
        parts.append({"type": "text", "text": text})
    for img in images:
        parts.append(img.to_part())
    return parts
