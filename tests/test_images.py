import asyncio
import base64
from pathlib import Path

import pytest

from anixcode import commands, compaction
from anixcode.agent import Agent, Attached, Done
from anixcode.images import (
    IMAGE_TOKEN_ESTIMATE,
    ImageError,
    build_user_content,
    content_image_count,
    content_text,
    extract_pasted_image_paths,
    from_bytes,
    load_image,
)
from anixcode.llm import Completion, TextDelta, friendly_error
from anixcode.mentions import expand_image_mentions
from anixcode.settings import Settings
from anixcode.storage import Session, Store
from anixcode.tools import ToolContext

# Minimal valid 1x1 PNG bytes
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class FakeClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def stream_chat(self, model, messages, tools=None):
        self.calls.append([dict(m) for m in messages])
        item = self.script.pop(0)
        if item.text:
            yield TextDelta(item.text)
        yield item


def _run(agent, session, text, images=None):
    async def go():
        return [ev async for ev in agent.run(session, text, images=images)]

    return asyncio.run(go())


def test_load_image_and_validation(tmp_path):
    p = tmp_path / "shot.png"
    p.write_bytes(TINY_PNG)
    img = load_image(p)
    assert img.name == "shot.png" and img.mime == "image/png" and img.size == len(TINY_PNG)
    part = img.to_part()
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")

    bad = tmp_path / "notes.txt"
    bad.write_text("hello", encoding="utf-8")
    with pytest.raises(ImageError):
        load_image(bad)
    with pytest.raises(ImageError):
        load_image(tmp_path / "missing.png")
    with pytest.raises(ImageError):
        from_bytes(b"", name="empty.png")


def test_extract_pasted_image_paths(tmp_path):
    folder = tmp_path / "my shots"
    folder.mkdir()
    a = folder / "bug 1.png"
    b = folder / "bug 2.jpg"
    a.write_bytes(TINY_PNG)
    b.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)

    assert extract_pasted_image_paths(str(a)) == [a.resolve()]
    assert extract_pasted_image_paths(f'"{a}"') == [a.resolve()]
    assert extract_pasted_image_paths(f"& '{a}'") == [a.resolve()]
    assert extract_pasted_image_paths(a.as_uri()) == [a.resolve()]
    assert extract_pasted_image_paths(f"{a}\n{b}") == [a.resolve(), b.resolve()]
    # Normal text or non-image paths must not be intercepted
    assert extract_pasted_image_paths("just some pasted code") is None
    txt = tmp_path / "code.py"
    txt.write_text("x = 1\n")
    assert extract_pasted_image_paths(str(txt)) is None


def test_agent_sends_multimodal_payload_from_mentions_and_explicit_images(tmp_path):
    (tmp_path / "ui.png").write_bytes(TINY_PNG)
    (tmp_path / "app.py").write_text("x = 1\n")
    ext_dir = tmp_path.parent / (tmp_path.name + "_ext")
    ext_dir.mkdir(exist_ok=True)
    ext_img = ext_dir / "clip.png"
    ext_img.write_bytes(TINY_PNG)

    imgs, labels = expand_image_mentions("check @ui.png and @app.py", ToolContext(tmp_path))
    assert len(imgs) == 1 and labels == ["ui.png"]

    client = FakeClient([Completion(text="вижу кнопку")])
    store = Store(tmp_path / "s.db")
    session = store.create(str(tmp_path))
    events = _run(
        Agent(client, "gpt-4o", tmp_path, Settings()),
        session,
        "поправь отступ на @ui.png в @app.py",
        images=[load_image(ext_img), load_image(tmp_path / "ui.png")],  # ui.png duplicated -> deduped
    )
    assert isinstance(events[0], Attached)
    assert events[0].paths == ["app.py"] and events[0].images == ["ui.png"]
    assert isinstance(events[-1], Done)

    sent_user = client.calls[0][1]
    assert sent_user["role"] == "user"
    assert isinstance(sent_user["content"], list)
    assert content_image_count(sent_user["content"]) == 2
    assert '<file path="app.py">' in content_text(sent_user["content"])

    # Persisted cleanly in SQLite with readable title (not raw list repr)
    loaded = store.load(session.id)
    assert loaded.title.startswith("поправь отступ на @ui.png")
    assert content_image_count(loaded.messages[0]["content"]) == 2
    store.close()


def test_image_only_session_title_and_export(tmp_path):
    p = tmp_path / "shot.png"
    p.write_bytes(TINY_PNG)
    img = load_image(p)
    session = Session(id="s", cwd=str(tmp_path))
    session.add({"role": "user", "content": build_user_content("", [img])})
    assert "Изображение" in session.title or "Image" in session.title
    md = commands.session_markdown(session.title, "gpt-4o", session.messages)
    assert "data:image/png" not in md and "1" in md


def test_compaction_handles_images_without_base64_bloat():
    big_b64 = "A" * 600_000  # simulates ~450 KB image
    img_part = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{big_b64}"}}
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "turn 1"}, img_part]},
        {"role": "assistant", "content": "ok 1"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "ok 2"},
        {"role": "user", "content": [{"type": "text", "text": "turn 3"}, dict(img_part)]},
    ]
    # Must estimate ~2 * IMAGE_TOKEN_ESTIMATE, NOT ~400,000 tokens from base64 length
    est = compaction.estimate_tokens(msgs)
    assert est < IMAGE_TOKEN_ESTIMATE * 4

    # Prune drops image from turn 1, keeps image in turn 3
    saved = compaction.prune(msgs, keep_turns=2)
    assert saved > 0
    assert content_image_count(msgs[0]["content"]) == 0
    assert compaction.PRUNED_IMAGE in content_text(msgs[0]["content"])
    assert content_image_count(msgs[4]["content"]) == 1

    # Transcript never leaks base64
    tr_text = compaction.transcript(msgs, max_chars=5000)
    assert "AAAA" not in tr_text and "[1 image(s) attached]" in tr_text


def test_friendly_error_vision_hint():
    msg = friendly_error(400, '{"error":{"message":"unknown variant `image_url`, expected `text`"}}', "x")
    assert "vision" in msg.lower() or "изображен" in msg.lower()


def test_tui_paste_image_path_attaches_chip(tmp_path):
    from textual import events

    from anixcode.tui.app import AnixApp
    from anixcode.tui.widgets import AttachmentBar, PromptInput

    img_file = tmp_path / "demo.png"
    img_file.write_bytes(TINY_PNG)
    settings = Settings(provider="openai", model="gpt-4o", animations=False)
    store = Store(tmp_path / "s.db")

    async def go():
        app = AnixApp(tmp_path, settings, store, base=tmp_path)
        async with app.run_test() as pilot:
            prompt = app.query_one(PromptInput)
            await prompt._on_paste(events.Paste(str(img_file)))
            await pilot.pause(0.1)
            assert len(app._pending_images) == 1
            assert app._pending_images[0].name == "demo.png"
            assert app.query_one(AttachmentBar).display is True
            # Removing the chip clears pending attachments
            app._remove_image(0)
            await pilot.pause(0.1)
            assert app._pending_images == []
            assert app.query_one(AttachmentBar).display is False
            # /image <path> and /image clear work too
            app.action_image(str(img_file))
            await pilot.pause(0.1)
            assert len(app._pending_images) == 1
            app.action_image("clear")
            await pilot.pause(0.1)
            assert app._pending_images == []

    asyncio.run(go())
    store.close()
