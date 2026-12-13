"""Tests for v0.15.0: prompt-cache stability, Anthropic thinking signatures, undo/redo/rewind,
project command shell guard, LSP/instant diagnostics, subagents 2.0 (profiles/streaming/worktree),
local HTTP/SSE server + OpenAPI + RemoteAnixClient, and env/GitHub auth."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx

from anixcode import commands, providers
from anixcode.agent import Agent, Done, PermissionRequest, ToolFinished, ToolOutputDelta
from anixcode.diagnostics import DiagnosticsManager, LspClient, instant_syntax_check
from anixcode.llm import (
    AnthropicStreamParser, Completion, LLMClient, ReasoningDelta, TextDelta, ToolCall,
    _openai_to_anthropic_messages,
)
from anixcode.server import AnixServer, RemoteAnixClient
from anixcode.settings import Credentials, Settings
from anixcode.storage import Session, Store
from anixcode.subagents import discover_agents


class ScriptClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    async def stream_chat(self, model, messages, tools=None):
        self.calls.append([json.loads(json.dumps(m)) for m in messages])
        item = self.script.pop(0)
        if item.text:
            yield TextDelta(item.text)
        yield item


def _call(name: str, cid: str, **args) -> ToolCall:
    return ToolCall(cid, name, json.dumps(args))


async def _collect(agen):
    return [ev async for ev in agen]


# -- 1. Prompt cache prefix stability -------------------------------------------------------------

def test_repeated_reads_do_not_mutate_prefix_before_prune_threshold(tmp_path):
    (tmp_path / "big.py").write_text("x = 1\n" * 200, encoding="utf-8")
    client = ScriptClient([
        Completion(tool_calls=[_call("read", "r1", path="big.py")]),
        Completion(tool_calls=[_call("read", "r2", path="big.py")]),
        Completion(text="done"),
    ])
    agent = Agent(client, "claude-sonnet-4", tmp_path, Settings(eco_mode=True, prune_at_tokens=55_000))
    session = Session("cache1", str(tmp_path))
    events = asyncio.run(_collect(agent.run(session, "inspect big.py twice")))
    assert isinstance(events[-1], Done)
    # Call 1 (after first read) vs Call 2 (after second read): the earlier tool message MUST stay byte-identical
    msg_after_first = client.calls[1][3]
    msg_after_second = client.calls[2][3]
    assert msg_after_first == msg_after_second
    assert "x = 1" in msg_after_second["content"]


# -- 2. Anthropic Extended Thinking signature_delta & roundtrip -----------------------------------

def test_anthropic_thinking_signature_and_redacted_blocks_roundtrip(tmp_path):
    p = AnthropicStreamParser()
    events = []
    for obj in (
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "step 1 "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "step 2"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_abc"}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "_123"}},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "redacted_thinking", "data": "enc_blob"}},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tu_1", "name": "read"}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path":"a.py"}'}},
    ):
        events += p.feed_line("data: " + json.dumps(obj))

    comp = p.result()
    assert [type(e) for e in events] == [ReasoningDelta, ReasoningDelta]
    assert comp.reasoning == "step 1 step 2"
    assert comp.thinking_blocks == [
        {"type": "thinking", "thinking": "step 1 step 2", "signature": "sig_abc_123"},
        {"type": "redacted_thinking", "data": "enc_blob"},
    ]

    # Verify _openai_to_anthropic_messages places thinking blocks BEFORE text and tool_use
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "check"},
        {
            "role": "assistant", "content": "checking",
            "thinking_blocks": comp.thinking_blocks,
            "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "read", "arguments": '{"path":"a.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "tu_1", "content": "file data"},
    ]
    _, anth_msgs = _openai_to_anthropic_messages(msgs)
    asst_blocks = anth_msgs[1]["content"]
    assert [b["type"] for b in asst_blocks] == ["thinking", "redacted_thinking", "text", "tool_use"]
    assert asst_blocks[0]["signature"] == "sig_abc_123"

    # Verify Agent stores thinking_blocks on assistant message
    (tmp_path / "a.py").write_text("ok = True\n")
    client = ScriptClient([comp, Completion(text="done")])
    session = Session("th1", str(tmp_path))
    asyncio.run(_collect(Agent(client, "claude-sonnet-4", tmp_path, Settings()).run(session, "go")))
    asst = next(m for m in session.messages if m.get("role") == "assistant" and m.get("tool_calls"))
    assert asst["thinking_blocks"] == comp.thinking_blocks


# -- 3. Undo -> Redo -> Undo cycle & persistent /rewind across restart ----------------------------

def test_undo_redo_undo_cycle_and_rewind_survives_restart(tmp_path):
    f = tmp_path / "app.txt"
    f.write_text("v1", encoding="utf-8")
    store = Store(tmp_path / "s.db")
    session = store.create(str(tmp_path), "m")

    async def allow(_req):
        return "once"

    client = ScriptClient([
        Completion(tool_calls=[_call("write", "w1", path="app.txt", content="v2")]),
        Completion(text="turn 1"),
        Completion(tool_calls=[_call("write", "w2", path="app.txt", content="v3")]),
        Completion(text="turn 2"),
    ])
    agent = Agent(client, "m", tmp_path, Settings(), ask=allow)
    agent.ctx.mark_read(f)
    asyncio.run(_collect(agent.run(session, "first")))
    asyncio.run(_collect(agent.run(session, "second")))
    assert f.read_text() == "v3"

    # Undo -> Redo -> Undo must keep restoring cleanly!
    assert agent.undo(session) is not None and f.read_text() == "v2"
    assert agent.redo(session) is not None and f.read_text() == "v3"
    assert agent.undo(session) is not None and f.read_text() == "v2"
    assert agent.redo(session) is not None and f.read_text() == "v3"

    # Simulate full app restart: brand new Agent + reloaded Session from SQLite
    reloaded = store.load(session.id)
    assert reloaded is not None
    agent_after_restart = Agent(ScriptClient([]), "m", tmp_path, Settings())
    rw = agent_after_restart.rewind(reloaded, turns_back=1)
    assert rw is not None and rw.turns_reverted == 1 and "app.txt" in rw.restored
    assert f.read_text() == "v2"
    store.close()


# -- 4. Project shell snippet detection & blocking ------------------------------------------------

def test_project_command_shell_snippet_extraction_and_guard(tmp_path):
    tpl = "Status: !`echo hi_$1` and !`git status`"
    snips = commands.shell_snippets(tpl, "world")
    assert snips == ["echo hi_world", "git status"]
    blocked = commands.render(tpl, "world", root=tmp_path, allow_shell=False)
    assert "!`echo hi_world`" in blocked


# -- 5. Auto-Diagnostics & stdlib LSP client ------------------------------------------------------

def test_instant_syntax_diagnostics_and_post_edit_feedback(tmp_path):
    bad_py = tmp_path / "broken.py"
    bad_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
    diags = instant_syntax_check(bad_py)
    assert len(diags) == 1 and diags[0].severity == "error" and diags[0].source == "python-ast"

    bad_json = tmp_path / "cfg.json"
    bad_json.write_text('{"a": 1,}', encoding="utf-8")
    assert len(instant_syntax_check(bad_json)) == 1

    bad_toml = tmp_path / "cfg.toml"
    bad_toml.write_text("[broken\nx = 1", encoding="utf-8")
    assert len(instant_syntax_check(bad_toml)) == 1

    # Post-edit feedback loop: writing broken Python immediately returns [diagnostics] in ToolResult
    client = ScriptClient([
        Completion(tool_calls=[_call("write", "w1", path="calc.py", content="def add(a, b\n    return a + b\n")]),
        Completion(text="oops, fixing"),
    ])

    async def allow(_req):
        return "once"

    agent = Agent(client, "m", tmp_path, Settings(auto_diagnostics=True), ask=allow)
    events = asyncio.run(_collect(agent.run(Session("d1", str(tmp_path)), "write calc")))
    fin = next(e for e in events if isinstance(e, ToolFinished))
    assert "[diagnostics]" in fin.result.output and "calc.py:" in fin.result.output
    asyncio.run(agent.aclose())


def test_stdlib_lsp_client_handshake_and_publish_diagnostics(tmp_path):
    fake_lsp = tmp_path / "fake_lsp.py"
    fake_lsp.write_text(
        "import json, sys\n"
        "def send(obj):\n"
        "    b = json.dumps(obj).encode('utf-8')\n"
        "    sys.stdout.buffer.write(f'Content-Length: {len(b)}\\r\\n\\r\\n'.encode('ascii') + b)\n"
        "    sys.stdout.buffer.flush()\n"
        "while True:\n"
        "    cl = 0\n"
        "    while True:\n"
        "        ln = sys.stdin.buffer.readline()\n"
        "        if not ln: sys.exit(0)\n"
        "        if ln in (b'\\r\\n', b'\\n'): break\n"
        "        if ln.lower().startswith(b'content-length:'): cl = int(ln.split(b':',1)[1])\n"
        "    msg = json.loads(sys.stdin.buffer.read(cl))\n"
        "    m = msg.get('method')\n"
        "    if m == 'initialize':\n"
        "        send({'jsonrpc':'2.0','id':msg['id'],'result':{'capabilities':{}}})\n"
        "    elif m == 'textDocument/didOpen':\n"
        "        uri = msg['params']['textDocument']['uri']\n"
        "        send({'jsonrpc':'2.0','method':'textDocument/publishDiagnostics','params':{'uri':uri,'diagnostics':[\n"
        "            {'range':{'start':{'line':1,'character':4}},'severity':1,'message':'Undefined name foo','source':'fake-lsp'}\n"
        "        ]}})\n",
        encoding="utf-8",
    )
    target = tmp_path / "sample.py"
    target.write_text("x = 1\ny = foo\n", encoding="utf-8")

    async def go():
        lsp = LspClient([sys.executable, str(fake_lsp)], tmp_path, name="fake-lsp")
        try:
            items = await lsp.check_file(target, wait_timeout=3.0)
            assert len(items) == 1
            assert items[0].line == 2 and items[0].col == 5 and "Undefined name foo" in items[0].message
        finally:
            await lsp.close()

    asyncio.run(go())


# -- 6. Subagents 2.0: Custom profiles, parallel live streaming, isolated git worktree ------------

def test_subagent_profiles_live_streaming_and_isolated_worktree(tmp_path):
    # Custom project agent profile
    ag_dir = tmp_path / ".anixcode" / "agents"
    ag_dir.mkdir(parents=True)
    (ag_dir / "sec.md").write_text(
        "---\ndescription: Security auditor\nmode: read\nmodel: main\n---\nCheck for vulnerabilities.",
        encoding="utf-8",
    )
    profiles = {p.name: p for p in discover_agents(tmp_path, global_dir=tmp_path / "g")}
    assert {"research", "reviewer", "coder", "sec"} <= set(profiles)
    assert profiles["sec"].source == "project" and profiles["sec"].model == "main"

    # Real git repo to test isolated worktree write-subagent + live progress streaming
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (tmp_path / "hello.py").write_text("VAL = 1\n", encoding="utf-8")
    git("add", "hello.py")
    git("commit", "-m", "init")

    client = ScriptClient([
        # Main agent launches 'coder' worktree subagent
        Completion(tool_calls=[_call("subagent", "sub1", agent="coder", task="change VAL to 42 in hello.py")]),
        # Coder subagent reads and edits inside its isolated worktree
        Completion(tool_calls=[_call("read", "cr1", path="hello.py")]),
        Completion(tool_calls=[_call("edit", "ce1", path="hello.py", old_string="VAL = 1", new_string="VAL = 42")]),
        Completion(text="Updated VAL to 42 in isolated worktree."),
        # Main agent finishes
        Completion(text="Subagent completed safely."),
    ])
    agent = Agent(client, "m", tmp_path, Settings())
    events = asyncio.run(_collect(agent.run(Session("wt1", str(tmp_path)), "delegate edit")))
    asyncio.run(agent.aclose())

    # Main working tree was NOT touched!
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "VAL = 1\n"
    # Live ToolOutputDelta streamed subagent steps
    deltas = [e.chunk for e in events if isinstance(e, ToolOutputDelta) and e.tool == "subagent"]
    assert any("read hello.py" in d for d in deltas)
    assert any("edit hello.py" in d for d in deltas)
    # ToolFinished includes unified diff from the isolated worktree
    fin = next(e for e in events if isinstance(e, ToolFinished) and e.tool == "subagent")
    assert not fin.result.error and fin.result.diff and "+VAL = 42" in fin.result.diff


# -- 7. Client-Server Runtime (AnixServer + OpenAPI + Web UI + RemoteAnixClient) ------------------

def test_local_http_sse_server_permissions_and_remote_client(tmp_path):
    (tmp_path / "note.txt").write_text("old\n", encoding="utf-8")
    store = Store(tmp_path / "srv.db")
    client_llm = ScriptClient([
        Completion(tool_calls=[_call("read", "r1", path="note.txt")]),
        Completion(tool_calls=[_call("edit", "e1", path="note.txt", old_string="old", new_string="new")]),
        Completion(text="Updated note.txt!"),
    ])
    agent = Agent(client_llm, "deepseek-chat", tmp_path, Settings(provider="deepseek", model="deepseek-chat"))
    server = AnixServer(agent, store, host="127.0.0.1", port=0, token="secret123")

    async def go():
        await server.start()
        try:
            # Unauthorized request gets 401; Web UI & OpenAPI stay accessible
            async with httpx.AsyncClient(base_url=server.url) as raw:
                assert (await raw.get("/health")).status_code == 401
                assert (await raw.get("/")).status_code == 200
                spec = (await raw.get("/openapi.json")).json()
                assert spec["openapi"] == "3.1.0" and "/sessions/{id}/messages" in spec["paths"]

            rc = RemoteAnixClient(server.url, token="secret123")
            try:
                h = await rc.health()
                assert h["ok"] is True and h["model"] == "deepseek-chat"
                sess = await rc.create_session()
                sid = sess["id"]

                seen_events: list[str] = []
                text_parts: list[str] = []
                async for ev, payload in rc.stream_message(sid, "update note"):
                    seen_events.append(ev)
                    if ev == "permission":
                        # Approve remotely over HTTP!
                        res = await rc.resolve_permission(payload["request_id"], "once")
                        assert res["ok"] is True
                    elif ev == "text":
                        text_parts.append(payload["text"])

                assert "permission" in seen_events and "done" in seen_events
                assert "Updated note.txt!" in "".join(text_parts)
                assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "new\n"

                # Undo & redo over HTTP
                u = await rc.undo(sid)
                assert u["ok"] is True and (tmp_path / "note.txt").read_text(encoding="utf-8") == "old\n"
                r = await rc.redo(sid)
                assert r["ok"] is True and (tmp_path / "note.txt").read_text(encoding="utf-8") == "new\n"
            finally:
                await rc.aclose()
        finally:
            await server.close()
            await agent.aclose()
            store.close()

    asyncio.run(go())


# -- 8. Env-var & GitHub Models auth + TUI /agents & /diagnostics ---------------------------------

def test_provider_env_fallback_and_tui_new_commands(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-test-123")
    assert providers.resolve_api_keys("openai", Credentials()) == ["sk-env-test-123"]
    assert providers.resolve_api_keys("openai", Credentials(api_key="sk-explicit")) == ["sk-explicit"]
    assert providers.get("github").base_url == "https://models.github.ai/inference"

    from anixcode.tui.app import AnixApp

    async def go():
        store = Store(tmp_path / "tui15.db")
        app = AnixApp(tmp_path, Settings(provider="deepseek", model="deepseek-chat", animations=False),
                      store, base=tmp_path)
        async with app.run_test() as pilot:
            app.action_agents()
            app.action_diagnostics()
            app.action_diagnostics("off")
            await pilot.pause()
            assert app.settings.auto_diagnostics is False
            app.action_diagnostics("on")
            await pilot.pause()
            assert app.settings.auto_diagnostics is True

    asyncio.run(go())


# -- 9. Multi-chat switching (TUI switcher, Alt+Left/Right, /chat, /rename, Server CRUD) ----------

def test_chat_switching_rename_delete_and_cycle_in_tui_and_server(tmp_path):
    from anixcode.tui.app import AnixApp
    from anixcode.tui.screens import SessionsScreen

    store = Store(tmp_path / "chats.db")
    s1 = store.create(str(tmp_path), "deepseek-chat")
    s1.add({"role": "user", "content": "Build auth service"})
    s1.add({"role": "assistant", "content": "Done auth"})
    s2 = store.create(str(tmp_path), "claude-sonnet-4")
    s2.add({"role": "user", "content": "Fix payment webhook"})
    s2.add({"role": "assistant", "content": "Done payment"})

    # Store rename & message_count
    assert store.rename(s1.id, "Auth Refactor")
    listed = store.list(str(tmp_path), include_empty=False)
    assert len(listed) == 2 and all(x.message_count == 2 for x in listed)

    async def go_tui():
        app = AnixApp(tmp_path, Settings(provider="deepseek", model="deepseek-chat", animations=False),
                      store, base=tmp_path)
        async with app.run_test() as pilot:
            # Open chat switcher via Ctrl+S / action_sessions
            app.action_sessions()
            await pilot.pause(0.05)
            assert isinstance(app.screen, SessionsScreen)
            app.screen._render_list("Auth")
            assert len(app.screen._filtered) == 1 and app.screen._filtered[0].id == s1.id
            app.screen._open_selected()
            await pilot.pause(0.1)
            assert app.session.id == s1.id

            # Cycle to next/prev chat (switches to s2)
            app.action_prev_chat()
            await pilot.pause(0.1)
            assert app.session.id == s2.id

            # Direct /chat jump by substring and /rename
            app.action_chat("auth")
            await pilot.pause(0.1)
            assert app.session.id == s1.id
            app.action_rename("Auth v2")
            await pilot.pause(0.05)
            assert app.session.title == "Auth v2"
            assert store.load(s1.id).title == "Auth v2"

    asyncio.run(go_tui())

    # Server PATCH / DELETE endpoints + Web UI sidebar (fresh Store over the same SQLite DB)
    store2 = Store(tmp_path / "chats.db")
    agent = Agent(ScriptClient([]), "deepseek-chat", tmp_path, Settings(provider="deepseek", model="deepseek-chat"))
    server = AnixServer(agent, store2, host="127.0.0.1", port=0)

    async def go_srv():
        await server.start()
        try:
            rc = RemoteAnixClient(server.url)
            try:
                renamed = await rc.rename_session(s2.id, "Webhook Fix")
                assert renamed["title"] == "Webhook Fix"
                fetched = await rc.get_session(s2.id)
                assert len(fetched["messages"]) == 2
                deleted = await rc.delete_session(s2.id)
                assert deleted["ok"] is True
                assert store2.load(s2.id) is None
            finally:
                await rc.aclose()
        finally:
            await server.close()
            await agent.aclose()
            store2.close()

    asyncio.run(go_srv())
