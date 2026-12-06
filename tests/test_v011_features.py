import asyncio
import http.server
import json
import socketserver
import threading
import time

from anixcode.agent import (
    Agent, Done, GoalProgress, PermissionRequest, TodosUpdated, ToolFinished, ToolOutputDelta,
)
from anixcode.browser import HeadlessBrowser
from anixcode.llm import (
    AnthropicClient, AnthropicStreamParser, Completion, LLMClient, ReasoningDelta, TextDelta, ToolCall, Usage,
    _openai_to_anthropic_messages, _openai_to_anthropic_tools, estimate_cost, format_cost, make_client,
)
from anixcode.prompts import discover_skills, project_rules
from anixcode.settings import Settings, load_project_mcp
from anixcode.storage import Session, Store
from anixcode.tools import BrowserTool, EditTool, MultiEditTool, ToolContext


class ScriptClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    async def stream_chat(self, model, messages, tools=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0)
        if item.reasoning:
            yield ReasoningDelta(item.reasoning)
        if item.text:
            yield TextDelta(item.text)
        yield item


def _call(name, cid="c1", **args):
    return ToolCall(cid, name, json.dumps(args))


def test_goal_mode_continues_until_complete_and_stops_on_blocked(tmp_path):
    client = ScriptClient([
        Completion(text="Step 1 done, still working."),
        Completion(text="All verified! [GOAL_COMPLETE]"),
    ])
    agent = Agent(client, "m", tmp_path, Settings(goal_max_rounds=5))
    session = Session("g1", str(tmp_path))

    async def go():
        return [ev async for ev in agent.run_goal(session, "ship feature")]

    events = asyncio.run(go())
    progress = [e for e in events if isinstance(e, GoalProgress)]
    assert [(p.round, p.status) for p in progress] == [(1, "running"), (2, "running"), (2, "complete")]
    assert agent.active_goal == ""

    client2 = ScriptClient([Completion(text="Need API credentials [GOAL_BLOCKED]")])
    agent2 = Agent(client2, "m", tmp_path, Settings(goal_max_rounds=5))
    events2 = asyncio.run(_collect(agent2.run_goal(Session("g2", str(tmp_path)), "deploy")))
    progress2 = [e for e in events2 if isinstance(e, GoalProgress)]
    assert progress2[-1].status == "blocked"


def test_btw_does_not_mutate_session_and_handles_mid_turn_snapshot(tmp_path):
    store = Store(tmp_path / "s.db")
    session = store.create(str(tmp_path))
    session.add({"role": "user", "content": "refactor api"})
    # Simulate an in-flight tool call that hasn't produced a tool result yet
    session.add({
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
    })
    before_count = len(session.messages)

    client = ScriptClient([Completion(text="Port 8080 is used in config.py.")])
    agent = Agent(client, "m", tmp_path, Settings())
    events = asyncio.run(_collect(agent.ask_btw(session, "what port does the app use?")))

    assert any(isinstance(e, TextDelta) and "8080" in e.text for e in events)
    assert isinstance(events[-1], Done)
    assert client.calls[0]["tools"] is None
    # Trailing incomplete tool_calls message was stripped from the /btw snapshot
    assert all(not m.get("tool_calls") for m in client.calls[0]["messages"])
    # Session history and SQLite store were NOT mutated
    assert len(session.messages) == before_count
    assert len(store.load(session.id).messages) == before_count


def test_headless_browser_http_navigation_and_tool(tmp_path):
    pages = {
        "/": "<html><head><title>Home</title></head><body><h1>Welcome</h1><a href='/docs'>Read Docs</a></body></html>",
        "/docs": "<html><head><title>Docs</title></head><body><h2>API Guide</h2><p>Hello world</p></body></html>",
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = pages.get(self.path, "<h1>404</h1>").encode("utf-8")
            self.send_response(200 if self.path in pages else 404)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        updates = []
        browser = HeadlessBrowser(on_update=updates.append, prefer_playwright=False)
        ctx = ToolContext(tmp_path, browser=browser)
        tool = BrowserTool()

        async def run_flow():
            r1 = await tool.run({"action": "open", "url": f"http://127.0.0.1:{port}/"}, ctx)
            assert "Welcome" in r1.output and "Read Docs" in r1.output
            r2 = await tool.run({"action": "click", "target": "1"}, ctx)
            assert "API Guide" in r2.output and "Hello world" in r2.output
            r3 = await tool.run({"action": "back"}, ctx)
            assert "Welcome" in r3.output
            r4 = await tool.run({"action": "close"}, ctx)
            assert "closed" in r4.output.lower()

        asyncio.run(run_flow())
        assert len(updates) >= 3
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_anthropic_prompt_caching_and_stream_parser():
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]
    tools = [{"type": "function", "function": {"name": "read", "description": "Read", "parameters": {"type": "object"}}}]
    sys_blocks, anth_msgs = _openai_to_anthropic_messages(msgs)
    anth_tools = _openai_to_anthropic_tools(tools)

    assert sys_blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert anth_tools[-1]["cache_control"] == {"type": "ephemeral"}
    assert anth_msgs[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}

    p = AnthropicStreamParser()
    events = []
    for obj in (
        {"type": "message_start", "message": {"usage": {"input_tokens": 100, "cache_read_input_tokens": 500, "cache_creation_input_tokens": 50}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "plan"}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi"}},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "tu_1", "name": "read"}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path":"a.py"}'}},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 42}},
    ):
        events += p.feed_line("data: " + json.dumps(obj))

    res = p.result()
    assert [type(e) for e in events] == [ReasoningDelta, TextDelta]
    assert res.text == "Hi" and res.reasoning == "plan"
    assert res.usage.prompt == 650 and res.usage.cached == 500 and res.usage.completion == 42
    assert res.tool_calls[0].name == "read" and res.tool_calls[0].parse_args() == {"path": "a.py"}

    assert isinstance(make_client("https://api.anthropic.com/v1/", "k", "anthropic"), AnthropicClient)
    assert isinstance(make_client("https://api.deepseek.com/v1", "k", "deepseek"), LLMClient)
    cost = estimate_cost("claude-sonnet-4-20250514", 1_000_000, 100_000, tokens_cached=800_000)
    assert cost is not None and 2.0 < cost < 3.0 and format_cost(cost).startswith("~$")


def test_fuzzy_edit_and_atomic_multi_edit(tmp_path):
    f = tmp_path / "code.py"
    f.write_text("def greet():\n    x = 1   \n    return x\n", encoding="utf-8")
    ctx = ToolContext(tmp_path)
    ctx.mark_read(f)

    # Trailing-space drift still matches uniquely via fuzzy fallback
    res = EditTool().run_sync({
        "path": "code.py",
        "old_string": "def greet():\n    x = 1\n    return x",
        "new_string": "def greet():\n    x = 2\n    return x",
    }, ctx)
    assert not res.error and "x = 2" in f.read_text(encoding="utf-8")

    # MultiEdit atomic rollback when second hunk fails
    ctx.mark_read(f)
    try:
        MultiEditTool().run_sync({
            "path": "code.py",
            "edits": [
                {"old_string": "x = 2", "new_string": "x = 3"},
                {"old_string": "nonexistent", "new_string": "y"},
            ],
        }, ctx)
        assert False, "expected ToolError"
    except Exception:
        pass
    assert "x = 2" in f.read_text(encoding="utf-8")

    # MultiEdit succeeds atomically
    res2 = MultiEditTool().run_sync({
        "path": "code.py",
        "edits": [
            {"old_string": "greet", "new_string": "hello"},
            {"old_string": "x = 2", "new_string": "x = 9"},
        ],
    }, ctx)
    assert not res2.error and "def hello():" in f.read_text() and "x = 9" in f.read_text()


def test_parallel_read_tools_reasoning_preservation_todo_and_subagent(tmp_path):
    (tmp_path / "a.txt").write_text("alpha\n")
    (tmp_path / "b.txt").write_text("beta\n")
    client = ScriptClient([
        Completion(
            reasoning="thinking carefully",
            tool_calls=[
                _call("read", "r1", path="a.txt"),
                _call("read", "r2", path="b.txt"),
            ],
            usage=Usage(prompt=200, completion=30, cached=100),
        ),
        Completion(tool_calls=[_call("todo", "t1", items=[{"content": "check files", "status": "done"}])]),
        Completion(tool_calls=[_call("subagent", "s1", task="summarize a.txt")]),
        # Subagent response (consumes next item from shared ScriptClient)
        Completion(text="Subagent summary: a.txt has alpha."),
        Completion(text="All done!"),
    ])
    session = Session("p1", str(tmp_path))
    agent = Agent(client, "m", tmp_path, Settings())
    events = asyncio.run(_collect(agent.run(session, "inspect")))

    assert any(isinstance(e, TodosUpdated) and e.items[0]["status"] == "done" for e in events)
    finished = [e for e in events if isinstance(e, ToolFinished)]
    assert [f.call_id for f in finished[:2]] == ["r1", "r2"]
    assert any(f.tool == "subagent" and "alpha" in f.result.output for f in finished)
    # reasoning_content preserved on assistant message with tool_calls
    asst_with_tools = next(m for m in session.messages if m.get("role") == "assistant" and m.get("tool_calls"))
    assert asst_with_tools.get("reasoning_content") == "thinking carefully"
    assert session.tokens_cached == 100 and session.last_prompt_tokens == 200


def test_bash_streaming_and_security_rules_and_hooks(tmp_path):
    (tmp_path / ".env").write_text("API_KEY=secret123\n")
    (tmp_path / "app.py").write_text("v = 1\n")

    asked: list[PermissionRequest] = []

    async def ask(req: PermissionRequest):
        asked.append(req)
        return "deny" if req.tool == "read" else "once"

    settings = Settings(
        command_allow=["echo*"],
        command_deny=["*forbidden*"],
        protect_secrets=True,
        hooks={"post_edit": "echo HOOK_RAN_{path}"},
    )
    client = ScriptClient([
        Completion(tool_calls=[_call("read", "sec", path=".env")]),
        Completion(tool_calls=[_call("bash", "b1", command="echo streamed_line")]),
        Completion(tool_calls=[_call("bash", "b2", command="echo forbidden_cmd")]),
        Completion(tool_calls=[_call("read", "r1", path="app.py")]),
        Completion(tool_calls=[_call("edit", "e1", path="app.py", old_string="v = 1", new_string="v = 2")]),
        Completion(text="ok"),
    ])
    agent = Agent(client, "m", tmp_path, settings, ask=ask)
    events = asyncio.run(_collect(agent.run(Session("sec", str(tmp_path)), "test")))

    # .env triggered secret warning and was denied
    assert any(r.tool == "read" and r.warnings for r in asked)
    fin = {e.call_id: e.result for e in events if isinstance(e, ToolFinished)}
    assert fin["sec"].error and "sensitive" in fin["sec"].output.lower()
    # echo* auto-allowed without asking and streamed output deltas
    assert not fin["b1"].error and "streamed_line" in fin["b1"].output
    assert any(isinstance(e, ToolOutputDelta) and "streamed_line" in e.chunk for e in events)
    # forbidden blocked by command_deny
    assert fin["b2"].error and "command_deny" in fin["b2"].output
    # post_edit hook ran and appended output
    assert "HOOK_RAN" in fin["e1"].output


def test_project_mcp_skills_global_rules_and_wal(tmp_path):
    anix = tmp_path / ".anixcode"
    (anix / "skills" / "demo").mkdir(parents=True)
    (anix / "skills" / "demo" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: Helps with demos\n---\nInstructions here.\n", encoding="utf-8"
    )
    (anix / "mcp.json").write_text(json.dumps({"mcpServers": {"local": {"command": "echo"}}}), encoding="utf-8")
    gdir = tmp_path / "global_cfg"
    gdir.mkdir()
    (gdir / "AGENTS.md").write_text("Global rule.", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("Project rule.", encoding="utf-8")

    assert "local" in load_project_mcp(tmp_path)
    skills = discover_skills(tmp_path, gdir)
    assert len(skills) == 1 and skills[0][0] == "demo-skill"
    rules = project_rules(tmp_path, gdir)
    assert "Global rule." in rules and "Project rule." in rules

    store = Store(tmp_path / "wal.db")
    mode = store._db.execute("PRAGMA journal_mode").fetchone()[0]
    store.close()
    assert mode.lower() == "wal"


def test_tui_boots_with_browser_pane_and_todo_bar(tmp_path):
    from anixcode.tui.app import AnixApp
    from anixcode.tui.screens import ModelPickerScreen, SetupScreen
    from anixcode.tui.widgets import BrowserPane, TodoBar

    class FakeModelClient:
        async def list_models(self):
            return ["deepseek-chat", "deepseek-reasoner", "qwen-coder"]

        async def aclose(self):
            pass

    async def go():
        store = Store(tmp_path / "tui.db")
        app = AnixApp(tmp_path, Settings(provider="deepseek", model="deepseek-chat", animations=False),
                      store, base=tmp_path)
        async with app.run_test() as pilot:
            assert app.query_one("#welcome") is not None
            pane = app.query_one(BrowserPane)
            todos = app.query_one(TodoBar)
            assert not pane.display and not todos.display
            app.action_toggle_browser()
            await pilot.pause()
            assert pane.display
            todos.set_items([{"id": "1", "content": "Test task", "status": "in_progress"}])
            assert todos.display
            app.action_skills()
            app.action_reasoning("medium")
            await pilot.pause()
            assert app.settings.reasoning_effort == "medium"

            # Direct /model <name> switches immediately
            app._llm_client = FakeModelClient()
            app.action_model("qwen-coder")
            assert app.settings.model == "qwen-coder" and app.agent.model == "qwen-coder"

            # Clicking model / calling /model opens ModelPickerScreen with live list & filter
            app.action_model()
            await pilot.pause(0.1)
            assert isinstance(app.screen, ModelPickerScreen)
            app.screen._render_list("reasoner")
            app.screen._confirm()
            await pilot.pause()
            assert app.settings.model == "deepseek-reasoner" and app.agent.model == "deepseek-reasoner"

            app.action_connect()
            await pilot.pause()
            assert isinstance(app.screen, SetupScreen)
            app.screen.action_cancel()

    asyncio.run(go())


def test_unlimited_steps_by_default_and_legacy_50_migrates(tmp_path):
    from anixcode.settings import load_settings

    # Old settings.json with default max_steps=50 migrates to 0 (unlimited)
    (tmp_path / "settings.json").write_text('{"max_steps": 50}', encoding="utf-8")
    assert load_settings(tmp_path).max_steps == 0

    (tmp_path / "a.txt").write_text("hi\n")
    script = [Completion(tool_calls=[_call("read", f"r{i}", path="a.txt")]) for i in range(55)]
    script.append(Completion(text="finished after 55 steps"))
    agent = Agent(ScriptClient(script), "m", tmp_path, Settings())
    events = asyncio.run(_collect(agent.run(Session("u1", str(tmp_path)), "run long")))
    assert isinstance(events[-1], Done)
    assert any(isinstance(e, TextDelta) and "55 steps" in e.text for e in events)


async def _collect(aiter):
    return [ev async for ev in aiter]
