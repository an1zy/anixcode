"""Tests for v0.14.0 Token Saver, budget/failover, cost/context diagnostics, and harness commands."""
from __future__ import annotations

import asyncio
import json

from anixcode import commands, compaction
from anixcode.agent import Agent, AgentError, Done, ModelSwitched
from anixcode.llm import (
    Completion, LLMError, TextDelta, ToolCall, Usage, _apply_openrouter_cache_control, estimate_cache_savings,
    estimate_cost, parse_rate_limit_headers,
)
from anixcode.prompts import system_prompt
from anixcode.settings import Credentials, Settings, load_auth, load_settings, save_auth, save_settings
from anixcode.storage import Session, Store
from anixcode.tools.base import ToolContext, clean_shell_output
from anixcode.tools.files import ReadTool


class RecordingClient:
    def __init__(self, script):
        self.script = list(script)
        self.calls: list[tuple[str, list[dict]]] = []

    async def stream_chat(self, model, messages, tools=None):
        self.calls.append((model, [dict(m) for m in messages]))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.text:
            yield TextDelta(item.text)
        yield item


def test_prefix_cache_stability_across_mode_and_goal(tmp_path):
    (tmp_path / "AGENTS.md").write_text("Always use pytest and keep changes minimal.\n", encoding="utf-8")
    p_build = system_prompt(tmp_path, "build", global_dir=tmp_path / "g")
    p_plan = system_prompt(tmp_path, "plan", global_dir=tmp_path / "g")
    p_goal = system_prompt(tmp_path, "build", goal="ship v0.14", eco=True, global_dir=tmp_path / "g")
    # Static prefix (BASE + AGENTS.md + static env) must stay byte-identical across switches
    anchor = "# Mode:"
    assert p_build.split(anchor)[0] == p_plan.split(anchor)[0] == p_goal.split(anchor)[0]
    assert "Always use pytest" in p_build.split(anchor)[0]
    assert "Token Saver (ECO)" in p_goal


def test_openrouter_cache_control_and_pricing_and_rate_limits():
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
    ]
    cached = _apply_openrouter_cache_control("anthropic/claude-sonnet-4", msgs)
    assert isinstance(cached[0]["content"], list)
    assert cached[0]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert cached[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    # Non-Claude/Gemini models stay plain strings
    plain = _apply_openrouter_cache_control("openai/gpt-4.1", msgs)
    assert plain is msgs

    # Pricing accounts for cache_write surcharge (+25%) and computes cache savings
    cost_plain = estimate_cost("claude-sonnet-4", 1_000_000, 0, tokens_cached=0, tokens_cache_write=0)
    cost_write = estimate_cost("claude-sonnet-4", 1_000_000, 0, tokens_cached=0, tokens_cache_write=1_000_000)
    cost_hit = estimate_cost("claude-sonnet-4", 1_000_000, 0, tokens_cached=1_000_000, tokens_cache_write=0)
    assert cost_plain == 3.0 and cost_write == 3.75 and cost_hit == 0.3
    assert estimate_cache_savings("claude-sonnet-4", 1_000_000) == 2.7

    rl = parse_rate_limit_headers({
        "x-ratelimit-remaining-requests": "42",
        "x-ratelimit-limit-requests": "60",
        "x-ratelimit-remaining-tokens": "90000",
    })
    assert rl is not None and rl.remaining_requests == 42 and rl.limit_requests == 60 and rl.remaining_tokens == 90000
    rl_anth = parse_rate_limit_headers({"anthropic-ratelimit-requests-remaining": "15"})
    assert rl_anth is not None and rl_anth.remaining_requests == 15
    assert parse_rate_limit_headers({}) is None


def test_credentials_multi_key_and_settings_roundtrip(tmp_path):
    save_auth({"gemini": Credentials(api_key="k1, k2", extra_keys=["k3", "k1"])}, base=tmp_path)
    loaded = load_auth(base=tmp_path)
    assert loaded["gemini"].all_keys() == ["k1", "k2", "k3"]

    assert Settings().eco_mode is True
    s = Settings(small_model="gemini-2.5-flash", fallback_models=["deepseek-chat", "gpt-4.1-mini"],
                 eco_mode=False, session_budget=1.5, prune_at_tokens=40_000)
    save_settings(s, base=tmp_path)
    s2 = load_settings(base=tmp_path)
    assert s2.small_model == "gemini-2.5-flash"
    assert s2.fallback_models == ["deepseek-chat", "gpt-4.1-mini"]
    assert s2.eco_mode is False and s2.session_budget == 1.5 and s2.prune_at_tokens == 40_000


def test_dedupe_reads_and_context_breakdown():
    big = "line\n" * 400
    msgs = [
        {"role": "user", "content": "check app.py"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "r1", "type": "function", "function": {"name": "read", "arguments": '{"path": "app.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "r1", "content": big},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "r2", "type": "function", "function": {"name": "read", "arguments": '{"path": "app.py"}'}},
        ]},
        {"role": "tool", "tool_call_id": "r2", "content": big},
    ]
    saved = compaction.dedupe_reads(msgs)
    assert saved > 1000
    assert msgs[2]["content"] == compaction.SUPERSEDED_READ
    assert msgs[4]["content"] == big

    rep = compaction.context_breakdown(
        msgs, system_text="sys" * 300, rules_text="rule" * 100,
        tool_schemas=[
            {"type": "function", "function": {"name": "read", "description": "r", "parameters": {}}},
            {"type": "function", "function": {"name": "mcp__github__search", "description": "s" * 300, "parameters": {}}},
        ],
        window=128_000,
    )
    assert rep["tools_mcp"] > rep["tools_builtin"]
    assert "github" in rep["mcp_by_server"]
    assert rep["top_tools"][0][0] > 0


def test_clean_shell_output_and_eco_read_limit(tmp_path):
    raw = "\x1b[32mDownloading\x1b[0m\r10%\r50%\r100% done\n\n\n\nOK"
    cleaned = clean_shell_output(raw)
    assert "\x1b" not in cleaned
    assert "10%" not in cleaned and "100% done" in cleaned
    assert "\n\n\n" not in cleaned

    big_file = tmp_path / "big.py"
    big_file.write_text("\n".join(f"x = {i}" for i in range(600)), encoding="utf-8")
    ctx_eco = ToolContext(tmp_path, eco_mode=True)
    res = ReadTool().run_sync({"path": "big.py"}, ctx_eco)
    assert "lines 1-400 of 600" in res.output


def test_small_model_routing_for_subagent_btw_and_compact(tmp_path):
    (tmp_path / "a.py").write_text("print(1)\n", encoding="utf-8")
    client = RecordingClient([
        Completion(tool_calls=[ToolCall("s1", "subagent", json.dumps({"task": "check a.py"}))]),
        Completion(text="subagent answer", usage=Usage(prompt=100, completion=20)),
        Completion(text="main answer", usage=Usage(prompt=200, completion=30)),
        Completion(text="btw answer", usage=Usage(prompt=50, completion=10)),
        Completion(text="- summary", usage=Usage(prompt=60, completion=15)),
    ])
    settings = Settings(model="claude-sonnet-4", small_model="claude-haiku-4")
    agent = Agent(client, "claude-sonnet-4", tmp_path, settings)
    session = Session("s1", str(tmp_path))

    async def go():
        events = [ev async for ev in agent.run(session, "inspect")]
        btw_events = [ev async for ev in agent.ask_btw(session, "quick?")]
        # Force compaction on a multi-turn history
        session.add({"role": "user", "content": "turn 2 " + "a" * 2000})
        session.add({"role": "assistant", "content": "ans 2"})
        session.add({"role": "user", "content": "turn 3"})
        await agent.compact(session, force=True)
        return events, btw_events

    events, btw_events = asyncio.run(go())
    assert isinstance(events[-1], Done) and isinstance(btw_events[-1], Done)
    # Calls: 0=main, 1=subagent(small), 2=main, 3=btw(small), 4=compact(small)
    models_called = [m for m, _ in client.calls]
    assert models_called == [
        "claude-sonnet-4", "claude-haiku-4", "claude-sonnet-4", "claude-haiku-4", "claude-haiku-4",
    ]
    # Subagent + btw + compact tokens were folded into the parent session
    assert session.tokens_in == 410 and session.tokens_out == 75 and session.cost_usd > 0


def test_budget_guard_and_model_failover(tmp_path):
    # Failover on 429 switches to fallback model and finishes
    client = RecordingClient([
        LLMError("rate limited", status=429),
        Completion(text="recovered on fallback", usage=Usage(prompt=1000, completion=500)),
    ])
    settings = Settings(model="claude-sonnet-4", fallback_models=["deepseek-chat"])
    agent = Agent(client, "claude-sonnet-4", tmp_path, settings)
    session = Session("s_fb", str(tmp_path))
    events = asyncio.run(_collect(agent.run(session, "hi")))
    switched = [e for e in events if isinstance(e, ModelSwitched)]
    assert len(switched) == 1 and switched[0].old_model == "claude-sonnet-4" and switched[0].new_model == "deepseek-chat"
    assert isinstance(events[-1], Done)

    # Budget guard blocks next step when cost_usd >= session_budget
    session.cost_usd = 2.0
    settings.session_budget = 1.5
    client2 = RecordingClient([Completion(text="should not run")])
    agent2 = Agent(client2, "claude-sonnet-4", tmp_path, settings)
    events2 = asyncio.run(_collect(agent2.run(session, "more work")))
    assert isinstance(events2[-1], AgentError) and not client2.calls


def test_store_fork_usage_summary_and_rewind(tmp_path):
    f = tmp_path / "f.txt"
    f.write_text("v1", encoding="utf-8")
    store = Store(tmp_path / "sessions.db")
    s1 = store.create(str(tmp_path), "deepseek-chat")
    client = RecordingClient([
        Completion(tool_calls=[ToolCall("w1", "write", json.dumps({"path": "f.txt", "content": "v2"}))]),
        Completion(text="changed to v2", usage=Usage(prompt=500, completion=100)),
        Completion(tool_calls=[ToolCall("w2", "write", json.dumps({"path": "f.txt", "content": "v3"}))]),
        Completion(text="changed to v3", usage=Usage(prompt=600, completion=100)),
    ])

    async def allow(_req):
        return "once"

    agent = Agent(client, "deepseek-chat", tmp_path, Settings(), ask=allow)
    agent.ctx.mark_read(f)
    asyncio.run(_collect(agent.run(s1, "turn 1")))
    asyncio.run(_collect(agent.run(s1, "turn 2")))
    assert f.read_text() == "v3"

    # Fork keeps full messages independently
    s_fork = store.fork(s1, title="Experiment")
    assert s_fork.id != s1.id and s_fork.title == "Experiment" and len(s_fork.messages) == len(s1.messages)

    # Usage summary aggregates tokens and cost
    summary = store.usage_summary(days=1)
    assert summary["sessions"] >= 1 and summary["tokens_in"] == 1100 and summary["cost_usd"] > 0

    # Rewind 1 turn restores file from v3 -> v2 AND drops turn 2 from messages
    res = agent.rewind(s1, turns_back=1)
    assert res is not None and res.turns_reverted == 1 and "f.txt" in res.restored
    assert f.read_text() == "v2"
    assert len(s1.messages) < len(s_fork.messages)
    store.close()


def test_custom_command_frontmatter_and_shell_injection(tmp_path):
    folder = tmp_path / ".anixcode" / "commands"
    folder.mkdir(parents=True)
    (folder / "quick.md").write_text(
        "---\ndescription: fast status check\nmodel: fast\nmode: plan\n---\nEcho: !`echo hello_from_shell`\nArg: $ARGUMENTS",
        encoding="utf-8",
    )
    cmds = commands.all_commands(tmp_path, None)
    for name in ("cost", "context", "budget", "smallmodel", "fallback", "diff", "copy", "fork", "rewind"):
        assert commands.find(name, cmds) is not None, f"missing command /{name}"
    assert commands.find("eco", cmds) is None
    q = commands.find("quick", cmds)
    assert q is not None and q.model == "fast" and q.mode == "plan"
    rendered = commands.render(q.template, "extra", root=tmp_path)
    assert "hello_from_shell" in rendered and "Arg: extra" in rendered
    assert commands.extract_last_code_block("hi\n```python\nx = 1\n```\nbye") == "x = 1"


async def _collect(agen):
    return [ev async for ev in agen]
