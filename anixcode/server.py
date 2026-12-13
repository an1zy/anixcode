"""Local Client-Server runtime for ANIX Code: zero-dependency asyncio HTTP + SSE + OpenAPI 3.1 + Web UI.

Run `anixcode serve` to expose the Agent runtime over HTTP/SSE so TUI (`anixcode attach`),
a browser Web UI (`GET /`), IDE extensions, or a future Desktop app can share the exact same
sessions, tools, MCP servers, checkpoints, and LSP diagnostics.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from . import __version__
from .agent import (
    Agent, AgentError, Compacted, Compacting, Done, GoalProgress, ModelSwitched, PermissionRequest,
    StepFinished, TodosUpdated, ToolFinished, ToolOutputDelta, ToolStarted,
)
from .llm import ReasoningDelta, Retrying, TextDelta
from .storage import Session, Store

MAX_BODY_BYTES = 10 * 1024 * 1024

_STATUS_TEXT = {
    200: "OK", 201: "Created", 204: "No Content",
    400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
    405: "Method Not Allowed", 409: "Conflict", 413: "Payload Too Large",
    500: "Internal Server Error",
}


def openapi_spec(base_url: str = "http://127.0.0.1:4096") -> dict[str, Any]:
    """Return an OpenAPI 3.1 contract describing the ANIX Code local server."""
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "ANIX Code Runtime API",
            "version": __version__,
            "description": "Local client-server HTTP + SSE API for ANIX Code coding agent sessions.",
        },
        "servers": [{"url": base_url}],
        "paths": {
            "/health": {"get": {"summary": "Runtime health, model, MCP, and diagnostics status"}},
            "/openapi.json": {"get": {"summary": "OpenAPI 3.1 specification"}},
            "/sessions": {
                "get": {"summary": "List sessions for the active project"},
                "post": {"summary": "Create a new session"},
            },
            "/sessions/{id}": {
                "get": {"summary": "Fetch session metadata and message history"},
                "patch": {"summary": "Rename a session"},
                "delete": {"summary": "Delete a session and its history"},
            },
            "/sessions/{id}/messages": {
                "post": {"summary": "Send a user prompt and stream AgentEvent SSE events"},
            },
            "/sessions/{id}/abort": {"post": {"summary": "Abort an in-flight agent run"}},
            "/sessions/{id}/mode": {"post": {"summary": "Switch session agent mode (build/plan)"}},
            "/sessions/{id}/undo": {"post": {"summary": "Undo last file edits"}},
            "/sessions/{id}/redo": {"post": {"summary": "Redo last undone file edits"}},
            "/sessions/{id}/rewind": {"post": {"summary": "Rewind N conversation turns and file edits"}},
            "/sessions/{id}/fork": {"post": {"summary": "Fork a session into a new branch"}},
            "/sessions/{id}/compact": {"post": {"summary": "Force context compaction"}},
            "/permissions/{request_id}": {"post": {"summary": "Approve or deny a pending tool permission"}},
        },
    }


def _session_dict(s: Session, include_messages: bool = False) -> dict[str, Any]:
    data: dict[str, Any] = {
        "id": s.id,
        "cwd": s.cwd,
        "title": s.title,
        "model": s.model,
        "created": s.created,
        "updated": s.updated,
        "tokens_in": s.tokens_in,
        "tokens_out": s.tokens_out,
        "tokens_cached": s.tokens_cached,
        "cost_usd": round(s.cost_usd, 6),
        "message_count": len(s.messages) if s.messages else s.message_count,
    }
    if include_messages:
        data["messages"] = s.messages
    return data


def _format_sse(event: str, payload: dict[str, Any]) -> bytes:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n".encode("utf-8")


@dataclass
class _PendingPermission:
    request_id: str
    req: PermissionRequest
    future: asyncio.Future[str]


class AnixServer:
    """Asyncio HTTP/1.1 + SSE server exposing an Agent runtime and SQLite Store."""

    def __init__(self, agent: Agent, store: Store, host: str = "127.0.0.1", port: int = 4096,
                 token: str = "", mcp_summary: list[tuple[str, bool, str]] | None = None) -> None:
        self.agent = agent
        self.store = store
        self.host = host
        self.port = port
        # Require a token automatically if binding beyond loopback
        self.token = token or ("" if host in ("127.0.0.1", "localhost", "::1") else secrets.token_urlsafe(18))
        self.mcp_summary = mcp_summary or []
        self._server: asyncio.Server | None = None
        self._sessions: dict[str, Session] = {}
        self._running: dict[str, asyncio.Task[Any]] = {}
        self._permissions: dict[str, _PendingPermission] = {}
        self._active_stream_queues: dict[str, asyncio.Queue[tuple[str, dict[str, Any]]]] = {}
        self.agent.ask = self._ask_permission

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_conn, self.host, self.port)
        socks = self._server.sockets
        if socks:
            self.port = int(socks[0].getsockname()[1])

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def close(self) -> None:
        for task in list(self._running.values()):
            task.cancel()
        for pend in list(self._permissions.values()):
            if not pend.future.done():
                pend.future.set_result("deny")
        self._permissions.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    def _get_session(self, session_id: str) -> Session | None:
        if session_id in self._sessions:
            return self._sessions[session_id]
        loaded = self.store.load(session_id)
        if loaded is not None:
            self._sessions[session_id] = loaded
        return loaded

    async def _ask_permission(self, req: PermissionRequest) -> str:
        req_id = uuid.uuid4().hex[:12]
        fut: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._permissions[req_id] = _PendingPermission(req_id, req, fut)
        payload = {
            "request_id": req_id,
            "tool": req.tool,
            "kind": req.kind,
            "title": req.title,
            "preview": req.preview or "",
            "danger": req.danger,
            "warnings": req.warnings,
            "call_id": req.call_id,
        }
        # Push permission prompt to active SSE listener(s)
        for q in list(self._active_stream_queues.values()):
            q.put_nowait(("permission", payload))
        try:
            return await fut
        finally:
            self._permissions.pop(req_id, None)

    def _authorized(self, headers: dict[str, str], query: dict[str, list[str]]) -> bool:
        if not self.token:
            return True
        auth = headers.get("authorization", "")
        if auth == f"Bearer {self.token}":
            return True
        qtok = (query.get("token") or [""])[0]
        return bool(qtok and secrets.compare_digest(qtok, self.token))

    async def _send_response(self, writer: asyncio.StreamWriter, status: int, body: bytes,
                             content_type: str = "application/json; charset=utf-8") -> None:
        reason = _STATUS_TEXT.get(status, "OK")
        headers = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
            f"Access-Control-Allow-Methods: GET, POST, PATCH, DELETE, OPTIONS\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(headers + body)
        await writer.drain()

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await self._send_response(writer, status, body)

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=15.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1").strip().split(" ", 2)
            if len(parts) < 2:
                await self._send_json(writer, 400, {"error": "malformed request"})
                return
            method, raw_target = parts[0].upper(), parts[1]
            headers: dict[str, str] = {}
            while True:
                hline = await asyncio.wait_for(reader.readline(), timeout=15.0)
                if not hline or hline in (b"\r\n", b"\n"):
                    break
                k, _, v = hline.decode("latin-1").partition(":")
                headers[k.strip().lower()] = v.strip()

            if method == "OPTIONS":
                await self._send_response(writer, 204, b"", content_type="text/plain")
                return

            parsed = urlparse(raw_target)
            path = parsed.path.rstrip("/") or "/"
            query = parse_qs(parsed.query)

            if path == "/" and method == "GET":
                await self._send_response(writer, 200, WEB_UI_HTML.encode("utf-8"),
                                          content_type="text/html; charset=utf-8")
                return
            if path == "/openapi.json" and method == "GET":
                await self._send_json(writer, 200, openapi_spec(self.url))
                return

            if not self._authorized(headers, query):
                await self._send_json(writer, 401, {"error": "unauthorized"})
                return

            body_bytes = b""
            cl_raw = headers.get("content-length")
            if cl_raw:
                try:
                    cl = int(cl_raw)
                except ValueError:
                    await self._send_json(writer, 400, {"error": "invalid content-length"})
                    return
                if cl > MAX_BODY_BYTES:
                    await self._send_json(writer, 413, {"error": "payload too large"})
                    return
                if cl > 0:
                    body_bytes = await asyncio.wait_for(reader.readexactly(cl), timeout=30.0)

            data: dict[str, Any] = {}
            if body_bytes:
                try:
                    loaded = json.loads(body_bytes.decode("utf-8"))
                    if isinstance(loaded, dict):
                        data = loaded
                except ValueError:
                    await self._send_json(writer, 400, {"error": "invalid json"})
                    return

            await self._route(method, path, data, writer)
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        except Exception as e:
            try:
                await self._send_json(writer, 500, {"error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _route(self, method: str, path: str, data: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        if path == "/health" and method == "GET":
            diag_tools = self.agent.diagnostics.available_tools() if self.agent.diagnostics else []
            await self._send_json(writer, 200, {
                "ok": True,
                "version": __version__,
                "root": str(self.agent.ctx.root),
                "provider": self.agent.provider,
                "model": self.agent.model,
                "mode": self.agent.mode,
                "diagnostics": [{"name": n, "kind": k} for n, k in diag_tools],
                "mcp": [{"name": n, "ok": ok, "detail": d} for n, ok, d in self.mcp_summary],
            })
            return

        if path == "/sessions" and method == "GET":
            rows = self.store.list(cwd=str(self.agent.ctx.root))
            await self._send_json(writer, 200, {"sessions": [_session_dict(s) for s in rows]})
            return

        if path == "/sessions" and method == "POST":
            s = self.store.create(str(self.agent.ctx.root), str(data.get("model") or self.agent.model))
            self._sessions[s.id] = s
            await self._send_json(writer, 201, _session_dict(s))
            return

        segs = [s for s in path.split("/") if s]
        if len(segs) >= 2 and segs[0] == "permissions" and method == "POST":
            req_id = segs[1]
            pend = self._permissions.get(req_id)
            if pend is None:
                await self._send_json(writer, 404, {"error": "permission request not found"})
                return
            decision = str(data.get("decision") or "deny")
            if decision not in ("once", "always", "deny"):
                decision = "deny"
            pend.req.feedback = str(data.get("feedback") or "")
            if not pend.future.done():
                pend.future.set_result(decision)
            await self._send_json(writer, 200, {"ok": True, "decision": decision})
            return

        if len(segs) >= 2 and segs[0] == "sessions":
            sid = segs[1]
            session = self._get_session(sid)
            if session is None:
                await self._send_json(writer, 404, {"error": "session not found"})
                return
            if len(segs) == 2 and method == "GET":
                await self._send_json(writer, 200, _session_dict(session, include_messages=True))
                return
            if len(segs) == 2 and method == "PATCH":
                title = str(data.get("title") or "").strip()
                if not title:
                    await self._send_json(writer, 400, {"error": "title is required"})
                    return
                session.title = title[:80]
                self.store.rename(sid, session.title)
                await self._send_json(writer, 200, _session_dict(session))
                return
            if len(segs) == 2 and method == "DELETE":
                task = self._running.pop(sid, None)
                if task and not task.done():
                    task.cancel()
                self._sessions.pop(sid, None)
                ok = self.store.delete(sid)
                await self._send_json(writer, 200, {"ok": ok})
                return
            sub = segs[2] if len(segs) == 3 else ""
            if sub == "messages" and method == "POST":
                await self._stream_message(session, data, writer)
                return
            if sub == "abort" and method == "POST":
                task = self._running.get(sid)
                if task and not task.done():
                    task.cancel()
                    await self._send_json(writer, 200, {"ok": True, "aborted": True})
                else:
                    await self._send_json(writer, 200, {"ok": True, "aborted": False})
                return
            if sub == "mode" and method == "POST":
                mode = str(data.get("mode") or "").lower()
                if mode not in ("build", "plan"):
                    await self._send_json(writer, 400, {"error": "mode must be 'build' or 'plan'"})
                    return
                self.agent.mode = mode  # type: ignore[assignment]
                await self._send_json(writer, 200, {"ok": True, "mode": mode})
                return
            if sub == "undo" and method == "POST":
                res = self.agent.undo(session)
                if res is None:
                    await self._send_json(writer, 200, {"ok": False, "restored": [], "deleted": []})
                else:
                    await self._send_json(writer, 200, {"ok": True, "restored": res.restored, "deleted": res.deleted})
                return
            if sub == "redo" and method == "POST":
                res = self.agent.redo(session)
                if res is None:
                    await self._send_json(writer, 200, {"ok": False, "restored": [], "deleted": []})
                else:
                    await self._send_json(writer, 200, {"ok": True, "restored": res.restored, "deleted": res.deleted})
                return
            if sub == "rewind" and method == "POST":
                turns = max(1, int(data.get("turns") or 1))
                res = self.agent.rewind(session, turns_back=turns)
                if res is None:
                    await self._send_json(writer, 200, {"ok": False})
                else:
                    await self._send_json(writer, 200, {
                        "ok": True, "turns_reverted": res.turns_reverted, "messages_removed": res.messages_removed,
                        "restored": res.restored, "deleted": res.deleted,
                    })
                return
            if sub == "fork" and method == "POST":
                forked = self.store.fork(session, title=str(data.get("title") or ""))
                self._sessions[forked.id] = forked
                await self._send_json(writer, 201, _session_dict(forked))
                return
            if sub == "compact" and method == "POST":
                res = await self.agent.compact(session, force=True)
                await self._send_json(writer, 200, {
                    "ok": res is not None,
                    "before": res.before if res else 0,
                    "after": res.after if res else 0,
                    "summarized": res.summarized if res else False,
                })
                return

        await self._send_json(writer, 404, {"error": "not found"})

    async def _stream_message(self, session: Session, data: dict[str, Any], writer: asyncio.StreamWriter) -> None:
        prompt = str(data.get("prompt") or "").strip()
        if not prompt:
            await self._send_json(writer, 400, {"error": "prompt is required"})
            return
        if session.id in self._running and not self._running[session.id].done():
            await self._send_json(writer, 409, {"error": "session is already running"})
            return

        goal_mode = bool(data.get("goal"))
        model_override = str(data.get("model") or "")

        sse_headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(sse_headers)
        await writer.drain()

        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()
        self._active_stream_queues[session.id] = queue  # type: ignore[assignment]

        async def _producer() -> None:
            try:
                stream = (
                    self.agent.run_goal(session, prompt)
                    if goal_mode
                    else self.agent.run(session, prompt, model_override=model_override)
                )
                async for ev in stream:
                    item = _event_to_sse(ev, session)
                    if item is not None:
                        queue.put_nowait(item)
            except asyncio.CancelledError:
                queue.put_nowait(("aborted", {"session_id": session.id}))
            except Exception as e:
                queue.put_nowait(("error", {"message": f"{type(e).__name__}: {e}"}))
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(_producer())
        self._running[session.id] = task
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_name, payload = item
                writer.write(_format_sse(ev_name, payload))
                await writer.drain()
        except (ConnectionError, OSError):
            task.cancel()
        finally:
            self._active_stream_queues.pop(session.id, None)
            self._running.pop(session.id, None)
            if not task.done():
                task.cancel()


def _event_to_sse(ev: Any, session: Session) -> tuple[str, dict[str, Any]] | None:
    if isinstance(ev, TextDelta):
        return "text", {"text": ev.text}
    if isinstance(ev, ReasoningDelta):
        return "reasoning", {"text": ev.text}
    if isinstance(ev, ToolStarted):
        return "tool_start", {"id": ev.call_id, "tool": ev.tool, "title": ev.title, "kind": ev.kind, "dangerous": ev.dangerous}
    if isinstance(ev, ToolOutputDelta):
        return "tool_output", {"id": ev.call_id, "tool": ev.tool, "chunk": ev.chunk}
    if isinstance(ev, ToolFinished):
        return "tool_end", {
            "id": ev.call_id, "tool": ev.tool, "title": ev.result.title, "error": ev.result.error,
            "diff": ev.result.diff or "", "added": ev.result.added, "removed": ev.result.removed,
            "output": ev.result.output[:4000],
        }
    if isinstance(ev, TodosUpdated):
        return "todos", {"items": ev.items}
    if isinstance(ev, GoalProgress):
        return "goal", {"round": ev.round, "max_rounds": ev.max_rounds, "status": ev.status}
    if isinstance(ev, ModelSwitched):
        return "model_switched", {"old": ev.old_model, "new": ev.new_model, "reason": ev.reason}
    if isinstance(ev, Retrying):
        return "retrying", {"attempt": ev.attempt, "max_attempts": ev.max_attempts, "delay": ev.delay, "reason": ev.reason}
    if isinstance(ev, Compacting):
        return "compacting", {}
    if isinstance(ev, Compacted):
        return "compacted", {"before": ev.before, "after": ev.after, "summarized": ev.summarized}
    if isinstance(ev, StepFinished):
        return "step", {"tokens_in": ev.tokens_in, "tokens_out": ev.tokens_out, "cost_usd": round(session.cost_usd, 6)}
    if isinstance(ev, AgentError):
        return "error", {"message": ev.message}
    if isinstance(ev, Done):
        return "done", {
            "session_id": session.id, "tokens_in": session.tokens_in, "tokens_out": session.tokens_out,
            "tokens_cached": session.tokens_cached, "cost_usd": round(session.cost_usd, 6),
        }
    return None


class RemoteAnixClient:
    """Thin async HTTP + SSE client for `anixcode serve` (used by `anixcode attach` and scripts)."""

    def __init__(self, base_url: str, token: str = "", timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._http = httpx.AsyncClient(
            base_url=self.base_url, headers=headers,
            timeout=httpx.Timeout(connect=10.0, read=timeout, write=30.0, pool=10.0),
        )

    async def aclose(self) -> None:
        await self._http.aclose()

    async def health(self) -> dict[str, Any]:
        r = await self._http.get("/health")
        r.raise_for_status()
        return r.json()

    async def list_sessions(self) -> list[dict[str, Any]]:
        r = await self._http.get("/sessions")
        r.raise_for_status()
        return list(r.json().get("sessions") or [])

    async def get_session(self, session_id: str) -> dict[str, Any]:
        r = await self._http.get(f"/sessions/{session_id}")
        r.raise_for_status()
        return r.json()

    async def rename_session(self, session_id: str, title: str) -> dict[str, Any]:
        r = await self._http.patch(f"/sessions/{session_id}", json={"title": title})
        r.raise_for_status()
        return r.json()

    async def delete_session(self, session_id: str) -> dict[str, Any]:
        r = await self._http.delete(f"/sessions/{session_id}")
        r.raise_for_status()
        return r.json()

    async def create_session(self, model: str = "") -> dict[str, Any]:
        r = await self._http.post("/sessions", json={"model": model} if model else {})
        r.raise_for_status()
        return r.json()

    async def set_mode(self, session_id: str, mode: str) -> dict[str, Any]:
        r = await self._http.post(f"/sessions/{session_id}/mode", json={"mode": mode})
        r.raise_for_status()
        return r.json()

    async def undo(self, session_id: str) -> dict[str, Any]:
        r = await self._http.post(f"/sessions/{session_id}/undo")
        r.raise_for_status()
        return r.json()

    async def redo(self, session_id: str) -> dict[str, Any]:
        r = await self._http.post(f"/sessions/{session_id}/redo")
        r.raise_for_status()
        return r.json()

    async def abort(self, session_id: str) -> dict[str, Any]:
        r = await self._http.post(f"/sessions/{session_id}/abort")
        r.raise_for_status()
        return r.json()

    async def resolve_permission(self, request_id: str, decision: str, feedback: str = "") -> dict[str, Any]:
        r = await self._http.post(f"/permissions/{request_id}", json={"decision": decision, "feedback": feedback})
        r.raise_for_status()
        return r.json()

    async def stream_message(self, session_id: str, prompt: str, goal: bool = False
                             ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        async with self._http.stream(
            "POST", f"/sessions/{session_id}/messages", json={"prompt": prompt, "goal": goal},
        ) as r:
            r.raise_for_status()
            event_name = "message"
            data_lines: list[str] = []
            async for line in r.aiter_lines():
                if line == "":
                    if data_lines:
                        raw = "\n".join(data_lines)
                        try:
                            parsed = json.loads(raw)
                        except ValueError:
                            parsed = {"raw": raw}
                        yield event_name, parsed if isinstance(parsed, dict) else {"value": parsed}
                        event_name, data_lines = "message", []
                elif line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())


WEB_UI_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ANIX Code</title>
<style>
  :root { --bg:#0d0e11; --panel:#14161b; --card:#1b1e25; --line:#272b35; --fg:#e6e8ee; --dim:#8b92a3; --acc:#f0a875; --ok:#69db7c; --err:#ff6b6b; --plan:#74c0fc; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; display:flex; flex-direction:column; height:100vh; }
  header { display:flex; align-items:center; gap:10px; padding:10px 16px; border-bottom:1px solid var(--line); background:var(--panel); }
  .brand { font-weight:700; color:var(--acc); }
  .meta { color:var(--dim); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .spacer { flex:1; }
  button { background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font:inherit; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  button.primary { background:var(--acc); color:#111; border-color:var(--acc); font-weight:700; }
  button.danger { border-color:var(--err); color:var(--err); }
  .layout { flex:1; display:flex; min-height:0; }
  aside { width:260px; border-right:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; padding:10px; gap:8px; }
  aside.hidden { display:none; }
  #chatSearch { width:100%; background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:6px 8px; font:inherit; font-size:12px; }
  #chatList { flex:1; overflow:auto; display:flex; flex-direction:column; gap:4px; }
  .chat-item { display:flex; align-items:center; gap:6px; padding:7px 8px; border-radius:6px; cursor:pointer; border:1px solid transparent; font-size:12px; }
  .chat-item:hover { background:var(--card); }
  .chat-item.active { background:var(--card); border-color:var(--acc); }
  .chat-item .title { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .chat-item .del { background:transparent; border:none; color:var(--dim); padding:0 4px; font-size:13px; }
  .chat-item .del:hover { color:var(--err); }
  .maincol { flex:1; display:flex; flex-direction:column; min-width:0; }
  main { flex:1; overflow:auto; padding:16px; max-width:960px; width:100%; margin:0 auto; display:flex; flex-direction:column; gap:10px; }
  .msg { padding:10px 14px; border-radius:8px; white-space:pre-wrap; word-break:break-word; }
  .msg.user { background:var(--card); border-left:3px solid var(--acc); }
  .msg.assistant { background:transparent; padding-left:4px; }
  .msg.error { background:#2a1416; border:1px solid var(--err); color:var(--err); }
  .tool { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:8px 10px; font-size:12px; }
  .tool summary { cursor:pointer; color:var(--dim); }
  .tool pre { margin:8px 0 0; overflow:auto; max-height:260px; color:#c8cedb; }
  #perm { display:none; max-width:960px; width:calc(100% - 32px); margin:0 auto 8px; padding:10px 12px; background:#231b14; border:1px solid var(--acc); border-radius:8px; }
  #perm pre { margin:6px 0; max-height:140px; overflow:auto; font-size:12px; color:#ddd; }
  footer { padding:10px 16px 14px; border-top:1px solid var(--line); background:var(--panel); }
  .composer { max-width:960px; margin:0 auto; display:flex; gap:8px; align-items:flex-end; }
  textarea { flex:1; min-height:46px; max-height:180px; background:var(--card); color:var(--fg); border:1px solid var(--line); border-left:3px solid var(--acc); border-radius:8px; padding:10px 12px; font:inherit; resize:vertical; }
  textarea:focus { outline:none; border-color:var(--acc); }
</style>
</head>
<body>
<header>
  <button id="toggleSidebar">Chats</button>
  <span class="brand">◆ ANIX Code</span>
  <span class="meta" id="info">connecting…</span>
  <span class="spacer"></span>
  <button id="modeBtn">BUILD</button>
  <button id="undoBtn">Undo</button>
  <button id="redoBtn">Redo</button>
  <button id="newBtn">+ New</button>
</header>
<div class="layout">
  <aside id="sidebar">
    <input id="chatSearch" placeholder="Filter chats…" />
    <div id="chatList"></div>
  </aside>
  <div class="maincol">
    <main id="chat"></main>
    <div id="perm">
      <div id="permTitle" style="font-weight:700"></div>
      <pre id="permPreview"></pre>
      <div style="display:flex;gap:8px;margin-top:6px">
        <button class="primary" onclick="decide('once')">Allow</button>
        <button onclick="decide('always')">Always</button>
        <button class="danger" onclick="decide('deny')">Deny</button>
      </div>
    </div>
    <footer>
      <div class="composer">
        <textarea id="prompt" placeholder="Ask ANIX Code… (Enter to send, Shift+Enter for newline)"></textarea>
        <button class="primary" id="sendBtn">Send</button>
        <button class="danger" id="stopBtn" style="display:none">Stop</button>
      </div>
    </footer>
  </div>
</div>
<script>
const tok = new URLSearchParams(location.search).get('token') || '';
const hdrs = tok ? {'Authorization':'Bearer '+tok, 'Content-Type':'application/json'} : {'Content-Type':'application/json'};
let sid = null, mode = 'build', permId = null, busy = false, sessions = [];
const chat = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const chatList = document.getElementById('chatList');
const chatSearch = document.getElementById('chatSearch');
function addEl(cls, txt){ const d=document.createElement('div'); d.className='msg '+cls; d.textContent=txt; chat.appendChild(d); chat.scrollTop=chat.scrollHeight; return d; }
async function api(p, opts={}){ const r=await fetch(p, {headers:hdrs, ...opts}); if(!r.ok) throw new Error('HTTP '+r.status); return r.json(); }
function renderSidebar(){
  const q = (chatSearch.value||'').trim().toLowerCase();
  chatList.innerHTML = '';
  for(const s of sessions){
    if(q && !(s.title||'').toLowerCase().includes(q) && !(s.model||'').toLowerCase().includes(q)) continue;
    const row = document.createElement('div');
    row.className = 'chat-item' + (s.id===sid ? ' active' : '');
    const t = document.createElement('span'); t.className='title'; t.textContent = (s.id===sid ? '● ' : '') + (s.title || 'New chat');
    t.onclick = () => switchChat(s.id);
    const del = document.createElement('button'); del.className='del'; del.textContent='×'; del.title='Delete chat';
    del.onclick = async (e) => { e.stopPropagation(); await deleteChat(s.id); };
    row.appendChild(t); row.appendChild(del); chatList.appendChild(row);
  }
}
async function refreshSessions(){
  const res = await api('/sessions');
  sessions = (res.sessions || []).filter(s => s.id === sid || (s.message_count || 0) > 0);
  renderSidebar();
}
async function switchChat(id){
  if(busy || id===sid) return;
  const s = await api('/sessions/' + id);
  sid = s.id;
  chat.innerHTML = '';
  for(const m of (s.messages || [])){
    if(m.role==='user'){ const txt = typeof m.content==='string' ? m.content : JSON.stringify(m.content); addEl('user', txt.split('\\n\\nAttached by the user:')[0]); }
    else if(m.role==='assistant' && m.content){ addEl('assistant', String(m.content)); }
  }
  await refreshSessions();
}
async function deleteChat(id){
  if(busy) return;
  await api('/sessions/' + id, {method:'DELETE'});
  if(id===sid){
    const res = await api('/sessions');
    const rem = (res.sessions || []).filter(s => (s.message_count || 0) > 0);
    if(rem.length){ await switchChat(rem[0].id); return; }
    const s = await api('/sessions', {method:'POST', body:'{}'}); sid = s.id; chat.innerHTML = '';
  }
  await refreshSessions();
}
async function boot(){
  const h = await api('/health');
  mode = h.mode || 'build';
  document.getElementById('modeBtn').textContent = mode.toUpperCase();
  document.getElementById('info').textContent = `${h.model || 'no model'} · ${h.root}`;
  const res = await api('/sessions');
  const existing = (res.sessions || []).filter(s => (s.message_count || 0) > 0);
  if(existing.length){ await switchChat(existing[0].id); }
  else { const s = await api('/sessions', {method:'POST', body:'{}'}); sid = s.id; await refreshSessions(); }
}
async function decide(d){
  if(!permId) return;
  const id = permId; permId = null;
  document.getElementById('perm').style.display='none';
  await api('/permissions/'+id, {method:'POST', body:JSON.stringify({decision:d})});
}
async function send(){
  const text = promptEl.value.trim();
  if(!text || busy || !sid) return;
  promptEl.value = ''; busy = true;
  document.getElementById('stopBtn').style.display='inline-block';
  addEl('user', text);
  let asst = null; const tools = {};
  try {
    const resp = await fetch(`/sessions/${sid}/messages`, {method:'POST', headers:hdrs, body:JSON.stringify({prompt:text})});
    const reader = resp.body.getReader(); const dec = new TextDecoder(); let buf = '';
    while(true){
      const {value, done} = await reader.read(); if(done) break;
      buf += dec.decode(value, {stream:true});
      let idx;
      while((idx = buf.indexOf('\\n\\n')) !== -1){
        const block = buf.slice(0, idx); buf = buf.slice(idx+2);
        let ev='message', dat='';
        for(const ln of block.split('\\n')){ if(ln.startsWith('event:')) ev=ln.slice(6).trim(); else if(ln.startsWith('data:')) dat+=ln.slice(5).trim(); }
        if(!dat) continue;
        const p = JSON.parse(dat);
        if(ev==='text'){ if(!asst) asst=addEl('assistant',''); asst.textContent+=p.text; }
        else if(ev==='tool_start'){ asst=null; const d=document.createElement('details'); d.className='tool'; d.innerHTML=`<summary>◌ ${p.title}</summary><pre></pre>`; chat.appendChild(d); tools[p.id]=d; }
        else if(ev==='tool_output' && tools[p.id]){ tools[p.id].open=true; tools[p.id].querySelector('pre').textContent+=p.chunk; }
        else if(ev==='tool_end' && tools[p.id]){ const d=tools[p.id]; d.querySelector('summary').textContent=`${p.error?'✗':'✓'} ${d.querySelector('summary').textContent.slice(2)}`; d.querySelector('pre').textContent=p.diff||p.output||''; }
        else if(ev==='permission'){ permId=p.request_id; document.getElementById('permTitle').textContent=`Allow ${p.title}?`; document.getElementById('permPreview').textContent=p.preview||''; document.getElementById('perm').style.display='block'; }
        else if(ev==='error'){ addEl('error', p.message||'error'); }
        chat.scrollTop = chat.scrollHeight;
      }
    }
  } catch(e){ addEl('error', String(e)); }
  busy = false; document.getElementById('stopBtn').style.display='none';
  await refreshSessions();
}
document.getElementById('toggleSidebar').onclick = () => document.getElementById('sidebar').classList.toggle('hidden');
chatSearch.oninput = renderSidebar;
document.getElementById('sendBtn').onclick = send;
document.getElementById('stopBtn').onclick = () => sid && api(`/sessions/${sid}/abort`, {method:'POST'});
document.getElementById('modeBtn').onclick = async () => { mode = mode==='build'?'plan':'build'; await api(`/sessions/${sid}/mode`, {method:'POST', body:JSON.stringify({mode})}); document.getElementById('modeBtn').textContent=mode.toUpperCase(); };
document.getElementById('undoBtn').onclick = async () => { const r=await api(`/sessions/${sid}/undo`, {method:'POST'}); addEl('assistant', r.ok ? 'Undone: '+[...r.restored,...r.deleted].join(', ') : 'Nothing to undo.'); };
document.getElementById('redoBtn').onclick = async () => { const r=await api(`/sessions/${sid}/redo`, {method:'POST'}); addEl('assistant', r.ok ? 'Redone: '+[...r.restored,...r.deleted].join(', ') : 'Nothing to redo.'); };
document.getElementById('newBtn').onclick = async () => { if(busy) return; const s=await api('/sessions', {method:'POST', body:'{}'}); sid=s.id; chat.innerHTML=''; await refreshSessions(); };
promptEl.addEventListener('keydown', e => { if(e.key==='Enter' && !e.shiftKey){ e.preventDefault(); send(); }});
boot();
</script>
</body>
</html>
"""
