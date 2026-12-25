"""Tests for the Claude-Mem UltraRAG MCP server against a loopback HTTP mock."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Self

import pytest
import yaml
from aiohttp import web

from ultrarag.client import build, run
from ultrarag.errors import ToolError
from ultrarag.server import local_server_mode

ROOT = Path(__file__).resolve().parents[3]
SERVER_DIR = ROOT / "servers" / "claude_mem"
SERVER_SRC = SERVER_DIR / "src" / "claude_mem.py"


def _load_claude_mem_module():
    spec = importlib.util.spec_from_file_location(
        "ultrarag_claude_mem_test", SERVER_SRC
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with local_server_mode():
        spec.loader.exec_module(module)
    return module


def _unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _MockWorker:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.search_rows: list[dict[str, Any]] = []
        self.semantic_context: str = ""
        self.timeline_text: str = ""
        self.batch_payload: Any = []
        self.saved_bodies: list[dict[str, Any]] = []
        self.app = web.Application()
        self.app.router.add_get("/api/health", self._health)
        self.app.router.add_get("/api/search", self._search)
        self.app.router.add_post("/api/context/semantic", self._semantic)
        self.app.router.add_get("/api/timeline", self._timeline)
        self.app.router.add_post("/api/observations/batch", self._batch)
        self.app.router.add_post("/api/memory/save", self._save)
        self.runner: web.AppRunner | None = None
        self.base_url: str = ""

    def _record(self, request: web.Request, body: Any = None) -> None:
        self.requests.append(
            {
                "method": request.method,
                "path": request.path,
                "query": dict(request.query),
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "body": body,
            }
        )

    async def _health(self, request: web.Request) -> web.Response:
        self._record(request)
        return web.json_response({"status": "ok", "version": "17.18.1"})

    async def _search(self, request: web.Request) -> web.Response:
        self._record(request)
        return web.json_response(
            {
                "observations": self.search_rows,
                "sessions": [],
                "prompts": [],
                "totalResults": len(self.search_rows),
                "query": request.query.get("query", ""),
            }
        )

    async def _semantic(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._record(request, body)
        return web.json_response({"context": self.semantic_context, "count": 2})

    async def _timeline(self, request: web.Request) -> web.Response:
        self._record(request)
        return web.json_response(
            {"content": [{"type": "text", "text": self.timeline_text}]}
        )

    async def _batch(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._record(request, body)
        return web.json_response(self.batch_payload)

    async def _save(self, request: web.Request) -> web.Response:
        body = await request.json()
        self._record(request, body)
        self.saved_bodies.append(body)
        return web.json_response({"id": 901, "status": "saved"})

    async def __aenter__(self) -> Self:
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        port = self.runner.addresses[0][1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self

    async def __aexit__(self, *args: object) -> None:
        if self.runner is not None:
            await self.runner.cleanup()


def test_local_import_does_not_load_mcp() -> None:
    code = f"""
import sys
from ultrarag.server import local_server_mode
import importlib.util

class RejectMCP:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.', 1)[0] in {{'mcp', 'fastmcp'}}:
            raise AssertionError('Unexpected MCP import: ' + fullname)

sys.meta_path.insert(0, RejectMCP())
spec = importlib.util.spec_from_file_location('claude_mem_local', {str(SERVER_SRC)!r})
mod = importlib.util.module_from_spec(spec)
with local_server_mode():
    spec.loader.exec_module(mod)
assert 'save_memory' not in mod.app.tools
assert 'recall' in mod.app.tools
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_strict_project_isolation_and_timeline_exclusivity() -> None:
    mod = _load_claude_mem_module()

    async def exercise() -> None:
        for empty in ("", "   "):
            with pytest.raises(ToolError, match="project"):
                await mod.search(query="auth", project=empty)
            with pytest.raises(ToolError, match="project"):
                await mod.timeline(project=empty, anchor=1)
            with pytest.raises(ToolError, match="project"):
                await mod.get_observations(ids=[1], project=empty)
            with pytest.raises(ToolError, match="project"):
                await mod.recall(q_ls=["auth"], project=empty)
            with pytest.raises(ToolError, match="project"):
                await mod.save_observation(text="note", project=empty)

        with pytest.raises(ToolError, match="mutually exclusive"):
            await mod.timeline(project="proj-a", anchor=12, query="auth")
        with pytest.raises(ToolError, match="either anchor or query"):
            await mod.timeline(project="proj-a")
        with pytest.raises(ToolError, match="positive integer"):
            await mod.timeline(project="proj-a", anchor=0)
        with pytest.raises(ToolError, match="text"):
            await mod.save_observation(text="   ", project="proj-a")

    asyncio.run(exercise())


def test_search_semantic_fallback_and_project_filtering() -> None:
    mod = _load_claude_mem_module()

    async def exercise() -> None:
        async with _MockWorker() as worker:
            # 1) Direct /api/search hit defensively filters cross-project rows.
            worker.search_rows = [
                {"id": 10, "project": "alpha", "title": "JWT", "text": "Use RS256"},
                {"id": 99, "project": "beta", "title": "Leak", "text": "Wrong project"},
            ]
            res = await mod.search(
                query="JWT",
                project="alpha",
                base_url=worker.base_url,
                auth_token="tok-123",
            )
            assert res["status"] == "ok"
            assert res["source"] == "search"
            assert res["ids"] == [10]
            assert [r["id"] for r in res["observations"]] == [10]
            search_req = worker.requests[-1]
            assert search_req["query"]["format"] == "json"
            assert search_req["headers"]["x-claude-mem-token"] == "tok-123"
            assert search_req["headers"]["authorization"] == "Bearer tok-123"
            assert "origin" not in search_req["headers"]
            assert "referer" not in search_req["headers"]

            # 2) Short query (<3 chars) skips /api/context/semantic when /api/search is empty.
            worker.search_rows = []
            worker.requests.clear()
            short = await mod.search(
                query="ab", project="alpha", base_url=worker.base_url
            )
            assert short["observations"] == []
            assert [r["path"] for r in worker.requests] == ["/api/search"]

            # 3) >=3 char query falls back to /api/context/semantic, parses #<id>, and hydrates with countAccess=False.
            worker.requests.clear()
            worker.semantic_context = "## Relevant Past Work\n- #11 Auth flow\n- #12 Token TTL\n- #11 Duplicate"
            worker.batch_payload = {
                "observations": [
                    {"id": 11, "project": "alpha", "title": "Auth", "text": "PKCE"},
                    {"id": 12, "project": "beta", "title": "Leak", "text": "Drop me"},
                ]
            }
            sem = await mod.search(
                query="OAuth PKCE", project="alpha", base_url=worker.base_url
            )
            assert sem["source"] == "semantic"
            assert sem["ids"] == [11]
            assert [r["id"] for r in sem["observations"]] == [11]
            assert [r["path"] for r in worker.requests] == [
                "/api/search",
                "/api/context/semantic",
                "/api/observations/batch",
            ]
            assert worker.requests[1]["body"]["format"] == "index"
            assert worker.requests[2]["body"]["ids"] == [11, 12]
            assert worker.requests[2]["body"]["countAccess"] is False

    asyncio.run(exercise())


def test_timeline_batch_list_and_save_redaction() -> None:
    mod = _load_claude_mem_module()

    async def exercise() -> None:
        async with _MockWorker() as worker:
            health = await mod.health(base_url=worker.base_url)
            assert health["healthy"] is True

            worker.timeline_text = "Before #7 -> Anchor #8 -> After #9"
            tl = await mod.timeline(
                project="alpha",
                anchor=8,
                depth_before=1,
                depth_after=1,
                base_url=worker.base_url,
            )
            assert tl["status"] == "ok"
            assert tl["ids"] == [7, 8, 9]
            assert "query" not in worker.requests[-1]["query"]
            assert worker.requests[-1]["query"]["anchor"] == "8"

            # Batch endpoint returning a raw JSON list ([...]) works too.
            worker.batch_payload = [
                {"id": 7, "project": "alpha", "text": "first"},
                {"id": 999, "project": "other", "text": "filtered"},
            ]
            batch = await mod.get_observations(
                ids=[7, 999], project="alpha", base_url=worker.base_url
            )
            assert [row["id"] for row in batch["observations"]] == [7]
            assert worker.requests[-1]["body"]["countAccess"] is False

            # 3-step recall with include_timeline=True hydrates search + timeline neighbors.
            worker.search_rows = [{"id": 8, "project": "alpha", "title": "Anchor"}]
            worker.batch_payload = [
                {"id": 8, "project": "alpha", "title": "Anchor", "text": "center"},
                {"id": 7, "project": "alpha", "title": "Before", "text": "prior"},
            ]
            recalled = await mod.recall(
                q_ls=["Anchor"],
                project="alpha",
                limit=5,
                include_timeline=True,
                base_url=worker.base_url,
            )
            assert recalled["status"] == "ok"
            assert recalled["ret_psg"] == [["#8 [Anchor] center", "#7 [Before] prior"]]

            # Opt-in save redacts nested <private> blocks and secrets in text, title, and metadata.
            secret_text = (
                "ok <private>outer <private>inner</private> OUTER_LEAK</private> done "
                "Keep this <private>internal password</private> "
                "sk-1234567890abcdef ghp_abcdef1234567890 "
                "AIzaSyD-1234567890abcdefg AKIAIOSFODNN7EXAMPLE "
                "Bearer mysecrettoken12345 bearer lowercase_secret_999 "
                "xoxb-12345678-abcdef"
            )
            saved = await mod.save_observation(
                text=secret_text,
                project="alpha",
                title=(
                    "Config <private>outer_t <private>inner_t</private> TITLE_LEAK</private> "
                    "bearer title_token_999 sk-abcdefghij"
                ),
                metadata={
                    "token": "gho_1234567890abcdef",
                    "auth": "bearer meta_token_999",
                    "nested": ["<private>a <private>b</private> META_LEAK</private>"],
                },
                base_url=worker.base_url,
            )
            assert saved["saved"] is True
            body = worker.saved_bodies[-1]
            assert body["project"] == "alpha"
            assert body["text"].startswith("ok [REDACTED] done ")
            assert body["title"] == "Config [REDACTED] Bearer [REDACTED] [REDACTED]"
            assert body["metadata"]["auth"] == "Bearer [REDACTED]"
            assert body["metadata"]["nested"] == ["[REDACTED]"]
            for forbidden in (
                "OUTER_LEAK",
                "TITLE_LEAK",
                "META_LEAK",
                "</private>",
                "internal password",
                "sk-1234567890abcdef",
                "ghp_abcdef1234567890",
                "AIzaSyD-1234567890abcdefg",
                "AKIAIOSFODNN7EXAMPLE",
                "mysecrettoken12345",
                "lowercase_secret_999",
                "title_token_999",
                "meta_token_999",
                "xoxb-12345678-abcdef",
                "sk-abcdefghij",
                "gho_1234567890abcdef",
            ):
                assert forbidden not in json.dumps(body)

    asyncio.run(exercise())


def test_offline_fallback() -> None:
    mod = _load_claude_mem_module()
    closed_url = f"http://127.0.0.1:{_unused_port()}"

    async def exercise() -> None:
        h = await mod.health(base_url=closed_url, timeout_s=0.5)
        assert h["healthy"] is False
        assert h["status"] == "offline"

        s = await mod.search(
            query="auth", project="alpha", base_url=closed_url, timeout_s=0.5
        )
        assert s["status"] == "offline"
        assert s["observations"] == []

        t = await mod.timeline(
            project="alpha", anchor=5, base_url=closed_url, timeout_s=0.5
        )
        assert t["status"] == "offline"
        assert t["timeline_text"] == ""

        g = await mod.get_observations(
            ids=[5], project="alpha", base_url=closed_url, timeout_s=0.5
        )
        assert g["status"] == "offline"
        assert g["observations"] == []

        r = await mod.recall(
            q_ls=["auth"], project="alpha", base_url=closed_url, timeout_s=0.5
        )
        assert r["status"] == "offline"
        assert r["ret_psg"] == [[]]

        sv = await mod.save_observation(
            text="note", project="alpha", base_url=closed_url, timeout_s=0.5
        )
        assert sv["saved"] is False
        assert sv["status"] == "offline"

    asyncio.run(exercise())


def test_ultrarag_pipeline_build_and_run_local_and_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))
    monkeypatch.setenv(
        "PATH",
        str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
    )

    async def exercise() -> None:
        async with _MockWorker() as worker:
            worker.search_rows = [
                {"id": 21, "project": "alpha", "title": "Gateway", "text": "Use JWT"}
            ]
            worker.batch_payload = [
                {"id": 21, "project": "alpha", "title": "Gateway", "text": "Use JWT"}
            ]
            worker.timeline_text = "Context #22 follow-up"

            server_copy = tmp_path / "claude_mem"
            (server_copy / "src").mkdir(parents=True)
            (server_copy / "src" / "claude_mem.py").write_text(
                SERVER_SRC.read_text(encoding="utf-8"), encoding="utf-8"
            )
            (server_copy / "parameter.yaml").write_text(
                yaml.safe_dump(
                    {
                        "base_url": worker.base_url,
                        "project": "alpha",
                        "auth_token": "",
                        "limit": 3,
                        "depth_before": 1,
                        "depth_after": 1,
                        "include_timeline": False,
                        "timeout_s": 5.0,
                        "q_ls": ["gateway auth"],
                    }
                ),
                encoding="utf-8",
            )
            pipeline_path = tmp_path / "pipeline.yaml"
            pipeline_path.write_text(
                yaml.safe_dump(
                    {
                        "servers": {"claude_mem": str(server_copy)},
                        "pipeline": ["claude_mem.recall"],
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )

            await build(str(pipeline_path), no_mcp=True)
            local_res = await run(str(pipeline_path), no_mcp=True)
            assert local_res["ret_psg"] == [["#21 [Gateway] Use JWT"]]
            assert local_res["status"] == "ok"

            if importlib.util.find_spec("fastmcp") is not None:
                await build(str(pipeline_path))
                mcp_res = await run(str(pipeline_path))
                assert mcp_res["ret_psg"] == local_res["ret_psg"]
                assert mcp_res["status"] == "ok"

    asyncio.run(exercise())
