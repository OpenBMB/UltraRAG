"""Tests for the SearchApi web search backend, run against a local aiohttp server."""

import asyncio
import logging
import sys
from pathlib import Path

import pytest
from aiohttp import web

from ultrarag.errors import ToolError

RETRIEVER_SRC = Path(__file__).resolve().parents[3] / "servers" / "retriever" / "src"
sys.path.insert(0, str(RETRIEVER_SRC))

from websearch_backends import create_websearch_backend


def _search(handler, config, queries, top_k):
    async def main():
        app = web.Application()
        app.router.add_get("/api/v1/search", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        config["base_url"] = f"http://127.0.0.1:{port}/api/v1/search"
        config.setdefault("base_delay", 0)
        try:
            backend = create_websearch_backend(
                "searchapi", logging.getLogger("searchapi"), config=config
            )
            return await backend.search(queries, top_k=top_k)
        finally:
            await runner.cleanup()

    return asyncio.run(main())


def test_search_returns_snippets_with_bearer_key_and_user_agent(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    seen = []

    async def handler(request):
        seen.append(
            (
                dict(request.query),
                request.headers["Authorization"],
                request.headers["User-Agent"],
            )
        )
        q = request.query["q"]
        results = [{"title": f"t{i}", "snippet": f"{q}-{i}"} for i in range(5)]
        results.insert(1, {"title": "no snippet"})
        return web.json_response({"organic_results": results})

    assert _search(handler, {"api_key": "k"}, ["a"], 2) == [["a-0", "a-1"]]
    assert seen == [({"engine": "google", "q": "a"}, "Bearer k", "UltraRAG")]


def test_top_k_above_one_page_fetches_the_next_pages(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    pages = []

    async def handler(request):
        page = int(request.query.get("page", "1"))
        pages.append(page)
        results = [{"snippet": f"p{page}-{i}"} for i in range(10)]
        return web.json_response({"organic_results": results})

    ret = _search(handler, {"api_key": "k"}, ["a"], 15)
    assert pages == [1, 2]
    assert len(ret[0]) == 15
    assert ret[0][10] == "p2-0"


def test_failing_later_page_keeps_the_earlier_passages(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    pages = []

    async def handler(request):
        page = int(request.query.get("page", "1"))
        pages.append(page)
        if page > 1:
            return web.json_response({}, status=503)
        return web.json_response(
            {"organic_results": [{"snippet": f"p1-{i}"} for i in range(10)]}
        )

    ret = _search(handler, {"api_key": "k", "retries": 2}, ["a"], 15)
    assert pages == [1, 2, 2]
    assert ret == [[f"p1-{i}" for i in range(10)]]


def test_no_results_is_an_empty_list(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    calls = []

    async def handler(request):
        calls.append(request.query["q"])
        if request.query["q"] == "a":
            return web.json_response({"error": "Google didn't return any results."})
        return web.json_response({"search_metadata": {"status": "Success"}})

    assert _search(handler, {"api_key": "k"}, ["a", "b"], 20) == [[], []]
    assert sorted(calls) == ["a", "b"]


def test_missing_key_unauthorized_and_api_errors_raise_tool_error(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)

    async def unauthorized(request):
        return web.json_response({"error": "Invalid API key."}, status=401)

    async def rejected(request):
        return web.json_response({"error": "Unsupported `hl` parameter."})

    for handler, config in (
        (unauthorized, {}),
        (unauthorized, {"api_key": "bad"}),
        (rejected, {"api_key": "k"}),
    ):
        with pytest.raises(ToolError):
            _search(handler, config, ["a"], 3)
