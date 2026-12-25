"""UltraRAG MCP server bridging progressive-disclosure memory via Claude-Mem."""

import os
import re
from typing import Any
from urllib.parse import urlparse

import httpx

from ultrarag.errors import ToolError
from ultrarag.server import UltraRAG_MCP_Server

app = UltraRAG_MCP_Server("claude_mem")

DEFAULT_BASE_URL = "http://127.0.0.1:37777"

_ID_RE = re.compile(r"#(\d+)\b")
_PRIVATE_BLOCK_RE = re.compile(
    r"<private\b[^>]*>(?:(?!</?private\b).)*?</private\s*>",
    re.IGNORECASE | re.DOTALL,
)
_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_SECRET_PATTERNS = (
    _PEM_BLOCK_RE,
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{10,}"),
    re.compile(r"\bgh[pou]_[A-Za-z0-9]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{16,}"),
    re.compile(r"\bAKIA[0-9A-Z]{12,}"),
    re.compile(r"\bxox[bpas]-[0-9A-Za-z-]{8,}"),
)


def _require_project(project: str) -> str:
    cleaned = str(project or "").strip()
    if not cleaned:
        raise ToolError("project must be a non-empty string for per-project isolation.")
    return cleaned


def _normalize_base_url(base_url: str) -> str:
    raw = str(base_url or os.getenv("CLAUDE_MEM_URL", "") or DEFAULT_BASE_URL).strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ToolError(f"Invalid Claude-Mem base_url: {raw!r}")
    return raw.rstrip("/")


def _build_headers(auth_token: str = "") -> dict[str, str]:
    token = str(auth_token or os.getenv("CLAUDE_MEM_TOKEN", "")).strip()
    headers = {"Accept": "application/json"}
    if token:
        headers["X-Claude-Mem-Token"] = token
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _redact_text(value: str) -> str:
    redacted = value
    while True:
        updated = _PRIVATE_BLOCK_RE.sub("[REDACTED]", redacted)
        if updated == redacted:
            break
        redacted = updated
    for pattern in _SECRET_PATTERNS:
        if pattern.pattern.startswith(r"\bBearer"):
            redacted = pattern.sub("Bearer [REDACTED]", redacted)
        else:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _redact_value(v) for k, v in value.items()}
    return value


def _filter_by_project(rows: list[Any], project: str) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        row_project = row.get("project")
        if row_project is not None and str(row_project).strip() != project:
            continue
        filtered.append(row)
    return filtered


def _extract_ids(observations: list[dict[str, Any]]) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for row in observations:
        raw_id = row.get("id")
        if (
            isinstance(raw_id, int)
            and not isinstance(raw_id, bool)
            and raw_id > 0
            and raw_id not in seen
        ):
            seen.add(raw_id)
            ids.append(raw_id)
    return ids


def _parse_ids_from_text(text: str, limit: int) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for match in _ID_RE.findall(text):
        obs_id = int(match)
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
            if len(ids) >= limit:
                break
    return ids


def _parse_observations_payload(payload: Any, project: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return _filter_by_project(payload, project)
    if isinstance(payload, dict):
        rows = payload.get("observations")
        if isinstance(rows, list):
            return _filter_by_project(rows, project)
    return []


def _extract_timeline_text(payload: Any) -> str:
    if isinstance(payload, str):
        return payload
    if isinstance(payload, dict):
        content = payload.get("content")
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                return "\n".join(parts)
        if isinstance(payload.get("text"), str):
            return payload["text"]
    return ""


async def _fetch_observations_batch(
    client: httpx.AsyncClient,
    base_url: str,
    headers: dict[str, str],
    ids: list[int],
    project: str,
    limit: int,
) -> list[dict[str, Any]]:
    if not ids:
        return []
    response = await client.post(
        f"{base_url}/api/observations/batch",
        headers=headers,
        json={
            "ids": ids,
            "project": project,
            "countAccess": False,
            "limit": limit,
        },
    )
    response.raise_for_status()
    return _parse_observations_payload(response.json(), project)


@app.tool(output="base_url,timeout_s->healthy,status,worker")
async def health(
    base_url: str = DEFAULT_BASE_URL,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Check Claude-Mem local worker liveness via GET /api/health."""
    url = _normalize_base_url(base_url)
    timeout = max(float(timeout_s), 0.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{url}/api/health",
                headers={"Accept": "application/json"},
            )
            response.raise_for_status()
            payload = response.json() if response.content else {}
            if not isinstance(payload, dict):
                payload = {"raw": payload}
            return {"healthy": True, "status": "ok", "worker": payload}
    except (httpx.HTTPError, OSError, ValueError) as exc:
        app.logger.warning("Claude-Mem worker health check failed: %s", exc)
        return {"healthy": False, "status": "offline", "worker": {"error": str(exc)}}


@app.tool(
    output="query,project,limit,obs_type,base_url,auth_token,timeout_s->observations,ids,source,status"
)
async def search(
    query: str,
    project: str,
    limit: int = 5,
    obs_type: str = "",
    base_url: str = DEFAULT_BASE_URL,
    auth_token: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Search Claude-Mem observations (Step 1 index + semantic fallback)."""
    clean_project = _require_project(project)
    url = _normalize_base_url(base_url)
    headers = _build_headers(auth_token)
    clean_query = str(query or "").strip()
    safe_limit = max(int(limit), 1)
    timeout = max(float(timeout_s), 0.5)

    if not clean_query:
        return {"observations": [], "ids": [], "source": "empty", "status": "ok"}

    params: dict[str, Any] = {
        "query": clean_query,
        "project": clean_project,
        "limit": safe_limit,
        "format": "json",
    }
    if str(obs_type or "").strip():
        params["type"] = str(obs_type).strip()

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{url}/api/search",
                headers=headers,
                params=params,
            )
            response.raise_for_status()
            observations = _parse_observations_payload(response.json(), clean_project)
            if observations:
                observations = observations[:safe_limit]
                return {
                    "observations": observations,
                    "ids": _extract_ids(observations),
                    "source": "search",
                    "status": "ok",
                }

            if len(clean_query) >= 3:
                sem_response = await client.post(
                    f"{url}/api/context/semantic",
                    headers=headers,
                    json={
                        "q": clean_query,
                        "project": clean_project,
                        "limit": safe_limit,
                        "format": "index",
                    },
                )
                sem_response.raise_for_status()
                sem_payload = sem_response.json()
                context_text = (
                    str(sem_payload.get("context", ""))
                    if isinstance(sem_payload, dict)
                    else ""
                )
                parsed_ids = _parse_ids_from_text(context_text, safe_limit)
                if parsed_ids:
                    hydrated = await _fetch_observations_batch(
                        client,
                        url,
                        headers,
                        parsed_ids,
                        clean_project,
                        safe_limit,
                    )
                    return {
                        "observations": hydrated[:safe_limit],
                        "ids": _extract_ids(hydrated) or parsed_ids,
                        "source": "semantic",
                        "status": "ok",
                    }
            return {"observations": [], "ids": [], "source": "search", "status": "ok"}
    except (httpx.HTTPError, OSError, ValueError) as exc:
        app.logger.warning("Claude-Mem search failed (offline fallback): %s", exc)
        return {"observations": [], "ids": [], "source": "offline", "status": "offline"}


@app.tool(
    output="project,anchor,query,depth_before,depth_after,base_url,auth_token,timeout_s->timeline_text,ids,status"
)
async def timeline(
    project: str,
    anchor: int | None = None,
    query: str = "",
    depth_before: int = 2,
    depth_after: int = 2,
    base_url: str = DEFAULT_BASE_URL,
    auth_token: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Fetch chronological context around an anchor ID or query (mutually exclusive)."""
    clean_project = _require_project(project)
    url = _normalize_base_url(base_url)
    headers = _build_headers(auth_token)
    clean_query = str(query or "").strip()

    if anchor is not None and clean_query:
        raise ToolError("anchor and query are mutually exclusive for /api/timeline.")
    if anchor is None and not clean_query:
        raise ToolError("Provide either anchor or query for /api/timeline.")
    if anchor is not None and (isinstance(anchor, bool) or int(anchor) <= 0):
        raise ToolError("anchor must be a positive integer.")

    params: dict[str, Any] = {
        "project": clean_project,
        "depth_before": max(int(depth_before), 0),
        "depth_after": max(int(depth_after), 0),
    }
    if anchor is not None:
        params["anchor"] = int(anchor)
    else:
        params["query"] = clean_query

    timeout = max(float(timeout_s), 0.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{url}/api/timeline",
                headers=headers,
                params=params,
            )
            response.raise_for_status()
            timeline_text = _extract_timeline_text(response.json())
            return {
                "timeline_text": timeline_text,
                "ids": _parse_ids_from_text(timeline_text, 50),
                "status": "ok",
            }
    except (httpx.HTTPError, OSError, ValueError) as exc:
        app.logger.warning("Claude-Mem timeline failed (offline fallback): %s", exc)
        return {"timeline_text": "", "ids": [], "status": "offline"}


@app.tool(output="ids,project,limit,base_url,auth_token,timeout_s->observations,status")
async def get_observations(
    ids: list[int],
    project: str,
    limit: int = 10,
    base_url: str = DEFAULT_BASE_URL,
    auth_token: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Hydrate full observation records via POST /api/observations/batch."""
    clean_project = _require_project(project)
    url = _normalize_base_url(base_url)
    headers = _build_headers(auth_token)
    clean_ids = [
        int(item)
        for item in (ids or [])
        if isinstance(item, int) and not isinstance(item, bool) and item > 0
    ]
    if not clean_ids:
        return {"observations": [], "status": "ok"}

    safe_limit = max(int(limit), len(clean_ids))
    timeout = max(float(timeout_s), 0.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            observations = await _fetch_observations_batch(
                client,
                url,
                headers,
                clean_ids,
                clean_project,
                safe_limit,
            )
            return {"observations": observations, "status": "ok"}
    except (httpx.HTTPError, OSError, ValueError) as exc:
        app.logger.warning(
            "Claude-Mem get_observations failed (offline fallback): %s", exc
        )
        return {"observations": [], "status": "offline"}


@app.tool(
    output="q_ls,project,limit,depth_before,depth_after,include_timeline,base_url,auth_token,timeout_s->ret_psg,observations,status"
)
async def recall(
    q_ls: list[str],
    project: str,
    limit: int = 5,
    depth_before: int = 2,
    depth_after: int = 2,
    include_timeline: bool = False,
    base_url: str = DEFAULT_BASE_URL,
    auth_token: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run 3-step progressive disclosure recall for UltraRAG q_ls -> ret_psg pipelines."""
    clean_project = _require_project(project)
    _normalize_base_url(base_url)

    queries = [str(q or "") for q in (q_ls or [])]
    ret_psg: list[list[str]] = []
    collected: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    overall_status = "ok"

    for query in queries:
        step1 = await search(
            query=query,
            project=clean_project,
            limit=limit,
            base_url=base_url,
            auth_token=auth_token,
            timeout_s=timeout_s,
        )
        if step1["status"] == "offline":
            overall_status = "offline"
            ret_psg.append([])
            continue

        obs_list: list[dict[str, Any]] = list(step1["observations"])
        ids: list[int] = list(step1["ids"])

        if include_timeline and ids:
            step2 = await timeline(
                project=clean_project,
                anchor=ids[0],
                depth_before=depth_before,
                depth_after=depth_after,
                base_url=base_url,
                auth_token=auth_token,
                timeout_s=timeout_s,
            )
            seen_query_ids = set(ids)
            combined_ids = list(ids) + [
                obs_id
                for obs_id in step2.get("ids", [])
                if obs_id not in seen_query_ids
            ]
            target_ids = (
                combined_ids
                if step1["source"] == "search"
                else [
                    obs_id
                    for obs_id in step2.get("ids", [])
                    if obs_id not in seen_query_ids
                ]
            )
            if target_ids:
                step3 = await get_observations(
                    ids=target_ids,
                    project=clean_project,
                    limit=max(int(limit), len(target_ids)),
                    base_url=base_url,
                    auth_token=auth_token,
                    timeout_s=timeout_s,
                )
                if step1["source"] == "search" and step3["observations"]:
                    obs_list = step3["observations"]
                else:
                    obs_list.extend(step3["observations"])
        elif step1["source"] == "search" and ids:
            # Hydrate full observation bodies via batch endpoint with countAccess=False.
            step3 = await get_observations(
                ids=ids,
                project=clean_project,
                limit=max(int(limit), len(ids)),
                base_url=base_url,
                auth_token=auth_token,
                timeout_s=timeout_s,
            )
            if step3["observations"]:
                obs_list = step3["observations"]

        passages: list[str] = []
        for row in obs_list[: max(int(limit), 1)]:
            obs_id = row.get("id")
            title = str(row.get("title") or "").strip()
            body = str(
                row.get("text")
                or row.get("narrative")
                or row.get("summary")
                or row.get("subtitle")
                or ""
            ).strip()
            prefix = f"#{obs_id}" if obs_id is not None else "#"
            line = (
                f"{prefix} [{title}] {body}".strip()
                if title
                else f"{prefix} {body}".strip()
            )
            if line:
                passages.append(line)
            if (
                isinstance(obs_id, int)
                and not isinstance(obs_id, bool)
                and obs_id not in seen_ids
            ):
                seen_ids.add(obs_id)
                collected.append(row)
        ret_psg.append(passages)

    return {
        "ret_psg": ret_psg,
        "observations": collected,
        "status": overall_status,
    }


@app.tool(
    output="text,project,title,metadata,base_url,auth_token,timeout_s->saved,status,response"
)
async def save_observation(
    text: str,
    project: str,
    title: str = "",
    metadata: dict[str, Any] | None = None,
    base_url: str = DEFAULT_BASE_URL,
    auth_token: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Opt-in durable save to POST /api/memory/save after redacting private blocks and secrets."""
    clean_project = _require_project(project)
    url = _normalize_base_url(base_url)
    headers = _build_headers(auth_token)

    clean_text = _redact_text(str(text or "")).strip()
    if not clean_text:
        raise ToolError("text must be a non-empty string.")

    payload: dict[str, Any] = {
        "text": clean_text,
        "project": clean_project,
    }
    clean_title = _redact_text(str(title or "")).strip()
    if clean_title:
        payload["title"] = clean_title
    if metadata:
        payload["metadata"] = _redact_value(dict(metadata))

    timeout = max(float(timeout_s), 0.5)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                f"{url}/api/memory/save",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            body = response.json() if response.content else {}
            if not isinstance(body, dict):
                body = {"raw": body}
            return {"saved": True, "status": "ok", "response": body}
    except (httpx.HTTPError, OSError, ValueError) as exc:
        app.logger.warning(
            "Claude-Mem save_observation failed (offline fallback): %s", exc
        )
        return {"saved": False, "status": "offline", "response": {"error": str(exc)}}


if __name__ == "__main__":
    app.run(transport="stdio")
