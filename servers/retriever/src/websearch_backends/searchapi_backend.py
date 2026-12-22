from __future__ import annotations

import asyncio
import math
import os
from typing import Any, Dict, List, Optional, Sequence

import aiohttp
from ultrarag.errors import ToolError

from .base import BaseWebSearchBackend

# SearchApi answers HTTP 200 with this error when Google has no results.
_NO_RESULTS_ERROR = "Google didn't return any results."
# Google returns at most 10 organic results per page.
_PAGE_SIZE = 10


class SearchApiWebSearchBackend(BaseWebSearchBackend):
    """Web search backend for SearchApi (Google search results)."""

    def __init__(self, config: Optional[Dict[str, Any]], logger, **kwargs: Any) -> None:
        super().__init__(config=config, logger=logger, **kwargs)
        api_key = self.config.get("api_key") or os.environ.get("SEARCHAPI_API_KEY", "")
        if not api_key:
            err_msg = (
                "SEARCHAPI_API_KEY environment variable is not set. "
                "Please set it to use SearchApi."
            )
            self.logger.error(err_msg)
            raise ToolError(err_msg)

        self._api_key = api_key
        self._base_url = self.config.get(
            "base_url", "https://www.searchapi.io/api/v1/search"
        )

    async def search(
        self,
        query_list: Sequence[str],
        top_k: Optional[int] = 5,
        retrieve_thread_num: Optional[int] = 1,
    ) -> List[List[str]]:
        queries = [str(q) for q in query_list]
        if not queries:
            return []
        retries = int(self.config.get("retries", 3))
        base_delay = float(self.config.get("base_delay", 1.0))
        search_kwargs = dict(self.config.get("search_kwargs", {}) or {})
        content_key = self.config.get("content_key", "snippet")
        max_pages = max(1, int(self.config.get("max_pages", 3)))
        effective_top_k = None if top_k is None else int(top_k)
        # More than one page is fetched only when top_k asks for more than a page holds.
        pages = (
            1
            if effective_top_k is None
            else min(max_pages, max(1, math.ceil(effective_top_k / _PAGE_SIZE)))
        )

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": "UltraRAG",
        }

        timeout = self.config.get("timeout", None)
        timeout_cfg = aiohttp.ClientTimeout(total=float(timeout)) if timeout else None

        async with aiohttp.ClientSession(timeout=timeout_cfg) as session:

            async def fetch_page(q: str, page: int) -> List[Dict[str, Any]]:
                params: Dict[str, Any] = {"engine": "google", "q": q, **search_kwargs}
                if page > 1:
                    params["page"] = page
                async with session.get(
                    self._base_url, params=params, headers=headers
                ) as resp:
                    if resp.status in (401, 403):
                        err_msg = (
                            f"Unauthorized ({resp.status}): invalid SEARCHAPI_API_KEY."
                        )
                        self.logger.error(err_msg)
                        raise ToolError(err_msg)
                    resp.raise_for_status()
                    data = await resp.json()
                error = data.get("error")
                if error and error != _NO_RESULTS_ERROR:
                    # Any other error on a 200 is a rejected request (e.g. an invalid
                    # parameter in search_kwargs), so retrying would not help.
                    err_msg = f"SearchApi error: {error}"
                    self.logger.error(err_msg)
                    raise ToolError(err_msg)
                return data.get("organic_results", []) or []

            async def worker_factory(idx: int, q: str):
                delay = base_delay
                # Kept across retries, so a failure on a later page neither refetches
                # nor drops the pages that already arrived.
                psg_ls: List[str] = []
                page = 1
                for attempt in range(retries):
                    try:
                        while page <= pages:
                            results = await fetch_page(q, page)
                            page += 1
                            psg_ls.extend(
                                r.get(content_key)
                                for r in results
                                if r.get(content_key)
                            )
                            if not results or (
                                effective_top_k is not None
                                and len(psg_ls) >= effective_top_k
                            ):
                                break
                        return idx, psg_ls[:effective_top_k]
                    except ToolError:
                        raise
                    except (aiohttp.ClientError, Exception) as e:
                        warn_msg = (
                            f"[searchapi][retry {attempt + 1}] failed (idx={idx}): {e}"
                        )
                        self.logger.warning(warn_msg)
                        await asyncio.sleep(delay)
                        delay *= 2
                return idx, psg_ls[:effective_top_k]

            return await self._parallel_search(
                query_list=queries,
                retrieve_thread_num=retrieve_thread_num or 1,
                desc="SearchApi Searching:",
                worker_factory=worker_factory,
            )
