import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import trafilatura
from ddgs import DDGS

_executor = ThreadPoolExecutor(max_workers=8)


def _ddg_search(query: str, max_results: int) -> list[dict]:
    """Synchronous DuckDuckGo search with simple retry."""
    for attempt in range(3):
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(query, max_results=max_results, region="wt-wt"))
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    return []


def _extract_content(url: str) -> str | None:
    """Synchronous web content extraction."""
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            return trafilatura.extract(downloaded, max_tree_size=8000, include_comments=False)
    except Exception:
        pass
    return None


async def search_web(query: str, max_results: int = 6) -> list[dict]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, _ddg_search, query, max_results)


async def extract_content(url: str) -> str | None:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, _extract_content, url)
