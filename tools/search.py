import asyncio
import time
from concurrent.futures import ThreadPoolExecutor

import trafilatura
from ddgs import DDGS
from trafilatura.settings import use_config

# Enough threads that 5 researchers x 3 page fetches never queue behind each other.
_executor = ThreadPoolExecutor(max_workers=24)

# trafilatura defaults to a 30s download timeout with long retry backoff, so one slow
# site could stall a whole run. Keep each download short; extraction timeouts rely on
# signals, which do not work in worker threads, so disable them.
_config = use_config()
_config.set("DEFAULT", "DOWNLOAD_TIMEOUT", "6")
_config.set("DEFAULT", "EXTRACTION_TIMEOUT", "0")

# Hard ceiling per page, including extraction, after which the page is skipped.
PAGE_DEADLINE_S = 8.0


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
        downloaded = trafilatura.fetch_url(url, config=_config)
        if downloaded:
            return trafilatura.extract(
                downloaded, max_tree_size=8000, include_comments=False, config=_config
            )
    except Exception:
        pass
    return None


async def search_web(query: str, max_results: int = 6) -> list[dict]:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_executor, _ddg_search, query, max_results)


async def extract_content(url: str) -> str | None:
    loop = asyncio.get_running_loop()
    try:
        return await asyncio.wait_for(
            loop.run_in_executor(_executor, _extract_content, url), timeout=PAGE_DEADLINE_S
        )
    except asyncio.TimeoutError:
        return None
