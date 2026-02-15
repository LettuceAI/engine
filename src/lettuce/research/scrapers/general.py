"""General web scraper — search via DuckDuckGo, extract via trafilatura."""

from __future__ import annotations

import re
from urllib.parse import quote_plus

import aiohttp
import structlog
import trafilatura

from .wikipedia import ScrapedContent

log = structlog.get_logger()

# Sites to skip (paywalls, login walls, unhelpful results)
_SKIP_DOMAINS = {
    "youtube.com", "facebook.com", "twitter.com", "x.com", "instagram.com",
    "tiktok.com", "pinterest.com", "reddit.com", "linkedin.com",
}

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
}


class GeneralScraper:
    async def search(self, query: str, max_results: int = 5) -> list[ScrapedContent]:
        """Search the web via DuckDuckGo HTML and scrape top results."""
        urls = await self._search_ddg(query, max_results)
        log.info("web_search", query=query, urls_found=len(urls))

        results = []
        for url in urls[:max_results]:
            content = await self.scrape_url(url)
            if content:
                results.append(content)
        return results

    async def _search_ddg(self, query: str, max_results: int = 5) -> list[str]:
        """Get result URLs from DuckDuckGo HTML search."""
        search_url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
        try:
            async with aiohttp.ClientSession(headers=_HEADERS) as session:
                async with session.get(
                    search_url, timeout=aiohttp.ClientTimeout(total=10)
                ) as resp:
                    if resp.status != 200:
                        log.warning("ddg_search_failed", status=resp.status)
                        return []
                    html = await resp.text()

            # Extract result URLs from DuckDuckGo HTML
            # DDG HTML results have links in <a class="result__a" href="...">
            urls = re.findall(r'class="result__a"[^>]*href="([^"]+)"', html)
            # Also try the uddg= redirect param format
            uddg_urls = re.findall(r'uddg=([^&"]+)', html)
            from urllib.parse import unquote
            uddg_urls = [unquote(u) for u in uddg_urls]

            all_urls = []
            seen = set()
            for url in uddg_urls + urls:
                if not url.startswith("http"):
                    continue
                domain = url.split("/")[2].replace("www.", "")
                if domain in _SKIP_DOMAINS:
                    continue
                if url not in seen:
                    seen.add(url)
                    all_urls.append(url)

            return all_urls[:max_results]

        except Exception as e:
            log.warning("ddg_search_error", error=str(e))
            return []

    async def scrape_url(self, url: str) -> ScrapedContent | None:
        """Scrape a URL and extract clean text content."""
        try:
            async with aiohttp.ClientSession(headers=_HEADERS) as session:
                async with session.get(
                    url,
                    timeout=aiohttp.ClientTimeout(total=15),
                    allow_redirects=True,
                ) as resp:
                    if resp.status != 200:
                        return None
                    html = await resp.text()

            text = trafilatura.extract(html, include_comments=False, include_tables=False)
            if not text or len(text) < 100:
                return None

            # Try to get a real title
            title_match = re.search(r"<title[^>]*>([^<]+)</title>", html, re.IGNORECASE)
            title = title_match.group(1).strip() if title_match else url.split("/")[-1]

            log.debug("scraped_url", url=url, chars=len(text))
            return ScrapedContent(
                title=title,
                url=url,
                content=text[:5000],
                source="web",
            )

        except Exception as e:
            log.warning("scrape_error", error=str(e), url=url[:80])
            return None
