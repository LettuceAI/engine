"""Fandom wiki scraper for fictional characters."""

from __future__ import annotations

import aiohttp
from bs4 import BeautifulSoup
import structlog

from .wikipedia import ScrapedContent

log = structlog.get_logger()


class FandomScraper:
    async def search(self, query: str, wiki_name: str = "") -> list[ScrapedContent]:
        """Search Fandom wikis. wiki_name is the subdomain (e.g., 'harrypotter')."""
        results = []

        if not wiki_name:
            log.debug("fandom_no_wiki_name", query=query)
            return results

        url = f"https://{wiki_name}.fandom.com/wiki/{query.replace(' ', '_')}"

        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status != 200:
                        log.debug("fandom_not_found", url=url, status=resp.status)
                        return results
                    html = await resp.text()

            soup = BeautifulSoup(html, "html.parser")

            # Extract main content
            content_div = soup.find("div", class_="mw-parser-output")
            if content_div:
                # Remove tables, navboxes, etc.
                for tag in content_div.find_all(["table", "nav", "aside"]):
                    tag.decompose()
                text = content_div.get_text(separator="\n", strip=True)
                results.append(
                    ScrapedContent(
                        title=query,
                        url=url,
                        content=text[:5000],
                        source=f"fandom:{wiki_name}",
                    )
                )

        except Exception as e:
            log.warning("fandom_scrape_error", error=str(e), url=url)

        return results
