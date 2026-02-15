"""Wikipedia scraper using wikipedia-api."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

log = structlog.get_logger()


@dataclass
class ScrapedContent:
    title: str
    url: str
    content: str
    source: str


class WikipediaScraper:
    def __init__(self):
        import wikipediaapi

        self._wiki = wikipediaapi.Wikipedia(
            user_agent="LettuceEngine/0.1 (character research)",
            language="en",
        )

    async def search(self, query: str, max_results: int = 3) -> list[ScrapedContent]:
        """Search Wikipedia and return page contents."""
        results = []

        page = self._wiki.page(query)
        if page.exists():
            results.append(
                ScrapedContent(
                    title=page.title,
                    url=page.fullurl,
                    content=page.text[:5000],
                    source="wikipedia",
                )
            )

            # Also grab linked pages that seem relevant
            for title, linked_page in list(page.links.items())[:max_results - 1]:
                if linked_page.exists():
                    results.append(
                        ScrapedContent(
                            title=linked_page.title,
                            url=linked_page.fullurl,
                            content=linked_page.text[:3000],
                            source="wikipedia",
                        )
                    )

        log.debug("wikipedia_search", query=query, results=len(results))
        return results
