from __future__ import annotations

from urllib.parse import urlparse

from app.models import WebSearchResult


class WebSearchError(RuntimeError):
    pass


class DuckDuckGoSearchTool:
    def search(self, query: str, limit: int = 8) -> list[WebSearchResult]:
        try:
            from ddgs import DDGS
        except Exception as exc:
            raise WebSearchError("ddgs package is not installed. Run: pip install ddgs") from exc

        try:
            with DDGS(timeout=15) as ddgs:
                rows = list(ddgs.text(query, max_results=max(1, min(limit * 2, 20))))
        except Exception as exc:
            raise WebSearchError(f"DuckDuckGo search failed: {exc}") from exc

        results: list[WebSearchResult] = []
        seen: set[str] = set()
        for item in rows:
            url = str(item.get("href") or item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue
            domain = urlparse(url).netloc.lower()
            if "fda.gov" in domain:
                continue
            key = url.lower()
            if key in seen:
                continue
            seen.add(key)
            results.append(
                WebSearchResult(
                    title=title,
                    url=url,
                    snippet=str(item.get("body") or item.get("snippet") or "").strip(),
                    domain=domain,
                    source="DuckDuckGo",
                )
            )
            if len(results) >= limit:
                break
        return results
