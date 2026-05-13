from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse
from xml.etree import ElementTree

import requests

from app.models import ApiQuery, NewsArticle


class NewsSearchError(RuntimeError):
    pass


class NewsSearchTool:
    BASE = "https://api.gdeltproject.org"
    GOOGLE_NEWS_RSS = "https://news.google.com/rss/search"

    def __init__(self, raw_root: str | Path = "evidence/raw") -> None:
        self.raw_root = Path(raw_root)

    def search(self, query: str, run_id: str, limit: int = 8, timespan: str = "24months") -> tuple[list[NewsArticle], ApiQuery, str]:
        clean_query = self._clean_query(query)
        gdelt_params = {
            "query": clean_query,
            "mode": "ArtList",
            "format": "json",
            "maxrecords": max(1, min(limit * 3, 50)),
            "sort": "hybridrel",
            "timespan": timespan,
        }
        gdelt_url = f"{self.BASE}/api/v2/doc/doc"
        gdelt_error = ""
        try:
            response = requests.get(gdelt_url, params=gdelt_params, timeout=18)
            if response.status_code >= 400:
                raise NewsSearchError(f"GDELT HTTP {response.status_code}: {response.text[:240]}")
            raw = response.json()
            articles = self._articles(raw, limit)
            if articles:
                raw_file = self._save_raw(run_id, "news_search_gdelt", raw)
                return articles, self._api_query("/gdelt/doc/v2", gdelt_url, gdelt_params, clean_query, limit), raw_file
        except (requests.Timeout, requests.RequestException, ValueError, NewsSearchError) as exc:
            gdelt_error = str(exc)

        google_params = {
            "q": clean_query,
            "hl": "en-US",
            "gl": "US",
            "ceid": "US:en",
        }
        try:
            response = requests.get(self.GOOGLE_NEWS_RSS, params=google_params, timeout=18)
            if response.status_code >= 400:
                raise NewsSearchError(f"Google News RSS HTTP {response.status_code}: {response.text[:240]}")
            raw = self._parse_google_news(response.text, limit)
        except requests.Timeout as exc:
            raise NewsSearchError(f"news search timed out; GDELT: {gdelt_error or 'no results'}; Google News RSS timed out") from exc
        except (requests.RequestException, ValueError, ElementTree.ParseError) as exc:
            raise NewsSearchError(f"news search failed; GDELT: {gdelt_error or 'no results'}; Google News RSS: {exc}") from exc
        raw_file = self._save_raw(run_id, "news_search_google", raw)
        api_query = self._api_query("/google-news/rss/search", self.GOOGLE_NEWS_RSS, google_params, clean_query, limit)
        return [NewsArticle(**item) for item in raw["articles"]], api_query, raw_file

    def _articles(self, raw: dict[str, Any], limit: int) -> list[NewsArticle]:
        articles: list[NewsArticle] = []
        seen: set[str] = set()
        for item in raw.get("articles") or []:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            title = str(item.get("title") or "").strip()
            if not url or not title:
                continue
            domain = str(item.get("domain") or urlparse(url).netloc).lower()
            if self._is_fda_domain(domain, url):
                continue
            key = url.lower()
            if key in seen:
                continue
            seen.add(key)
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    source=str(item.get("sourcecountry") or item.get("sourceCountry") or ""),
                    domain=domain,
                    published_at=str(item.get("seendate") or ""),
                    language=str(item.get("language") or ""),
                )
            )
            if len(articles) >= limit:
                break
        return articles

    def _save_raw(self, run_id: str, label: str, data: dict[str, Any]) -> str:
        out_dir = self.raw_root / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = hashlib.sha1(label.encode("utf-8")).hexdigest()[:8]
        target = out_dir / f"{label}_{suffix}.json"
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)

    def _parse_google_news(self, xml_text: str, limit: int) -> dict[str, Any]:
        root = ElementTree.fromstring(xml_text)
        articles: list[NewsArticle] = []
        for item in root.findall(".//item"):
            title = (item.findtext("title") or "").strip()
            url = (item.findtext("link") or "").strip()
            published = (item.findtext("pubDate") or "").strip()
            source_node = item.find("source")
            source = (source_node.text or "").strip() if source_node is not None else ""
            domain = urlparse(url).netloc.lower()
            if not title or not url or self._is_fda_domain(domain, url):
                continue
            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    source=source,
                    domain=domain,
                    published_at=published,
                    language="en",
                )
            )
            if len(articles) >= limit:
                break
        return {"provider": "google_news_rss", "articles": [item.model_dump() for item in articles]}

    def _api_query(self, endpoint: str, url: str, params: dict[str, Any], query: str, limit: int) -> ApiQuery:
        return ApiQuery(
            endpoint=endpoint,
            search=query,
            limit=limit,
            count=None,
            skip=None,
            used_api_key=False,
            url=f"{url}?{urlencode(params)}",
        )

    def _clean_query(self, query: str) -> str:
        terms = " ".join(query.replace("\n", " ").split())
        return terms[:220] or "drug safety"

    def _is_fda_domain(self, domain: str, url: str) -> bool:
        value = f"{domain} {url}".lower()
        return "fda.gov" in value or "accessdata.fda.gov" in value
