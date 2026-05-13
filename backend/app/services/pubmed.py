from __future__ import annotations

import os
from typing import Any
from xml.etree import ElementTree

import requests

from app.models import PubMedArticle


class PubMedSearchError(RuntimeError):
    pass


class PubMedSearchTool:
    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def __init__(self) -> None:
        self.api_key = os.getenv("NCBI_API_KEY", "").strip()
        self.email = os.getenv("NCBI_EMAIL", "").strip()

    def search(self, query: str, limit: int = 6) -> list[PubMedArticle]:
        ids = self._search_ids(query, limit)
        if not ids:
            return []
        return self._fetch_articles(ids)

    def _base_params(self) -> dict[str, str]:
        params: dict[str, str] = {"tool": "FDA-Safety-Lens"}
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _search_ids(self, query: str, limit: int) -> list[str]:
        params: dict[str, Any] = {
            **self._base_params(),
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": max(1, min(limit, 20)),
            "sort": "relevance",
        }
        try:
            response = requests.get(f"{self.BASE}/esearch.fcgi", params=params, timeout=15)
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise PubMedSearchError(f"PubMed esearch failed: {exc}") from exc
        return [str(x) for x in ((data.get("esearchresult") or {}).get("idlist") or []) if x]

    def _fetch_articles(self, ids: list[str]) -> list[PubMedArticle]:
        params: dict[str, Any] = {
            **self._base_params(),
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
        }
        try:
            response = requests.get(f"{self.BASE}/efetch.fcgi", params=params, timeout=20)
            response.raise_for_status()
            root = ElementTree.fromstring(response.text)
        except Exception as exc:
            raise PubMedSearchError(f"PubMed efetch failed: {exc}") from exc

        articles: list[PubMedArticle] = []
        for node in root.findall(".//PubmedArticle"):
            pmid = (node.findtext(".//PMID") or "").strip()
            title = " ".join((node.findtext(".//ArticleTitle") or "").split())
            journal = " ".join((node.findtext(".//Journal/Title") or "").split())
            year = (node.findtext(".//PubDate/Year") or node.findtext(".//PubDate/MedlineDate") or "").strip()[:4]
            authors = []
            for author in node.findall(".//Author")[:6]:
                last = author.findtext("LastName") or ""
                fore = author.findtext("ForeName") or ""
                name = " ".join(part for part in [fore, last] if part).strip()
                if name:
                    authors.append(name)
            abstract_parts = [" ".join((x.text or "").split()) for x in node.findall(".//AbstractText") if x.text]
            abstract = " ".join(abstract_parts)[:900]
            if pmid and title:
                articles.append(
                    PubMedArticle(
                        pmid=pmid,
                        title=title,
                        journal=journal,
                        published_year=year,
                        authors=authors,
                        abstract=abstract,
                        url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    )
                )
        return articles
