from __future__ import annotations

from app.services.news_search import NewsSearchTool


class _Response:
    status_code = 200
    text = ""

    def json(self):
        return {
            "articles": [
                {
                    "title": "FDA source should be excluded",
                    "url": "https://www.fda.gov/news-events/example",
                    "domain": "fda.gov",
                    "seendate": "20260101T000000Z",
                },
                {
                    "title": "Independent coverage of a safety issue",
                    "url": "https://example-news.test/story",
                    "domain": "example-news.test",
                    "seendate": "20260102T000000Z",
                    "language": "English",
                },
            ]
        }


def test_news_search_filters_fda_domains(monkeypatch, tmp_path):
    captured = {}

    def fake_get(url, params, timeout):
        captured["url"] = url
        captured["params"] = params
        captured["timeout"] = timeout
        return _Response()

    monkeypatch.setattr("app.services.news_search.requests.get", fake_get)

    tool = NewsSearchTool(raw_root=tmp_path)
    articles, api_query, raw_file = tool.search("ibuprofen safety", "run123", limit=5)

    assert captured["url"].endswith("/api/v2/doc/doc")
    assert captured["params"]["query"] == "ibuprofen safety"
    assert api_query.endpoint == "/gdelt/doc/v2"
    assert len(articles) == 1
    assert articles[0].domain == "example-news.test"
    assert "news_search" in raw_file
