"""news_fetcher: odporność parsowania newsów Yahoo i cache po błędach."""

import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_fetching  # noqa: E402
import news_fetcher  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_cache():
    news_fetcher._news_cache.clear()
    yield
    news_fetcher._news_cache.clear()


def _ticker_with_news(news):
    class _T:
        def __init__(self, symbol):
            pass

        @property
        def news(self):
            if isinstance(news, Exception):
                raise news
            return news
    return _T


_NEWS = [
    {"content": {"title": "A", "clickThroughUrl": None,
                 "canonicalUrl": {"url": "https://example.com/a"}, "provider": None}},
    {"content": None, "title": "B", "link": "https://example.com/b"},
    {"content": {"title": "C", "clickThroughUrl": {"url": "https://example.com/c"},
                 "provider": {"displayName": "Reuters"}, "summary": None}},
    "nie-słownik",
    {"content": {"title": "D", "clickThroughUrl": None, "canonicalUrl": None}},
]


def test_yfinance_news_tolerates_none_fields(monkeypatch):
    monkeypatch.setattr(news_fetcher.yf, "Ticker", _ticker_with_news(_NEWS))
    articles = news_fetcher.fetch_yfinance_news("FPS", max_per_ticker=10)
    assert [a["title"] for a in articles] == ["A", "B", "C", "D"]
    assert articles[0]["url"] == "https://example.com/a"
    assert articles[0]["publisher"] == ""
    assert articles[1]["url"] == "https://example.com/b"
    assert articles[2]["publisher"] == "Reuters" and articles[2]["summary"] == ""
    assert articles[3]["url"] == ""


def test_yfinance_news_error_is_not_cached(monkeypatch):
    monkeypatch.setattr(news_fetcher.yf, "Ticker", _ticker_with_news(Exception("429 Too Many Requests")))
    assert news_fetcher.fetch_yfinance_news("NBIS") == []
    assert "yfinance:NBIS" not in news_fetcher._news_cache
    monkeypatch.setattr(news_fetcher.yf, "Ticker", _ticker_with_news(_NEWS[2:3]))
    assert [a["title"] for a in news_fetcher.fetch_yfinance_news("NBIS")] == ["C"]


class _Resp:
    def __init__(self, status, content=b""):
        self.status_code = status
        self.content = content

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Client Error: Too Many Requests")


_RSS = (b"<rss><channel><item><title>Tytul</title><link>https://n.example/1</link>"
        b"<pubDate>Tue, 01 Dec 2026 08:30:00 GMT</pubDate></item></channel></rss>")


def test_google_rss_429_is_not_cached(monkeypatch):
    responses = [_Resp(429), _Resp(200, _RSS)]
    monkeypatch.setattr(news_fetcher.requests, "get", lambda *a, **k: responses.pop(0))
    assert news_fetcher.fetch_google_news_rss("SLV") == []
    assert news_fetcher._cache_key("google_rss", "SLV") not in news_fetcher._news_cache
    assert [a["title"] for a in news_fetcher.fetch_google_news_rss("SLV")] == ["Tytul"]
    assert news_fetcher._cache_key("google_rss", "SLV") in news_fetcher._news_cache


def test_google_rss_empty_success_is_cached(monkeypatch):
    monkeypatch.setattr(news_fetcher.requests, "get",
                        lambda *a, **k: _Resp(200, b"<rss><channel></channel></rss>"))
    assert news_fetcher.fetch_google_news_rss("XYZ") == []
    assert news_fetcher._news_cache[news_fetcher._cache_key("google_rss", "XYZ")] == []


def test_earnings_call_context_tolerates_none_click_through(monkeypatch):
    news = [
        {"content": {"title": "Q3 earnings call transcript", "clickThroughUrl": None,
                     "canonicalUrl": {"url": "https://example.com/t"}}},
        "zly-wpis",
        {"content": {"title": "Guidance raised", "summary": None, "clickThroughUrl": None,
                     "canonicalUrl": None}},
    ]
    monkeypatch.setattr(data_fetching, "FMP_API_KEY", None)
    monkeypatch.delenv("FMP_API_KEY", raising=False)
    monkeypatch.delenv("FINANCIAL_MODELING_PREP_API_KEY", raising=False)
    monkeypatch.setattr(data_fetching.yf, "Ticker", _ticker_with_news(news))
    result = data_fetching.fetch_earnings_call_context(["CSCO"])
    assert [i["url"] for i in result["CSCO"]] == ["https://example.com/t", ""]
