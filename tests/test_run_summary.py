"""Podsumowanie przebiegu dla GitHub Actions."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_fetching  # noqa: E402
import run_summary  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    run_summary.reset()
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    yield
    run_summary.reset()


_REPORT = "# Raport\n\ntreść\n\n> **Disclaimer**: x\n\n> Źródło analizy: Gemini gemini-4-hydrogen"


def test_summary_written_with_model_length_errors_and_fallbacks(monkeypatch, tmp_path, capsys):
    summary_file = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    run_summary.record_degradation("nasdaq_fallback", "NASDAQ-100: 20-tickerowy fallback")
    run_summary.record_degradation("wig20_epol", "WIG20: proxy EPOL")
    run_summary.write_github_summary(_REPORT, ["EEX.WA", "SPL.WA"], "raport wygenerowany i wysłany")

    text = summary_file.read_text(encoding="utf-8")
    assert "Źródło analizy: Gemini gemini-4-hydrogen" in text
    assert f"Długość raportu: {len(_REPORT)} znaków" in text
    assert "Tickery z błędem pobierania: 2" in text
    assert "NASDAQ-100: 20-tickerowy fallback" in text and "WIG20: proxy EPOL" in text
    out = capsys.readouterr().out
    assert out.count("::warning::") == 3
    assert "::warning::Tickery z błędem pobierania: 2 (EEX.WA, SPL.WA)." in out


def test_rule_based_fallback_is_a_warning(monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    report = "x\n\n> Źródło analizy: generator regułowy (błąd Gemini: TimeoutError)"
    run_summary.write_github_summary(report, [], "ok")
    assert "::warning::Raport bez Gemini: generator regułowy (błąd Gemini: TimeoutError)." in capsys.readouterr().out


def test_clean_run_has_no_warnings():
    summary, warnings = run_summary.build_summary(_REPORT, [])
    assert warnings == []
    assert "Użyte fallbacki: brak" in summary


def test_noop_outside_actions(capsys, tmp_path):
    run_summary.record_degradation("x", "coś")
    run_summary.write_github_summary(_REPORT, ["A"], "ok")
    assert capsys.readouterr().out == ""


def test_fetch_error_tickers_reads_global_cache(monkeypatch):
    cache = data_fetching.TickerCache()
    cache._cache.update({
        "AAPL_5d": {"symbol": "AAPL", "error": False},
        "EEX.WA_5d": {"symbol": "EEX.WA", "error": True, "permanent": True},
        "EEX.WA_7d": {"symbol": "EEX.WA", "error": True},
    })
    monkeypatch.setattr(data_fetching, "GLOBAL_CACHE", cache)
    assert data_fetching.fetch_error_tickers() == ["EEX.WA"]


def test_epol_and_nasdaq_fallbacks_are_recorded(monkeypatch):
    monkeypatch.setattr(data_fetching, "fetch_quote_cached", lambda t, period="5d": {"error": True})
    data_fetching.resolve_wig20_ticker()

    def boom(*args, **kwargs):
        raise data_fetching.requests.ConnectionError("offline")

    monkeypatch.setattr(data_fetching.requests, "get", boom)
    assert len(data_fetching.fetch_nasdaq100_tickers()) == 20
    assert set(run_summary.degradations()) == {"wig20_epol", "nasdaq_fallback"}
