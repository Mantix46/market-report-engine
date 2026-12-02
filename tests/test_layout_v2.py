"""Testy deterministycznych sekcji layoutu v2 — fixture bez sieci."""

import os
import sys
from datetime import datetime
from decimal import Decimal

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import layout_v2  # noqa: E402
from earnings_report import Earnings, Measure, Period
from sec_edgar import Filing, SecScan


@pytest.fixture
def sample_data():
    """Minimalny ReportData + klucz 'v2', wystarczający dla sekcji deterministycznych."""
    quote = {"price": 100.0, "change_pct": 1.5, "volume": 1000, "error": None,
             "data_date": "2026-07-07", "is_stale": False}
    return {
        "now": datetime(2026, 7, 8, 7, 30),
        "skip": set(),
        "status": {"US": {"open": True}, "PL": {"open": True}},
        "us_active": True,
        "pl_active": True,
        "active_tickers": ["MU", "XTB.WA"],
        "portfolio_details": {
            "MU": {
                "quote": dict(quote),
                "technicals": {"rsi_14": 55.0, "price_vs_sma20": 1.0, "price_vs_sma50": 2.0,
                               "macd_trend": "bullish", "bollinger_signal": "neutral",
                               "volume_ratio_10d": 1.8, "macd_histogram": 0.5,
                               "bollinger_position": 0.6},
                "fundamentals": {"forward_pe": 12.5, "trailing_pe": None, "ev_to_ebitda": 8.1,
                                 "peg_ratio": 1.2, "price_to_book": 3.3, "fcf_yield_pct": 4.56,
                                 "return_on_equity": 0.23, "debt_to_ebitda": 0.8,
                                 "operating_margin": 0.31, "short_pct_float": 0.15,
                                 "insider_signal": "neutral", "insider_summary": {}},
            },
            "XTB.WA": {
                "quote": {**quote, "price": 70.0, "change_pct": -2.5},
                "technicals": {},
                "fundamentals": {},
            },
        },
        "macro_quotes": {
            "VIX": {"price": 14.2, "change_pct": -0.5, "error": None},
            "US 10Y Treasury": {"price": 4.1, "change_pct": 0.2, "error": None},
        },
        "macro_calendar": [
            {"date": "2026-07-08", "country": "PL", "event": "Decyzja RPP",
             "impact": "high", "source": "schedule"},
            {"date": "2026-07-10", "country": "US", "event": "CPI (inflacja US)",
             "impact": "high", "source": "fred"},
        ],
        "earnings_dates": {"MU": {"date": "2026-07-12", "days_until": 4, "is_range": False}},
        "today_movers": {
            "us_winners": [("NVDA", {"price": 200.0, "change_pct": 5.0})],
            "us_losers": [("INTC", {"price": 30.0, "change_pct": -4.0})],
            "gpw_winners": [("KGH.WA", {"price": 150.0, "change_pct": 3.0})],
            "gpw_losers": [],
            "sc_winners": [("AIXA.DE", {"price": 25.0, "change_pct": 6.0})],
            "sc_losers": [],
        },
        "news_data": {"MU": [{"publisher": "Reuters", "title": "Micron beats estimates",
                              "url": "https://example.com/mu"}]},
        "last_snapshots": {},
        "v2": {
            "index_tickers": {"S&P 500": "^GSPC", "WIG20": "WIG20.WA"},
            "index_quotes": {
                "S&P 500": {"price": 6100.0, "change_pct": 0.8, "error": None},
                "WIG20": {"price": 2600.0, "change_pct": None, "error": "fail"},
            },
            "index_periods": {
                "S&P 500": {"weekly": 1.2, "ytd": 15.3},
                "WIG20": {"weekly": None, "ytd": None},
            },
            "analyst_recs": {
                "MU": {"rec_summary": {"strong_buy": 10, "buy": 20, "hold": 5},
                       "price_targets": {"mean": 130.0, "low": 90.0, "high": 175.0},
                       "recent_changes": [{"date": "2026-07-01", "firm": "MS",
                                           "action": "up", "from_grade": "Hold",
                                           "to_grade": "Buy"}]},
                "XTB.WA": {"rec_summary": None, "price_targets": None, "recent_changes": []},
            },
        },
    }


def test_benchmarks_table(sample_data):
    md = layout_v2.build_benchmarks_md(sample_data)
    assert md.startswith("## 2. Benchmarki rynkowe")
    assert "| **S&P 500** | 6,100.00 |" in md
    assert "**+1.20%**" in md and "**+15.30%**" in md
    # indeks z błędem -> cały wiersz b/d
    assert "| **WIG20** | b/d | b/d | b/d | b/d |" in md


@pytest.mark.parametrize("saturday", [False, True])
def test_earnings_are_used_only_in_saturday_forecast(sample_data, monkeypatch, saturday):
    day = sample_data["now"].date()
    source = "https://www.sec.gov/Archives/edgar/data/723125/"
    filing = Filing("MU", "0000723125", "0000723125-26-000001", "6-K", day.isoformat(),
                    day.isoformat(), "", (), "results.htm", source)
    entry = Earnings("MU", Period("quarter", day), filings=[filing])
    entry.measures[("revenue", "GAAP")] = Measure(
        "revenue", "GAAP", "USD", Decimal("2500000000"), source, Decimal("2000000000"),
    )
    sample_data.update(
        is_saturday=saturday,
        persist=False,
        earnings=[entry] if saturday else [],
        sec_scan=SecScan(weekly_filings=[filing]),
        market_sentiment={
            "ofr_fsi": {"value": -1.95, "date": day, "change": None, "previous_date": None, "is_stale": False},
            "cftc_sp500": None,
        },
        current_prices={"MU": 100, "XTB.WA": 70},
        prediction_evaluation={"new": []},
        prediction_feedback={"summary": "b/d"},
    )
    prompts = []
    forecasts = "\n".join([
        layout_v2.PREDICTIONS_HEADER,
        "- MU: kierunek=up; horyzont=5 sesji; teza=malejący stres sprzyja popytowi na akcje.",
        "- XTB.WA: kierunek=neutral; horyzont=5 sesji; teza=brak przewagi sygnałów.",
    ])

    def gemini(prompt, api_key):
        prompts.append(prompt)
        assert api_key == "mock-key"
        sections = "\n\n".join(f"{heading}\nTreść" for heading in layout_v2.V2_AI_HEADERS)
        if len(prompts) == 2:
            return forecasts.replace("malejący stres sprzyja popytowi na akcje",
                                     "mocniejsze wyniki mogą poprawić oczekiwania inwestorów"), "gemini-3.5-flash"
        if saturday:
            sections += f"\n\n{layout_v2.PREDICTION_REVIEW_HEADER}\nBrak rozliczeń.\n\n{forecasts}"
        return sections, "gemini-4-hydrogen"

    monkeypatch.setattr(layout_v2, "_call_gemini_v2", gemini)
    ai_report = layout_v2.render_ai_report_v2(sample_data, "mock-key")
    for report in (ai_report, layout_v2.render_basic_report_v2(sample_data)):
        assert "## SEC EDGAR" in report
        assert ("Publikacje wynikowe emitenta zagranicznego" in report) is saturday
        assert "## Wyniki spółek" not in report
        assert "2,5 mld USD" not in report
        sentiment = report.split("## 9. Sentyment", 1)[1].split("## 10. Watchlist", 1)[0]
        assert "OFR Financial Stress Index" in sentiment
    assert len(prompts) == (2 if saturday else 1)
    assert all("OFR Financial Stress Index" in prompt and "CFTC COT" in prompt for prompt in prompts)
    assert "2,5 mld USD" not in prompts[0]
    if saturday:
        assert "2,5 mld USD" in prompts[1]
        body, forecast_section = ai_report.split(layout_v2.PREDICTIONS_HEADER, 1)
        expected = "mocniejsze wyniki mogą poprawić oczekiwania inwestorów"
        assert expected not in body and expected in forecast_section
        monkeypatch.setattr(layout_v2, "_call_gemini_v2", lambda *_: (forecasts.replace(
            "malejący stres", "przychody 2,5 mld USD",
        ), "gemini-4-hydrogen"))
        section, _ = layout_v2._weekly_forecasts(sample_data, forecasts, "mock-key")
        assert section == forecasts


def test_monitoring_uses_only_current_company_filings_and_reported_figures(sample_data):
    day = sample_data["now"].date()
    source = "https://www.sec.gov/Archives/edgar/data/723125/"
    filing = Filing("MU", "0000723125", "0000723125-26-000001", "8-K", day.isoformat(),
                    day.isoformat(), "", ("2.02",), "results.htm", source, "Quarterly results")
    entry = Earnings("MU", Period("quarter", day), filings=[filing])
    entry.measures[("revenue", "GAAP")] = Measure(
        "revenue", "GAAP", "USD", Decimal("2500000000"), source,
    )
    sample_data.update(earnings=[entry], monitoring_filings=[])
    assert "2,5 mld USD" not in layout_v2._company_data_block(sample_data)
    assert "ROE" not in layout_v2._company_data_block(sample_data)
    assert "szacunki analityków" in layout_v2._basic_monitoring(sample_data)

    sample_data["monitoring_filings"] = [filing]
    for section in (layout_v2._company_data_block(sample_data), layout_v2._basic_monitoring(sample_data)):
        assert "SEC EDGAR" in section
        assert "Wyniki i sytuacja finansowa" in section
        assert "Quarterly results" in section
        assert "2,5 mld USD" in section


def test_macro_section_emoji_and_today_prefix(sample_data):
    md = layout_v2.build_macro_md(sample_data)
    assert md.startswith("## 3. Makroekonomia")
    assert "🔴" in md
    assert "**DZIŚ** **2026-07-08**" in md
    assert "VIX | 14.20" in md


def test_basic_macro_top5(sample_data):
    md = layout_v2._basic_macro_top5(sample_data)
    assert md.startswith("## 5. Top 5 wydarzeń makro")
    assert "🔴" in md
    assert "**DZIŚ** **2026-07-08**" in md  # prefiks dla dzisiejszej daty
    # max 5 pozycji
    assert sum(1 for line in md.splitlines() if line.startswith("- ")) <= 5


def test_basic_macro_top5_high_impact_first(sample_data):
    sample_data["macro_calendar"] = [
        {"date": "2026-07-09", "country": "US", "event": "Niska waga",
         "impact": "low", "source": "fred"},
        {"date": "2026-07-10", "country": "US", "event": "CPI",
         "impact": "high", "source": "fred"},
    ]
    md = layout_v2._basic_macro_top5(sample_data)
    bullets = [line for line in md.splitlines() if line.startswith("- ")]
    assert "CPI" in bullets[0]  # high-impact przed low mimo późniejszej daty


def test_macro_news_block_excludes_portfolio(sample_data):
    sample_data["news_data"]["^GSPC"] = [
        {"publisher": "Bloomberg", "title": "Fed signals pause", "url": "https://example.com/fed"}
    ]
    block = layout_v2._macro_news_block(sample_data)
    assert "Fed signals pause" in block
    assert "Micron beats estimates" not in block  # MU jest w portfelu


def test_movers_section(sample_data):
    md = layout_v2.build_movers_md(sample_data)
    assert md.startswith("## 6. Radar rynkowy -- Największe ruchy dnia")
    assert md.count("| **") == 4
    assert "Wolumen vs poprzednie sesje" in md
    assert "$200.00" in md and "+5.00%" in md
    assert "150.00 PLN" in md
    assert "| 25.00 |" in md  # ticker EU bez znaku $


def test_valuation_table(sample_data):
    md = layout_v2.build_valuation_md(sample_data)
    assert "## 8. Wycena i technika" in md
    assert "| **MU** | 12.50 | 8.10 | 4.6% |" in md
    assert "Trailing P/E" not in md
    sample_data["is_saturday"] = True
    md = layout_v2.build_valuation_md(sample_data)
    assert "| **MU** | 12.50 | b/d | 8.10 | 1.20 | 3.30 | 4.6% | 23.0% | 0.80 | 31.0% |" in md
    assert "RSI 55.0 · vs SMA50 +2.0% · MACD wzrostowy" in md
    # spółka bez fundamentów -> b/d wszędzie, bez wyjątku
    assert "| **XTB.WA** | b/d |" in md


def test_parse_ai_sections_roundtrip():
    text = "\n".join(f"{h}\ntreść {i}" for i, h in enumerate(layout_v2.V2_AI_HEADERS))
    sections = layout_v2._parse_ai_sections(text)
    assert set(sections) == set(layout_v2.V2_AI_HEADERS)
    assert sections["## 7. Ryzyka"].startswith("## 7. Ryzyka")


def test_parse_ai_sections_missing_header_raises():
    text = "## 1. Executive Summary\ncoś\n## 7. Ryzyka\ncoś"
    with pytest.raises(ValueError, match="brak wymaganej sekcji"):
        layout_v2._parse_ai_sections(text)


def test_executive_summary_includes_recent_news_and_five_points(sample_data):
    article = {"title": "Dzisiejsza informacja", "url": "https://example.com/today",
               "date": "2026-07-08 06:30"}
    sample_data["news_data"]["MU"] = [
        article, {**article, "title": "Powtórzenie"},
        {"title": "Wczorajsza informacja", "url": "https://example.com/yesterday", "date": "2026-07-07"},
        {"title": "Stara informacja", "url": "https://example.com/old", "date": "2026-06-30"},
    ]

    summary = layout_v2._basic_executive_summary(sample_data)

    assert sum(line.startswith("- ") for line in summary.splitlines()) == 5
    assert "Dzisiejsza informacja" in summary
    assert "Wczorajsza informacja" in summary
    assert "Powtórzenie" not in summary
    assert "Stara informacja" not in summary


def test_basic_report_has_all_nine_sections(sample_data):
    md = layout_v2.render_basic_report_v2(sample_data)
    for i in range(1, 10):
        assert f"## {i}." in md, f"Brak sekcji {i} w raporcie regułowym"
    assert md.startswith("# RAPORT RYNKOWY -- ")
    assert "Disclaimer" in md
    # ocena wpływu w monitoringu spółek
    assert "**Wpływ: " in md
    assert "Top 5 wydarzeń makro" in md
    assert "Radar rynkowy" in md


def test_parse_ai_sections_extended_headers():
    headers = layout_v2.V2_AI_HEADERS + [layout_v2.PREDICTIONS_HEADER]
    text = "\n".join(f"{h}\ntreść" for h in headers)
    sections = layout_v2._parse_ai_sections(text, headers)
    assert layout_v2.PREDICTIONS_HEADER in sections
    with pytest.raises(ValueError):  # bez sekcji prognoz przy rozszerzonej liście
        layout_v2._parse_ai_sections("\n".join(f"{h}\nx" for h in layout_v2.V2_AI_HEADERS), headers)


def test_saturday_basic_report(sample_data, monkeypatch):
    """Sobota: raport regułowy zawiera analizę trendu, trafność i czytelne prognozy."""
    sample_data["is_saturday"] = True
    sample_data["persist"] = False
    monkeypatch.setattr(layout_v2, "evaluate_previous_predictions", lambda dry_run: {"dry": dry_run})
    monkeypatch.setattr(
        layout_v2, "format_accuracy_section",
        lambda result: "### Trafnosc prognoz tygodniowych\n\n*mock*\n",
    )
    monkeypatch.setattr(
        layout_v2, "build_rule_based_predictions",
        lambda details: [{"ticker": "MU", "direction": "up", "horizon_days": 5,
                          "thesis": "RSI 55 przy trendzie wzrostowym"}],
    )
    saved = []
    monkeypatch.setattr(layout_v2, "save_predictions", lambda preds: saved.append(preds))

    md = layout_v2.render_basic_report_v2(sample_data)
    assert "## Analiza trendu (tygodniowa)" in md
    assert "Trafnosc prognoz tygodniowych" in md
    assert layout_v2.PREDICTION_REVIEW_HEADER in md
    assert "## Prognozy do weryfikacji" in md
    assert md.find("## Analiza trendu") < md.find("### Trafnosc prognoz tygodniowych")
    assert md.find("### Trafnosc prognoz tygodniowych") < md.find(layout_v2.PREDICTION_REVIEW_HEADER)
    assert md.find(layout_v2.PREDICTION_REVIEW_HEADER) < md.find("## Prognozy do weryfikacji")
    assert not saved  # persist=False -> brak zapisu prognoz

    forecast = md.split(layout_v2.PREDICTIONS_HEADER, 1)[1]
    assert "### MU" in forecast and "wzrost" in forecast
    assert "RSI 55 przy trendzie wzrostowym" in forecast
    assert "kierunek=" not in forecast


def test_saturday_feedback_keeps_only_current_company_details(monkeypatch):
    monkeypatch.setattr(layout_v2, "US_TICKERS", ["MU"])
    monkeypatch.setattr(layout_v2, "GPW_TICKERS_MAP", {})
    monkeypatch.setattr(layout_v2, "evaluate_previous_predictions", lambda dry_run: {
        "new": [{"ticker": "MU"}, {"ticker": "AAOI"}], "total_evaluated": 2,
    })
    monkeypatch.setattr(layout_v2, "load_accuracy_feedback", lambda limit, lesson_tickers: {
        "lessons": sorted(lesson_tickers),
    })

    evaluation, feedback = layout_v2._ensure_saturday_feedback({"persist": False})

    assert evaluation == {"new": [{"ticker": "MU"}], "total_evaluated": 2}
    assert feedback == {"lessons": ["MU"]}


def test_saturday_prompt_contains_feedback_and_upcoming_events(sample_data):
    sample_data["is_saturday"] = True
    sample_data["prediction_evaluation"] = {
        "new": [{"prediction_date": "2026-07-04", "ticker": "MU",
                 "source": "gemini_report", "direction": "up", "realized_pct": -4.2,
                 "horizon_price": 95.8, "threshold_pct": 2.1,
                 "hit": False, "thesis": "odbicie od SMA20"}]
    }
    sample_data["prediction_feedback"] = {
        "summary": "gemini_report: 1/2 (50%)",
        "lessons": ["2026-06-27 MU: brak katalizatora; lekcja: nie przeceniać techniki"],
    }
    prompt = layout_v2._build_prompt_v2(sample_data)
    assert layout_v2.PREDICTION_REVIEW_HEADER in prompt
    assert "NOWE ROZLICZENIA DO ANALIZY" in prompt
    assert "próg_ATR=2.1%" in prompt
    assert "nie przeceniać techniki" in prompt
    assert "2026-07-12" in prompt  # nadchodzące wyniki
    assert "CPI (inflacja US)" in prompt  # nadchodzące makro
    assert "KAŻDEJ aktywnej spółki" in prompt
    assert "MU" in prompt and "XTB.WA" in prompt


def test_saturday_basic_report_persist_saves(sample_data, monkeypatch):
    sample_data["is_saturday"] = True
    sample_data["persist"] = True
    monkeypatch.setattr(layout_v2, "evaluate_previous_predictions", lambda dry_run: {})
    monkeypatch.setattr(layout_v2, "format_accuracy_section", lambda result: "*mock*")
    preds = [{"ticker": "MU", "direction": "up", "horizon_days": 5, "thesis": "t"}]
    monkeypatch.setattr(layout_v2, "build_rule_based_predictions", lambda details: preds)
    saved = []
    monkeypatch.setattr(layout_v2, "save_predictions", lambda p: saved.append(p))
    layout_v2.render_basic_report_v2(sample_data)
    assert saved == [preds]


def test_non_saturday_has_no_saturday_sections(sample_data):
    md = layout_v2.render_basic_report_v2(sample_data)
    assert "Analiza trendu" not in md
    assert "Prognozy do weryfikacji" not in md


def test_insider_lines_avoid_zero_million_and_label_plan():
    from report_builder import format_insider_lines, format_money_amount

    assert format_money_amount(0, "USD") == "brak"
    assert format_money_amount(49456, "USD") == "49.5 tys. USD"
    assert "mln" in format_money_amount(38_756_162, "USD")

    fund = {
        "insider_data_status": "available",
        "insider_data_source": "Yahoo Finance + FMP/Form 4",
        "insider_signal": "recent_selling_pressure",
        "insider_summary": {
            "buy_value_90d": 0,
            "sell_value_90d": 182_000_000,
            "recent_buys_90d": 0,
            "recent_sales_90d": 3,
            "planned_sell_value_90d": 150_000_000,
            "discretionary_sell_value_90d": 32_000_000,
            "unknown_sell_value_90d": 0,
        },
        "insider_transactions": [{
            "insider": "MEHROTRA SANJAY",
            "transaction": "Sale at price 959.14 per share.",
            "shares": 40000,
            "value": 38_756_162,
            "date": "2026-08-21",
            "plan": "planned",
        }],
    }
    lines = "\n".join(format_insider_lines("MU", fund))
    assert "kupno 0" not in lines
    assert "brak zakupów" in lines
    assert "sprzedaż" in lines
    assert "zaplanowane" in lines
    assert "nagłe" in lines
    assert "MEHROTRA SANJAY" in lines
    assert "zaplanowane 10b5-1" in lines


def test_saturday_fallback_reviews_include_driver(sample_data, monkeypatch):
    sample_data["is_saturday"] = True
    sample_data["persist"] = False
    sample_data["portfolio_details"]["MU"]["technicals"]["change_5d"] = -4.2
    sample_data["prediction_evaluation"] = {
        "new": [{
            "prediction_date": "2026-07-04",
            "ticker": "MU",
            "source": "gemini_report",
            "direction": "up",
            "realized_pct": -4.2,
            "horizon_price": 95.8,
            "threshold_pct": 2.1,
            "hit": False,
            "thesis": "odbicie od SMA20",
        }]
    }
    monkeypatch.setattr(layout_v2, "evaluate_previous_predictions", lambda dry_run: sample_data["prediction_evaluation"])
    monkeypatch.setattr(layout_v2, "format_accuracy_section", lambda result: "*mock*")
    md = layout_v2.render_basic_report_v2(sample_data)
    assert "wynik=nietrafiona" in md
    assert "przeważyło=" in md
    assert "Micron beats estimates" in md


def test_saturday_prompt_forbids_zero_usd_and_has_week_facts(sample_data):
    sample_data["is_saturday"] = True
    sample_data["prediction_evaluation"] = {
        "new": [{
            "prediction_date": "2026-07-04",
            "ticker": "MU",
            "source": "gemini_report",
            "direction": "up",
            "realized_pct": -4.2,
            "base_price": 100,
            "horizon_price": 95.8,
            "threshold_pct": 2.1,
            "hit": False,
            "thesis": "odbicie od SMA20",
            "forecast_context": "{\"news\":[]}",
        }]
    }
    sample_data["prediction_feedback"] = {"summary": "b/d", "lessons": []}
    prompt = layout_v2._build_prompt_v2(sample_data)
    assert 'NIE opisuj jako "0 USD"' in prompt or "NIE opisuj jako \"0 USD\"" in prompt
    assert "przeważyło=" in prompt
    assert "tydzień=" in prompt
    assert "kontekst_z_dnia_prognozy=" in prompt
    assert "10b5-1" in prompt


def test_basic_company_impact_rules():
    assert layout_v2._basic_company_impact(
        {"change_pct": 3.0}, {"volume_ratio_10d": 1.5}) == "pozytywny"
    assert layout_v2._basic_company_impact(
        {"change_pct": -3.0}, {}) == "negatywny"
    assert layout_v2._basic_company_impact(
        {"change_pct": 0.5}, {"volume_ratio_10d": 1.0}) == "neutralny"


def test_basic_report_footer_names_rule_generator_and_reason(sample_data):
    md = layout_v2.render_basic_report_v2(sample_data, reason="błąd Gemini: TimeoutError")
    assert md.rstrip().endswith("> Źródło analizy: generator regułowy (błąd Gemini: TimeoutError)")
    assert sample_data["analysis_source"].startswith("generator regułowy")
    assert layout_v2.render_basic_report_v2(sample_data).rstrip().endswith(
        "> Źródło analizy: generator regułowy")


def test_ai_report_footer_names_model(sample_data, monkeypatch):
    sections = "\n\n".join(f"{heading}\nTreść" for heading in layout_v2.V2_AI_HEADERS)
    monkeypatch.setattr(layout_v2, "_call_gemini_v2", lambda *_: (sections, "gemini-3.5-flash"))
    md = layout_v2.render_ai_report_v2(sample_data, "mock-key")
    assert md.rstrip().endswith("> Źródło analizy: Gemini gemini-3.5-flash")
    assert sample_data["analysis_model"] == "gemini-3.5-flash"


def test_enrich_predictions_sets_model(sample_data):
    preds = [{"ticker": "MU"}, {"ticker": "XTB.WA", "model": "gemini-3.5-flash"}]
    layout_v2._enrich_predictions(sample_data, preds, "gemini_report", model="gemini-4-hydrogen")
    assert [p["model"] for p in preds] == ["gemini-4-hydrogen", "gemini-3.5-flash"]
    rule = layout_v2._enrich_predictions(sample_data, [{"ticker": "MU"}], "rule_based_pre_gemini")
    assert rule[0]["model"] == ""
