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
                              "date": "2026-07-08 05:10", "url": "https://example.com/mu"}]},
        "last_snapshots": {},
        "v2": {
            "index_tickers": {"S&P 500": "^GSPC", "WIG20": "WIG20.WA"},
            "index_quotes": {
                "S&P 500": {"price": 6100.0, "change_pct": 0.8, "error": None},
                "WIG20": {"price": 2600.0, "change_pct": None, "error": "fail"},
            },
            "index_periods": {
                "S&P 500": 1.2,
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
        sections = "\n\n".join(f"{heading}\n- Treść" for heading in layout_v2.V2_AI_HEADERS)
        if len(prompts) == 2:
            return forecasts.replace("malejący stres sprzyja popytowi na akcje",
                                     "mocniejsze wyniki mogą poprawić oczekiwania inwestorów"), "gemini-3.5-flash"
        if saturday:
            sections += f"\n\n{layout_v2.PREDICTION_REVIEW_HEADER}\nBrak rozliczeń.\n\n{forecasts}"
        return sections, "gemini-4-hydrogen"

    monkeypatch.setattr(layout_v2, "_call_gemini_v2", gemini)
    ai_report = layout_v2.render_ai_report_v2(sample_data, "mock-key")
    for report in (ai_report, layout_v2.render_basic_report_v2(sample_data)):
        assert "2,5 mld USD" not in report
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
    assert "szacunki analityków" in layout_v2._company_data_block(sample_data)

    sample_data["monitoring_filings"] = [filing]
    section = layout_v2._company_data_block(sample_data)
    for expected in ("SEC EDGAR", "Wyniki i sytuacja finansowa", "Quarterly results", "2,5 mld USD"):
        assert expected in section


def test_macro_news_block_excludes_portfolio(sample_data):
    sample_data["news_data"]["^GSPC"] = [
        {"publisher": "Bloomberg", "title": "Fed signals pause", "date": "2026-07-08", "url": "https://example.com/fed"}
    ]
    block = layout_v2._macro_news_block(sample_data)
    assert "Fed signals pause" in block
    assert "Micron beats estimates" not in block  # MU jest w portfelu


def test_parse_ai_sections_roundtrip():
    text = "\n".join(f"{h}\ntreść {i}" for i, h in enumerate(layout_v2.V2_AI_HEADERS))
    sections = layout_v2._parse_ai_sections(text)
    assert set(sections) == set(layout_v2.V2_AI_HEADERS)
    assert sections["## Newsy"].startswith("## Newsy")


def test_parse_ai_sections_missing_header_raises():
    text = "## Skrót\ncoś\n## Newsy\ncoś"
    with pytest.raises(ValueError, match="brak wymaganej sekcji"):
        layout_v2._parse_ai_sections(text)


def test_parse_ai_sections_extended_headers():
    headers = layout_v2.V2_AI_HEADERS + [layout_v2.PREDICTIONS_HEADER]
    text = "\n".join(f"{h}\ntreść" for h in headers)
    sections = layout_v2._parse_ai_sections(text, headers)
    assert layout_v2.PREDICTIONS_HEADER in sections
    with pytest.raises(ValueError):  # bez sekcji prognoz przy rozszerzonej liście
        layout_v2._parse_ai_sections("\n".join(f"{h}\nx" for h in layout_v2.V2_AI_HEADERS), headers)


def test_saturday_basic_report(sample_data, monkeypatch):
    """Sobota: ruchy tygodniowe i jeden wiersz prognozy na spółkę, bez zapisu w podglądzie."""
    sample_data.update(is_saturday=True, persist=False, now=datetime(2026, 7, 11, 7, 30),
                       prediction_evaluation={})
    sample_data["portfolio_details"]["MU"]["technicals"]["change_5d"] = -4.2
    monkeypatch.setattr(layout_v2, "load_accuracy_feedback", lambda **_: {})
    monkeypatch.setattr(
        layout_v2, "build_rule_based_predictions",
        lambda details: [{"ticker": "MU", "direction": "up", "horizon_days": 5,
                          "thesis": "RSI 55 przy trendzie wzrostowym"}],
    )
    saved = []
    monkeypatch.setattr(layout_v2, "save_predictions", lambda preds: saved.append(preds))

    md = layout_v2.render_basic_report_v2(sample_data)
    assert md.startswith("# Tydzień na rynkach · 11.07")
    assert "| S&P 500 | 6,100.00 | **+1.20%** |" in md
    assert "| **MU** | 100.00 USD | **-4.20%** |" in md
    assert "| **MU** | 12.5 | 8.1 | 4.6% | 55 | +2.0% |" in md
    assert "| **XTB** | b/d | b/d | b/d | b/d | b/d |" in md
    assert "- **MU** ▲ wzrost · RSI 55 przy trendzie wzrostowym" in md
    assert "Trafność wcześniejszych prognoz" in md
    assert layout_v2.PREDICTION_REVIEW_HEADER not in md
    assert not saved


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
    preds = [{"ticker": "MU", "direction": "up", "horizon_days": 5, "thesis": "t"}]
    monkeypatch.setattr(layout_v2, "build_rule_based_predictions", lambda details: preds)
    saved = []
    monkeypatch.setattr(layout_v2, "save_predictions", lambda p: saved.append(p))
    layout_v2.render_basic_report_v2(sample_data)
    assert saved == [preds]


def test_non_saturday_has_no_saturday_sections(sample_data):
    md = layout_v2.render_basic_report_v2(sample_data)
    assert "Prognozy do weryfikacji" not in md
    assert "Wycena i wskaźniki" not in md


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
    md = layout_v2._basic_prediction_reviews(sample_data)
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


def test_basic_report_footer_names_rule_generator_and_reason(sample_data):
    md = layout_v2.render_basic_report_v2(sample_data, reason="błąd Gemini: TimeoutError")
    assert md.rstrip().endswith("> Źródło analizy: generator regułowy (błąd Gemini: TimeoutError)")
    assert sample_data["analysis_source"].startswith("generator regułowy")
    assert layout_v2.render_basic_report_v2(sample_data).rstrip().endswith(
        "> Źródło analizy: generator regułowy")


def test_ai_report_footer_names_model(sample_data, monkeypatch):
    sections = "\n\n".join(f"{heading}\n- Treść" for heading in layout_v2.V2_AI_HEADERS)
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


def test_markets_table_is_narrow_and_handles_missing_quotes(sample_data):
    md = layout_v2.build_markets_md(sample_data)
    assert "| S&P 500 | 6,100.00 | **+0.80%** |" in md
    assert "VIX" not in md  # jest w Sentymencie
    assert "| WIG20 | b/d | b/d |" in md
    assert all(line.count("|") == 4 for line in md.splitlines() if line.startswith("|"))
    assert "AIXA.DE +6.00% · NVDA +5.00% · INTC -4.00% · KGH +3.00%" in md


def test_events_show_nearest_dates_with_macro_and_earnings(sample_data):
    sample_data["macro_calendar"] += [
        {"date": "2026-07-10", "country": "US", "event": "PPI", "impact": "high"},
        {"date": "2026-07-09", "country": "US", "event": "Drobiazg", "impact": "low"},
    ]
    assert layout_v2.build_events_md(sample_data).splitlines()[2:] == [
        "- **dziś** · Decyzja RPP",
        "- **pt. 10.07** · CPI (inflacja US), PPI",
        "- **niedz. 12.07** · wyniki MU",
    ]
    sample_data.update(macro_calendar=[], earnings_dates={})
    assert layout_v2.build_events_md(sample_data) == ""


def test_basic_report_is_short_and_uses_only_fresh_news(sample_data):
    sample_data["news_data"] = {
        "MU": [{"title": "Stara informacja", "url": "https://example.com/old", "date": "2026-06-30"},
               {"title": "Nowa fabryka - Reuters", "publisher": "Reuters",
                "url": "https://example.com/new", "date": "2026-07-08 06:30"}],
        "^GSPC": [{"title": "Fed bez zmian", "publisher": "CNBC", "url": "https://example.com/fed",
                   "date": "2026-07-07"}],
    }
    md = layout_v2.render_basic_report_v2(sample_data)
    headers = [line for line in md.splitlines() if line.startswith("## ")]
    assert headers == ["## Skrót", "## Rynki", "## Spółki", "## Makro", "## Sentyment", "## Newsy", "## Na co patrzeć"]
    assert md.startswith("# Raport rynkowy · śr. 08.07")
    assert "Nowa fabryka [Reuters](https://example.com/new)" in md
    assert "Fed bez zmian [CNBC](https://example.com/fed)" in md
    assert "Stara informacja" not in md
    assert "nie rekomendacja" in md


def test_ai_report_enforces_limits_and_resolves_sources(sample_data, monkeypatch):
    long_sentence = "bardzo długie zdanie " * 40
    prompts = []

    def gemini(prompt, _):
        prompts.append(prompt)
        return "\n".join([
            "## Skrót", *[f"- Punkt {i} {long_sentence}" for i in range(6)],
            "## Spółki", "- MU: Wyniki powyżej prognoz [Z1].", "- XTB.WA: brak nowych informacji.",
            "## Makro", "- Inflacja spada.", "- Dane słabsze.", "- Trzeci punkt.",
            "## Sentyment", "- Rynek jest spokojny.",
            "## Newsy", "- **Fed:** bez zmian [Z99]", "- **Ropa:** drożeje [link](https://evil.example)",
        ]), "gemini-test"

    monkeypatch.setattr(layout_v2, "_call_gemini_v2", gemini)
    md = layout_v2.render_ai_report_v2(sample_data, "mock-key")

    assert "https://example.com/mu" not in prompts[0] and "Micron beats estimates | [Z1]" in prompts[0]
    assert "Wyniki powyżej prognoz. [Reuters](https://example.com/mu)" in md
    assert "Punkt 3" in md and "Punkt 4" not in md
    assert all(len(line.split()) <= layout_v2.MAX_WORDS + 2 for line in md.splitlines() if "Punkt" in line)
    assert "evil.example" not in md and "Z99" not in md
    assert "## Newsy" not in md  # żaden punkt nie ma znanego źródła
    assert "Dane słabsze." in md and "Trzeci punkt" not in md
    assert "Rynek jest spokojny." in md
    assert "| **XTB** | 70.00 PLN | **-2.50%** |" in md and "brak nowych" not in md


def test_ai_report_without_summary_falls_back(sample_data, monkeypatch):
    monkeypatch.setattr(layout_v2, "_call_gemini_v2",
                        lambda *_: ("\n".join(layout_v2.V2_AI_HEADERS), "gemini-test"))
    with pytest.raises(ValueError, match="pusty Skrót"):
        layout_v2.render_ai_report_v2(sample_data, "mock-key")


@pytest.mark.parametrize(("text", "expected"), [
    ("Krótko [A B](https://a.pl/x).", "Krótko [A B](https://a.pl/x)."),
    ("Raz dwa trzy cztery. Pięć sześć [A B](https://a.pl/x)", "Raz dwa trzy cztery. [A B](https://a.pl/x)"),
    ("Ma 5 tys. **akcji spółki** i więcej", "Ma 5 tys. **akcji spółki**…"),
    ("Raz dwa trzy cztery **pięć sześć**", "Raz dwa trzy cztery **pięć…**"),
])
def test_clip_keeps_links_bold_and_sentences(text, expected):
    assert layout_v2._clip(text, 5) == expected


def test_key_filings_are_never_dropped(sample_data):
    """Zgłoszenie po wysyłce maila jest oznaczane jako dostarczone, więc musi w nim być."""
    def filing(ticker, form, number):
        return Filing(ticker, "1", number, form, "2026-07-08", "", "", (), "a.htm", f"https://www.sec.gov/{number}")

    scan = SecScan(filings=[filing("MU", "8-K", "a1"), filing("MU", "4", "a2"), filing("NBIS", "6-K", "a3")],
                   warnings=["SEC HTTP 503"])
    sample_data["sec_scan"] = scan
    with_note = layout_v2.build_companies_md(sample_data, "## Spółki\n- MU: Nowa umowa.")
    assert "Nowa umowa. [SEC 8-K](https://www.sec.gov/a1)" in with_note
    without_note = layout_v2.build_companies_md(sample_data, "## Spółki\n- MU: brak")
    assert "https://www.sec.gov/a1" in without_note
    assert "**Zgłoszenia spoza portfela:** NBIS [SEC 6-K](https://www.sec.gov/a3)" in without_note
    assert "sec.gov/a2" not in without_note
    assert "> Braki danych: SEC HTTP 503." in layout_v2.render_basic_report_v2(sample_data)


def test_macro_shows_yield_change_in_basis_points(sample_data):
    sample_data["macro_quotes"]["US 10Y Treasury"] = {"price": 4.10, "change_pct": 2.5, "error": None}
    sample_data["macro_quotes"]["USD/PLN"] = {"price": None, "error": "fail"}
    md = layout_v2.build_macro_md(sample_data, "")
    assert "**Rentowność 10Y USA** 4.10% (+10 pb w dzień)" in md
    assert "**USD/PLN** b/d" in md


def test_sentiment_is_compact_and_dated(sample_data):
    day = sample_data["now"].date()
    sample_data["market_sentiment"] = {
        "ofr_fsi": {"value": -1.954, "date": day, "is_stale": False},
        "cftc_sp500": {"value": -13.21, "date": day, "is_stale": True},
    }
    md = layout_v2.build_sentiment_md(sample_data, "## Sentyment\n- Rynek jest spokojny.\n- Drugi punkt.")
    assert "**VIX 14.20** · spokój (-0.50%)" in md
    assert "Rynek jest spokojny." in md and "Drugi punkt" not in md
    assert "**Stres finansowy (OFR):** -1.95, poniżej średniej (08.07)" in md
    assert "przewaga pozycji krótkich, 13.2% kontraktów (08.07, odczyt opóźniony)" in md
    sample_data.update(macro_quotes={}, market_sentiment={})
    assert layout_v2.build_sentiment_md(sample_data, "") == ""


def test_stale_quote_is_marked(sample_data):
    sample_data["portfolio_details"]["MU"]["quote"]["is_stale"] = True
    md = layout_v2.build_companies_md(sample_data, "")
    assert "| **MU** | 100.00 USD* |" in md
    assert "Kurs z wcześniejszej sesji." in md
    sample_data["portfolio_details"]["MU"]["quote"]["is_stale"] = False
    assert "wcześniejszej sesji" not in layout_v2.build_companies_md(sample_data, "")


def test_company_notes_keep_impact_and_share_word_budget(sample_data):
    sample_data["active_tickers"] = ["MU", "AVGO", "NBIS", "FPS", "XTB.WA"]
    long_text = "słowo " * 100
    notes = layout_v2._company_notes(sample_data, "\n".join([
        "- MU | pozytywny | Popyt rośnie. [Reuters](https://example.com/mu)",
        f"- AVGO | negatywny | {long_text}", f"- NBIS | neutralny | {long_text}",
        f"- FPS | negatywny | {long_text}", f"- XTB | {long_text}",
    ]))
    assert notes["MU"] == "🟢 wpływ pozytywny\nPopyt rośnie. [Reuters](https://example.com/mu)"
    assert notes["AVGO"].startswith("🔴 wpływ negatywny\n")
    words = {ticker: note.count("słowo") for ticker, note in notes.items()}
    assert words["AVGO"] == layout_v2.MAX_COMPANY_WORDS
    assert words["XTB.WA"] == layout_v2.MIN_COMPANY_WORDS
    assert layout_v2._company_notes(sample_data, "- MU | brak\n- NBIS: brak nowych informacji.") == {}
