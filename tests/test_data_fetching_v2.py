"""Testy nowych funkcji data_fetching dla layoutu v2 — zamockowany yfinance."""

import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_fetching  # noqa: E402


class _EmptyTicker:
    """Symulacja starego yfinance (0.2.x) / tickera GPW: brak atrybutów lub puste dane."""
    info = {}

    @property
    def recommendations_summary(self):
        raise AttributeError("recommendations_summary not available")

    @property
    def upgrades_downgrades(self):
        return pd.DataFrame()


class _RichTicker:
    """Symulacja nowego yfinance z pełnymi danymi rekomendacji."""
    info = {"targetMeanPrice": 130.0, "targetLowPrice": 90.0, "targetHighPrice": 175.0,
            "currentPrice": 100.0, "numberOfAnalystOpinions": 30}
    recommendations_summary = pd.DataFrame([
        {"period": "0m", "strongBuy": 10, "buy": 20, "hold": 5, "sell": 1, "strongSell": 0},
        {"period": "-1m", "strongBuy": 9, "buy": 21, "hold": 5, "sell": 1, "strongSell": 0},
    ])
    analyst_price_targets = {"low": 90.0, "high": 175.0, "mean": 130.0,
                             "median": 128.0, "current": 100.0}
    upgrades_downgrades = pd.DataFrame(
        {"Firm": ["MS"], "Action": ["up"], "FromGrade": ["Hold"], "ToGrade": ["Buy"]},
        index=pd.DatetimeIndex([pd.Timestamp("2099-01-01")]),  # zawsze w oknie 30 dni
    )


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(data_fetching.time, "sleep", lambda *_: None)
    monkeypatch.setattr(data_fetching, "FMP_API_KEY", None)


def test_analyst_recs_tolerates_empty_and_missing(monkeypatch):
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda t: _EmptyTicker())
    out = data_fetching.fetch_analyst_recommendations("XTB.WA")
    assert out == {"rec_summary": None, "price_targets": None, "recent_changes": []}


def test_analyst_recs_full_data(monkeypatch):
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda t: _RichTicker())
    monkeypatch.setattr(
        data_fetching, "warsaw_today",
        lambda: pd.Timestamp("2099-01-15").date(),
    )
    out = data_fetching.fetch_analyst_recommendations("MU")
    assert out["rec_summary"]["strong_buy"] == 10
    assert out["rec_summary"]["buy"] == 20
    assert out["price_targets"]["mean"] == 130.0
    assert len(out["recent_changes"]) == 1
    assert out["recent_changes"][0]["to_grade"] == "Buy"


def test_analyst_recs_ticker_constructor_failure(monkeypatch):
    def boom(t):
        raise RuntimeError("network down")
    monkeypatch.setattr(data_fetching.yf, "Ticker", boom)
    out = data_fetching.fetch_analyst_recommendations("MU")
    assert out == {"rec_summary": None, "price_targets": None, "recent_changes": []}


class _FundamentalsTicker:
    """Ticker do testu rozszerzonej wyceny: ujemna EBITDA -> debt_to_ebitda = None."""
    def __init__(self, ebitda):
        self.info = {
            "forwardPE": 12.0, "trailingPE": 15.0, "enterpriseToEbitda": 8.0,
            "priceToBook": 3.0, "returnOnEquity": 0.2, "profitMargins": 0.1,
            "operatingMargins": 0.15, "trailingPegRatio": 1.1,
            "totalDebt": 1000.0, "ebitda": ebitda,
            "freeCashflow": 50.0, "marketCap": 1000.0,
            "fiftyTwoWeekHigh": 120.0, "fiftyTwoWeekLow": 60.0,
        }
        self.fast_info = {"lastPrice": 100.0}
        self.insider_transactions = pd.DataFrame()


def test_fundamentals_negative_ebitda_gives_none(monkeypatch):
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda t: _FundamentalsTicker(ebitda=-500.0))
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["debt_to_ebitda"] is None
    assert out["fcf_yield_pct"] == 5.0
    assert out["ev_to_ebitda"] == 8.0
    assert out["peg_ratio"] == 1.1


def test_fundamentals_positive_ebitda(monkeypatch):
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda t: _FundamentalsTicker(ebitda=500.0))
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["debt_to_ebitda"] == 2.0


def test_fundamentals_exception_fallback_has_v2_keys(monkeypatch):
    def boom(t):
        raise RuntimeError("network down")
    monkeypatch.setattr(data_fetching.yf, "Ticker", boom)
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    for key in ("trailing_pe", "peg_ratio", "ev_to_ebitda", "price_to_book",
                "return_on_equity", "profit_margin", "operating_margin",
                "debt_to_ebitda", "fcf_yield_pct"):
        assert key in out and out[key] is None


def test_insiders_use_text_and_aggregate_all_recent_rows(monkeypatch):
    class _TextOnlyTicker(_FundamentalsTicker):
        def __init__(self):
            super().__init__(ebitda=500.0)
            rows = []
            for i in range(13):
                rows.append({
                    "Start Date": "2026-08-01",
                    "Insider": f"SELLER {i}",
                    "Position": "Officer",
                    "Transaction": "",
                    "Text": "Sale at price 10.00 per share.",
                    "Shares": 100 + i,
                    "Value": 1000 + i,
                })
            rows.append({
                "Start Date": "2026-08-02",
                "Insider": "GRANTOR",
                "Position": "Officer",
                "Transaction": None,
                "Text": "Stock Award(Grant) at price 0.00 per share.",
                "Shares": 500,
                "Value": 0,
            })
            self.insider_transactions = pd.DataFrame(rows)

    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda _ticker: _TextOnlyTicker())
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: pd.Timestamp("2026-08-20").date())
    out = data_fetching.fetch_fundamentals_short_insider("MU")

    assert out["insider_data_status"] == "available"
    assert out["insider_summary"]["recent_sales_90d"] == 13
    assert out["insider_summary"]["recent_other_90d"] == 1
    assert out["insider_summary"]["sell_shares_90d"] == sum(100 + i for i in range(13))
    assert len(out["insider_transactions"]) == 5


def test_empty_gpw_insiders_are_unavailable_not_zero(monkeypatch):
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda _ticker: _FundamentalsTicker(ebitda=500.0))
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: pd.Timestamp("2026-08-20").date())
    out = data_fetching.fetch_fundamentals_short_insider("XTB.WA")
    assert out["insider_data_status"] == "unavailable"
    assert out["insider_data_source"] == "Yahoo Finance"


def test_insider_fetch_error_is_visible(monkeypatch):
    class _BrokenInsidersTicker:
        def __init__(self):
            self.info = {
                "fiftyTwoWeekHigh": 120.0,
                "fiftyTwoWeekLow": 60.0,
                "totalDebt": 1000.0,
                "ebitda": 500.0,
                "freeCashflow": 50.0,
                "marketCap": 1000.0,
            }
            self.fast_info = {"lastPrice": 100.0}

        @property
        def insider_transactions(self):
            raise RuntimeError("Yahoo holders unavailable")

    monkeypatch.setattr(
        data_fetching.yf,
        "Ticker",
        lambda _ticker: _BrokenInsidersTicker(),
    )
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["insider_data_status"] == "error"


def test_sale_with_zero_value_uses_price_from_text(monkeypatch):
    class _ZeroValueTicker(_FundamentalsTicker):
        def __init__(self):
            super().__init__(ebitda=500.0)
            self.insider_transactions = pd.DataFrame([{
                "Start Date": "2026-08-01",
                "Insider": "CEO NAME",
                "Position": "Officer",
                "Transaction": "",
                "Text": "Sale at price 10.00 per share.",
                "Shares": 1000,
                "Value": 0,
            }])

    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda _ticker: _ZeroValueTicker())
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: pd.Timestamp("2026-08-20").date())
    monkeypatch.setattr(data_fetching, "fetch_fmp_insider_trades", lambda *_args, **_kwargs: [])
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["insider_data_status"] == "available"
    assert out["insider_summary"]["recent_sales_90d"] == 1
    assert out["insider_summary"]["sell_value_90d"] == 10000


def test_grant_is_not_counted_as_sale(monkeypatch):
    class _GrantTicker(_FundamentalsTicker):
        def __init__(self):
            super().__init__(ebitda=500.0)
            self.insider_transactions = pd.DataFrame([{
                "Start Date": "2026-08-01",
                "Insider": "CEO NAME",
                "Position": "Officer",
                "Transaction": "",
                "Text": "Stock Award(Grant) at price 0.00 per share.",
                "Shares": 500,
                "Value": 0,
            }])

    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda _ticker: _GrantTicker())
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: pd.Timestamp("2026-08-20").date())
    monkeypatch.setattr(data_fetching, "fetch_fmp_insider_trades", lambda *_args, **_kwargs: [])
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["insider_summary"]["recent_sales_90d"] == 0
    assert out["insider_summary"]["recent_other_90d"] == 1
    assert out["insider_data_status"] == "no_open_market_trades"


def test_form4_plan_flag_and_matching(monkeypatch):
    class _PlanTicker(_FundamentalsTicker):
        def __init__(self):
            super().__init__(ebitda=500.0)
            self.insider_transactions = pd.DataFrame([
                {
                    "Start Date": "2026-08-01",
                    "Insider": "MEHROTRA SANJAY",
                    "Position": "CEO",
                    "Transaction": "",
                    "Text": "Sale at price 10.00 per share.",
                    "Shares": 1000,
                    "Value": 10000,
                },
                {
                    "Start Date": "2026-08-02",
                    "Insider": "SADANA SUMIT",
                    "Position": "Officer",
                    "Transaction": "",
                    "Text": "Sale at price 10.00 per share.",
                    "Shares": 500,
                    "Value": 5000,
                },
            ])

    fmp_trades = [
        {"date": "2026-08-01", "name": "MEHROTRA SANJAY", "type": "S-Sale",
         "shares": 1000, "link": "https://www.sec.gov/Archives/a-index.htm"},
        {"date": "2026-08-02", "name": "SADANA SUMIT", "type": "S-Sale",
         "shares": 500, "link": "https://www.sec.gov/Archives/b-index.htm"},
    ]
    monkeypatch.setattr(data_fetching.yf, "Ticker", lambda _ticker: _PlanTicker())
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: pd.Timestamp("2026-08-20").date())
    monkeypatch.setattr(data_fetching, "fetch_fmp_insider_trades", lambda *_a, **_k: fmp_trades)
    monkeypatch.setattr(
        data_fetching, "fetch_form4_plan_map",
        lambda *_a, **_k: {
            "https://www.sec.gov/Archives/a-index.htm": True,
            "https://www.sec.gov/Archives/a.txt": True,
            "https://www.sec.gov/Archives/b-index.htm": False,
            "https://www.sec.gov/Archives/b.txt": False,
        },
    )
    out = data_fetching.fetch_fundamentals_short_insider("MU")
    assert out["insider_summary"]["planned_sell_value_90d"] == 10000
    assert out["insider_summary"]["discretionary_sell_value_90d"] == 5000
    plans = {item["insider"]: item["plan"] for item in out["insider_transactions"]}
    assert plans["MEHROTRA SANJAY"] == "planned"
    assert plans["SADANA SUMIT"] == "discretionary"


def test_parse_form4_plan_flag():
    assert data_fetching.parse_form4_plan_flag("<aff10b5One>true</aff10b5One>") is True
    assert data_fetching.parse_form4_plan_flag("<ownershipDocument><aff10b5One>false</aff10b5One>") is False
    assert data_fetching.parse_form4_plan_flag("Footnote: pursuant to Rule 10b5-1") is True
    assert data_fetching.parse_form4_plan_flag("<ownershipDocument>no plan here</ownershipDocument>") is False
    assert data_fetching.parse_form4_plan_flag("") is None


def test_get_index_tickers_v2_fallback_to_epol(monkeypatch):
    monkeypatch.setattr(
        data_fetching, "fetch_quote_cached",
        lambda t, period="5d": {"error": "fail", "price": None},
    )
    idx = data_fetching.get_index_tickers_v2()
    assert idx["Euro Stoxx 50"] == "^STOXX50E"
    assert idx["WIG20 (Proxy EPOL)"] == "EPOL"


def test_get_index_tickers_v2_real_wig20(monkeypatch):
    monkeypatch.setattr(
        data_fetching, "fetch_quote_cached",
        lambda t, period="5d": {"error": None, "price": 2600.0},
    )
    monkeypatch.setattr(data_fetching, "fetch_period_change", lambda t, period="7d": 1.5)
    idx = data_fetching.get_index_tickers_v2()
    assert idx["WIG20"] == "WIG20.WA"  # pierwszy kandydat wygrywa


def test_get_index_tickers_v2_single_row_history_falls_back(monkeypatch):
    """Cena jest, ale historia 1-wierszowa (WIG20.WA) -> proxy EPOL."""
    monkeypatch.setattr(
        data_fetching, "fetch_quote_cached",
        lambda t, period="5d": {"error": None, "price": 3666.0},
    )
    monkeypatch.setattr(data_fetching, "fetch_period_change", lambda t, period="7d": None)
    idx = data_fetching.get_index_tickers_v2()
    assert idx["WIG20 (Proxy EPOL)"] == "EPOL"


def test_gpw_radar_uses_current_tickers():
    """02.12.2026: pełny WIG20+mWIG40+sWIG80; Erste (EBP.WA) zamiast Santandera, Passus zamiast Bumechu."""
    radar = data_fetching.GPW_100_TICKERS
    assert "EBP.WA" in radar and "PAS.WA" in radar
    assert not {"SPL.WA", "EEX.WA", "BMC.WA"} & set(radar)
    assert len(radar) == len(set(radar)) == 140


# --- Stooq jako zapasowe źródło historii indeksów GPW (WIG20/mWIG40/sWIG80) ---

_STOOQ_CSV = (
    "Date,Open,High,Low,Close,Volume\n"
    "2026-11-24,3000,3010,2990,3000,100\n"
    "2026-11-25,3000,3030,2995,3030,120\n"
    "2026-11-26,3030,3040,3000,3015,110\n"
    "2026-11-27,3015,3050,3010,3045,130\n"
    "2026-11-28,3045,3070,3040,3060,90\n"
    "2026-12-01,3060,3100,3050,3090,140\n"
)
_STOOQ_HTML = "<!DOCTYPE html><html><head><script>challenge()</script></head><body></body></html>"


class _OneRowTicker:
    """Yahoo dla WIG20.WA: tylko 1 wiersz historii."""
    fast_info = {}

    def __init__(self, symbol):
        self.symbol = symbol

    def history(self, period="5d"):
        idx = pd.DatetimeIndex([pd.Timestamp("2026-12-01")])
        return pd.DataFrame({"Open": [3060.0], "High": [3100.0], "Low": [3050.0],
                             "Close": [3090.0], "Volume": [0]}, index=idx)


class _Resp:
    def __init__(self, text, content_type="text/csv", status=200):
        self.text = text
        self.headers = {"Content-Type": content_type}
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise data_fetching.requests.HTTPError(f"{self.status_code}")


@pytest.fixture
def stooq_env(monkeypatch):
    import datetime as _dt
    data_fetching._STOOQ_CACHE.clear()
    monkeypatch.setattr(data_fetching, "GLOBAL_CACHE", data_fetching.TickerCache(max_retries=1))
    monkeypatch.setattr(data_fetching.yf, "Ticker", _OneRowTicker)
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: _dt.date(2026, 12, 2))
    calls = []

    def install(response):
        def fake_get(url, params=None, timeout=None, headers=None):
            calls.append((url, params, timeout))
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(data_fetching.requests, "get", fake_get)
        return calls
    yield install
    data_fetching._STOOQ_CACHE.clear()


def test_one_row_yahoo_uses_stooq_history_for_wig20(stooq_env):
    calls = stooq_env(_Resp(_STOOQ_CSV))
    idx = data_fetching.get_index_tickers_v2()
    assert idx["WIG20"] == "WIG20.WA"
    quote = data_fetching.fetch_quote_cached("WIG20.WA", period="5d")
    assert quote["source"] == "stooq" and quote["price"] == 3090.0
    assert quote["change_pct"] == round((3090 / 3060 - 1) * 100, 2)
    assert data_fetching.fetch_period_change("WIG20.WA", "5d") == round((3090 / 3030 - 1) * 100, 2)
    # Jedno zapytanie do Stooq na przebieg (cache), z krótkim timeoutem.
    assert len(calls) == 1
    assert calls[0][1]["s"] == "wig20" and calls[0][2] == data_fetching.STOOQ_TIMEOUT


def test_stooq_html_challenge_falls_back_to_epol(stooq_env):
    stooq_env(_Resp(_STOOQ_HTML, content_type="text/html; charset=utf-8"))
    idx = data_fetching.get_index_tickers_v2()
    assert idx["WIG20 (Proxy EPOL)"] == "EPOL"
    assert "WIG20" not in idx


def test_stooq_html_without_content_type_is_rejected(stooq_env):
    stooq_env(_Resp(_STOOQ_HTML, content_type=""))
    assert data_fetching.fetch_stooq_history("wig20") is None


def test_stooq_timeout_falls_back_to_epol(stooq_env):
    stooq_env(data_fetching.requests.Timeout("read timeout"))
    assert data_fetching.get_index_tickers_v2()["WIG20 (Proxy EPOL)"] == "EPOL"


def test_stooq_supports_mwig40_and_swig80(stooq_env):
    calls = stooq_env(_Resp(_STOOQ_CSV))
    for ticker, symbol in (("MWIG40.WA", "mwig40"), ("SWIG80.WA", "swig80")):
        assert data_fetching.fetch_period_change(ticker, "ytd") is not None
        assert calls[-1][1]["s"] == symbol


def test_stooq_not_used_for_regular_tickers(stooq_env):
    calls = stooq_env(_Resp(_STOOQ_CSV))
    quote = data_fetching.fetch_quote("PKO.WA")
    assert quote["source"] == "yahoo" and quote["change_pct"] is None
    assert calls == []


def test_slice_period_variants():
    df = pd.read_csv(data_fetching.io.StringIO(_STOOQ_CSV), parse_dates=["Date"]).set_index("Date")
    assert len(data_fetching._slice_period(df, "5d")) == 5
    assert len(data_fetching._slice_period(df, "7d")) == 5  # 25.11-01.12 (kalendarzowo)
    assert len(data_fetching._slice_period(df, "ytd")) == 6
    assert len(data_fetching._slice_period(df, "1mo")) == 6


# --- TickerCache: błędy trwałe bez ponawiania ---

@pytest.mark.parametrize("message", [
    "Quote not found for symbol: SPL.WA",
    "$EEX.WA: No data found, symbol may be delisted",
    "possibly delisted; no price data found (period=5d)",
])
def test_ticker_cache_does_not_retry_permanent_errors(monkeypatch, message):
    calls, sleeps = [], []
    monkeypatch.setattr(data_fetching.time, "sleep", lambda s: sleeps.append(s))

    class _DeadPriceHistory:
        _last_error = message

    class _DeadTicker:
        fast_info = {}
        _price_history = _DeadPriceHistory()

        def __init__(self, symbol):
            calls.append(symbol)

        def history(self, period="5d"):
            return pd.DataFrame()

    monkeypatch.setattr(data_fetching.yf, "Ticker", _DeadTicker)
    result = data_fetching.TickerCache().fetch("DEAD.WA")
    assert result["error"] and result["permanent"]
    assert calls == ["DEAD.WA"] and sleeps == []


def test_ticker_cache_permanent_error_from_exception(monkeypatch):
    sleeps = []
    monkeypatch.setattr(data_fetching.time, "sleep", lambda s: sleeps.append(s))

    class _RaisingTicker:
        def __init__(self, symbol):
            pass

        def history(self, period="5d"):
            raise Exception("Quote not found for symbol: SPL.WA")

    monkeypatch.setattr(data_fetching.yf, "Ticker", _RaisingTicker)
    assert data_fetching.TickerCache().fetch("SPL.WA")["permanent"] is True
    assert sleeps == []


def test_ticker_cache_retries_transient_errors(monkeypatch):
    attempts, sleeps = [], []
    monkeypatch.setattr(data_fetching.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(
        data_fetching, "fetch_quote",
        lambda t, period="5d": attempts.append(t) or {"symbol": t, "error": True},
    )
    assert data_fetching.TickerCache().fetch("AAPL")["error"]
    assert len(attempts) == 3 and sleeps == [2.0, 4.0]
