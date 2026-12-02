import yfinance as yf
from datetime import datetime, timedelta
from typing import Optional
import os
import re
import time
import concurrent.futures
import numpy as np
import pandas as pd
import io
import requests
import json
import sys

import logging

from market_calendar import warsaw_today
from run_summary import record_degradation
from sec_edgar import SecError, sec_budget, sec_get

logger = logging.getLogger(__name__)

FMP_API_KEY = os.getenv("FMP_API_KEY") or os.getenv("FINANCIAL_MODELING_PREP_API_KEY")
if FMP_API_KEY in (None, "", "your_financial_modeling_prep_api_key_here", "WKLEJ_KLUCZ_API"):
    FMP_API_KEY = None

# ============================================================
# Publiczna konfiguracja przykładowa (nadpisywana przez prywatny watchlists.json)
# ============================================================

US_TICKERS = ["AAPL", "MSFT"]
GPW_TICKERS_MAP = {
    "PKO.WA": "PKO BP",
}
GPW_NEWS_QUERIES = {
    "PKO.WA": "PKO BP akcje",
}
INDEX_TICKERS = {
    "S&P 500": "^GSPC",
    "NASDAQ 100": "^NDX",
    "WIG20 (Proxy EPOL)": "EPOL",
}

# Benchmarki do liczenia alpha portfela — SEKTOROWE, nie szeroki rynek:
# portfel US to semi/AI-hardware, wiec alpha vs S&P mierzylaby glownie "czy semis > rynek".
US_BENCHMARK = "SMH"   # VanEck Semiconductor ETF
PL_BENCHMARK = "EPOL"  # iShares MSCI Poland

# Radar GPW = pełny skład WIG20 + mWIG40 + sWIG80 (stan na 02.12.2026, po sesji).
# Źródło: skład StockWatch z 02.12.2026 + korekta nadzwyczajna GPW Benchmark
# (Passus PAS.WA zastępuje Bumech BMC.WA w sWIG80 po sesji 02.12.2026).
# Najbliższa korekta kwartalna: ogłoszenie 03.12.2026, wejście po sesji 18.12.2026.
# Symbole Yahoo zweryfikowane notowaniami z 02.12.2026 (gpw-oki-screener).
GPW_100_TICKERS = [
    # WIG20 (20)
    'ALE.WA', 'ALR.WA', 'BDX.WA', 'CDR.WA', 'DNP.WA', 'EBP.WA', 'KGH.WA', 'KRU.WA', 'KTY.WA', 'LPP.WA',
    'MBK.WA', 'MDV.WA', 'PCO.WA', 'PEO.WA', 'PGE.WA', 'PKN.WA', 'PKO.WA', 'PZU.WA', 'TPE.WA', 'ZAB.WA',
    # mWIG40 (40)
    'ABE.WA', 'ACP.WA', 'APR.WA', 'ASB.WA', 'ASE.WA', 'ATT.WA', 'BFT.WA', 'BHW.WA', 'BNP.WA', 'CAR.WA',
    'CBF.WA', 'CPS.WA', 'CRI.WA', 'DIA.WA', 'DOM.WA', 'DVL.WA', 'EAT.WA', 'ENA.WA', 'GPP.WA', 'GPW.WA',
    'ING.WA', 'JSW.WA', 'LBW.WA', 'MBR.WA', 'MIL.WA', 'MRB.WA', 'MUR.WA', 'NEU.WA', 'NWG.WA', 'OPL.WA',
    'PEP.WA', 'PXM.WA', 'RBW.WA', 'SNT.WA', 'TEN.WA', 'TXT.WA', 'VOX.WA', 'VRC.WA', 'WPL.WA', 'XTB.WA',
    # sWIG80 (80)
    '11B.WA', 'ABS.WA', 'AGO.WA', 'AMB.WA', 'AMC.WA', 'ANR.WA', 'APT.WA', 'ARH.WA', 'ARL.WA', 'AST.WA',
    'ATA.WA', 'ATC.WA', 'ATR.WA', 'BCX.WA', 'BIO.WA', 'BLO.WA', 'BOS.WA', 'BRS.WA', 'CIG.WA', 'CLN.WA',
    'CMP.WA', 'COG.WA', 'CRJ.WA', 'CRQ.WA', 'CTX.WA', 'DAD.WA', 'DAT.WA', 'DCR.WA', 'DIG.WA', 'ECH.WA',
    'ELT.WA', 'ENT.WA', 'EUR.WA', 'FRO.WA', 'FTE.WA', 'GNS.WA', 'GRX.WA', 'HUG.WA', 'ICE.WA', 'IMC.WA',
    'KGN.WA', 'LWB.WA', 'MCI.WA', 'MDG.WA', 'MLG.WA', 'MNC.WA', 'MRC.WA', 'MSZ.WA', 'OND.WA', 'OPN.WA',
    'PAS.WA', 'PCR.WA', 'PLW.WA', 'QRS.WA', 'REX.WA', 'ROB.WA', 'RVU.WA', 'S2B.WA', 'SCP.WA', 'SCW.WA',
    'SEL.WA', 'SGN.WA', 'SKA.WA', 'SLV.WA', 'SNK.WA', 'STP.WA', 'STX.WA', 'SVE.WA', 'TAR.WA', 'TOA.WA',
    'TOR.WA', 'UNI.WA', 'UNT.WA', 'VGO.WA', 'VOT.WA', 'VRG.WA', 'WLT.WA', 'WWL.WA', 'ZEP.WA', 'ZRE.WA',
]

RADAR_GPW = GPW_100_TICKERS

RADAR_SMALLCAPS = ["SOFI", "PLTR", "IONQ"]

# Noty ostrzegawcze per ticker (nadpisywane przez watchlists.json -> TICKER_NOTES)
TICKER_NOTES = {}

# Wczytywanie z watchlists.json
watchlist_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watchlists.json")
if os.path.exists(watchlist_path):
    try:
        with open(watchlist_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
            US_TICKERS = config_data.get("US_TICKERS", US_TICKERS)
            GPW_TICKERS_MAP = config_data.get("GPW_TICKERS_MAP", GPW_TICKERS_MAP)
            GPW_NEWS_QUERIES = config_data.get("GPW_NEWS_QUERIES", GPW_NEWS_QUERIES)
            RADAR_SMALLCAPS = config_data.get("RADAR_SMALLCAPS", RADAR_SMALLCAPS)
            TICKER_NOTES = config_data.get("TICKER_NOTES", TICKER_NOTES)
    except Exception as e:
        logger.warning(f"Błąd wczytywania watchlists.json: {e}. Używam wbudowanej konfiguracji.")

TICKER_NAMES = {
    "AAPL": "Apple",
    "FPS": "Forgent Power Solutions",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "MU": "Micron Technology",
    "AAOI": "Applied Optoelectronics",
    "XTB.WA": "XTB S.A.",
    "ZAB.WA": "Zabka Group",
    "CBF.WA": "cyber_Folks",
    "INTC": "Intel",
    "CSCO": "Cisco Systems",
    "ANET": "Arista Networks",
    "AMD": "AMD",
    "TSLA": "Tesla",
    "META": "Meta Platforms",
    "GOOG": "Alphabet",
    "MSFT": "Microsoft",
    "DNP.WA": "Dino Polska",
    "KGH.WA": "KGHM",
    "CDR.WA": "CD Projekt",
    "PKO.WA": "PKO BP",
    "BFT.WA": "Benefit Systems",
    "PEO.WA": "Bank Pekao",
    "NBIS": "Nebius Group",
    "AVGO": "Broadcom Inc.",
    "AMKR": "Amkor Technology",
    "ASYS": "Amtech Systems",
}

for t, name in GPW_TICKERS_MAP.items():
    if t not in TICKER_NAMES:
        TICKER_NAMES[t] = name

MACRO_TICKERS = {
    "VIX": "^VIX",
    "US 10Y Treasury": "^TNX",
    "USD/PLN": "USDPLN=X",
}

# ============================================================
# Pobieranie danych przez yfinance (z Cache i Retry)
# ============================================================

def clean_history(ticker: str, hist: pd.DataFrame, t: Optional[yf.Ticker] = None) -> pd.DataFrame:
    """
    Czyszczenie i uzupełnianie historii notowań z yfinance.
    Jeśli ostatni wiersz w DataFrame ma Close jako NaN, próbujemy uzupełnić go
    przy użyciu t.fast_info['lastPrice'] (lub pobieramy nowy Ticker).
    Dzięki temu wiersz z wczorajszą/dzisiejszą sesją nie zostanie utracony.
    """
    if hist.empty:
        return hist
    
    # Jeśli ostatni wiersz ma NaN w Close
    if pd.isna(hist["Close"].iloc[-1]):
        try:
            if t is None:
                t = yf.Ticker(ticker)
            last_price = t.fast_info.get("lastPrice")
            if last_price is not None and not pd.isna(last_price) and last_price > 0:
                idx = hist.index[-1]
                hist.loc[idx, "Close"] = last_price
                # Uzupełnij Open, High, Low jeśli są NaN
                for col in ["Open", "High", "Low"]:
                    if col in hist.columns and pd.isna(hist[col].iloc[-1]):
                        hist.loc[idx, col] = last_price
                # Jeśli Volume jest NaN lub 0, spróbujmy uzupełnić z fast_info['lastVolume']
                if "Volume" in hist.columns and (pd.isna(hist["Volume"].iloc[-1]) or hist["Volume"].iloc[-1] == 0):
                    last_vol = t.fast_info.get("lastVolume")
                    if last_vol is not None and not pd.isna(last_vol):
                        hist.loc[idx, "Volume"] = last_vol
        except Exception as e:
            logger.warning(f"Nie udało się uzupełnić ostatniego wiersza dla {ticker}: {e}")
            
    # Po ewentualnym uzupełnieniu, jeśli nadal są jakieś NaN w Close, usuwamy je
    hist = hist.dropna(subset=["Close"])
    return hist


# ============================================================
# Stooq — zapasowe źródło dziennej historii indeksów GPW
# ============================================================
# Yahoo zwraca dla WIG20.WA / MWIG40.WA / SWIG80.WA tylko 1 wiersz historii
# (brak zmiany 1D/1T/YTD). Stooq udostępnia dzienny CSV bez klucza, ale bywa,
# że zamiast CSV odsyła stronę HTML z wyzwaniem JS — wtedy traktujemy to jak błąd.
STOOQ_INDEX_SYMBOLS = {
    "WIG20.WA": "wig20",
    "MWIG40.WA": "mwig40",
    "SWIG80.WA": "swig80",
}
STOOQ_CSV_URL = "https://stooq.com/q/d/l/"
STOOQ_TIMEOUT = (3, 6)  # (połączenie, odczyt) w sekundach
_STOOQ_CACHE: dict[str, Optional[pd.DataFrame]] = {}


def fetch_stooq_history(symbol: str) -> Optional[pd.DataFrame]:
    """Dzienna historia (od 1 stycznia poprzedniego roku) ze Stooq albo None.

    None, gdy odpowiedź nie jest CSV (np. HTML z wyzwaniem JS, "Brak danych"),
    ma mniej niż 2 wiersze lub zapytanie się nie powiodło. Wynik (także None)
    jest cache'owany na przebieg, żeby nie powtarzać timeoutów."""
    if symbol in _STOOQ_CACHE:
        return _STOOQ_CACHE[symbol]
    result = None
    today = warsaw_today()
    params = {
        "s": symbol,
        "i": "d",
        "d1": f"{today.year - 1}0101",
        "d2": today.strftime("%Y%m%d"),
    }
    try:
        resp = requests.get(STOOQ_CSV_URL, params=params, timeout=STOOQ_TIMEOUT,
                            headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        text = (resp.text or "").lstrip("﻿").lstrip()
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if text.startswith("<") or "html" in content_type or not text.lower().startswith("date,"):
            logger.warning(f"Stooq {symbol}: odpowiedź nie jest CSV (np. wyzwanie JS) — pomijam.")
        else:
            df = pd.read_csv(io.StringIO(text))
            df.columns = [str(c).strip().capitalize() for c in df.columns]
            if "Date" in df.columns and "Close" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
                df = df.dropna(subset=["Date", "Close"]).set_index("Date").sort_index()
                if "Volume" not in df.columns:
                    df["Volume"] = 0
                df["Volume"] = df["Volume"].fillna(0)
                if len(df) >= 2:
                    result = df
            if result is None:
                logger.warning(f"Stooq {symbol}: za mało danych w CSV.")
    except Exception as e:
        logger.warning(f"Stooq {symbol}: błąd pobierania ({type(e).__name__}: {e}).")
    _STOOQ_CACHE[symbol] = result
    return result


def _slice_period(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Przycina dzienną historię do okresu w notacji yfinance (5d, 7d, 1mo, ytd, 1y)."""
    if df is None or df.empty:
        return df
    last = df.index[-1]
    p = (period or "").lower()
    if p == "ytd":
        return df[df.index.year == last.year]
    m = re.fullmatch(r"(\d+)(d|mo|y)", p)
    if not m:
        return df
    n, unit = int(m.group(1)), m.group(2)
    days = {"d": n, "mo": 31 * n, "y": 366 * n}[unit]
    if unit == "d" and n <= 5:
        # yfinance "5d" = 5 ostatnich sesji
        return df.iloc[-n:]
    return df[df.index > last - pd.Timedelta(days=days)]


def _stooq_fallback_history(ticker: str, period: str) -> Optional[pd.DataFrame]:
    """Historia ze Stooq dla indeksów GPW z STOOQ_INDEX_SYMBOLS (None dla innych)."""
    symbol = STOOQ_INDEX_SYMBOLS.get(ticker)
    if not symbol:
        return None
    df = fetch_stooq_history(symbol)
    if df is None:
        return None
    sliced = _slice_period(df, period)
    return sliced if len(sliced) >= 2 else None


# Komunikaty yfinance/Yahoo oznaczające trwały brak danych — ponawianie nic nie da.
PERMANENT_FETCH_ERRORS = ("no data found", "quote not found", "possibly delisted")


def _is_permanent_fetch_error(message: Optional[str]) -> bool:
    text = (message or "").lower()
    return any(token in text for token in PERMANENT_FETCH_ERRORS)


def fetch_quote(ticker: str, period: str = "5d") -> dict:
    """Pobiera surowe dane notowania jednej spółki z yfinance.

    Dla indeksów GPW (STOOQ_INDEX_SYMBOLS), gdy Yahoo zwraca < 2 wierszy,
    historia pochodzi ze Stooq (pole "source": "stooq")."""
    try:
        t = yf.Ticker(ticker)
        hist = t.history(period=period)

        hist = clean_history(ticker, hist, t)
        source = "yahoo"
        if len(hist) < 2:
            stooq = _stooq_fallback_history(ticker, period)
            if stooq is not None:
                hist, source = stooq, "stooq"

        if hist.empty:
            last_error = getattr(getattr(t, "_price_history", None), "_last_error", None)
            if isinstance(last_error, str) and _is_permanent_fetch_error(last_error):
                return {"symbol": ticker, "error": True, "permanent": True,
                        "error_message": last_error}
            return {"symbol": ticker, "error": True}
        
        latest_close = hist["Close"].iloc[-1]
        
        if len(hist) >= 2:
            prev_close = hist["Close"].iloc[-2]
            change_pct = ((latest_close - prev_close) / prev_close) * 100
        else:
            change_pct = None
            prev_close = None
        
        volume = hist["Volume"].iloc[-1] if "Volume" in hist.columns else 0
        average_volume = hist["Volume"].iloc[:-1].mean() if len(hist) >= 2 and "Volume" in hist else 0
        
        latest_date = hist.index[-1].date()
        today = warsaw_today()
        # Liczymy dni ROBOCZE, nie kalendarzowe — piątkowe dane w poniedziałek nie są "stale"
        is_stale = int(np.busday_count(latest_date, today)) > 2
        
        return {
            "symbol": ticker,
            "price": round(latest_close, 2),
            "change_pct": round(change_pct, 2) if change_pct is not None else None,
            "volume_ratio": float(volume / average_volume) if average_volume > 0 else None,
            "prev_close": round(prev_close, 2) if prev_close is not None else None,
            "volume": int(volume),
            "error": False,
            "data_date": str(latest_date),
            "is_stale": is_stale,
            "source": source,
        }
    except Exception as e:
        logger.warning(f"Błąd pobierania {ticker}: {e}")
        if _is_permanent_fetch_error(str(e)):
            return {"symbol": ticker, "error": True, "permanent": True, "error_message": str(e)}
        return {"symbol": ticker, "error": True}


class TickerCache:
    """Cache + retry dla danych tickerów z rate limiting."""
    def __init__(self, max_retries: int = 3, backoff: float = 2.0):
        self._cache = {}
        self.max_retries = max_retries
        self.backoff = backoff
    
    def fetch(self, ticker: str, period: str = "5d") -> dict:
        key = f"{ticker}_{period}"
        if key in self._cache:
            return self._cache[key]
        
        for attempt in range(self.max_retries):
            result = fetch_quote(ticker, period)
            if not result.get("error"):
                self._cache[key] = result
                return result
            if result.get("permanent"):
                # "No data found" / "Quote not found" / "possibly delisted" — błąd trwały.
                logger.warning(
                    f"{ticker}: brak danych w Yahoo ({result.get('error_message') or 'błąd trwały'}) "
                    "— bez ponawiania, ticker do weryfikacji."
                )
                break
            if attempt < self.max_retries - 1:
                wait = self.backoff * (attempt + 1)
                logger.info(f"Re-trying {ticker} (attempt {attempt+1}/{self.max_retries}) in {wait}s...")
                time.sleep(wait)
        
        self._cache[key] = result  # cache even if error
        return result

    def clear(self):
        self._cache.clear()
        _STOOQ_CACHE.clear()
    
    def fetch_batch(self, tickers: list[str], period: str = "5d") -> dict:
        """Pobiera dane dla listy tickerów (wykorzystuje ThreadPoolExecutor oraz cache)."""
        results = {}
        uncached = []
        for t in tickers:
            key = f"{t}_{period}"
            if key in self._cache:
                results[t] = self._cache[key]
            else:
                uncached.append(t)
        
        if uncached:
            fetched = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                future_to_ticker = {executor.submit(self.fetch, t, period): t for t in uncached}
                for future in concurrent.futures.as_completed(future_to_ticker):
                    t = future_to_ticker[future]
                    try:
                        fetched[t] = future.result()
                    except Exception:
                        fetched[t] = {"symbol": t, "error": True}
            
            for t, data in fetched.items():
                self._cache[f"{t}_{period}"] = data
                results[t] = data
                
        return results


GLOBAL_CACHE = TickerCache()


def fetch_error_tickers() -> list[str]:
    """Tickery, których notowanie w GLOBAL_CACHE zakończyło się błędem (do podsumowania CI)."""
    return sorted({
        quote.get("symbol") or key.rsplit("_", 1)[0]
        for key, quote in list(GLOBAL_CACHE._cache.items())
        if isinstance(quote, dict) and quote.get("error")
    })


def fetch_quote_cached(ticker: str, period: str = "5d") -> dict:
    """Pobiera dane notowania z użyciem cache."""
    return GLOBAL_CACHE.fetch(ticker, period)


def fetch_quotes_batch(tickers: list[str], period: str = "5d") -> dict:
    """Pobiera notowania dla listy tickerów z użyciem cache (asynchronicznie)."""
    return GLOBAL_CACHE.fetch_batch(tickers, period)


# Kandydaci na realny indeks WIG20 (kolejność prób); fallback: proxy EPOL.
# WIG20.WA: Yahoo, a gdy Yahoo zwraca < 2 wierszy — historia ze Stooq.
# "^WIG20" usunięty 02.12.2026: zawsze "No data found" i ~7 s ponowień.
WIG20_CANDIDATES = ["WIG20.WA"]


def resolve_wig20_ticker() -> tuple[str, str]:
    """Zwraca (etykieta, ticker) dla WIG20: pierwszy kandydat z poprawnym notowaniem
    I wielodniową historią, w razie niepowodzenia proxy EPOL.

    Sama cena nie wystarcza: WIG20.WA potrafi zwracać 1 wiersz historii (zmiana
    dzienna 0.00%, brak 1T/YTD). Wtedy fetch_quote/fetch_period_change biorą
    historię ze Stooq; EPOL zostaje tylko, gdy zawiodą oba źródła."""
    for cand in WIG20_CANDIDATES:
        q = fetch_quote_cached(cand, period="5d")
        if not q.get("error") and q.get("price") and fetch_period_change(cand, "5d") is not None:
            return "WIG20", cand
    record_degradation("wig20_epol", "WIG20: proxy EPOL (brak historii z Yahoo i Stooq)")
    return "WIG20 (Proxy EPOL)", "EPOL"


def get_index_tickers_v2() -> dict:
    """Zestaw indeksów dla layoutu v2 (SPX, NDX, SX5E, WIG20).

    Celowo FUNKCJA, nie stała: rozstrzygnięcie tickera WIG20 wymaga sieci,
    więc nie może dziać się przy imporcie. NIE modyfikuje INDEX_TICKERS (v1)."""
    label, wig = resolve_wig20_ticker()
    return {
        "S&P 500": "^GSPC",
        "NASDAQ 100": "^NDX",
        "Euro Stoxx 50": "^STOXX50E",
        label: wig,
    }


def fetch_period_change(ticker: str, period: str = "7d") -> Optional[float]:
    """Zmiana procentowa za CAŁY okres (np. tydzień): ostatnie zamknięcie vs pierwsze.
    W odróżnieniu od change_pct z fetch_quote (który zawsze jest 1-sesyjny)."""
    try:
        t = yf.Ticker(ticker)
        hist = clean_history(ticker, t.history(period=period), t)
        if len(hist) < 2:
            stooq = _stooq_fallback_history(ticker, period)
            if stooq is not None:
                hist = stooq
        if len(hist) >= 2:
            first = hist["Close"].iloc[0]
            last = hist["Close"].iloc[-1]
            if first and first > 0:
                return round((last / first - 1) * 100, 2)
    except Exception as e:
        logger.warning(f"Blad liczenia zmiany {period} dla {ticker}: {e}")
    return None


def get_top_movers(tickers: list[str], top_n: int = 3, period: str = "5d") -> tuple[list, list]:
    """Zwraca top N zyskujących i tracących."""
    quotes = fetch_quotes_batch(tickers, period)
    valid = [(k, v) for k, v in quotes.items() if not v.get("error") and not v.get("is_stale")
             and v.get("change_pct") is not None and (v.get("volume_ratio") or 0) >= 0.7]
    
    sorted_by_change = sorted(valid, key=lambda x: x[1].get("change_pct", 0))
    
    losers = [(ticker, quote) for ticker, quote in sorted_by_change if quote["change_pct"] < 0][:top_n]
    winners = [(ticker, quote) for ticker, quote in reversed(sorted_by_change) if quote["change_pct"] > 0][:top_n]
    
    return winners, losers


def fetch_nasdaq100_tickers() -> list[str]:
    """Pobiera skład NASDAQ-100 dynamicznie z Wikipedii."""
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36"}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        tables = pd.read_html(io.StringIO(r.text), attrs={"id": "constituents"})
        if tables:
            df = tables[0]
            tickers = df["Ticker"].tolist()
            return sorted(list(set(tickers)))
    except Exception as e:
        logger.warning(f"Błąd pobierania składu NASDAQ-100 z Wiki: {e}. Używam fallbacku.")
    
    # Fallback w razie problemów z siecią
    record_degradation("nasdaq_fallback", "NASDAQ-100: 20-tickerowy fallback zamiast składu z Wikipedii")
    return ["AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "AVGO", "COST", "PEP",
            "AZN", "CSCO", "TMUS", "ADBE", "QCOM", "TXN", "AMGN", "INTC", "ISRG", "HON"]


def fetch_earnings_dates(tickers: list[str]) -> dict:
    """Pobiera daty najbliższych earnings dla spółek portfelowych."""
    results = {}
    for ticker in tickers:
        try:
            t = yf.Ticker(ticker)
            cal = t.calendar
            if cal and isinstance(cal, dict):
                earnings_dates = cal.get("Earnings Date", [])
                if earnings_dates:
                    next_date = earnings_dates[0]
                    days_until = (next_date - warsaw_today()).days
                    results[ticker] = {
                        "date": str(next_date),
                        "days_until": days_until,
                        "is_range": len(earnings_dates) > 1
                    }
            time.sleep(0.3)  # rate limiting
        except Exception as e:
            logger.warning(f"Błąd pobierania kalendarza dla {ticker}: {e}")
    return results


def fetch_analyst_recommendations(ticker: str) -> dict:
    """Rekomendacje analityków (layout v2): rozkład ocen, ceny docelowe, zmiany 30 dni.

    Każdy blok w osobnym try/except — CI używa yfinance 0.2.x, lokalnie nowsze wersje
    mają inne atrybuty/kształty DataFrame, a tickery GPW zwykle zwracają puste dane."""
    out = {"rec_summary": None, "price_targets": None, "recent_changes": []}
    try:
        t = yf.Ticker(ticker)
    except Exception as e:
        logger.warning(f"Blad tworzenia Ticker dla rekomendacji {ticker}: {e}")
        return out

    # 1. Rozkład ocen (strongBuy/buy/hold/sell/strongSell) z bieżącego miesiąca
    try:
        rec_df = getattr(t, "recommendations_summary", None)
        if rec_df is not None and not rec_df.empty:
            row = rec_df[rec_df["period"] == "0m"] if "period" in rec_df.columns else rec_df.head(1)
            if not row.empty:
                r = row.iloc[0]
                out["rec_summary"] = {
                    k: int(r[col]) for k, col in [
                        ("strong_buy", "strongBuy"), ("buy", "buy"), ("hold", "hold"),
                        ("sell", "sell"), ("strong_sell", "strongSell"),
                    ] if col in row.columns and not pd.isna(r[col])
                }
    except Exception as e:
        logger.debug(f"Brak recommendations_summary dla {ticker}: {e}")

    # 2. Ceny docelowe analityków (fallback: pola z t.info)
    try:
        targets = getattr(t, "analyst_price_targets", None)
        if isinstance(targets, dict) and targets.get("mean"):
            out["price_targets"] = {
                "low": targets.get("low"), "high": targets.get("high"),
                "mean": targets.get("mean"), "median": targets.get("median"),
                "current": targets.get("current"),
            }
    except Exception as e:
        logger.debug(f"Brak analyst_price_targets dla {ticker}: {e}")
    if out["price_targets"] is None:
        try:
            info = t.info
            if info.get("targetMeanPrice"):
                out["price_targets"] = {
                    "low": info.get("targetLowPrice"), "high": info.get("targetHighPrice"),
                    "mean": info.get("targetMeanPrice"), "median": info.get("targetMedianPrice"),
                    "current": info.get("currentPrice"),
                    "analysts": info.get("numberOfAnalystOpinions"),
                }
        except Exception as e:
            logger.debug(f"Brak target price w info dla {ticker}: {e}")

    # 3. Ostatnie zmiany rekomendacji (30 dni, max 5)
    try:
        ud = getattr(t, "upgrades_downgrades", None)
        if ud is not None and not ud.empty:
            cutoff = pd.Timestamp(warsaw_today() - timedelta(days=30))
            if isinstance(ud.index, pd.DatetimeIndex):
                idx = ud.index.tz_localize(None) if ud.index.tz is not None else ud.index
                recent = ud[idx >= cutoff]
            else:
                recent = ud.head(5)
            for idx, row in recent.head(5).iterrows():
                out["recent_changes"].append({
                    "date": str(getattr(idx, "date", lambda: idx)()),
                    "firm": row.get("Firm", ""),
                    "action": row.get("Action", ""),
                    "from_grade": row.get("FromGrade", ""),
                    "to_grade": row.get("ToGrade", ""),
                })
    except Exception as e:
        logger.debug(f"Brak upgrades_downgrades dla {ticker}: {e}")

    if out["rec_summary"] is None and out["price_targets"] is None:
        logger.warning("Rekomendacje %s: Yahoo Finance nie zwróciło rozkładu ocen ani celów cenowych.", ticker)
    time.sleep(0.3)  # rate limiting jak w fetch_earnings_dates
    return out


FORM4_FILING_LIMIT = 8
_PRICE_IN_TEXT_RE = re.compile(
    r"at price\s+([\d.,]+)(?:\s*-\s*([\d.,]+))?\s+per share",
    re.IGNORECASE,
)


def _cell_str(value) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def _is_non_market_transaction(text: str) -> bool:
    t = (text or "").lower()
    return any(token in t for token in (
        "award", "grant", "gift", "tax withholding",
        "conversion of exercise", "exercise of derivative",
    ))


def _transaction_side(text: str) -> str:
    t = (text or "").lower()
    if _is_non_market_transaction(text):
        return "other"
    if "sale" in t or "sell" in t:
        return "sell"
    if "purchase" in t or "buy" in t:
        return "buy"
    return "other"


def _parse_value_from_text(text: str, shares: int) -> Optional[float]:
    if not shares:
        return None
    match = _PRICE_IN_TEXT_RE.search(text or "")
    if not match:
        return None
    try:
        low = float(match.group(1).replace(",", ""))
        high = float(match.group(2).replace(",", "")) if match.group(2) else low
    except Exception:
        return None
    if low <= 0 and high <= 0:
        return None
    return shares * ((low + high) / 2.0)


def _parse_row_value(row, shares: int, transaction: str) -> Optional[float]:
    raw = row.get("Value")
    try:
        value = float(raw) if raw is not None and not pd.isna(raw) else None
    except Exception:
        value = None
    if value is not None and value > 0:
        return value
    side = _transaction_side(transaction)
    if side == "other":
        return 0.0 if value == 0 else None
    text_value = _parse_value_from_text(transaction, shares)
    if text_value:
        return text_value
    return None


def _trade_date_key(value) -> str:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return ""
    return parsed.strftime("%Y-%m-%d")


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", (name or "").lower())


def form4_txt_url(index_url: str) -> Optional[str]:
    if not index_url:
        return None
    if index_url.endswith("-index.html"):
        return index_url[:-11] + ".txt"
    if index_url.endswith("-index.htm"):
        return index_url[:-10] + ".txt"
    return index_url


def parse_form4_plan_flag(filing_text: str) -> Optional[bool]:
    """True = 10b5-1, False = filing bez planu, None = nie da się odczytać."""
    if not filing_text:
        return None
    match = re.search(
        r"<aff10b5One>\s*(true|false|1|0)\s*</aff10b5One>",
        filing_text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).lower() in ("true", "1")
    if re.search(r"10b5-1", filing_text, re.IGNORECASE):
        return True
    if "<ownershipDocument" in filing_text or re.search(r"\bFORM\s*4\b", filing_text, re.IGNORECASE):
        return False
    return None


def fetch_fmp_insider_trades(ticker: str, cutoff) -> list[dict]:
    key = os.getenv("FMP_API_KEY") or os.getenv("FINANCIAL_MODELING_PREP_API_KEY") or FMP_API_KEY
    if not key or ticker.endswith(".WA"):
        return []
    symbol = ticker.replace(".WA", "")
    try:
        response = requests.get(
            "https://financialmodelingprep.com/stable/insider-trading/search",
            params={"symbol": symbol, "page": 0, "limit": 100, "apikey": key},
            timeout=12,
        )
        if response.status_code in (401, 402, 403):
            logger.info(f"FMP insider trades niedostępne (status {response.status_code})")
            return []
        if not response.ok:
            return []
        rows = response.json() or []
    except Exception as exc:
        logger.warning(f"Błąd FMP insiderów dla {ticker}: {exc}")
        return []

    cutoff_str = cutoff.strftime("%Y-%m-%d")
    out = []
    for item in rows:
        date_key = _trade_date_key(item.get("transactionDate"))
        if date_key and date_key < cutoff_str:
            continue
        out.append({
            "date": date_key,
            "name": item.get("reportingName") or "",
            "type": str(item.get("transactionType") or ""),
            "shares": item.get("securitiesTransacted"),
            "link": item.get("link") or "",
        })
    return out


def fetch_form4_plan_map(fmp_trades: list[dict], max_filings: int = FORM4_FILING_LIMIT) -> dict:
    flags = {}
    fetched = 0
    with sec_budget(20):
        for trade in fmp_trades:
            link = trade.get("link") or ""
            txt_url = form4_txt_url(link)
            if not txt_url or txt_url in flags:
                continue
            if fetched >= max_filings:
                break
            fetched += 1
            try:
                with sec_get(txt_url) as response:
                    flag = parse_form4_plan_flag(response.text)
            except SecError as exc:
                logger.debug("Form 4 SEC: %s", exc)
                flag = None
            flags[txt_url] = flag
            if link:
                flags[link] = flag
    return flags


def _fmp_type_matches_side(transaction_type: str, side: str) -> bool:
    t = (transaction_type or "").lower()
    if side == "sell":
        return "sale" in t or t.startswith("s-") or t == "s"
    if side == "buy":
        return "purchase" in t or t.startswith("p-") or t == "p"
    return False


def classify_plan_for_row(row_date, insider_name, shares, side, fmp_trades, plan_flags) -> str:
    if side not in ("buy", "sell"):
        return "other"
    if not fmp_trades:
        return "unknown"
    date_key = _trade_date_key(row_date)
    name_key = _norm_name(insider_name)
    matches = []
    for trade in fmp_trades:
        if trade.get("date") != date_key:
            continue
        if not _fmp_type_matches_side(trade.get("type") or "", side):
            continue
        trade_name = _norm_name(trade.get("name") or "")
        name_hit = bool(name_key and trade_name and (name_key in trade_name or trade_name in name_key))
        try:
            trade_shares = float(trade.get("shares") or 0)
        except Exception:
            trade_shares = 0.0
        shares_hit = bool(
            shares and trade_shares and abs(trade_shares - shares) / max(abs(shares), 1) < 0.05
        )
        if name_hit or shares_hit:
            matches.append(trade)
    if not matches:
        return "unknown"
    saw_unplanned = False
    for trade in matches:
        link = trade.get("link") or ""
        flag = plan_flags.get(link)
        if flag is None:
            flag = plan_flags.get(form4_txt_url(link) or "")
        if flag is True:
            return "planned"
        if flag is False:
            saw_unplanned = True
    if saw_unplanned:
        return "discretionary"
    return "unknown"


def fetch_fundamentals_short_insider(ticker: str) -> dict:
    """Fetch fundamentals, short interest and a richer insider/smart-money summary."""
    try:
        t = yf.Ticker(ticker)
        try:
            info = t.info or {}
        except Exception as exc:
            logger.warning("Wycena %s: odczyt Yahoo Finance nieudany (%s).", ticker, type(exc).__name__)
            info = {}

        try:
            price = t.fast_info.get("lastPrice")
        except Exception:
            price = None

        high = info.get("fiftyTwoWeekHigh")
        low = info.get("fiftyTwoWeekLow")
        pct_from_high = round(((price / high - 1) * 100), 2) if price and high else None
        pct_from_low = round(((price / low - 1) * 100), 2) if price and low else None

        insiders = []
        buy_shares_90d = 0
        sell_shares_90d = 0
        buy_value_90d = 0.0
        sell_value_90d = 0.0
        recent_buys_90d = 0
        recent_sales_90d = 0
        recent_other_90d = 0
        recent_total_90d = 0
        unknown_value_90d = 0
        planned_buy_value_90d = 0.0
        planned_sell_value_90d = 0.0
        discretionary_buy_value_90d = 0.0
        discretionary_sell_value_90d = 0.0
        unknown_buy_value_90d = 0.0
        unknown_sell_value_90d = 0.0
        planned_buys_90d = 0
        planned_sales_90d = 0
        discretionary_buys_90d = 0
        discretionary_sales_90d = 0
        insider_data_status = "available"
        insider_data_source = "Yahoo Finance"
        cutoff = warsaw_today() - timedelta(days=90)

        try:
            insider_df = t.insider_transactions
            if insider_df is None or insider_df.empty:
                # Yahoo nie zwraca tabel insiderów dla tickerów GPW. To nie jest
                # równoznaczne z zerową aktywnością i nie może być tak pokazane.
                insider_data_status = "unavailable"
            else:
                fmp_trades = fetch_fmp_insider_trades(ticker, cutoff)
                plan_flags = fetch_form4_plan_map(fmp_trades) if fmp_trades else {}
                if fmp_trades:
                    insider_data_source = "Yahoo Finance + FMP/Form 4"

                for _, row in insider_df.iterrows():
                    transaction_value = row.get("Transaction")
                    if not _cell_str(transaction_value):
                        transaction_value = row.get("Text")
                    transaction = _cell_str(transaction_value)
                    shares = row.get("Shares", 0) or 0
                    try:
                        shares = int(shares)
                    except Exception:
                        shares = 0

                    value = _parse_row_value(row, shares, transaction)
                    raw_date = row.get("Start Date", "")
                    parsed_date = pd.to_datetime(raw_date, errors="coerce")
                    is_recent = bool(not pd.isna(parsed_date) and parsed_date.date() >= cutoff)
                    if not is_recent:
                        continue

                    side = _transaction_side(transaction)
                    if value is None and side in ("buy", "sell"):
                        unknown_value_90d += 1
                    plan = classify_plan_for_row(
                        raw_date, _cell_str(row.get("Insider")), shares, side,
                        fmp_trades, plan_flags,
                    )
                    recent_total_90d += 1
                    if side == "sell":
                        sell_shares_90d += shares
                        sell_value_90d += value or 0.0
                        recent_sales_90d += 1
                        if plan == "planned":
                            planned_sell_value_90d += value or 0.0
                            planned_sales_90d += 1
                        elif plan == "discretionary":
                            discretionary_sell_value_90d += value or 0.0
                            discretionary_sales_90d += 1
                        else:
                            unknown_sell_value_90d += value or 0.0
                    elif side == "buy":
                        buy_shares_90d += shares
                        buy_value_90d += value or 0.0
                        recent_buys_90d += 1
                        if plan == "planned":
                            planned_buy_value_90d += value or 0.0
                            planned_buys_90d += 1
                        elif plan == "discretionary":
                            discretionary_buy_value_90d += value or 0.0
                            discretionary_buys_90d += 1
                        else:
                            unknown_buy_value_90d += value or 0.0
                    else:
                        recent_other_90d += 1
                        plan = "other"

                    if len(insiders) < 5:
                        insiders.append({
                            "insider": _cell_str(row.get("Insider")),
                            "position": _cell_str(row.get("Position")),
                            "transaction": transaction,
                            "shares": shares,
                            "value": round(value, 0) if value is not None else None,
                            "date": _trade_date_key(raw_date) or _cell_str(raw_date),
                            "plan": plan,
                        })

                if recent_buys_90d == 0 and recent_sales_90d == 0:
                    insider_data_status = "no_open_market_trades"
        except Exception as exc:
            insider_data_status = "error"
            logger.warning(f"Błąd pobierania insiderów dla {ticker}: {exc}")

        net_shares_90d = buy_shares_90d - sell_shares_90d
        # Sygnał na podstawie WARTOŚCI transakcji (nie liczby akcji)
        insider_signal = "neutral"
        if recent_sales_90d >= 2 and sell_value_90d > max(buy_value_90d, 0.0):
            insider_signal = "recent_selling_pressure"
        elif recent_buys_90d >= 1 and buy_value_90d > sell_value_90d:
            insider_signal = "recent_buying_support"

        # Rozszerzona wycena (layout v2) — te same dane z już pobranego t.info,
        # zero dodatkowych zapytań. Debt/EBITDA tylko przy dodatniej EBITDA.
        total_debt = info.get("totalDebt")
        ebitda = info.get("ebitda")
        debt_to_ebitda = (
            round(total_debt / ebitda, 2)
            if total_debt is not None and ebitda and ebitda > 0 else None
        )
        fcf = info.get("freeCashflow")
        mcap = info.get("marketCap")
        fcf_yield_pct = round(fcf / mcap * 100, 2) if fcf is not None and mcap else None

        return {
            "symbol": ticker,
            "forward_pe": info.get("forwardPE"),
            "price_to_sales": info.get("priceToSalesTrailing12Months"),
            "market_cap": info.get("marketCap"),
            "trailing_pe": info.get("trailingPE"),
            "peg_ratio": info.get("trailingPegRatio") or info.get("pegRatio"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "price_to_book": info.get("priceToBook"),
            "return_on_equity": info.get("returnOnEquity"),
            "profit_margin": info.get("profitMargins"),
            "operating_margin": info.get("operatingMargins"),
            "debt_to_ebitda": debt_to_ebitda,
            "fcf_yield_pct": fcf_yield_pct,
            "pct_from_52w_high": pct_from_high,
            "pct_from_52w_low": pct_from_low,
            "short_pct_float": info.get("shortPercentOfFloat"),
            "short_ratio": info.get("shortRatio"),
            "insider_transactions": insiders[:5],
            "insider_summary": {
                "unknown_value_90d": unknown_value_90d,
                "buy_shares_90d": buy_shares_90d,
                "sell_shares_90d": sell_shares_90d,
                "buy_value_90d": round(buy_value_90d, 0),
                "sell_value_90d": round(sell_value_90d, 0),
                "net_shares_90d": net_shares_90d,
                "recent_buys_90d": recent_buys_90d,
                "recent_sales_90d": recent_sales_90d,
                "recent_other_90d": recent_other_90d,
                "recent_total_90d": recent_total_90d,
                "planned_buy_value_90d": round(planned_buy_value_90d, 0),
                "planned_sell_value_90d": round(planned_sell_value_90d, 0),
                "discretionary_buy_value_90d": round(discretionary_buy_value_90d, 0),
                "discretionary_sell_value_90d": round(discretionary_sell_value_90d, 0),
                "unknown_buy_value_90d": round(unknown_buy_value_90d, 0),
                "unknown_sell_value_90d": round(unknown_sell_value_90d, 0),
                "planned_buys_90d": planned_buys_90d,
                "planned_sales_90d": planned_sales_90d,
                "discretionary_buys_90d": discretionary_buys_90d,
                "discretionary_sales_90d": discretionary_sales_90d,
            },
            "insider_signal": insider_signal,
            "insider_data_status": insider_data_status,
            "insider_data_source": insider_data_source,
        }
    except Exception as e:
        logger.warning(f"Blad fundamentals dla {ticker}: {e}")
        return {
            "symbol": ticker,
            "forward_pe": None,
            "price_to_sales": None,
            "market_cap": None,
            "trailing_pe": None,
            "peg_ratio": None,
            "ev_to_ebitda": None,
            "price_to_book": None,
            "return_on_equity": None,
            "profit_margin": None,
            "operating_margin": None,
            "debt_to_ebitda": None,
            "fcf_yield_pct": None,
            "pct_from_52w_high": None,
            "pct_from_52w_low": None,
            "short_pct_float": None,
            "short_ratio": None,
            "insider_transactions": [],
            "insider_summary": {},
            "insider_signal": "neutral",
            "insider_data_status": "error",
            "insider_data_source": "Yahoo Finance",
        }


# Publikacje makro US śledzone w FRED (release_id → etykieta w raporcie).
# Kalendarz makro FMP wymaga płatnego planu, więc korzystamy z darmowego API FRED.
FRED_RELEASES = {
    10: "CPI (inflacja US)",
    46: "PPI (ceny producentow US)",
    50: "Payrolls (raport z rynku pracy US)",
    53: "GDP (PKB US)",
    54: "PCE (inflacja PCE US)",
    9: "Sprzedaz detaliczna US",
}

# Daty DECYZJI (ostatni dzień posiedzenia) wg oficjalnych harmonogramów:
# FOMC: federalreserve.gov/monetarypolicy/fomccalendars.htm (2027: komunikat z 12.11.2026,
#       posiedzenie 26-27.10.2027 jest strategiczne, bez decyzji — pominięte);
# RPP: nbp.pl/polityka-pieniezna/rada-polityki-pienieznej/harmonogram-rpp/ (sierpień = niedecyzyjne).
# Sprawdzono 02.12.2026. Uzupełnij o kolejny rok, gdy banki opublikują harmonogramy
# (fetch_macro_calendar ostrzega w logu MACRO_CALENDAR_WARN_DAYS dni przed końcem listy).
MACRO_MEETINGS = {
    "US": ("Decyzja FOMC ws. stop procentowych (Fed)", [
        "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
        "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
        "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
        "2027-07-28", "2027-09-15", "2027-11-17",
    ]),
    "PL": ("Decyzja RPP ws. stop procentowych (NBP)", [
        "2026-01-14", "2026-02-04", "2026-03-04", "2026-04-09",
        "2026-05-06", "2026-06-02", "2026-07-08", "2026-09-09",
        "2026-10-07", "2026-11-04", "2026-12-02",
        "2027-01-13", "2027-02-03", "2027-03-03", "2027-04-07",
        "2027-05-06", "2027-06-02", "2027-07-07", "2027-09-08",
        "2027-10-06", "2027-11-04", "2027-12-08",
    ]),
}
MACRO_CALENDAR_WARN_DAYS = 45


def fetch_macro_calendar(days_ahead: int = 10, countries: Optional[list[str]] = None) -> list[dict]:
    """Nadchodzące wydarzenia makro: publikacje US z FRED + stały harmonogram FOMC/RPP."""
    countries = countries or ["US", "PL"]
    date_from = warsaw_today()
    date_to = date_from + timedelta(days=days_ahead)
    events = []

    fred_key = os.getenv("FRED_API_KEY")
    if fred_key and "US" in countries:
        url = "https://api.stlouisfed.org/fred/releases/dates"
        params = {
            "api_key": fred_key,
            "file_type": "json",
            "realtime_start": str(date_from),
            "realtime_end": str(date_to),
            "include_release_dates_with_no_data": "true",
            "sort_order": "asc",
            "limit": 1000,
        }
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            seen = set()
            for item in r.json().get("release_dates", []):
                label = FRED_RELEASES.get(item.get("release_id"))
                date_val = item.get("date")
                if not label or not date_val or (date_val, label) in seen:
                    continue
                seen.add((date_val, label))
                events.append({
                    "date": date_val,
                    "country": "US",
                    "event": label,
                    "impact": "high",
                    "source": "fred",
                })
        except Exception as e:
            logger.warning("Błąd pobierania kalendarza FRED (%s).", type(e).__name__)
    elif not fred_key:
        logger.info("Brak FRED_API_KEY — kalendarz makro bez publikacji US z FRED.")

    # Posiedzenia banków centralnych ze stałego harmonogramu (FRED ich nie kalendarzuje sensownie)
    for country, (name, dates) in MACRO_MEETINGS.items():
        if country not in countries:
            continue
        last = max(dates)
        if last < str(date_from + timedelta(days=MACRO_CALENDAR_WARN_DAYS)):
            logger.warning(
                "Kalendarz '%s' kończy się %s — uzupełnij MACRO_MEETINGS o kolejny rok.",
                name, last,
            )
        for d in dates:
            if str(date_from) <= d <= str(date_to):
                events.append({
                    "date": d,
                    "country": country,
                    "event": name,
                    "impact": "high",
                    "source": "schedule",
                })

    events.sort(key=lambda e: e.get("date") or "")

    if not events:
        events = [{
            "date_range": f"{date_from} - {date_to}",
            "country": "US/PL",
            "event": "Brak dopasowanych wydarzen (lub brak FRED_API_KEY). Sprawdz recznie CPI, FOMC/FED, NBP/RPP, payrolls, PCE i GDP.",
            "impact": "watchlist",
            "source": "fallback_watchlist",
        }]

    return events[:12]


def fetch_earnings_call_context(tickers: list[str], max_items: int = 2) -> dict:
    """Fetch earnings-call transcript context when possible, otherwise use guidance-related news."""
    transcript_key = os.getenv("FMP_API_KEY") or os.getenv("FINANCIAL_MODELING_PREP_API_KEY") or FMP_API_KEY
    results = {}
    for ticker in tickers:
        items = []

        if transcript_key:
            try:
                symbol = ticker.replace(".WA", "")
                transcript_url = f"https://financialmodelingprep.com/api/v3/earning_call_transcript/{symbol}"
                params = {"limit": max_items, "apikey": transcript_key}
                r = requests.get(transcript_url, params=params, timeout=12)
                if r.status_code in (401, 402, 403):
                    logger.info("FMP transkrypty niedostępne (HTTP %s).", r.status_code)
                    transcript_key = None
                elif r.ok:
                    for item in (r.json() or [])[:max_items]:
                        content = item.get("content") or ""
                        items.append({
                            "date": item.get("date"),
                            "quarter": item.get("quarter"),
                            "year": item.get("year"),
                            "summary": content[:700],
                            "source": "financialmodelingprep_transcript",
                        })
            except Exception as e:
                logger.warning("Błąd pobierania transkryptu %s (%s).", ticker, type(e).__name__)

        if not items:
            try:
                t = yf.Ticker(ticker)
                raw_news = t.news or []
                keywords = ("earnings call", "transcript", "guidance", "outlook", "results", "earnings")
                for item in raw_news:
                    try:
                        content = item.get("content") or {}
                        title = content.get("title") or item.get("title") or ""
                        summary = content.get("summary") or ""
                        haystack = f"{title} {summary}".lower()
                        if not any(keyword in haystack for keyword in keywords):
                            continue
                        link = (
                            item.get("link")
                            or (content.get("clickThroughUrl") or {}).get("url")
                            or (content.get("canonicalUrl") or {}).get("url")
                        )
                    except Exception as e:
                        logger.warning(f"Pomijam wadliwy wpis newsów {ticker}: {e}")
                        continue
                    items.append({
                        "title": title,
                        "summary": summary[:500] if summary else "",
                        "url": link or "",
                        "source": "yahoo_finance_news",
                    })
                    if len(items) >= max_items:
                        break
            except Exception as e:
                logger.warning(f"Brak kontekstu earnings call dla {ticker}: {e}")

        if items:
            results[ticker] = items

    return results
