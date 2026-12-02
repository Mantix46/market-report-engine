"""Podsumowanie przebiegu dla GitHub Actions ($GITHUB_STEP_SUMMARY i ::warning::).

Zielony status runu ukrywał ciche degradacje danych (proxy EPOL, 20-tickerowy
fallback NASDAQ-100, raport regułowy zamiast Gemini). Moduły zgłaszają je przez
record_degradation(), a main.py na końcu wypisuje krótkie podsumowanie.
Poza Actions (brak zmiennych środowiskowych) nic nie jest zapisywane.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

_DEGRADATIONS: dict[str, str] = {}
_SOURCE_LINE = re.compile(r"^> Źródło analizy: (.+)$", re.MULTILINE)
MAX_LISTED_TICKERS = 15


def reset() -> None:
    _DEGRADATIONS.clear()


def record_degradation(key: str, message: str) -> None:
    """Zapamiętuje degradację (jedna wiadomość na klucz w przebiegu)."""
    _DEGRADATIONS[key] = message


def degradations() -> dict[str, str]:
    return dict(_DEGRADATIONS)


def analysis_source(report: str) -> Optional[str]:
    """Źródło analizy z końcowej linii raportu ('Gemini <model>' / 'generator regułowy (...)')."""
    matches = _SOURCE_LINE.findall(report or "")
    return matches[-1].strip() if matches else None


def build_summary(
    report: Optional[str],
    error_tickers: Iterable[str] = (),
    status: str = "raport wygenerowany",
) -> tuple[str, list[str]]:
    """Zwraca (markdown podsumowania, lista ostrzeżeń dla ::warning::)."""
    errors = sorted(set(error_tickers))
    source = analysis_source(report) if report else None
    warnings = list(_DEGRADATIONS.values())
    if source and source.startswith("generator regułowy"):
        warnings.append(f"Raport bez Gemini: {source}.")
    if errors:
        listed = ", ".join(errors[:MAX_LISTED_TICKERS]) + (" …" if len(errors) > MAX_LISTED_TICKERS else "")
        warnings.append(f"Tickery z błędem pobierania: {len(errors)} ({listed}).")

    lines = [
        "## Market Report — podsumowanie przebiegu",
        "",
        f"- Status: {status}",
        f"- Źródło analizy: {source or 'b/d'}",
        f"- Długość raportu: {len(report)} znaków" if report else "- Długość raportu: b/d",
        f"- Tickery z błędem pobierania: {len(errors)}",
    ]
    fallbacks = list(_DEGRADATIONS.values())
    lines.append("- Użyte fallbacki: " + ("; ".join(fallbacks) if fallbacks else "brak"))
    if errors:
        lines.append(f"- Lista tickerów z błędem: {', '.join(errors)}")
    return "\n".join(lines) + "\n", warnings


def write_github_summary(
    report: Optional[str],
    error_tickers: Iterable[str] = (),
    status: str = "raport wygenerowany",
) -> None:
    """Dopisuje podsumowanie do $GITHUB_STEP_SUMMARY i wypisuje ::warning:: (tylko w Actions)."""
    summary_path = os.getenv("GITHUB_STEP_SUMMARY")
    in_actions = os.getenv("GITHUB_ACTIONS") == "true"
    if not summary_path and not in_actions:
        return
    try:
        summary, warnings = build_summary(report, error_tickers, status)
        if summary_path:
            with open(summary_path, "a", encoding="utf-8") as handle:
                handle.write(summary)
        if in_actions:
            for warning in warnings:
                # Komendy workflow muszą być w jednej linii.
                print(f"::warning::{' '.join(warning.split())}", flush=True)
    except Exception as exc:  # podsumowanie nie może zatrzymać wysyłki raportu
        logger.warning(f"Nie udało się zapisać podsumowania GitHub Actions: {exc}")
