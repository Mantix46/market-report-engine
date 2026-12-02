"""Testy stałego harmonogramu FOMC/RPP w kalendarzu makro."""

import logging
import os
import sys
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_fetching  # noqa: E402


def _schedule_events(monkeypatch, today, days_ahead=10):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(data_fetching, "warsaw_today", lambda: today)
    events = data_fetching.fetch_macro_calendar(days_ahead=days_ahead)
    return [e for e in events if e.get("source") == "schedule"]


def test_meeting_dates_are_sorted_unique_and_valid():
    for _country, (_name, dates) in data_fetching.MACRO_MEETINGS.items():
        assert dates == sorted(dates)
        assert len(dates) == len(set(dates))
        for d in dates:
            date.fromisoformat(d)


def test_2027_decisions_appear_in_january(monkeypatch):
    events = _schedule_events(monkeypatch, date(2027, 1, 11), days_ahead=20)
    assert [(e["country"], e["date"]) for e in events] == [
        ("PL", "2027-01-13"),
        ("US", "2027-01-27"),
    ]


def test_fed_strategy_meeting_without_decision_is_skipped(monkeypatch):
    events = _schedule_events(monkeypatch, date(2027, 10, 20), days_ahead=14)
    assert ("US", "2027-10-27") not in [(e["country"], e["date"]) for e in events]


def test_no_expiry_warning_while_schedule_covers_horizon(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=data_fetching.logger.name):
        _schedule_events(monkeypatch, date(2027, 6, 1))
    assert "uzupełnij MACRO_MEETINGS" not in caplog.text


def test_expiry_warning_before_schedule_runs_out(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger=data_fetching.logger.name):
        _schedule_events(monkeypatch, date(2027, 11, 1))
    assert "uzupełnij MACRO_MEETINGS" in caplog.text
