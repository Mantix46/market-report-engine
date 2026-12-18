"""Łańcuch modeli Gemini — testy gemini_client (wydzielone z layout_v2)."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gemini_client  # noqa: E402


_DAILY_QUOTA_MSG = (
    "429 RESOURCE_EXHAUSTED. Quota exceeded for metric "
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20"
)
_OVERLOAD_MSG = "503 UNAVAILABLE. This model is currently experiencing high demand."


class _FakeModels:
    def __init__(self, script, calls):
        self.script = script
        self.calls = calls

    def generate_content(self, model, contents, **kwargs):
        self.calls.append(model)
        outcomes = self.script.get(model, [])
        idx = sum(1 for c in self.calls if c == model) - 1
        outcome = outcomes[idx] if idx < len(outcomes) else Exception(_OVERLOAD_MSG)
        if isinstance(outcome, Exception):
            raise outcome
        return type("R", (), {"text": outcome})()


class _FakeGenai:
    def __init__(self, script, calls):
        self._script, self._calls = script, calls
        self.http_options = None

    def Client(self, api_key, http_options=None):
        self.http_options = http_options
        models = _FakeModels(self._script, self._calls)
        return type("C", (), {"models": models, "close": lambda self: None})()


class _HttpOptions:
    def __init__(self, timeout=None):
        self.timeout = timeout


class _Types:
    HttpOptions = _HttpOptions
    AutomaticFunctionCallingConfig = None
    GenerateContentConfig = None


@pytest.fixture
def gemini_env(monkeypatch):
    calls, sleeps = [], []
    monkeypatch.setattr(gemini_client.random, "uniform", lambda a, b: 0.0)
    monkeypatch.setattr(gemini_client.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini_client, "genai_types", _Types)

    def install(script):
        fake = _FakeGenai(script, calls)
        monkeypatch.setattr(gemini_client, "genai", fake)
        return calls, sleeps, fake
    return install


def test_helium_success_does_not_call_later_models(gemini_env):
    calls, sleeps, fake = gemini_env({"gemini-4-helium": ["RAPORT"]})
    text, model = gemini_client.call_gemini("prompt", "key")
    assert text == "RAPORT" and model == "gemini-4-helium"
    assert calls == ["gemini-4-helium"]
    assert sleeps == []
    assert fake.http_options.timeout == gemini_client.GEMINI_ATTEMPT_TIMEOUTS["gemini-4-helium"] * 1000




def test_daily_quota_on_helium_skips_wait(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_DAILY_QUOTA_MSG)],
        "gemini-3.5-flash": ["RAPORT Z 3.5"],
    })
    text, model = gemini_client.call_gemini("prompt", "key")
    assert text == "RAPORT Z 3.5" and model == "gemini-3.5-flash"
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash"]
    assert sleeps == []




def test_35_retries_after_client_timeout(gemini_env):
    slow = TimeoutError("Przekroczono pozostały limit 180s dla modelu gemini-3.5-flash.")
    calls, _sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_DAILY_QUOTA_MSG)],
        "gemini-3.5-flash": [slow, "RAPORT Z 3.5"],
    })
    text, model = gemini_client.call_gemini("prompt", "key")
    assert text == "RAPORT Z 3.5" and model == "gemini-3.5-flash"
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash", "gemini-3.5-flash"]




def test_gemini_hard_timeout_returns_control(monkeypatch):
    release_request = threading.Event()

    class BlockingModels:
        def generate_content(self, model, contents, **kwargs):
            release_request.wait()
            return type("R", (), {"text": "ZA PÓŹNO"})()

    class BlockingGenai:
        def Client(self, api_key, http_options=None):
            return type("C", (), {"models": BlockingModels(), "close": lambda self: None})()

    monkeypatch.setattr(gemini_client, "genai", BlockingGenai())
    monkeypatch.setattr(gemini_client, "genai_types", _Types)
    try:
        with pytest.raises(TimeoutError, match="Przekroczono .*limit"):
            gemini_client._generate_content_with_timeout(
                "prompt",
                "key",
                "model",
                timeout_seconds=0.01,
            )
    finally:
        release_request.set()




def test_gemini_chain_all_fail_raises(gemini_env):
    gemini_env({
        "gemini-4-helium": [Exception(_OVERLOAD_MSG)],
        "gemini-3.8-flash": [Exception(_OVERLOAD_MSG)],
        "gemini-3.5-flash": [Exception(_OVERLOAD_MSG)],
    })
    with pytest.raises(Exception, match="503"):
        gemini_client.call_gemini("prompt", "key")


def test_build_model_chain_dedup_with_env(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    assert gemini_client.build_model_chain() == [
        "gemini-3.8-flash",
        "gemini-4-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash",
    ]


def test_build_model_chain_default(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert gemini_client.build_model_chain() == [
        "gemini-4-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
    ]


def test_build_model_chain_empty_env_uses_default(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "")
    assert gemini_client.build_model_chain() == [
        "gemini-4-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
    ]


def test_is_daily_quota_error():
    assert gemini_client._is_daily_quota_error(_DAILY_QUOTA_MSG)
    assert gemini_client._is_daily_quota_error("429 ... limit: 0, model: x")
    assert not gemini_client._is_daily_quota_error(_OVERLOAD_MSG)
    assert not gemini_client._is_daily_quota_error(
        "429 RESOURCE_EXHAUSTED limit: 20 PerMinute")


def test_503_retries_same_model_with_backoff_then_success(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_DAILY_QUOTA_MSG)],
        "gemini-3.5-flash": [Exception(_OVERLOAD_MSG), Exception(_OVERLOAD_MSG), "RAPORT Z 3.5"],
    })
    text, model = gemini_client.call_gemini("prompt", "key")
    assert text == "RAPORT Z 3.5" and model == "gemini-3.5-flash"
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen"] + ["gemini-3.5-flash"] * 3
    assert sleeps == [5, 15]


@pytest.mark.parametrize("msg", [
    "429 RESOURCE_EXHAUSTED. Rate limit per minute.",
    "500 INTERNAL. An internal error has occurred.",
    "502 Bad Gateway",
    "504 DEADLINE_EXCEEDED. Deadline expired.",
])
def test_other_transient_errors_are_retried(gemini_env, msg):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_DAILY_QUOTA_MSG)],
        "gemini-3.5-flash": [Exception(msg), "OK"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("OK", "gemini-3.5-flash")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen"] + ["gemini-3.5-flash"] * 2
    assert sleeps == [5]


def test_503_exhausts_attempts_then_next_model(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_DAILY_QUOTA_MSG)],
        "gemini-3.5-flash": [Exception(_OVERLOAD_MSG)] * 4,
        "gemini-3.8-flash": ["RAPORT Z 3.8"],
    })
    text, model = gemini_client.call_gemini("prompt", "key")
    assert model == "gemini-3.8-flash"
    assert calls == (
        ["gemini-4-helium", "gemini-4-hydrogen"] + ["gemini-3.5-flash"] * 4 + ["gemini-3.8-flash"]
    )
    assert sleeps == [5, 15, 30]


def test_timeout_on_helium_moves_on_without_wait(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [TimeoutError("limit 240s")],
        "gemini-3.5-flash": ["RAPORT Z 3.5"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z 3.5", "gemini-3.5-flash")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash"]
    assert sleeps == []


def test_permanent_error_skips_model(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception("400 INVALID_ARGUMENT")],
        "gemini-3.5-flash": ["OK"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("OK", "gemini-3.5-flash")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash"] and sleeps == []


def test_run64_scenario_uses_budget_then_raises(monkeypatch):
    """Timeout pierwszego modelu, potem same 503 — ponawiamy aż do końca budżetu."""
    clock = {"t": 0.0}
    calls = []
    monkeypatch.setattr(gemini_client.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        gemini_client.time, "sleep", lambda seconds: clock.__setitem__("t", clock["t"] + seconds)
    )
    monkeypatch.setattr(gemini_client.random, "uniform", lambda a, b: 0.0)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini_client, "genai_types", _Types)

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append((model_name, timeout_seconds))
        if model_name in ("gemini-4-helium", "gemini-4-hydrogen", "gemini-3.8-flash"):
            clock["t"] += timeout_seconds
            raise TimeoutError("limit")
        clock["t"] += 1
        raise Exception(_OVERLOAD_MSG)

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    with pytest.raises(Exception):
        gemini_client.call_gemini("prompt", "key")
    models = [name for name, _timeout in calls]
    assert models[0] == "gemini-4-helium"
    assert calls[0][1] == 240
    assert models.count("gemini-4-helium") == 1  # timeout -> bez drugiej próby
    assert models.count("gemini-4-hydrogen") == 1
    # Po 240 s Helium i 240 s Hydrogen 3.5 dostaje 4 próby z backoffem, potem 3.8 jedną.
    assert models.count("gemini-3.5-flash") == 4
    assert models.count("gemini-3.8-flash") == 1
    assert clock["t"] > gemini_client.GEMINI_TIMEOUT_SECONDS - 60  # budżet realnie wykorzystany
    assert clock["t"] <= gemini_client.GEMINI_TIMEOUT_SECONDS


def test_backoff_has_jitter_bounded():
    for i, base in enumerate(gemini_client.GEMINI_RETRY_BACKOFF_SECONDS):
        d = gemini_client._backoff_delay(i)
        assert base <= d <= base * (1 + gemini_client.GEMINI_RETRY_JITTER)
    assert gemini_client._is_transient_error(Exception(_OVERLOAD_MSG))
    assert not gemini_client._is_transient_error(Exception(_DAILY_QUOTA_MSG))


# --- Runy #66/#67/#69: 3.8 zjadała budżet retry'ami, runda 2 dostawała 400 za krótki deadline.

def _fake_clock(monkeypatch):
    clock = {"t": 0.0}
    monkeypatch.setattr(gemini_client.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        gemini_client.time, "sleep", lambda seconds: clock.__setitem__("t", clock["t"] + seconds)
    )
    monkeypatch.setattr(gemini_client.random, "uniform", lambda a, b: 0.0)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(gemini_client, "genai_types", _Types)
    return clock


def test_helium_single_attempt_on_504_then_next_model(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception("504 DEADLINE_EXCEEDED. Deadline expired."),
                              "NIE POWINNO BYC WYWOLANE"],
        "gemini-3.5-flash": ["RAPORT Z 3.5"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z 3.5", "gemini-3.5-flash")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash"]
    assert sleeps == []


def test_helium_fast_503_gets_second_attempt_after_backoff(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_OVERLOAD_MSG), "RAPORT Z HELIUM"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z HELIUM", "gemini-4-helium")
    assert calls == ["gemini-4-helium", "gemini-4-helium"]
    assert sleeps == [gemini_client.GEMINI_FAST_RETRY_BACKOFF]


def test_helium_two_fast_503_then_35(gemini_env):
    calls, sleeps, _fake = gemini_env({
        "gemini-4-helium": [Exception(_OVERLOAD_MSG), Exception(_OVERLOAD_MSG), "NIE"],
        "gemini-3.5-flash": ["RAPORT Z 3.5"],
    })
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z 3.5", "gemini-3.5-flash")
    assert calls == ["gemini-4-helium", "gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash"]
    assert sleeps == [20]


def test_helium_slow_503_moves_on_without_retry(monkeypatch):
    """503 po 129 s (jak 28.11) — druga próba zjadłaby budżet 3.5."""
    clock = _fake_clock(monkeypatch)
    calls = []

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append(model_name)
        if model_name == "gemini-4-helium":
            clock["t"] += 129
            raise Exception(_OVERLOAD_MSG)
        clock["t"] += 60
        return type("R", (), {"text": "RAPORT Z HYDROGEN"})()

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z HYDROGEN", "gemini-4-hydrogen")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen"]


def test_helium_second_attempt_leaves_reserve_for_fallbacks(monkeypatch):
    clock = _fake_clock(monkeypatch)
    # Budżet 360 s: wtedy rezerwa (a nie limit 240 s) obcina drugą próbę Helium.
    monkeypatch.setattr(gemini_client, "GEMINI_TIMEOUT_SECONDS", 360)
    calls = []

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append((model_name, timeout_seconds, clock["t"]))
        if model_name == "gemini-4-helium":
            if len(calls) == 1:
                clock["t"] += 3
                raise Exception(_OVERLOAD_MSG)
            clock["t"] += timeout_seconds
            raise TimeoutError("limit")
        if model_name == "gemini-4-hydrogen":
            raise Exception(_DAILY_QUOTA_MSG)
        clock["t"] += 60
        return type("R", (), {"text": "RAPORT Z 3.5"})()

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    assert gemini_client.call_gemini("prompt", "key") == ("RAPORT Z 3.5", "gemini-3.5-flash")
    assert [c[0] for c in calls] == [
        "gemini-4-helium", "gemini-4-helium", "gemini-4-hydrogen", "gemini-3.5-flash",
    ]
    # Druga próba startuje po 3 s + 20 s przerwy i zostawia 120 s rezerwy.
    _model, second_timeout, second_start = calls[1]
    assert second_start == 23
    assert second_timeout == 360 - 23 - 120
    assert 360 - calls[2][2] == 120
    assert calls[3][1] == 120  # Hydrogen z dzienną quotą nie zjada czasu, 3.5 dostaje całą rezerwę


def test_helium_no_second_attempt_when_budget_too_small(monkeypatch):
    _fake_clock(monkeypatch)
    monkeypatch.setattr(gemini_client, "GEMINI_TIMEOUT_SECONDS", 140)
    calls = []

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append(model_name)
        if model_name == "gemini-4-helium":
            raise Exception(_OVERLOAD_MSG)
        return type("R", (), {"text": "OK"})()

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    assert gemini_client.call_gemini("prompt", "key") == ("OK", "gemini-4-hydrogen")
    assert calls == ["gemini-4-helium", "gemini-4-hydrogen"]


def test_response_metadata_is_logged(caplog):
    class _Usage:
        prompt_token_count = 1000
        thoughts_token_count = 200
        candidates_token_count = 300
        total_token_count = 1500

    class _Finish:
        name = "STOP"

    response = type("R", (), {
        "text": "RAPORT", "model_version": "gemini-4-helium-001",
        "usage_metadata": _Usage(),
        "candidates": [type("C", (), {"finish_reason": _Finish()})()],
    })()
    gemini_client._log_response_metadata("gemini-4-helium", object())  # brak pól: bez wyjątku
    with caplog.at_level("INFO", logger="gemini_client"):
        gemini_client._log_response_metadata("gemini-4-helium", response)
    assert "model_version=gemini-4-helium-001" in caplog.text
    assert "thinking=200" in caplog.text and "finish_reason=STOP" in caplog.text


def test_helium_hydrogen_and_38_not_retried_in_later_rounds(monkeypatch):
    clock = _fake_clock(monkeypatch)
    calls = []

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append(model_name)
        clock["t"] += 1
        raise Exception("504 DEADLINE_EXCEEDED. Deadline expired.")

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    with pytest.raises(Exception):
        gemini_client.call_gemini("prompt", "key")
    assert calls[0] == "gemini-4-helium"
    assert calls.count("gemini-4-helium") == 1
    assert calls.count("gemini-4-hydrogen") == 1
    assert calls.count("gemini-3.8-flash") == 1
    assert calls.count("gemini-3.5-flash") > 4  # 3.5 wraca w kolejnych rundach


def test_no_call_when_budget_below_minimum_and_deadline_never_below_10s(monkeypatch):
    clock = _fake_clock(monkeypatch)
    sent = []  # (model, budżet w chwili wysłania, deadline przekazany do API)

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        remaining = gemini_client.GEMINI_TIMEOUT_SECONDS - clock["t"]
        sent.append((model_name, remaining, timeout_seconds))
        # Każda próba zjada cały swój limit — budżet kończy się "w połowie" próby.
        clock["t"] += timeout_seconds
        raise TimeoutError("limit")

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    with pytest.raises(TimeoutError, match="łączny limit"):
        gemini_client.call_gemini("prompt", "key")
    assert gemini_client.GEMINI_MIN_ATTEMPT_SECONDS == 10
    assert sent
    for _model, remaining, timeout in sent:
        assert remaining >= 10
        assert 10 <= timeout <= remaining
    assert clock["t"] <= gemini_client.GEMINI_TIMEOUT_SECONDS


def test_small_leftover_budget_skips_attempt(monkeypatch):
    """Zostaje 6 s budżetu (jak w runie #69) — próba nie idzie do API."""
    clock = _fake_clock(monkeypatch)
    calls = []

    def fake_generate(prompt, api_key, model_name, timeout_seconds):
        calls.append((model_name, timeout_seconds))
        clock["t"] = gemini_client.GEMINI_TIMEOUT_SECONDS - 6
        raise TimeoutError("limit")

    monkeypatch.setattr(gemini_client, "_generate_content_with_timeout", fake_generate)
    with pytest.raises(TimeoutError, match="łączny limit"):
        gemini_client.call_gemini("prompt", "key")
    assert calls == [("gemini-4-helium", 240.0)]

