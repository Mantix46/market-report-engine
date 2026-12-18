"""Klient Gemini: łańcuch modeli, timeout per próba, wyłączone AFC.

Wydzielony z layout_v2, żeby renderer raportu nie trzymał logiki HTTP.
"""

from __future__ import annotations

import logging
import os
import queue
import random
import threading
import time
from typing import Optional

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

logger = logging.getLogger(__name__)

GEMINI_DEFAULT_MODEL = "gemini-4-helium"
# Helium (najnowszy), potem Hydrogen (poprzedni model główny), potem 3.5
# (pisał raport w dni bez Hydrogen), na końcu 3.8.
# Logi 18.11-02.12.2026: 3.8-flash nie odpowiedział ani razu (503 po 1-3 s
# albo 504 po ~58 s), 3.7-flash z limitem 20 s też nigdy — 3.7 usunięty.
GEMINI_MODEL_CHAIN = [
    "gemini-4-helium",
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
]
GEMINI_FALLBACK_CHAIN = GEMINI_MODEL_CHAIN[1:]
# 600 s (wcześniej 360): po dodaniu Helium przed Hydrogen dwa wolne modele muszą
# zostawić 3.5-flash realny budżet. Workflow Actions nie ma własnego timeoutu.
GEMINI_TIMEOUT_SECONDS = 600
# Helium i Hydrogen: próba do 240 s (domyślny thinking_level=high jest wolny).
# 3.5: 180 s, bo limit 75 s kończył się 504 po stronie Google (w logach 45-90 s).
# 3.8: jedna próba i przejście dalej po 60 s od jej startu.
GEMINI_ATTEMPT_TIMEOUTS = {
    "gemini-4-helium": 240,
    "gemini-4-hydrogen": 240,
    "gemini-3.5-flash": 180,
    "gemini-3.8-flash": 60,
}
# Druga próba Helium (model główny) tylko po SZYBKIM 503/UNAVAILABLE (< 30 s; w logach 5 z 7
# przypadków przychodziło po 2-11 s), po ~20 s przerwy. Jej limit zostawia
# modelom zapasowym co najmniej GEMINI_FAST_RETRY_RESERVE_SECONDS budżetu.
GEMINI_FAST_RETRY_MODELS = {"gemini-4-helium"}
GEMINI_FAST_RETRY_MAX_ELAPSED = 30
GEMINI_FAST_RETRY_BACKOFF = 20
GEMINI_FAST_RETRY_RESERVE_SECONDS = 120
GEMINI_PRIMARY_SWITCH_SECONDS = 60
GEMINI_ATTEMPT_TIMEOUT_SECONDS = GEMINI_ATTEMPT_TIMEOUTS[GEMINI_DEFAULT_MODEL]
# Backoff po błędach przejściowych (429/500/502/503/504) — kolejne odstępy w sekundach.
GEMINI_RETRY_BACKOFF_SECONDS = (5, 15, 30)
GEMINI_RETRY_JITTER = 0.2  # +0..20% losowo, żeby nie trafiać równo w szczyt obciążenia
# API odrzuca deadline < 10 s (400 "deadline ... too short, minimum 10s"), więc przy
# mniejszym budżecie próby nie wysyłamy wcale.
GEMINI_MIN_ATTEMPT_SECONDS = 10
# Limit prób na model w całym wywołaniu (tylko w pierwszym przejściu łańcucha).
# Helium: 2, ale druga wyłącznie po szybkim 503 (GEMINI_FAST_RETRY_*).
# Hydrogen i 3.8: jedna próba. Pozostałe: domyślny limit z backoffu.
GEMINI_MAX_ATTEMPTS_PER_MODEL = {
    "gemini-4-helium": 2,
    "gemini-4-hydrogen": 1,
    "gemini-3.8-flash": 1,
}
GEMINI_MAX_ROUNDS = 3  # bezpiecznik: ile razy maksymalnie przejść cały łańcuch


def build_model_chain() -> list[str]:
    """Podstawowy model (GEMINI_MODEL lub gemini-4-helium) + reszta łańcucha.

    Pusty GEMINI_MODEL (np. sekret Actions bez wartości) zostawia domyślną kolejność.
    """
    primary = os.getenv("GEMINI_MODEL") or GEMINI_DEFAULT_MODEL
    chain = []
    for model in [primary] + GEMINI_MODEL_CHAIN:
        if model not in chain:
            chain.append(model)
    return chain


def _attempt_limit(model_name: str) -> float:
    return float(GEMINI_ATTEMPT_TIMEOUTS.get(model_name, GEMINI_PRIMARY_SWITCH_SECONDS))


def _max_attempts(model_name: str) -> int:
    default = len(GEMINI_RETRY_BACKOFF_SECONDS) + 1
    return GEMINI_MAX_ATTEMPTS_PER_MODEL.get(model_name, default)


def _is_transient_error(err: BaseException) -> bool:
    """429 (nie dobowa quota), 500, 502, 503, 504 — warto ponowić ten sam model."""
    text = str(err).lower()
    if _is_daily_quota_error(text):
        return False
    tokens = ("429", "500", "502", "503", "504", "unavailable", "overloaded",
              "resource_exhausted", "internal", "bad gateway", "deadline")
    return any(token in text for token in tokens)


def _is_unavailable_error(err: BaseException) -> bool:
    """503 / UNAVAILABLE ("high demand") — bez timeoutów i 504."""
    if isinstance(err, TimeoutError):
        return False
    text = str(err).lower()
    return "503" in text or "unavailable" in text


def _log_response_metadata(model_name: str, response) -> None:
    """Loguje model_version, zużycie tokenów i finish_reason udanej odpowiedzi."""
    try:
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            tokens = ", ".join(
                f"{label}={getattr(usage, field, None)}"
                for label, field in (
                    ("prompt", "prompt_token_count"),
                    ("thinking", "thoughts_token_count"),
                    ("odpowiedź", "candidates_token_count"),
                    ("razem", "total_token_count"),
                )
            )
        else:
            tokens = "b/d"
        candidates = getattr(response, "candidates", None) or []
        finish = getattr(candidates[0], "finish_reason", None) if candidates else None
        finish = getattr(finish, "name", finish)
        logger.info(
            f"Gemini — [{model_name}] model_version={getattr(response, 'model_version', None)}, "
            f"tokeny: {tokens}, finish_reason={finish}."
        )
    except Exception as exc:  # metadane służą tylko diagnostyce
        logger.debug(f"Gemini — nie udało się odczytać metadanych odpowiedzi: {exc}")


def _error_status(err: BaseException) -> str:
    if isinstance(err, TimeoutError):
        return "timeout"
    code = getattr(err, "code", None) or getattr(err, "status_code", None)
    if code:
        return str(code)
    head = str(err).split(" ", 1)[0].rstrip(".")
    return head if head.isdigit() else type(err).__name__


def _backoff_delay(retry_index: int) -> float:
    steps = GEMINI_RETRY_BACKOFF_SECONDS
    base = steps[min(retry_index, len(steps) - 1)]
    return base * (1 + random.uniform(0, GEMINI_RETRY_JITTER))


def _generate_content_config():
    """Wyłącza AFC — inaczej SDK woła narzędzia i request wisi aż do 504."""
    if genai_types is None:
        return None
    afc = getattr(genai_types, "AutomaticFunctionCallingConfig", None)
    cfg_cls = getattr(genai_types, "GenerateContentConfig", None)
    if afc is None or cfg_cls is None:
        return None
    return cfg_cls(automatic_function_calling=afc(disable=True))


def _is_daily_quota_error(err_text: str) -> bool:
    t = err_text.lower()
    return ("resource_exhausted" in t or "429" in t) and (
        "perday" in t or "per day" in t or "limit: 0" in t
    )


def _generate_content_with_timeout(
    prompt: str,
    api_key: str,
    model_name: str,
    timeout_seconds: float,
):
    result_queue = queue.Queue(maxsize=1)
    timeout_ms = max(1, int(timeout_seconds * 1000))

    def run_request():
        client = None
        try:
            client = genai.Client(
                api_key=api_key,
                http_options=genai_types.HttpOptions(
                    timeout=timeout_ms,
                ),
            )
            kwargs = {
                "model": model_name,
                "contents": prompt,
            }
            config = _generate_content_config()
            if config is not None:
                kwargs["config"] = config
            response = client.models.generate_content(**kwargs)
            result_queue.put((True, response))
        except BaseException as exc:
            result_queue.put((False, exc))
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except TypeError:
                    pass

    request_thread = threading.Thread(
        target=run_request,
        name=f"gemini-{model_name}",
        daemon=True,
    )
    request_thread.start()
    request_thread.join(timeout_seconds)

    if request_thread.is_alive():
        raise TimeoutError(
            f"Przekroczono pozostały limit {timeout_seconds:.0f}s "
            f"dla modelu {model_name}."
        )

    succeeded, result = result_queue.get_nowait()
    if succeeded:
        return result
    raise result


def call_gemini(prompt: str, api_key: str) -> tuple[str, str]:
    """Wywołanie Gemini z łańcuchem modeli zapasowych.

    Zwraca (tekst, nazwa_modelu). Po wyczerpaniu budżetu rzuca wyjątek
    (report_builder składa wtedy raport regułowy).

    Każdy model: błędy przejściowe (429/500/502/503/504) są ponawiane z backoffem
    5/15/30 s + jitter, ograniczonym pozostałym budżetem — poza modelami
    z GEMINI_MAX_ATTEMPTS_PER_MODEL (Hydrogen i 3.8: jedna próba łącznie, potem kolejny model;
    Helium: druga próba tylko po 503 w < 30 s, po ~20 s przerwy, z limitem
    zostawiającym modelom zapasowym GEMINI_FAST_RETRY_RESERVE_SECONDS).
    Modele z limitem prób są próbowane tylko w pierwszym przejściu łańcucha.
    Próba nie jest wysyłana, gdy budżet < GEMINI_MIN_ATTEMPT_SECONDS (minimum API).
    Timeout klienta ponawia tylko gemini-3.5-flash (inne modele od razu ustępują
    miejsca kolejnemu).
    Dobowa quota i błędy trwałe (np. 400) wykluczają model. Łańcuch jest
    przechodzony w kolejnych rundach (max GEMINI_MAX_ROUNDS), dopóki starcza budżetu.
    """
    chain = build_model_chain()
    deadline = time.monotonic() + GEMINI_TIMEOUT_SECONDS
    logger.info(f"Gemini — łańcuch modeli: {' -> '.join(chain)}")
    limits = ", ".join(
        f"{model.removeprefix('gemini-')} {secs}s" for model, secs in GEMINI_ATTEMPT_TIMEOUTS.items()
    )
    logger.info(
        f"Gemini — łączny timeout: {GEMINI_TIMEOUT_SECONDS}s (limity prób: {limits}, "
        f"backoff: {'/'.join(str(b) for b in GEMINI_RETRY_BACKOFF_SECONDS)}s + jitter)."
    )
    last_error: Optional[Exception] = None
    excluded: set[str] = set()
    attempts_total: dict[str, int] = {}
    for round_no in range(1, GEMINI_MAX_ROUNDS + 1):
        active = [m for m in chain if m not in excluded]
        if not active:
            break
        for model_name in active:
            max_attempts = _max_attempts(model_name)
            capped = model_name in GEMINI_MAX_ATTEMPTS_PER_MODEL
            if capped and attempts_total.get(model_name, 0) >= max_attempts:
                continue
            attempt = 0
            fast_retry = False
            while attempt < max_attempts:
                remaining = deadline - time.monotonic()
                if remaining < GEMINI_MIN_ATTEMPT_SECONDS:
                    raise TimeoutError(
                        f"Przekroczono łączny limit {GEMINI_TIMEOUT_SECONDS}s dla Gemini."
                    ) from last_error
                attempt += 1
                attempts_total[model_name] = attempts_total.get(model_name, 0) + 1
                # Nigdy poniżej minimum API (remaining >= minimum, więc mieści się w budżecie).
                attempt_timeout = max(
                    GEMINI_MIN_ATTEMPT_SECONDS, min(remaining, _attempt_limit(model_name))
                )
                if fast_retry:
                    attempt_timeout = min(
                        attempt_timeout, remaining - GEMINI_FAST_RETRY_RESERVE_SECONDS
                    )
                started = time.monotonic()
                try:
                    logger.info(
                        f"Gemini — [{model_name}] runda {round_no}, próba "
                        f"{attempt}/{max_attempts} (budżet {remaining:.0f}s)..."
                    )
                    response = _generate_content_with_timeout(
                        prompt, api_key, model_name, attempt_timeout,
                    )
                    if not response.text:
                        raise Exception("Pusta odpowiedź z Gemini.")
                    logger.info(
                        f"Gemini — odpowiedź z modelu {model_name} (próba {attempt}, "
                        f"{time.monotonic() - started:.0f}s)."
                    )
                    _log_response_metadata(model_name, response)
                    return response.text, model_name
                except Exception as e:
                    last_error = e
                    status = _error_status(e)
                    logger.warning(
                        f"Gemini — [{model_name}] próba {attempt} nieudana "
                        f"(status: {status}): {e}"
                    )
                    if _is_daily_quota_error(str(e)):
                        logger.info(f"Gemini — [{model_name}] dobowa quota, wykluczam model.")
                        excluded.add(model_name)
                        break
                    if isinstance(e, TimeoutError):
                        if model_name == "gemini-3.5-flash" and attempt < 2:
                            continue
                        logger.info(f"Gemini — [{model_name}] timeout, przechodzę dalej.")
                        break
                    if not _is_transient_error(e):
                        logger.info(f"Gemini — [{model_name}] błąd trwały, wykluczam model.")
                        excluded.add(model_name)
                        break
                    if model_name in GEMINI_FAST_RETRY_MODELS:
                        elapsed = time.monotonic() - started
                        left = deadline - time.monotonic()
                        delay = GEMINI_FAST_RETRY_BACKOFF * (
                            1 + random.uniform(0, GEMINI_RETRY_JITTER)
                        )
                        budget_after = left - delay - GEMINI_FAST_RETRY_RESERVE_SECONDS
                        if (attempt >= max_attempts or not _is_unavailable_error(e)
                                or elapsed >= GEMINI_FAST_RETRY_MAX_ELAPSED
                                or budget_after < GEMINI_MIN_ATTEMPT_SECONDS):
                            logger.info(
                                f"Gemini — [{model_name}] bez ponowienia (status {status}, "
                                f"{elapsed:.0f}s), przechodzę dalej."
                            )
                            break
                        logger.info(
                            f"Gemini — [{model_name}] szybkie 503 po {elapsed:.0f}s, czekam "
                            f"{delay:.1f}s przed próbą {attempt + 1}/{max_attempts}."
                        )
                        time.sleep(delay)
                        fast_retry = True
                        continue
                    if attempt >= max_attempts:
                        logger.info(f"Gemini — [{model_name}] limit prób, przechodzę dalej.")
                        break
                    delay = _backoff_delay(attempt - 1)
                    left = deadline - time.monotonic()
                    if delay + GEMINI_MIN_ATTEMPT_SECONDS > left:
                        logger.info(
                            f"Gemini — [{model_name}] backoff {delay:.0f}s nie mieści się "
                            f"w budżecie ({left:.0f}s), przechodzę dalej."
                        )
                        break
                    logger.info(
                        f"Gemini — [{model_name}] status {status}, czekam {delay:.1f}s "
                        f"przed próbą {attempt + 1}/{max_attempts}."
                    )
                    time.sleep(delay)
            if capped:
                # Modele z limitem prób nie wracają w kolejnych rundach.
                attempts_total[model_name] = max_attempts
    raise last_error or Exception("Gemini: wszystkie modele nieudane")
