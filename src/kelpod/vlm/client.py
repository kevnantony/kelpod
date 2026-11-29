"""Cached, budgeted client for an OpenAI-compatible vision chat API (experiment D, KISSKI).

Every answer is cached on disk, keyed by (model, prompt hash, image hash), so reruns cost no
request. The KISSKI key limits are enforced here, not by the caller (the key is Kelpod's alone):

* at most ``KELPOD_VLM_DAILY_MAX`` (default 800) uncached requests per day (Europe/Berlin date)
  and 400 per clock hour, counted in ``<cache>/budget.json`` across processes (file lock);
* at least ``MIN_INTERVAL_S`` between request starts (the key allows 10 per 10 s), so threads
  may run requests concurrently;
* HTTP 429: wait ``retry-after`` and retry (up to 5 times); stop for the day when a response
  reports ``x-ratelimit-remaining-requests-day`` of 0.

The API key is read from ``KISSKI_API_KEY`` and never logged, cached or written anywhere.
When the budget is spent, :class:`BudgetExhausted` is raised; callers fall back to no VLM.
"""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

API_URL = "https://chat-ai.academiccloud.de/v1/chat/completions"
DEFAULT_MODEL = "gemma-4-31b-it"
STOP_BELOW = 1
HOURLY_MAX = 400
MIN_INTERVAL_S = 1.05
TZ = ZoneInfo("Europe/Berlin")


class BudgetExhausted(RuntimeError):
    """No request allowed today (own cap reached, shared quota low, or HTTP 429)."""


class VlmUnavailable(RuntimeError):
    """No key, cache miss in offline mode, or the API failed."""


def cache_dir() -> Path:
    return Path(os.environ.get("KELPOD_VLM_CACHE", "~/kelpod-runs/vlm-reader/cache")).expanduser()


def daily_max() -> int:
    return int(os.environ.get("KELPOD_VLM_DAILY_MAX", "800"))


def _today() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%d")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class VlmAnswer:
    text: str
    model: str
    cached: bool
    seconds: float
    usage: dict
    key: str


@contextmanager
def _locked_budget(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "budget.json"
    with open(root / "budget.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(path.read_text()) if path.is_file() else {}
        day = _today()
        if state.get("day") != day:
            state = {"day": day, "requests": 0, "stopped": None, "remaining_day": None}
        hour = datetime.now(TZ).strftime("%H")
        if state.get("hour") != hour:
            state["hour"], state["hour_requests"] = hour, 0
        yield state
        path.write_text(json.dumps(state, indent=1))


def budget_state() -> dict:
    with _locked_budget(cache_dir()) as st:
        return dict(st)


def _cache_key(model: str, prompt: str, image_png: bytes, params: dict) -> str:
    h = sha(json.dumps([model, sha(prompt.encode()), sha(image_png), params], sort_keys=True)
            .encode())  # fmt: skip
    return h[:32]


def ask(
    prompt: str,
    image_png: bytes,
    *,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 6000,
    temperature: float = 0.0,
    timeout_s: float = 240.0,
    offline: bool | None = None,
) -> VlmAnswer:
    """Send one image + prompt; return the answer text (from the cache when possible)."""
    params = {"max_tokens": max_tokens, "temperature": temperature}
    key = _cache_key(model, prompt, image_png, params)
    root = cache_dir()
    hit = root / f"{key}.json"
    if hit.is_file():
        rec = json.loads(hit.read_text())
        return VlmAnswer(rec["text"], model, True, rec.get("seconds", 0.0), rec.get("usage", {}),
                         key)  # fmt: skip
    if offline is None:
        offline = os.environ.get("KELPOD_VLM_OFFLINE") == "1"
    if offline:
        raise VlmUnavailable("cache miss in offline mode")
    api_key = os.environ.get("KISSKI_API_KEY")
    if not api_key:
        raise VlmUnavailable("KISSKI_API_KEY is not set")

    for _attempt in range(6):
        status, headers, payload, seconds = _send(root, api_key, model, prompt, image_png,
                                                  params, timeout_s)  # fmt: skip
        if status != 429:
            break
        hdr = {k.lower(): v for k, v in headers.items()}
        try:
            wait = float(hdr.get("retry-after", "10"))
        except ValueError:
            wait = 10.0
        time.sleep(min(max(wait, 1.0), 3700.0))
    if status == 429:
        raise BudgetExhausted("HTTP 429 after retries")
    if status != 200:
        raise VlmUnavailable(f"HTTP {status}: {payload[:200]!r}")
    data = json.loads(payload)
    text = data["choices"][0]["message"].get("content") or ""
    usage = data.get("usage") or {}
    rec = {
        "model": model,
        "prompt_sha": sha(prompt.encode()),
        "image_sha": sha(image_png),
        "params": params,
        "text": text,
        "usage": usage,
        "seconds": round(seconds, 2),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "utc": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
    }
    hit.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return VlmAnswer(text, model, False, seconds, usage, key)


def _send(root, api_key, model, prompt, image_png, params, timeout_s):
    temperature, max_tokens = params["temperature"], params["max_tokens"]
    with _locked_budget(root) as st:
        if st["stopped"]:
            raise BudgetExhausted(f"stopped for today: {st['stopped']}")
        if st.get("hour_requests", 0) >= HOURLY_MAX:
            raise BudgetExhausted("hourly limit of 400 reached; retry next hour")
        if st["requests"] >= daily_max():
            st["stopped"] = f"own cap of {daily_max()} requests reached"
            raise BudgetExhausted(st["stopped"])
        wait = MIN_INTERVAL_S - (time.time() - st.get("last_t", 0.0))
        if wait > 0:
            time.sleep(wait)
        st["hour_requests"] = st.get("hour_requests", 0) + 1
        st["requests"] += 1  # counted before sending: a failed request may still count upstream
        st["last_t"] = time.time()

    body = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64," + base64.b64encode(image_png).decode()
                        },
                    },
                ],
            }
        ],
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    status, headers, payload = 0, {}, b""
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status, headers, payload = resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        status, headers, payload = exc.code, dict(exc.headers or {}), exc.read()
    except Exception as exc:  # network error / timeout
        raise VlmUnavailable(f"request failed: {type(exc).__name__}") from None
    seconds = time.perf_counter() - t0
    hdr = {k.lower(): v for k, v in headers.items()}
    remaining = hdr.get("x-ratelimit-remaining-requests-day")
    with _locked_budget(root) as st:
        if remaining is not None:
            try:
                st["remaining_day"] = int(remaining)
                if int(remaining) < STOP_BELOW:
                    st["stopped"] = f"daily quota used up ({remaining} left)"
            except ValueError:
                pass
        st["n_429"] = st.get("n_429", 0) + int(status == 429)
    return status, headers, payload, seconds
