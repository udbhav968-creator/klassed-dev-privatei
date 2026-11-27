"""
Lightweight thread-safe snapshot cache for heavy per-student ML endpoints
(/air_estimate, /ml_diagnostics). Cache keys include the student's live DB
watermark (attempt count, max attempt_id, submission count) so any new paper
submission invalidates stale entries immediately with zero manual flush needed.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Callable

MAX_ENTRIES = 256
TTL_SECONDS = 300.0

_LOCK = threading.Lock()
_CACHE: OrderedDict[tuple, tuple[float, Any]] = OrderedDict()
_STATS = {"hits": 0, "misses": 0}


def get_or_compute(key: tuple, compute_fn: Callable[[], Any]) -> Any:
    now = time.monotonic()
    with _LOCK:
        entry = _CACHE.get(key)
        if entry is not None:
            expires_at, value = entry
            if now < expires_at:
                _CACHE.move_to_end(key)
                _STATS["hits"] += 1
                return value
            del _CACHE[key]
        _STATS["misses"] += 1

    value = compute_fn()
    with _LOCK:
        _CACHE[key] = (now + TTL_SECONDS, value)
        _CACHE.move_to_end(key)
        while len(_CACHE) > MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return value


def cache_stats() -> dict[str, int]:
    with _LOCK:
        return {"entries": len(_CACHE), **_STATS}


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _STATS["hits"] = 0
        _STATS["misses"] = 0
