"""Process- and thread-shared throttling for the original cached HTTP collector."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import sqlite3
import time
from urllib.error import HTTPError


class AdaptiveTransport:
    """Serialize request starts using a shared SQLite transaction.

    Cache reads never enter this wrapper. The original request, response, retry
    loop and parser remain unchanged. A shared state file coordinates different
    category processes in addition to each collector's thread pools.
    """

    def __init__(self, state: Path, urlopen):
        self.state = state.resolve()
        self.state.parent.mkdir(parents=True, exist_ok=True)
        self.urlopen = urlopen
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS limiter (id INTEGER PRIMARY KEY CHECK(id=1), payload TEXT NOT NULL)")
            connection.execute("INSERT OR IGNORE INTO limiter VALUES (1, ?)", (json.dumps({
                "next_request": 0.0, "interval_seconds": 1.0, "success_streak": 0,
                "successes": 0, "attempts": 0, "http_429": 0, "rate_headers": {},
            }),))

    def _connect(self):
        return sqlite3.connect(self.state, timeout=600)

    def snapshot(self):
        with self._connect() as connection:
            return json.loads(connection.execute("SELECT payload FROM limiter WHERE id=1").fetchone()[0])

    @staticmethod
    def _cooldown(header):
        try:
            return max(30.0, float(header))
        except (TypeError, ValueError):
            try:
                date = parsedate_to_datetime(header)
                if date.tzinfo is None:
                    date = date.replace(tzinfo=timezone.utc)
                return max(30.0, (date - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError, OverflowError):
                return 60.0

    def __call__(self, request, **kwargs):
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            state = json.loads(connection.execute("SELECT payload FROM limiter WHERE id=1").fetchone()[0])
            delay = state["next_request"] - time.time()
            if delay > 0:
                time.sleep(delay)
            state["attempts"] += 1
            state["next_request"] = time.time() + state["interval_seconds"]
            error = None
            response = None
            try:
                response = self.urlopen(request, **kwargs)
                state["successes"] += 1
                state["success_streak"] += 1
                headers = response.headers
                if state["success_streak"] >= 200:
                    state["interval_seconds"] = max(0.5, state["interval_seconds"] / 2)
                    state["success_streak"] = 0
            except BaseException as exc:
                error = exc
                headers = getattr(exc, "headers", {}) or {}
                if isinstance(exc, HTTPError) and exc.code == 429:
                    state["http_429"] += 1
                    state["success_streak"] = 0
                    state["interval_seconds"] = min(10.0, max(1.0, state["interval_seconds"] * 2))
                    cooldown = self._cooldown(headers.get("Retry-After"))
                    state["next_request"] = time.time() + cooldown
                    print(f"HTTP 429: shared collector cooldown {cooldown:.0f}s; request interval {state['interval_seconds']:.1f}s", flush=True)
            for key, value in headers.items():
                if key.lower().startswith("x-ratelimit"):
                    state["rate_headers"][key] = value
            connection.execute("UPDATE limiter SET payload=? WHERE id=1", (json.dumps(state),))
            connection.commit()
        if error is not None:
            raise error
        return response
