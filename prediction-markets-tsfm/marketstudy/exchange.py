"""Collect Kalshi's live and archived markets and the selected hourly YES books."""

import csv
import gzip
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from . import CFG, DATA, ROOT
from .clock import maturity

API = "https://api.elections.kalshi.com/trade-api/v2/"
CACHE = ROOT / ".cache" / "api" / datetime.now(UTC).date().isoformat()
FIELDS = (
    "ticker",
    "event_ticker",
    "open_time",
    "close_time",
    "expected_expiration_time",
    "latest_expiration_time",
    "settlement_ts",
    "result",
    "volume_fp",
    "title",
    "yes_sub_title",
    "can_close_early",
    "rules_primary",
)


def fetch(route, **params):
    url = API + route + "?" + urlencode(params)
    key = hashlib.sha256(url.encode()).hexdigest()
    path = CACHE / (key + ".json.gz")
    if path.exists():
        with gzip.open(path, "rt") as source:
            return json.load(source)
    for attempt in range(8):
        try:
            req = Request(url, headers={"User-Agent": "market-dynamics-research/1"})
            with urlopen(req, timeout=90) as response:
                raw = response.read()
            obj = json.loads(raw)
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(raw, compresslevel=2))
            tmp.replace(path)
            return obj
        except (HTTPError, URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 7:
                raise
            time.sleep(min(20, 2**attempt))


def pages(route, field, **params):
    cursor = ""
    seen = set()
    while True:
        page = fetch(route, **params, **({"cursor": cursor} if cursor else {}))
        yield from page[field] or []
        cursor = page.get("cursor")
        if not cursor:
            break
        if cursor in seen:
            raise ValueError("Repeated API cursor")
        seen.add(cursor)


def timestamp(s):
    return datetime.fromisoformat(s).timestamp()


def catalog():
    category = CFG["category"]
    series = [s for s in pages("series", "series", category=category) if s["category"] == category]
    start, end = map(timestamp, (CFG["window_start"], CFG["window_end"]))

    def markets(series_info):
        key = series_info["ticker"]
        found = {}
        for route, params in [("historical/markets", {}), ("markets", {"status": "settled"})]:
            for m in pages(route, "markets", series_ticker=key, limit=1000, **params):
                if m["market_type"] != "binary" or m["result"] not in ("yes", "no"):
                    continue
                if not m.get("settlement_ts") or not start <= timestamp(m["settlement_ts"]) < end:
                    continue
                row = {k: m.get(k) for k in FIELDS}
                found[m["ticker"]] = dict(row, series=key, frequency=series_info["frequency"])
        return list(found.values())

    with ThreadPoolExecutor(5) as pool:
        records = {r["ticker"]: r for group in pool.map(markets, series) for r in group}
    event_ids = sorted({r["event_ticker"] for r in records.values()})

    def settled_batch(batch):
        return {
            e["event_ticker"]
            for e in pages("events", "events", status="settled", tickers=",".join(batch), limit=200)
            if e["event_ticker"] in batch
        }

    with ThreadPoolExecutor(4) as pool:
        eligible = set().union(
            *pool.map(settled_batch, [event_ids[i : i + 25] for i in range(0, len(event_ids), 25)])
        )
    rows = sorted(
        (r for r in records.values() if r["event_ticker"] in eligible),
        key=lambda r: (-float(r["volume_fp"]), r["ticker"]),
    )
    if not rows:
        raise RuntimeError("Empty category/window; verify exchange response")
    n = math.ceil(len(rows) * CFG["volume_fraction"])
    write_csv(
        DATA / "contracts.csv.gz",
        [dict(r, volume_rank=i, selected=int(i <= n)) for i, r in enumerate(rows, 1)],
    )
    print(f"{len(series)} series, {len(rows)} contracts, {n} selected", flush=True)
    (DATA / "source.json").write_text(
        json.dumps(
            dict(
                api=API,
                category=category,
                series_count=len(series),
                retrieved=datetime.now(UTC).isoformat(),
                window=[CFG["window_start"], CFG["window_end"]],
                series=sorted(s["ticker"] for s in series),
            ),
            indent=2,
        )
        + "\n"
    )


def write_csv(path: Path, rows):
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def candles():
    with gzip.open(DATA / "contracts.csv.gz", "rt") as source:
        chosen = [
            r
            for r in csv.DictReader(source)
            if r["selected"] == "1"
            and maturity(r["rules_primary"], r["expected_expiration_time"]) is not None
        ]
    cutoff = timestamp(fetch("historical/cutoff")["market_settled_ts"])

    def hourly(r):
        ticker = quote(r["ticker"], safe="")
        if timestamp(r["settlement_ts"]) < cutoff:
            route = f"historical/markets/{ticker}/candlesticks"
        else:
            route = f"series/{r['series']}/markets/{ticker}/candlesticks"
        start, end = map(lambda s: int(timestamp(s)), (r["open_time"], r["close_time"]))
        rows = {}
        while start < end:
            stop = min(end, start + 3600 * 4500)
            for c in (
                fetch(route, start_ts=start, end_ts=stop, period_interval=60)["candlesticks"] or []
            ):
                ts = c["end_period_ts"]

                def close(side):
                    book = c[side]
                    return book.get("close_dollars", book.get("close"))

                rows[ts] = dict(
                    ticker=r["ticker"],
                    ts=ts,
                    bid=close("yes_bid"),
                    ask=close("yes_ask"),
                    volume=c.get("volume_fp", c.get("volume")),
                )
            start = stop + 1
        return sorted(rows.values(), key=lambda row: row["ts"])

    target = DATA / "hourly.csv.gz"
    tmp = target.with_suffix(".part")
    with gzip.open(tmp, "wt", newline="") as out, ThreadPoolExecutor(4) as pool:
        writer = csv.DictWriter(out, fieldnames=["ticker", "ts", "bid", "ask", "volume"])
        writer.writeheader()
        for group in pool.map(hourly, chosen):
            writer.writerows(group)
    tmp.replace(target)


if __name__ == "__main__":
    catalog()
    candles()
