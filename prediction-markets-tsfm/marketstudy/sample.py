"""Align finished hourly books to a causal normalized clock and split whole events."""

import numpy as np
import pandas as pd

from . import CFG, DATA
from .clock import maturity
from .exchange import timestamp


def align(book, opened, end, close):
    n = CFG["steps"]
    ts = opened + np.arange(n) / n * (end - opened)
    book = book.sort_values("ts").drop_duplicates("ts")
    book = book[(book.ts >= opened) & (book.ts < min(end, close))]
    if book.empty:
        return None
    # Search the full book first: an observed one-sided book invalidates that
    # snapshot, even if an older two-sided quote was available.
    times = book.ts.to_numpy()
    idx = times.searchsorted(ts, side="right") - 1
    row = book.iloc[idx.clip(min=0)]
    valid = (
        (idx >= 0)
        & (ts < close)
        & (ts - times[idx.clip(min=0)] <= 6 * 3600)
        & (row.bid.to_numpy() > 0)
        & (row.ask.to_numpy() < 1)
        & (row.bid.to_numpy() <= row.ask.to_numpy())
    )
    mid = np.where(valid, (row.bid + row.ask) / 2, np.nan)
    sp = np.where(valid, row.ask - row.bid, np.nan)
    if not np.all(valid[CFG["origins"]]) or np.any(sp[CFG["origins"]] > CFG["max_origin_spread"]):
        return None
    if np.isfinite(mid[: CFG["origins"][0] + 1]).sum() < 8:
        return None
    # Repeated normalized timestamps can share an hour. Disjoint volume bins
    # count each completed hour once.
    cum = np.r_[0.0, np.cumsum(book.volume.fillna(0))]
    vol = np.diff(np.r_[0.0, cum[idx + 1]])
    return pd.DataFrame(
        dict(
            step=np.arange(n),
            time=ts,
            quote_ts=np.where(valid, times[idx.clip(min=0)], np.nan),
            mid=mid,
            spread=sp,
            volume=vol,
        )
    )


def prepare():
    markets = pd.read_csv(DATA / "contracts.csv.gz", keep_default_na=False)
    markets["event_close"] = markets.groupby("event_ticker").close_time.transform(
        lambda s: max(map(timestamp, s))
    )
    markets["event_settled"] = markets.groupby("event_ticker").settlement_ts.transform(
        lambda s: max(map(timestamp, s))
    )
    markets = markets[markets.selected == 1].set_index("ticker")
    hourly = pd.read_csv(DATA / "hourly.csv.gz")
    frames = []
    for ticker, book in hourly.groupby("ticker", sort=True):
        r = markets.loc[ticker]
        opened, close = timestamp(r.open_time), timestamp(r.close_time)
        end = maturity(r.rules_primary, r.expected_expiration_time)
        if end is None or end <= opened:
            continue
        first = opened + (end - opened) * CFG["origins"][0] / CFG["steps"]
        test, val = map(timestamp, (CFG["test_start"], CFG["validation_start"]))
        if r.event_close >= test:
            if opened <= timestamp(CFG["latest_model_release"]) or first < test:
                continue
            split = "test"
        elif r.event_close >= val:
            if r.event_settled >= test:
                continue
            split = "validation"
        else:
            split = "train"
        path = align(book, opened, end, close)
        if path is not None:
            frames.append(
                path.assign(
                    ticker=ticker,
                    event=r.event_ticker,
                    split=split,
                    outcome=int(r.result == "yes"),
                    life_days=(end - opened) / 86400,
                )
            )
    if not frames:
        raise ValueError("No eligible paths; inspect category and hourly bid/ask fields")
    paths = pd.concat(frames, ignore_index=True)
    paths.to_csv(DATA / "paths.csv.gz", index=False)
    print(paths.groupby("split")[["event", "ticker"]].nunique())


if __name__ == "__main__":
    prepare()
