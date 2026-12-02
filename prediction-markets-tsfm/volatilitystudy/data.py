"""Causal three-hour realized-variance histories and future variance targets."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

HORIZONS = (6, 12, 24)
FLOOR = 1e-8


def build(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    anchors = (
        pd.read_csv(repo / "data/paths.csv.gz").query("step == 75").set_index("ticker")
    )
    contracts = pd.read_csv(
        repo / "data/contracts.csv.gz", keep_default_na=False
    ).set_index("ticker")
    hourly = pd.read_csv(repo / "data/hourly.csv.gz")
    books = {
        k: b.sort_values("ts").drop_duplicates("ts").set_index("ts")
        for k, b in hourly.groupby("ticker")
    }
    histories = {}
    rows = []
    excluded = []
    for ticker, meta in anchors.iterrows():
        b = books[ticker]
        good = (b.bid > 0) & (b.ask < 1) & (b.bid <= b.ask)
        mid = ((b.bid + b.ask) / 2).where(good)
        origin = np.floor(meta.time / 3600) * 3600
        times = origin + np.arange(-288, 25) * 3600
        p = mid.reindex(times).to_numpy()
        sp = (b.ask - b.bid).reindex(times).to_numpy()
        vol = b.volume.reindex(times).to_numpy()
        increments = np.diff(p)
        block = (increments.reshape(-1, 3) ** 2).sum(1)
        block_p = p[3::3]
        block_sp = sp[3::3]
        block_vol = vol[1:].reshape(-1, 3).sum(1)
        block_ts = times[3::3]
        opened = pd.Timestamp(contracts.loc[ticker, "open_time"]).timestamp()
        life = meta.life_days * 86400
        remaining = np.clip(1 - (block_ts - opened) / life, 0, 1)
        context = block[:96]
        complete = np.isfinite(context)
        eligible = (
            complete.sum() >= 12 and complete[-24:].sum() >= 8 and np.isfinite(p[288])
        )
        for h in HORIZONS:
            target = increments[288 : 288 + h]
            good_future = np.isfinite(target).all()
            excluded.append(
                dict(
                    ticker=ticker,
                    event=meta.event,
                    split=meta.split,
                    horizon=h,
                    context_eligible=eligible,
                    target_complete=good_future,
                    observed_target_hours=int(np.isfinite(target).sum()),
                )
            )
            if not (eligible and good_future):
                continue
            rows.append(
                dict(
                    ticker=ticker,
                    event=meta.event,
                    split=meta.split,
                    horizon=h,
                    origin_ts=origin,
                    scheduled_origin_ts=meta.time,
                    feature_max_ts=block_ts[95],
                    target_end_ts=origin + h * 3600,
                    target_rv=float(np.sum(target**2)),
                    p=float(p[288]),
                    series=contracts.loc[ticker, "series"],
                    settled_ts=pd.Timestamp(
                        contracts.loc[ticker, "settlement_ts"]
                    ).timestamp(),
                    context_blocks=int(complete.sum()),
                    life_hours=float(life / 3600),
                )
            )
        if eligible:
            histories[ticker] = dict(
                rv=block,
                price=block_p,
                spread=block_sp,
                volume=block_vol,
                remaining=remaining,
                timestamps=block_ts,
                event=str(meta.event),
                split=str(meta.split),
                context_end=96,
                origin=origin,
            )
    panel = pd.DataFrame(rows)
    panel.to_csv(out / "targets.csv", index=False)
    pd.DataFrame(excluded).to_csv(out / "availability.csv", index=False)
    # Store non-object arrays only; the first 96 blocks are the sole inference input.
    arrays = {}
    metadata = {}
    for i, (ticker, hist) in enumerate(histories.items()):
        key = f"s{i:03d}"
        metadata[key] = {k: v for k, v in hist.items() if not isinstance(v, np.ndarray)}
        metadata[key]["ticker"] = ticker
        for name in ["rv", "price", "spread", "volume", "remaining", "timestamps"]:
            arrays[key + "_" + name] = hist[name]
    np.savez_compressed(out / "histories.npz", **arrays)
    (out / "history-index.json").write_text(json.dumps(metadata, indent=2) + "\n")
    hashes = {
        f: hashlib.sha256((repo / f).read_bytes()).hexdigest()
        for f in ["data/paths.csv.gz", "data/contracts.csv.gz", "data/hourly.csv.gz"]
    }
    (out / "input-hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(
        panel.groupby(["horizon", "split"])
        .agg(events=("event", "nunique"), contracts=("ticker", "size"))
        .to_string(),
        flush=True,
    )


def load_histories(folder):
    meta = json.loads((folder / "history-index.json").read_text())
    arrays = np.load(folder / "histories.npz", allow_pickle=False)
    return {
        m["ticker"]: {
            **m,
            **{
                n: arrays[k + "_" + n]
                for n in ["rv", "price", "spread", "volume", "remaining", "timestamps"]
            },
        }
        for k, m in meta.items()
    }


def features(hist, end=96):
    a = hist["rv"][:end]
    if np.isfinite(a).sum() < 12 or np.isfinite(a[-24:]).sum() < 8:
        return None
    price = hist["price"][end - 1]
    if not np.isfinite(price):
        return None

    def trailing(n):
        window = a[-n:]
        return np.nanmean(window) if np.isfinite(window).any() else np.nanmean(a)

    return np.array(
        [
            a[np.isfinite(a)][-1],
            trailing(4),
            trailing(16),
            price * (1 - price),
            hist["remaining"][end - 1],
        ],
        dtype=float,
    )


def weights(frame):
    # Each event gets total weight one, each contract within it equally weighted.
    contracts = frame.groupby("event").ticker.transform("nunique")
    count = frame.groupby(["event", "ticker"]).ticker.transform("size")
    return (1 / contracts / count).to_numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    build(args.repo, args.out)
