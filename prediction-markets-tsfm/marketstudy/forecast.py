"""Generate per-contract forecasts without passing outcomes or future quotes to models."""

import argparse

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from . import CFG, DATA, MODELS, RESULTS, brownian
from .foundations import Chronos, TabPFN
from .gbc import GBC
from .geometry import LEVELS, crps, logits, probability


def context(path, origin):
    observed = path.loc[:origin, ["mid", "spread", "volume"]]
    start = observed.mid.first_valid_index()
    observed = observed.loc[start:].ffill()
    return start, (observed[c].to_numpy() for c in observed)


def run(model):
    torch.set_num_threads(2)
    paths = pd.read_csv(DATA / "paths.csv.gz")
    paths = paths[paths.split != "train"]
    engine = {"Chronos-2": Chronos, "TabPFN-TS": TabPFN, "GBC": GBC}.get(model)
    engine = engine() if engine else None
    outcomes, prices = [], []
    for index, (ticker, path) in enumerate(paths.groupby("ticker", sort=True)):
        path = path.set_index("step").sort_index()
        meta = path.iloc[0]
        for origin in CFG["origins"]:
            start, (p, spread, volume) = context(path, origin)
            targets = (
                [origin + h for h in CFG["price_horizons"]] if origin == CFG["origins"][1] else []
            )
            key = dict(
                ticker=ticker, event=meta.event, split=meta.split, origin=origin, model=model
            )
            raw_outside = np.nan
            if model == "Brownian":
                q, predicted, null = brownian.forecast(p, spread, start, origin, targets)
            elif model == "GBC":
                q, predicted = engine.predict(p, spread, origin, targets)
            else:
                pred = engine.predict(logits(p), spread, volume, start, origin)
                if not np.isfinite(pred).all() or pred.shape != (
                    CFG["steps"] - origin - 1,
                    len(LEVELS),
                ):
                    raise ValueError(f"Invalid quantile array for {ticker} at {origin}")
                q = probability(pred[-1])
                predicted = [pred[t - origin - 1] for t in targets]
                if targets and meta.split == "test":
                    raw = engine.predict(p, spread, volume, start, origin)[-1]
                    raw_outside = int(raw[1] < 0 or raw[-2] > 1)
            outcomes.append(dict(key, p=p[-1], y=meta.outcome, q=q, raw_outside=raw_outside))
            for i, (t, quantile) in enumerate(zip(targets, predicted)):
                # Retain the exact model values when serializing float32 predictions to CSV.
                quantile = np.asarray(quantile, dtype=np.float64)
                actual = path.at[t, "mid"]
                if not np.isfinite(actual) or path.at[t, "quote_ts"] <= path.at[origin, "time"]:
                    continue
                prices.append(
                    dict(
                        key,
                        horizon=t - origin,
                        p=p[-1],
                        change=actual - p[-1],
                        drift=probability(quantile) - p[-1],
                        width=expit(quantile[-2]) - expit(quantile[1]),
                        crps=crps(quantile, logits(actual)),
                        null_crps=crps(null[i], logits(actual)) if model == "Brownian" else np.nan,
                        **{f"q{a:.2f}": v for a, v in zip(LEVELS, quantile)},
                    )
                )
        if index % 40 == 0:
            print(f"{model}  {index + 1}/{paths.ticker.nunique()}", flush=True)
    for label, rows in [("outcomes", outcomes), ("prices", prices)]:
        dest = RESULTS / f"{label}-{model}.csv.gz"
        tmp = dest.with_suffix(".part")
        pd.DataFrame(rows).to_csv(tmp, index=False, compression="gzip")
        tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", default=MODELS[2:])
    for name in parser.parse_args().models:
        if name not in MODELS[2:]:
            parser.error(f"Unknown model {name}")
        run(name)
