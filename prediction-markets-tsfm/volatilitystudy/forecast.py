"""New foundation-model forecasts of realized variance, never price forecasts."""

import os

os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import time
import numpy as np
import pandas as pd
import torch
from .data import load_histories, HORIZONS, FLOOR

LEVELS = np.r_[0.01, np.arange(1, 20) * 0.05, 0.99].round(2)
SHA = {
    "chronos/config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "chronos/model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    "tabpfn-v2-regressor-2noar4o2.ckpt": "e2d4a06eeb4521dee71fc68d819e277ffb97614cc3695dc9ac3030dd9da36c21",
}


def context(hist, transform):
    rv = hist["rv"][:96].copy()
    start = np.flatnonzero(np.isfinite(rv))[0]
    scale = max(float(np.nanmean(rv)), 1e-6)
    x = rv[start:] / scale
    if transform == "log":
        x = np.log1p(x)
    return start, scale, x


def inverse(q, scale, transform):
    # A three-hour sum of squared probability changes lies in [0,3].
    q = np.sort(np.asarray(q, dtype=float), axis=-1)
    if transform == "log":
        q = np.expm1(np.clip(q, 0, np.log1p(3 / scale)))
    return np.clip(q * scale, 0, 3)


def expected(q):
    return np.trapezoid(
        np.concatenate([q[:, :1], q, q[:, -1:]], axis=1), np.r_[0, LEVELS, 1], axis=1
    )


class Chronos:
    def __init__(self, weights):
        from chronos import Chronos2Pipeline

        self.model = Chronos2Pipeline.from_pretrained(
            str(weights / "chronos"), device_map="cpu"
        )

    def predict(self, hist, transform):
        start, scale, x = context(hist, transform)
        price = hist["price"][start:96]
        ctx = dict(
            target=x.astype("float32"),
            past_covariates=dict(
                remaining=hist["remaining"][start:96],
                uncertainty=price * (1 - price),
                spread=hist["spread"][start:96],
                volume=np.log1p(hist["volume"][start:96]),
            ),
            future_covariates=dict(remaining=hist["remaining"][96:104]),
        )
        q, _ = self.model.predict_quantiles(
            [ctx],
            prediction_length=8,
            quantile_levels=LEVELS.tolist(),
            cross_learning=False,
        )
        return inverse(q[0].cpu().numpy()[0], scale, transform)


class TabPFN:
    def __init__(self, weights):
        from tabpfn import TabPFNRegressor
        from tabpfn.base import RegressorModelSpecs, initialize_tabpfn_model
        from tabpfn_time_series.features import AutoSeasonalFeature

        spec = initialize_tabpfn_model(
            model_path=weights / "tabpfn-v2-regressor-2noar4o2.ckpt",
            which="regressor",
            fit_mode="fit_preprocessors",
        )
        self.model = TabPFNRegressor(
            model_path=RegressorModelSpecs(*spec),
            n_estimators=1,
            random_state=41916,
            device="cpu",
            n_jobs=1,
        )
        self.seasonal = AutoSeasonalFeature()

    def predict(self, hist, transform):
        start, scale, x = context(hist, transform)
        frame = pd.DataFrame(
            dict(
                target=np.r_[x, np.full(8, np.nan)],
                remaining=hist["remaining"][start:104],
            )
        )
        f = self.seasonal.generate(frame).drop(columns="target").to_numpy()
        good = np.isfinite(x)
        self.model.fit(f[: len(x)][good], x[good])
        q = self.model.predict(
            f[len(x) :], output_type="quantiles", quantiles=LEVELS.tolist()
        )
        return inverse(np.asarray(q).T, scale, transform)


def run(model, weights, out, limit=None):
    torch.set_num_threads(2)
    relevant = (
        ["chronos/config.json", "chronos/model.safetensors"]
        if model == "Chronos-2"
        else ["tabpfn-v2-regressor-2noar4o2.ckpt"]
    )
    for f in relevant:
        with (weights / f).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == SHA[f], f
    histories = load_histories(out)
    panel = pd.read_csv(out / "targets.csv")
    eligible = sorted(
        panel.loc[panel.split.isin(["validation", "test"]), "ticker"].unique()
    )
    if limit:
        eligible = eligible[:limit]
    engine = (Chronos if model == "Chronos-2" else TabPFN)(weights)
    rows = []
    qrows = []
    began = time.perf_counter()
    for i, ticker in enumerate(eligible):
        hist = histories[ticker]
        for transform in ["raw", "log"]:
            q = engine.predict(hist, transform)
            assert q.shape == (8, 21) and np.isfinite(q).all()
            means = expected(q)
            for block in range(8):
                qrows.append(
                    dict(
                        ticker=ticker,
                        model=model,
                        transform=transform,
                        block_ahead=block + 1,
                        predicted_rv=means[block],
                        **{f"q{a:.2f}": v for a, v in zip(LEVELS, q[block])},
                    )
                )
            for h in HORIZONS:
                rows.append(
                    dict(
                        ticker=ticker,
                        model=model,
                        variant=transform,
                        horizon=h,
                        prediction=max(float(means[: h // 3].sum()), FLOOR),
                    )
                )
        pd.DataFrame(rows).to_csv(out / f"forecast-{model}.csv", index=False)
        pd.DataFrame(qrows).to_csv(out / f"quantiles-{model}.csv.gz", index=False)
        if i % 5 == 0 or i == len(eligible) - 1:
            print(
                f"{model}: {i+1}/{len(eligible)} volatility histories; {time.perf_counter()-began:.1f}s",
                flush=True,
            )
    versions = {
        n: importlib.metadata.version(n)
        for n in [
            "numpy",
            "pandas",
            "scipy",
            "torch",
            "chronos-forecasting",
            "tabpfn",
            "tabpfn-time-series",
            "scikit-learn",
        ]
    }
    (out / f"runtime-{model}.json").write_text(
        json.dumps(
            dict(
                model=model,
                versions=versions,
                checkpoint_sha256={k: SHA[k] for k in relevant},
                source="New direct volatility inference",
                seconds=time.perf_counter() - began,
                contracts=len(eligible),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["Chronos-2", "TabPFN-TS"], required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(a.model, a.weights, a.out, a.limit)
