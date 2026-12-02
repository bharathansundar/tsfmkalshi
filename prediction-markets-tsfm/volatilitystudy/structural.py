"""Direct realized-variance forecasts from the original structural model families.

Brownian integrates conditional joint hourly quote paths. GBC amortizes the
conditional RV distribution under the original synthetic-market prior. Its new
checkpoint learns the new target; the original price/outcome checkpoint is intact.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from .data import FLOOR, HORIZONS

SEED = 41916
SIMULATIONS = 1_000_000
QUANTILES = np.r_[0.01, np.arange(1, 20) * 0.05, 0.99].round(2)
RV_SCALE = 0.001
MC_DRAWS = 4096


def input_prefixes(repo: Path, out: Path):
    """Remove every normalized observation after the floored hourly origin."""
    paths = pd.read_csv(repo / "data/paths.csv.gz")
    contracts = pd.read_csv(
        repo / "data/contracts.csv.gz", keep_default_na=False
    ).set_index("ticker")
    hourly = pd.read_csv(repo / "data/hourly.csv.gz")
    panel = pd.read_csv(out / "targets.csv")
    prefixes = {}
    for ticker, rows in panel[panel.split.isin(["validation", "test"])].groupby(
        "ticker"
    ):
        row = rows.iloc[0]
        past = paths[
            (paths.ticker == ticker) & (paths.time <= row.origin_ts)
        ].sort_values("time")
        past = past.loc[past.mid.first_valid_index() :].copy()
        past[["mid", "spread"]] = past[["mid", "spread"]].ffill()
        quote = hourly[(hourly.ticker == ticker) & (hourly.ts == row.origin_ts)].iloc[0]
        opened = pd.Timestamp(contracts.loc[ticker, "open_time"]).timestamp()
        # Price-column name is checked rather than silently substituting logits.
        price = past.mid.to_numpy()
        spread = past.spread.to_numpy()
        ts = past.time.to_numpy()
        if ts[-1] < row.origin_ts:
            ts = np.r_[ts, row.origin_ts]
            price = np.r_[price, row.p]
            spread = np.r_[spread, quote.ask - quote.bid]
        clock = (ts - opened) / (row.life_hours * 3600)
        assert len(price) >= 8 and np.all(np.diff(clock) >= 0)
        assert ts.max() <= row.origin_ts
        assert past.quote_ts.max() <= row.origin_ts
        assert np.isfinite(price).all() and np.isfinite(spread).all()
        prefixes[ticker] = dict(
            price=price,
            spread=spread,
            clock=clock,
            life_hours=float(row.life_hours),
            origin_ts=float(row.origin_ts),
        )
    return prefixes


def brownian(prefix):
    """Expected hourly quote RV, including the last observed quote in increment 1."""
    price, spread, clock = (prefix[k] for k in ["price", "spread", "clock"])
    m, v = 0.0, 1.0 + 0.8 * clock[0]
    previous = clock[0]
    for p, width, t in zip(price, spread, clock, strict=True):
        remaining = 1 - 0.8 * t
        z = ndtri(np.clip(p, 0.001, 0.999))
        density = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        noise = remaining * (max(0.005, width / np.sqrt(12)) / max(0.01, density)) ** 2
        pred_v = v + 0.8 * (t - previous)
        gain = pred_v / (pred_v + noise)
        m += gain * (np.sqrt(remaining) * z - m)
        v = (1 - gain) * pred_v
        previous = t
    life = prefix["life_hours"]
    future = clock[-1] + np.arange(1, 25) / life
    # All scored horizons precede scheduled resolution; longer unused paths
    # can reach it, so stop the information clock at one (terminal jump excluded).
    future = np.minimum(future, 1.0)
    rng = np.random.default_rng(SEED)
    normal = rng.standard_normal((MC_DRAWS // 2, 49))
    normal = np.r_[normal, -normal]
    initial = m + np.sqrt(v) * normal[:, :1]
    increment = np.sqrt(0.8 * np.diff(np.r_[clock[-1], future])) * normal[:, 1:25]
    w = initial + np.cumsum(increment, axis=1)
    latent = ndtr(w / np.sqrt(1 - 0.8 * future))
    # The original filter's quote-noise rule, held at its origin value.
    quote_sd = max(0.005, spread[-1] / np.sqrt(12))
    quotes = np.clip(latent + quote_sd * normal[:, 25:], 0.001, 0.999)
    changes = np.diff(np.c_[np.full(MC_DRAWS, price[-1]), quotes], axis=1)
    rv = np.cumsum(changes**2, axis=1)
    paired = (rv[: MC_DRAWS // 2] + rv[MC_DRAWS // 2 :]) / 2
    return {
        h: (
            float(rv[:, h - 1].mean()),
            float(paired[:, h - 1].std(ddof=1) / np.sqrt(MC_DRAWS // 2)),
        )
        for h in HORIZONS
    }


def synthetic_batch(rng, size):
    """Original information/quote-noise prior at nonuniform observation times."""
    from marketstudy.gbc import encode

    horizon = rng.choice(HORIZONS, size=size)
    low = np.maximum(48, 4 * horizon + 4)
    life = np.exp(rng.uniform(np.log(low), np.log(17520)))
    origin = rng.uniform(0.74, 0.75, size)
    past = origin[:, None] * np.linspace(0, 1, 76)
    future = origin[:, None] + np.arange(1, 25)[None] / life[:, None]
    future = np.minimum(future, 1.0)
    clock = np.c_[past, future]
    power = rng.uniform(0.65, 1.6, (size, 1))
    terminal_var = rng.uniform(0.03, 0.55, (size, 1))
    info = (1 - terminal_var) * clock**power
    increments = np.sqrt(np.maximum(np.diff(info), 0)) * rng.standard_normal((size, 99))
    w0 = rng.normal(0, 0.95, (size, 1))
    w = w0 + np.c_[np.zeros(size), increments.cumsum(axis=1)]
    latent = ndtr(w / np.sqrt(1 - info))
    spread = np.clip(
        rng.lognormal(-3.7, 0.9, (size, 1)) * rng.lognormal(0, 0.3, latent.shape),
        0.002,
        0.35,
    )
    quoted = np.clip(
        latent + rng.normal(size=latent.shape) * spread * 0.35, 0.001, 0.999
    )
    rv = np.cumsum(np.diff(quoted[:, 75:], axis=1) ** 2, axis=1)[
        np.arange(size), horizon - 1
    ]
    patch = encode(quoted[:, :76], spread[:, :76])
    tau = rng.uniform(0.001, 0.999, size)
    condition = np.c_[origin, horizon / life, np.log(life) / 10, ndtri(tau)].astype(
        "float32"
    )
    return (
        patch,
        condition,
        np.log1p(rv / RV_SCALE).astype("float32"),
        tau.astype("float32"),
    )


def train(out: Path):
    import torch
    from marketstudy.gbc import QuantileNetwork

    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = QuantileNetwork().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    started = time.perf_counter()
    for start in range(0, SIMULATIONS, 512):
        patch, condition, target, tau = synthetic_batch(
            rng, min(512, SIMULATIONS - start)
        )
        prediction = net(
            net.summary(torch.from_numpy(patch)), torch.from_numpy(condition)
        )
        error = torch.from_numpy(target) - prediction
        tau = torch.from_numpy(tau)
        loss = torch.maximum(tau * error, (tau - 1) * error).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        if start % (512 * 250) == 0:
            print(
                f"Volatility GBC {start:,}/{SIMULATIONS:,}, loss={loss.item():.4f}",
                flush=True,
            )
    checkpoint = dict(
        state=net.state_dict(),
        simulations=SIMULATIONS,
        seed=SEED,
        target="log1p(hourly realized variance / 0.001)",
        scale=RV_SCALE,
    )
    torch.save(checkpoint, out / "gbc-volatility.pt")
    metadata = dict(
        simulations=SIMULATIONS,
        seed=SEED,
        seconds=time.perf_counter() - started,
        checkpoint_sha256=hashlib.sha256(
            (out / "gbc-volatility.pt").read_bytes()
        ).hexdigest(),
        real_training_labels=0,
        torch_version=torch.__version__,
        simulator="Original GBC prior on a grid of 76 prefix quotes and 24 future hourly quotes",
    )
    (out / "runtime-GBC-training.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


class GBC:
    def __init__(self, out):
        import torch
        from marketstudy.gbc import QuantileNetwork

        self.net = QuantileNetwork().eval()
        checkpoint = torch.load(
            out / "gbc-volatility.pt", map_location="cpu", weights_only=True
        )
        self.net.load_state_dict(checkpoint["state"])

    def predict(self, prefix):
        import torch
        from marketstudy.gbc import encode

        patch = encode(prefix["price"][None], prefix["spread"][None])
        result = {}
        with torch.inference_mode():
            summary = self.net.summary(torch.from_numpy(patch)).expand(
                len(QUANTILES), -1
            )
            for h in HORIZONS:
                condition = np.column_stack(
                    [
                        np.broadcast_to(
                            [
                                prefix["clock"][-1],
                                h / prefix["life_hours"],
                                np.log(prefix["life_hours"]) / 10,
                            ],
                            (len(QUANTILES), 3),
                        ),
                        ndtri(QUANTILES),
                    ]
                )
                z = self.net(
                    summary, torch.tensor(condition, dtype=torch.float32)
                ).numpy()
                q = RV_SCALE * np.expm1(
                    np.clip(np.sort(z.astype(float)), 0, np.log1p(h / RV_SCALE))
                )
                mean = np.trapezoid(np.r_[q[0], q, q[-1]], np.r_[0, QUANTILES, 1])
                result[h] = (max(float(mean), FLOOR), q)
        return result


def run(repo: Path, out: Path, retrain=False):
    if retrain or not (out / "gbc-volatility.pt").exists():
        train(out)
    prefixes = input_prefixes(repo, out)
    engine = GBC(out)
    rows, quantiles, inputs = [], [], []
    for ticker, prefix in prefixes.items():
        bm = brownian(prefix)
        gbc = engine.predict(prefix)
        for h in HORIZONS:
            rows.extend(
                [
                    dict(
                        ticker=ticker,
                        model="Brownian",
                        variant="default",
                        horizon=h,
                        prediction=max(bm[h][0], FLOOR),
                        mc_se=bm[h][1],
                        family="structural",
                    ),
                    dict(
                        ticker=ticker,
                        model="GBC",
                        variant="default",
                        horizon=h,
                        prediction=gbc[h][0],
                        mc_se=np.nan,
                        family="structural",
                    ),
                ]
            )
            quantiles.append(
                dict(
                    ticker=ticker,
                    horizon=h,
                    **{
                        f"q{a:.2f}": v
                        for a, v in zip(QUANTILES, gbc[h][1], strict=True)
                    },
                )
            )
        inputs.append(
            dict(
                ticker=ticker,
                observations=len(prefix["price"]),
                origin_ts=prefix["origin_ts"],
                life_hours=prefix["life_hours"],
                origin_fraction=prefix["clock"][-1],
                last_price=prefix["price"][-1],
            )
        )
    pd.DataFrame(rows).to_csv(out / "forecast-structural.csv", index=False)
    pd.DataFrame(quantiles).to_csv(out / "quantiles-GBC.csv.gz", index=False)
    pd.DataFrame(inputs).to_csv(out / "structural-inputs.csv", index=False)
    print(
        f"Structural models: {len(prefixes)} contracts, {len(rows)} forecasts",
        flush=True,
    )
