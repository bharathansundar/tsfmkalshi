"""Compute the primary and secondary analyses shown on slides R1–R5."""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import chi2, t

from . import CFG, FM, MODELS, RESULTS
from .geometry import logits
from .inference import (
    Clusters,
    clustered_regression,
    contrast,
    horizon_test,
    interval,
    reliability,
)

H2 = CFG["origins"][1]


def save(name, rows):
    pd.DataFrame(rows).to_csv(RESULTS / f"{name}.csv", index=False)


def read_all(kind):
    frames = [pd.read_csv(RESULTS / f"{kind}-{m}.csv.gz") for m in MODELS[2:]]
    key = ["ticker", "origin"] + (["horizon"] if kind == "prices" else [])
    keys = frames[0].set_index(key).sort_index().index
    if keys.has_duplicates or not all(
        f.set_index(key).sort_index().index.equals(keys) for f in frames
    ):
        raise ValueError(f"Unpaired or duplicate {kind} forecasts")
    return pd.concat(frames, ignore_index=True)


def outcome_scores():
    df = read_all("outcomes")
    market = df[df.model == "Brownian"].assign(model="Market", q=lambda d: d.p)
    df = pd.concat([df, market], ignore_index=True)
    for _, rows in df.groupby(["model", "origin"]):
        val = rows[rows.split == "validation"]
        a, b = clustered_regression(val, logits(val.q), val.y, logistic=True, calibration=True)
        df.loc[rows.index, "adjusted"] = expit(a + b * logits(rows.q))
    recal = df[df.model == "Market"].assign(model="Recalibrated", q=lambda d: d.adjusted)
    df = pd.concat([df, recal], ignore_index=True)
    for name in ["q", "adjusted"]:
        df["brier_" + name] = (df[name] - df.y) ** 2
    q = df.q.clip(1.0e-6, 1 - 1.0e-6)
    df["log_loss"] = -(df.y * np.log(q) + (1 - df.y) * np.log1p(-q))
    scores = df.groupby(["split", "origin", "model", "event"])[["brier_q", "log_loss"]].mean()
    scores = scores.groupby(["split", "origin", "model"]).mean()
    scores.to_csv(RESULTS / "proper-scores.csv")
    val = scores.loc[("validation", H2)].brier_q
    best = val.loc[FM].idxmin()
    best_path = val.loc[MODELS[2:]].idxmin()
    return df[df.split == "test"].copy(), best, best_path


def secondary():
    price = read_all("prices").query("split == 'test'")
    records = []
    for h, sub in price.groupby("horizon"):
        ref = sub[sub.model == "Brownian"].set_index("ticker").null_crps
        for name, rows in sub.groupby("model"):
            c = Clusters(rows.event)
            base = c.totals(ref.loc[rows.ticker])
            score = c.totals(rows.crps)
            skill = interval(
                1 - score.mean() / base.mean(), 1 - (c.draws @ score) / (c.draws @ base)
            )
            coef, cov, df = clustered_regression(rows, rows.drift, rows.change)
            half = t.ppf(0.975, df) * np.sqrt(cov[1, 1])
            records.append(
                dict(
                    model=name,
                    horizon=h,
                    events=c.n,
                    contracts=len(rows),
                    slope=coef[1],
                    slope_lo=coef[1] - half,
                    slope_hi=coef[1] + half,
                    mean_drift=c.totals(rows.drift).mean(),
                    mean_width=c.totals(rows.width).mean(),
                    **skill,
                )
            )
    save("price-test", records)


def evaluate():
    test, best, best_path = outcome_scores()
    scores = test.groupby(["origin", "model", "event"]).brier_q.mean().unstack("model")
    forest, calibration, curves, murphy = [], [], [], []
    for h, rows in test.groupby("origin"):
        losses = scores.loc[h]
        for m in MODELS[1:]:
            forest.append(dict(origin=h, model=m, **contrast(100 * (losses[m] - losses.Market))))
        market = rows[rows.model == "Market"]
        coef, cov, df = clustered_regression(market, logits(market.q), market.y, logistic=True)
        diff = coef - [0, 1]
        ci = t.ppf(0.975, df) * np.sqrt(np.diag(cov))
        calibration.append(
            dict(
                origin=h,
                a=coef[0],
                a_se=np.sqrt(cov[0, 0]),
                a_lo=coef[0] - ci[0],
                a_hi=coef[0] + ci[0],
                b=coef[1],
                b_se=np.sqrt(cov[1, 1]),
                b_lo=coef[1] - ci[1],
                b_hi=coef[1] + ci[1],
                p_value=chi2.sf(diff @ np.linalg.pinv(cov) @ diff, 2),
            )
        )
        for m, group in rows.groupby("model"):
            if m != "Market" and h != H2:
                continue
            bins, components = reliability(group)
            curves.extend(bins.assign(model=m, origin=h).to_dict("records"))
            if h == H2:
                for term, v in components.items():
                    murphy.append(dict(model=m, component=term, **v))
    save("primary-forest", forest)
    save("mz-calibration", calibration)
    save("reliability", curves)
    save("murphy", murphy)
    adjusted = (
        test[test.origin == H2].groupby(["model", "event"]).brier_adjusted.mean().unstack("model")
    )
    losses = scores.loc[H2]
    gains = []
    for m in MODELS[2:]:
        raw = 100 * (losses.Market - losses[m]).mean()
        after = 100 * (adjusted.Market - adjusted[m]).mean()
        uncertainty = contrast(100 * (adjusted.Market - adjusted[m]))
        gains.append(
            dict(
                model=m,
                raw=raw,
                after=after,
                after_lo=uncertainty["lo"],
                after_hi=uncertainty["hi"],
                share=(raw - after) / raw if raw > 0 else np.nan,
            )
        )
    save("recalibration", gains)
    primary = []
    for i, (left, right) in enumerate([(best, "Market"), (best, "Recalibrated"), ("GBC", best)], 1):
        primary.append(
            dict(
                comparison=f"C{i}",
                left=left,
                right=right,
                **contrast(100 * (losses[left] - losses[right])),
            )
        )
    rank = sorted(primary, key=lambda c: c["p_value"])
    prev = 0.0
    for i, row in enumerate(rank):
        prev = max(prev, min(1.0, (len(rank) - i) * row["p_value"]))
        row["holm_p"] = prev
    save("comparisons", primary)
    summary = dict(
        best_foundation=best,
        best_path=best_path,
        horizon_p=horizon_test((scores[best] - scores.Market).unstack("origin")),
        raw_interval_escape=test.raw_outside.dropna().mean(),
        raw_interval_n=int(test.raw_outside.count()),
    )
    (RESULTS / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    secondary()


if __name__ == "__main__":
    evaluate()
