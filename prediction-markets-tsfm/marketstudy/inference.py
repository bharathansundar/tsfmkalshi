"""Event-balanced scores, paired cluster contrasts, calibration and reliability bins."""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2, t

from . import CFG


class Clusters:
    """A bootstrap draw assigns a single multiplicity to every row of an event."""

    def __init__(self, events):
        ids, self.codes, counts = np.unique(events, return_inverse=True, return_counts=True)
        self.n = len(ids)
        self.weight = 1 / counts[self.codes]
        self.draws = (
            np.random.default_rng(CFG["seed"]).multinomial(
                self.n, np.ones(self.n) / self.n, size=CFG["bootstrap_draws"]
            )
            / self.n
        )

    def totals(self, x):
        return np.bincount(self.codes, weights=self.weight * np.asarray(x), minlength=self.n)

    def interval(self, x):
        a = self.totals(x)
        return interval(a.mean(), self.draws @ a)


def interval(point, draws):
    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return dict(value=float(point), lo=float(lo), hi=float(hi))


def clustered_regression(frame, predictor, response, logistic=False, calibration=False):
    """Weighted two-parameter fit; event score-sum sandwich (finite-G correction)."""
    x = np.column_stack([np.ones(len(frame)), predictor])
    y = np.asarray(response)
    c = Clusters(frame.event)
    w = c.weight
    if logistic:
        # Tiny fixed ridge to the identity for validation mappings, including separation.
        penalty = 0.1 if calibration else 0.0
        prior = np.array([0.0, 1.0])

        def objective(b):
            z = x @ b
            loss = w @ (np.logaddexp(0, z) - y * z) + 0.5 * penalty * np.sum((b - prior) ** 2)
            grad = x.T @ (w * (expit(z) - y)) + penalty * (b - prior)
            return loss, grad

        fit = minimize(objective, prior, jac=True, method="BFGS", options={"gtol": 1.0e-7})
        if not fit.success and np.linalg.norm(fit.jac) > 1.0e-4:
            raise ValueError(f"Calibration fit failed: {fit.message}")
        coef = fit.x
        if calibration:
            return coef
        pred = expit(x @ coef)
        curvature = pred * (1 - pred)
    else:
        coef = np.linalg.lstsq(np.sqrt(w)[:, None] * x, np.sqrt(w) * y, rcond=None)[0]
        pred = x @ coef
        curvature = np.ones(len(x))
    bread = np.linalg.pinv(x.T @ ((w * curvature)[:, None] * x))
    meat = np.column_stack([c.totals((y - pred) * col) for col in x.T])
    cov = bread @ (meat.T @ meat) @ bread * (c.n / (c.n - 1))
    return coef, cov, c.n - 1


def contrast(delta):
    """Rows are events, each entry a contract-average paired loss difference."""
    delta = np.asarray(delta)
    n = len(delta)
    mean = delta.mean()
    se = delta.std(ddof=1) / np.sqrt(n)
    stat = mean / se if se > 0 else (0.0 if mean == 0 else np.copysign(np.inf, mean))
    return {
        **Clusters(np.arange(n)).interval(delta),
        "t": stat,
        "p_value": 2 * t.sf(abs(stat), n - 1),
        "events": n,
    }


def reliability(rows):
    """Fixed equal-count forecast bins with event-balanced mass and frequencies."""
    rows = rows.sort_values(["q", "ticker"]).reset_index(drop=True)
    clusters = Clusters(rows.event)
    bins = np.arange(len(rows)) * min(10, len(rows)) // len(rows)
    mask = np.eye(max(bins) + 1)[bins]

    def by_bin(x):
        return np.column_stack([clusters.totals(x * col) for col in mask.T])

    mass, wins, prob = by_bin(1.0), by_bin(rows.y), by_bin(rows.q)

    def components(weights):
        counts, sy, sq = weights @ mass, weights @ wins, weights @ prob
        with np.errstate(invalid="ignore", divide="ignore"):
            observed, predicted = sy / counts, sq / counts
        base = sy.sum(axis=-1, keepdims=True) / counts.sum(axis=-1, keepdims=True)
        rel = np.nansum(counts * (observed - predicted) ** 2, axis=-1)
        res = np.nansum(counts * (observed - base) ** 2, axis=-1)
        return observed, predicted, rel, res

    obs, pred, rel, res = components(np.ones(clusters.n) / clusters.n)
    boots, _, brel, bres = components(clusters.draws)
    return (
        pd.DataFrame(
            [
                dict(
                    bin=i + 1,
                    q=pred[i],
                    **interval(obs[i], boots[:, i]),
                    count=int(mask[:, i].sum()),
                )
                for i in range(len(obs))
            ]
        ),
        dict(REL=interval(rel, brel), RES=interval(res, bres)),
    )


def horizon_test(event_deltas):
    """Joint paired Wald test of equal gains across all three origins."""
    d = np.diff(event_deltas.dropna().to_numpy(), axis=1)
    avg = d.mean(0)
    cov = np.cov(d.T) / len(d)
    rank = np.linalg.matrix_rank(cov)
    return chi2.sf(avg @ np.linalg.pinv(cov) @ avg, rank) if rank else 1.0
