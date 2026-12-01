"""Shared probability transforms and quadrature for discrete quantile forecasts."""

import numpy as np
from scipy.special import expit, logit

LEVELS = np.r_[0.01, np.arange(1, 20) * 0.05, 0.99].round(2)
LEVELS.setflags(write=False)


def logits(p):
    return logit(np.clip(p, 0.001, 0.999))


def integrate(values, levels=LEVELS):
    """Piecewise-linear quantile quadrature with constant end tails."""
    return np.trapezoid(
        np.concatenate([values[..., :1], values, values[..., -1:]], axis=-1),
        np.r_[0, levels, 1],
        axis=-1,
    )


def probability(qx):
    return integrate(expit(qx))


def crps(qx, realized):
    levels = np.r_[0.0, LEVELS, 1.0]
    extended = np.concatenate([qx[..., :1], qx, qx[..., -1:]], axis=-1)
    error = np.asarray(realized)[..., None] - extended
    return 2 * np.trapezoid(np.maximum(levels * error, (levels - 1) * error), levels, axis=-1)
