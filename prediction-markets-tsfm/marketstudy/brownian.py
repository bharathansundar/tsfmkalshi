"""Gaussian belief filtering in probit coordinates with a terminal information jump."""

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri

from . import CFG
from .geometry import LEVELS


def probit_to_logit(z):
    return log_ndtr(z) - log_ndtr(-z)


def forecast(p, spread, start, origin, targets):
    # Fix diffusion and terminal shock variances ex ante (total variance one).
    dt = 0.8 / CFG["steps"]
    m, v = 0.0, 1.0 + start * dt
    for step, (price, width) in enumerate(zip(p, spread), start):
        rem = 1 - dt * step
        z = ndtri(np.clip(price, 0.001, 0.999))
        density = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        noise = rem * (max(0.005, width / np.sqrt(12)) / max(0.01, density)) ** 2
        pred_v = v + (step > start) * dt
        gain = pred_v / (pred_v + noise)
        m += gain * (np.sqrt(rem) * z - m)
        v = (1 - gain) * pred_v
    q = ndtr(m / np.sqrt(v + 1 - dt * origin))
    quantiles, null = [], []
    for t in targets:
        variance = v + (t - origin) * dt
        remaining = 1 - dt * t
        shock = np.sqrt(variance) * ndtri(LEVELS)
        quantiles.append(probit_to_logit((m + shock) / np.sqrt(remaining)))
        # Shift the belief location to make the predictive probability mean p_t.
        center = ndtri(p[-1]) * np.sqrt(variance + remaining)
        null.append(probit_to_logit((center + shock) / np.sqrt(remaining)))
    return q, quantiles, null
