"""Generative Bayesian computation with an amortized conditional quantile network.

A unit Brownian belief is observed in a random information clock. An independent
Gaussian shock reveals the residual information at maturity. Quote noise is added
only after computing the latent martingale probability.
"""

import numpy as np
import torch
from scipy.special import ndtr, ndtri
from torch import nn

from . import CFG, RESULTS
from .geometry import LEVELS, logits

N_PATCH = 8
MODEL = RESULTS / "gbc.pt"


def encode(p, spread):
    """Eight chronological patches; all inputs end at the forecast origin."""
    x = logits(p)
    patches = []
    for block in np.array_split(np.arange(x.shape[1]), N_PATCH):
        vals = x[:, block]
        patches.append(
            np.stack(
                (vals[:, 0], vals[:, -1], vals.mean(1), vals.std(1), spread[:, block].mean(1)),
                axis=-1,
            )
        )
    return np.stack(patches, axis=1).astype("float32")


def simulate(rng, size, origin, steps):
    clock = np.arange(steps + 1) / steps
    power = rng.uniform(0.65, 1.6, (size, 1))
    terminal_var = rng.uniform(0.03, 0.55, (size, 1))
    info = (1 - terminal_var) * clock**power
    increments = np.sqrt(np.diff(info)) * rng.standard_normal((size, steps))
    w0 = rng.normal(0, 0.95, (size, 1))
    w = w0 + np.c_[np.zeros(size), increments.cumsum(1)]
    latent = w / np.sqrt(1 - info)
    spread = np.clip(
        rng.lognormal(-3.7, 0.9, (size, 1)) * rng.lognormal(0, 0.3, latent.shape), 0.002, 0.35
    )
    quoted = np.clip(ndtr(latent) + rng.normal(size=latent.shape) * spread * 0.35, 0.001, 0.999)
    wt = w[:, -1] + np.sqrt(terminal_var[:, 0]) * rng.standard_normal(size)
    future = rng.integers(origin + 1, steps, size)
    future_x = logits(quoted[np.arange(size), future])
    return (encode(quoted[:, : origin + 1], spread[:, : origin + 1]), future, wt, future_x)


class QuantileNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Linear(5, 16)
        self.position = nn.Parameter(torch.zeros(1, N_PATCH, 16))
        self.encoder = nn.TransformerEncoderLayer(
            16, 2, 32, dropout=0, batch_first=True, activation="gelu"
        )
        self.head = nn.Sequential(nn.Linear(16 + 4, 32), nn.GELU(), nn.Linear(32, 1))

    def summary(self, patch):
        return self.encoder(self.patch(patch) + self.position)[:, -1]

    def forward(self, summary, condition):
        return self.head(torch.cat([summary, condition], dim=-1)).squeeze(-1)


def train():
    rng = np.random.default_rng(CFG["seed"])
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(2)
    net = QuantileNetwork().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    nsteps = CFG["steps"]
    n = CFG["simulations"]
    for start in range(0, n, 512):
        size = min(512, n - start)
        origin = int(rng.choice(CFG["origins"]))
        patch, future, wt, xf = simulate(rng, size, origin, nsteps)
        # Every simulation supplies independent random quantile levels for both targets.
        level = rng.uniform(0.001, 0.999, (2, size))
        conditions = np.column_stack(
            [
                np.full(2 * size, origin / nsteps),
                np.r_[np.ones(size), future / nsteps],
                np.repeat([1.0, 0.0], size),
                ndtri(level.ravel()),
            ]
        )
        summary = net.summary(torch.from_numpy(patch)).repeat(2, 1)
        pred = net(summary, torch.tensor(conditions, dtype=torch.float32))
        err = torch.tensor(np.r_[wt, xf], dtype=torch.float32) - pred
        tau = torch.tensor(level.ravel(), dtype=torch.float32)
        loss = torch.maximum(tau * err, (tau - 1) * err).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        if start % (512 * 250) == 0:
            print(f"GBC   {start:,}/{n:,} paths", flush=True)
    tmp = MODEL.with_suffix(".part")
    torch.save(
        {
            "state": net.state_dict(),
            "simulations": n,
            "seed": CFG["seed"],
            "steps": nsteps,
            "origins": CFG["origins"],
        },
        tmp,
    )
    tmp.replace(MODEL)


class GBC:
    def __init__(self):
        checkpoint = torch.load(MODEL, map_location="cpu", weights_only=True)
        self.net = QuantileNetwork().eval()
        self.net.load_state_dict(checkpoint["state"])

    @torch.inference_mode()
    def predict(self, p, spread, origin, targets):
        patch = encode(p[None], spread[None])
        summary = self.net.summary(torch.from_numpy(patch)).expand(len(LEVELS), -1)
        forecasts = []
        for t in [CFG["steps"], *targets]:
            terminal = t == CFG["steps"]
            features = np.column_stack(
                [
                    np.broadcast_to(
                        [origin / CFG["steps"], t / CFG["steps"], terminal], (len(LEVELS), 3)
                    ),
                    ndtri(LEVELS),
                ]
            )
            out = self.net(summary, torch.tensor(features, dtype=torch.float32)).numpy()
            forecasts.append(np.sort(out))
        q = 1 - np.interp(0.0, forecasts[0], LEVELS, left=0.0, right=1.0)
        return q, forecasts[1:]


if __name__ == "__main__":
    train()
