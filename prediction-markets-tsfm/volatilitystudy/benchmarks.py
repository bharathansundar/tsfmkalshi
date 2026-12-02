"""Seven transparent market-volatility controls, with train-only level estimates."""

import json
import numpy as np
import pandas as pd

from .data import load_histories, features, weights, HORIZONS, FLOOR


def run(out):
    histories = load_histories(out)
    training = []
    for ticker, hist in histories.items():
        if hist["split"] != "train":
            continue
        for end in range(16, 104):
            x = features(hist, end)
            if x is None or not np.isfinite(x).all():
                continue
            for h in HORIZONS:
                future = hist["rv"][end : end + h // 3]
                if len(future) != h // 3 or not np.isfinite(future).all():
                    continue
                training.append(
                    dict(
                        ticker=ticker,
                        event=hist["event"],
                        end=end,
                        horizon=h,
                        target=future.mean(),
                        **{f"x{j}": v for j, v in enumerate(x)},
                    )
                )
    training = pd.DataFrame(training)
    training.to_csv(out / "benchmark-training.csv.gz", index=False)
    six = training[training.horizon == 6]
    scale = float(np.average(six.target, weights=weights(six)))
    state = float(
        np.average(six.target / np.maximum(six.x3, 0.001), weights=weights(six))
    )
    rows = []
    for ticker, hist in histories.items():
        if hist["split"] not in ["validation", "test"]:
            continue
        a = hist["rv"][:96]
        valid = np.isfinite(a)
        x = features(hist)
        base = {
            "Training mean": scale,
            "Last block": a[valid][-1],
            "Trailing 12h": x[1],
            "Trailing 48h": x[2],
            "Price uncertainty": state * x[3],
        }
        for half in [12, 48]:
            lag = np.arange(len(a) - 1, -1, -1) * 3
            base[f"EWMA {half}h"] = np.average(
                a[valid], weights=(2.0 ** (-lag / half))[valid]
            )
        for h in HORIZONS:
            for model, value in base.items():
                rows.append(
                    dict(
                        ticker=ticker,
                        model=model,
                        variant="default",
                        horizon=h,
                        prediction=max(float(value * h / 3), FLOOR),
                        family="benchmark",
                    )
                )
    pd.DataFrame(rows).to_csv(out / "forecast-benchmarks.csv", index=False)
    parameters = dict(
        mean_three_hour_rv=scale,
        price_uncertainty_coefficient=state,
        events=training.event.nunique(),
        training_windows=len(training),
    )
    (out / "benchmark-parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n"
    )
