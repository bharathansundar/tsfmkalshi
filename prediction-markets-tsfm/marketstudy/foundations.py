"""Local inference with release-pinned Chronos-2 and original TabPFN-TS v2."""

import hashlib
import os

import numpy as np
import pandas as pd

from . import CFG, ROOT
from .geometry import LEVELS

WEIGHTS = ROOT / ".cache" / "weights"
CHRONOS_REV = "95a9710e2596287d08352589f42634fa5abdf0a7"
TAB_REV = "213f8e38ec399a2a385fa46cab6f22b95cd90de8"
TAB_FILE = "tabpfn-v2-regressor-2noar4o2.ckpt"


SHA256 = {
    "config.json": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "model.safetensors": "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42",
    TAB_FILE: "e2d4a06eeb4521dee71fc68d819e277ffb97614cc3695dc9ac3030dd9da36c21",
}


def verified(path):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == SHA256[path.name]


def download():
    from huggingface_hub import hf_hub_download

    for model, rev, files, path in [
        (
            "amazon/chronos-2",
            CHRONOS_REV,
            ["config.json", "model.safetensors"],
            WEIGHTS / "chronos",
        ),
        ("Prior-Labs/TabPFN-v2-reg", TAB_REV, [TAB_FILE], WEIGHTS),
    ]:
        for name in files:
            if verified(path / name):
                continue
            hf_hub_download(model, name, revision=rev, local_dir=path, force_download=True)
            if not verified(path / name):
                raise ValueError(f"Unexpected checkpoint digest for {name}")


class Chronos:
    def __init__(self):
        from chronos import Chronos2Pipeline

        self.net = Chronos2Pipeline.from_pretrained(str(WEIGHTS / "chronos"), device_map="cpu")

    def predict(self, x, spread, volume, start, origin):
        future = np.arange(origin + 1, CFG["steps"])
        remaining = 1 - np.arange(start, origin + 1) / CFG["steps"]
        context = dict(
            target=x.astype("float32"),
            past_covariates=dict(remaining=remaining, spread=spread, volume=np.log1p(volume)),
            future_covariates=dict(remaining=1 - future / CFG["steps"]),
        )
        q, _ = self.net.predict_quantiles(
            [context],
            prediction_length=len(future),
            quantile_levels=LEVELS.tolist(),
            cross_learning=False,
        )
        return np.sort(q[0].cpu().numpy()[0], axis=-1)


class TabPFN:
    def __init__(self):
        os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
        from tabpfn import TabPFNRegressor
        from tabpfn.base import RegressorModelSpecs, initialize_tabpfn_model
        from tabpfn_time_series.features import AutoSeasonalFeature

        spec = initialize_tabpfn_model(
            model_path=WEIGHTS / TAB_FILE, which="regressor", fit_mode="fit_preprocessors"
        )
        self.model = TabPFNRegressor(
            model_path=RegressorModelSpecs(*spec),
            n_estimators=1,
            random_state=CFG["seed"],
            device="cpu",
            n_jobs=1,
        )
        self.seasonal = AutoSeasonalFeature()

    def predict(self, x, spread, volume, start, origin):
        # The official features infer periods from the observed target only. The
        # running index is equivalent to time remaining on this fixed clock.
        n = CFG["steps"] - start
        frame = pd.DataFrame(
            {
                "target": np.r_[x, np.full(n - len(x), np.nan)],
                "remaining": 1 - np.arange(start, CFG["steps"]) / CFG["steps"],
            }
        )
        features = self.seasonal.generate(frame).drop(columns="target").to_numpy()
        self.model.fit(features[: len(x)], x)
        out = self.model.predict(
            features[len(x) :], output_type="quantiles", quantiles=LEVELS.tolist()
        )
        return np.sort(np.asarray(out).T, axis=-1)


if __name__ == "__main__":
    download()
