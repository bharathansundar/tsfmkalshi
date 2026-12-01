"""Prediction-market forecasts and event-level evaluation."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "study.toml").open("rb") as stream:
    CFG = tomllib.load(stream)
DATA, RESULTS, FIGS = (ROOT / name for name in ("data", "results", "figs"))

MODELS = ["Market", "Recalibrated", "Brownian", "Chronos-2", "TabPFN-TS", "GBC"]
FM = MODELS[3:5]
