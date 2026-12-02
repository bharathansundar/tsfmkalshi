"""Science and Technology volatility extension; original outcome pipeline unchanged."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies/science-tech-volatility"
MODELS = ("Brownian", "Chronos-2", "TabPFN-TS", "GBC")
