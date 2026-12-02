"""Rebuild all original-model reports offline from the saved forecasts.

Run in a fresh checkout if you want to retain the committed PDF/CSV bytes.
This regenerates statistics, figures, individual decks and the combined talk.
It does not collect data, download weights or fit/forecast any model.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = {
    "economics": "Economics",
    "politics": "Politics",
    "climate-and-weather": "Climate and Weather",
}


def run(*args):
    print("\n> " + " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


def main():
    run("-m", "unittest", "discover", "-s", "tests", "-v")
    for slug in [None, *CATEGORIES]:
        study = ROOT if slug is None else ROOT / "studies" / slug
        for stage in ["evaluate", "figures"]:
            run("scripts/replicate.py", "--root", study, "--stage", stage)
        if slug is None:
            run("-m", "marketstudy.presentation")
        else:
            run("scripts/category_presentation.py", "--source", ROOT, "--root", study)
            run("scripts/verify_replication.py", "--source", ROOT, "--root", study, "--deck")
    summary = ["scripts/category_summary.py"]
    for slug, category in CATEGORIES.items():
        summary += ["--root", ROOT / "studies" / slug, "--expected-category", category]
    run(*summary, "--output", "results/category-summary")
    run("-m", "volatilitystudy", "--reports-only")
    run("scripts/multicategory_presentation.py")
    print("All four category reports, Science/Tech volatility and the combined presentation were rebuilt offline.")


if __name__ == "__main__":
    main()
