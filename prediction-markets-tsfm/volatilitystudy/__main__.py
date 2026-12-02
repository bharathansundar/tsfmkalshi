"""Rebuild saved volatility results, or reproduce every model from source data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

from . import ROOT, STUDY

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


def manifest(out, study):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    source = Path(__file__).parent
    record = {
        "base_branch": "codex/multi-category-results",
        "base_commit": "f09ace9aaf46d714072c0ef941684b3689f23a14",
        "category": "Science and Technology",
        "protocol_sha256": sha(study / "protocol.json"),
        "source_sha256": {p.name: sha(p) for p in sorted(source.glob("*.py"))},
        "result_sha256": {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
        "input_sha256": json.loads((out / "input-hashes.json").read_text()),
    }
    (study / "provenance/manifest.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports-only",
        action="store_true",
        help="Use saved direct-volatility forecasts; no model fitting or inference",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Directory containing original pinned foundation-model weights",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=STUDY / "results",
        help="Results directory (default: committed study)",
    )
    parser.add_argument(
        "--figure-root",
        type=Path,
        default=ROOT / "figs/science-tech-volatility",
        help="Compact presentation figure directory",
    )
    args = parser.parse_args()
    if not args.reports_only and args.weights is None:
        parser.error(
            "Full reproduction requires --weights PATH; use --reports-only for offline reports"
        )
    out = args.out.resolve()
    study = out.parent
    out.mkdir(parents=True, exist_ok=True)
    (study / "provenance").mkdir(exist_ok=True)
    for relative in [
        "protocol.json",
        "provenance/initial-protocol.json",
        "provenance/initial-selection.json",
    ]:
        target = study / relative
        source = STUDY / relative
        if target.resolve() != source.resolve():
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise ValueError(f"Protocol mismatch: {target}")
            shutil.copy2(source, target)
    from . import audit, benchmarks, data, diagnostics, evaluate, report

    if args.reports_only:
        if (
            out != (STUDY / "results").resolve()
            and not (out / "forecast-structural.csv").exists()
        ):
            for path in (STUDY / "results").iterdir():
                if path.is_file():
                    shutil.copy2(path, out / path.name)
    else:
        from . import forecast, structural

        data.build(ROOT, out)
        for model in ["Chronos-2", "TabPFN-TS"]:
            forecast.run(model, args.weights.resolve(), out)
        benchmarks.run(out)
        structural.run(ROOT, out, retrain=True)

    evaluate.run(out)
    diagnostics.run(out)
    audit.run(ROOT, out, None if args.reports_only else args.weights.resolve())
    if not args.reports_only:
        from . import structural_audit

        structural_audit.run(ROOT, out)
    report.render(out, study, args.figure_root.resolve())
    manifest(out, study)
    print(f"Complete: {study / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
