"""Compare an independent full run with the saved volatility release."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import STUDY


def verify(reference, reproduced, destination, run_type="full"):
    csv_files = sorted(set(reference.glob("*.csv")) | set(reference.glob("*.csv.gz")))
    checked = []
    for path in csv_files:
        actual = reproduced / path.name
        if not actual.exists():
            raise FileNotFoundError(actual)
        expected_frame = pd.read_csv(path)
        actual_frame = pd.read_csv(actual)
        pd.testing.assert_frame_equal(
            expected_frame, actual_frame, check_exact=False, rtol=1e-12, atol=1e-12
        )
        checked.append(dict(file=path.name, rows=len(expected_frame)))
    expected_histories = np.load(reference / "histories.npz", allow_pickle=False)
    actual_histories = np.load(reproduced / "histories.npz", allow_pickle=False)
    assert expected_histories.files == actual_histories.files
    for key in expected_histories.files:
        np.testing.assert_array_equal(expected_histories[key], actual_histories[key])
    for name in [
        "history-index.json",
        "input-hashes.json",
        "benchmark-parameters.json",
    ]:
        assert json.loads((reference / name).read_text()) == json.loads(
            (reproduced / name).read_text()
        ), name
    expected_selection = json.loads(
        (reference / "validation-selection.json").read_text()
    )
    actual_selection = json.loads(
        (reproduced / "validation-selection.json").read_text()
    )
    for field in ["chosen", "calibration_factors", "protocol_sha256"]:
        assert expected_selection[field] == actual_selection[field], field
    for name in ["audit.json", "structural-audit.json"]:
        assert json.loads((reproduced / name).read_text())["status"] == "PASS", name
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(reference / "gbc-volatility.pt") == sha(reproduced / "gbc-volatility.pt")
    record = dict(
        status="PASS",
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        run_type=run_type,
        description="Supplied run matches the saved targets, model forecasts, statistics, frozen choices and GBC checkpoint",
        numeric_tolerance=dict(rtol=1e-12, atol=1e-12),
        csv_files=checked,
        history_arrays=len(expected_histories.files),
        gbc_checkpoint_sha256=sha(reference / "gbc-volatility.pt"),
        validation_choices_and_factors_identical=True,
        input_hashes_identical=True,
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"PASS: {len(checked)} CSVs, {len(expected_histories.files)} history arrays, frozen choices and exact GBC checkpoint",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=STUDY / "results")
    parser.add_argument("--reproduced", type=Path, required=True)
    parser.add_argument("--run-type", choices=["full", "reports-only"], default="full")
    parser.add_argument(
        "--output",
        type=Path,
        default=STUDY / "provenance/reproduction-verification.json",
    )
    args = parser.parse_args()
    verify(args.reference, args.reproduced, args.output, args.run_type)


if __name__ == "__main__":
    main()
