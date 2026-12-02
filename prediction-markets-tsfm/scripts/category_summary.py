"""Summarize the completed exact replications without selecting a category.

This leaves every original estimate and within-category correction untouched.
It adds the prespecified Holm correction across all new-category C1-C3 tests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def local_artifact(root, relative):
    """Verification records use Windows separators; exported studies are portable."""
    path = (root / relative.replace("\\", "/")).resolve()
    if root not in path.parents:
        raise ValueError(f"Verification artifact escapes its category root: {relative}")
    return path


def validate_completed(root):
    """Validate one complete cohort without evaluating any scientific results."""
    root = Path(root).resolve()
    config = tomllib.loads((root/"study.toml").read_text())
    category = config["category"]
    completion_path = root/"logs/full-replication.json"
    completion_hash = digest(completion_path)
    completion = read_json(completion_path)
    if completion.get("status") != "complete":
        raise ValueError(f"Category replication is not complete: {category}")
    verification_path = root/"logs/verification.json"
    verification = read_json(verification_path)
    if (verification.get("category") != category or verification.get("pages") != 24
            or any(verification.get(key) is not True for key in
                   ["upstream_scientific_tests_passed", "deck_checked", "order_preserved"])):
        raise ValueError(f"Category scientific/deck verification is incomplete: {category}")
    verified = {key.replace("\\", "/"): value
                for key, value in verification.get("saved_files_sha256", {}).items()}
    required = {"data/contracts.csv.gz", "data/hourly.csv.gz", "data/paths.csv.gz",
        "results/comparisons.csv", "results/proper-scores.csv", "results/sample-counts.csv",
        "results/selection.json", "slides/presentation.pdf", "slides/main-template.pdf"}
    required.update(f"results/{kind}-{model}.csv.gz" for kind in ["outcomes", "prices"]
                    for model in ["Brownian", "Chronos-2", "TabPFN-TS", "GBC"])
    required.update(f"results/incremental-{model}-complete.json" for model in ["Chronos-2", "TabPFN-TS"])
    if not required.issubset(verified):
        raise ValueError(f"Verification manifest lacks required artifacts: {category}: {sorted(required-set(verified))}")
    for relative, expected in verified.items():
        if digest(local_artifact(root, relative)) != expected:
            raise ValueError(f"Artifact changed after category verification: {category}/{relative}")

    # Exported studies carry this small, byte-identical snapshot proof bundle.
    # Absolute paths inside original manifests remain execution provenance.
    portable = root/"provenance/final-snapshot"
    if (portable/"ready.json").exists():
        snapshot = portable
        ready_path = snapshot/"ready.json"
        paths = snapshot/"data/paths.csv.gz"
    else:
        ready_path = Path(completion["final_snapshot"])
        if not ready_path.is_absolute():
            ready_path = root/ready_path
        snapshot = ready_path.parent
        ready_original = read_json(ready_path)
        paths = Path(ready_original["paths_file"])
        if not paths.is_absolute():
            paths = snapshot/paths
    ready = read_json(ready_path)
    if (ready.get("status") != "final" or ready.get("missing_tickers") != []
            or ready.get("final_paths_exactly_verified") is not True
            or ready.get("category") != category
            or ready.get("paths_sha256") != completion.get("final_paths_sha256")):
        raise ValueError(f"Final complete-cohort provenance is inconsistent: {category}")
    if not (portable/"ready.json").exists() and Path(ready["source_root"]).resolve() != root:
        raise ValueError(f"Final snapshot belongs to a different category directory: {category}")
    if digest(paths) != ready["paths_sha256"]:
        raise ValueError(f"Final snapshot paths changed: {category}")
    if digest(snapshot/"study.toml") != ready["config_sha256"]:
        raise ValueError(f"Final snapshot config changed: {category}")
    if tomllib.loads((snapshot/"study.toml").read_text()) != config:
        raise ValueError(f"Current category config differs from final snapshot: {category}")
    order = ["ticker", "step"]
    pd.testing.assert_frame_equal(pd.read_csv(paths).sort_values(order).reset_index(drop=True),
        pd.read_csv(root/"data/paths.csv.gz").sort_values(order).reset_index(drop=True), check_exact=True)
    for model in ["Chronos-2", "TabPFN-TS"]:
        model_ready = read_json(root/f"results/incremental-{model}-complete.json")
        if (model_ready.get("status") != "complete"
                or model_ready.get("final_paths_sha256") != ready["paths_sha256"]
                or model_ready.get("context", {}).get("config") != config):
            raise ValueError(f"Foundation forecasts do not certify this final cohort: {category}/{model}")
        for name, expected in model_ready["output_sha256"].items():
            if digest(local_artifact(root, "results/"+name)) != expected:
                raise ValueError(f"Final foundation forecast changed: {category}/{name}")
    if digest(completion_path) != completion_hash:
        raise ValueError(f"Category completion state changed during verification: {category}")
    return dict(category=category, root=str(root), final_paths_sha256=ready["paths_sha256"],
        completion_sha256=completion_hash, verification_sha256=digest(verification_path),
        verified_artifacts=len(verified), config=config)


def validate_family(roots, expected_categories):
    """The inferential family must be explicit and complete before reading scores."""
    if len(expected_categories) < 3 or len(set(expected_categories)) != len(expected_categories):
        raise ValueError("Supply at least three distinct --expected-category values for the fixed family")
    roots = [Path(root).resolve() for root in roots]
    if len(set(roots)) != len(roots):
        raise ValueError("A category root was included twice")
    actual = [tomllib.loads((root/"study.toml").read_text())["category"] for root in roots]
    if len(set(actual)) != len(actual) or set(actual) != set(expected_categories):
        raise ValueError(f"Supplied roots must match the entire expected category family: expected={expected_categories}, actual={actual}")
    by_category = dict(zip(actual, roots))
    return [by_category[name] for name in expected_categories]


def holm(p):
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all():
        raise ValueError("All headline tests need finite p-values for family correction")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def summarize(roots, destination, expected_categories):
    roots = validate_family(roots, expected_categories)
    proofs = [validate_completed(root) for root in roots]
    configurations = [{k: v for k, v in proof["config"].items() if k != "category"} for proof in proofs]
    if any(config != configurations[0] for config in configurations[1:]):
        raise ValueError("Exact replications must share all non-category study settings")
    destination.mkdir(parents=True, exist_ok=True)
    comparison_frames, score_frames, count_frames, details = [], [], [], []
    categories = []
    for root in roots:
        config = tomllib.loads((root/"study.toml").read_text())
        category = config["category"]
        if category in categories:
            raise ValueError("A category was included twice")
        categories.append(category)
        selection = json.loads((root/"results/selection.json").read_text())
        comparison = pd.read_csv(root/"results/comparisons.csv")
        if set(comparison.comparison) != {"C1", "C2", "C3"} or len(comparison) != 3:
            raise ValueError(f"Incomplete original comparisons: {category}")
        comparison_frames.append(comparison.assign(category=category))
        scores = pd.read_csv(root/"results/proper-scores.csv")
        score_frames.append(scores.assign(category=category))
        counts = pd.read_csv(root/"results/sample-counts.csv")
        count_frames.append(counts.assign(category=category))
        details.append(dict(category=category, selection=selection, configuration=config))
    comparisons = pd.concat(comparison_frames, ignore_index=True)
    # A restarted finisher publishes waiting/running before changing artifacts.
    # Reject any completion-state change while the validated tables were read.
    for root, proof in zip(roots, proofs):
        if digest(root/"logs/full-replication.json") != proof["completion_sha256"]:
            raise ValueError(f"Category restarted during summary: {proof['category']}")
    comparisons["across_categories_holm_p"] = holm(comparisons.p_value)
    comparisons["lower_brier_supported_across_categories"] = (
        (comparisons.value < 0) & (comparisons.across_categories_holm_p < .05))
    comparisons.to_csv(destination/"category-comparisons.csv", index=False)
    pd.concat(score_frames, ignore_index=True).to_csv(destination/"category-proper-scores.csv", index=False)
    pd.concat(count_frames, ignore_index=True).to_csv(destination/"category-sample-counts.csv", index=False)
    (destination/"category-summary.json").write_text(json.dumps(dict(
        categories=details, expected_categories=list(expected_categories), completion_proofs=proofs,
        across_category_family_size=len(comparisons),
        family="All C1-C3 tests in the completed new categories; none selected by scores",
        units="Original mean paired Brier difference multiplied by 100; negative favors left model",
        confidence_intervals="Original 95% event bootstrap intervals, not simultaneous intervals",
        original_methods_unchanged=True), indent=2)+'\n')
    draw(comparisons, categories, destination)
    return comparisons


def draw(frame, categories, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    titles = {"C1": "Selected foundation model\nvs current price",
              "C2": "Selected foundation model\nvs recalibrated price",
              "C3": "Synthetic GBC\nvs selected foundation model"}
    colors = {"C1": "#146C94", "C2": "#7E57A2", "C3": "#B05A36"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.2 + len(categories)*.85), sharey=True)
    for ax, comparison in zip(axes, ["C1", "C2", "C3"]):
        rows = frame[frame.comparison == comparison].set_index("category").loc[categories]
        low, high = min(0, rows.lo.min()), max(0, rows.hi.max())
        padding = max(high-low, .2)*.13
        ax.set_xlim(low-padding, high+padding)
        for i, (category, row) in enumerate(rows.iterrows()):
            ax.errorbar(row.value, i, xerr=[[max(0,row.value-row.lo)], [max(0,row.hi-row.value)]],
                        fmt="o", ms=9, capsize=5, elinewidth=2.2, color=colors[comparison])
            label = f"{row.left} − {row.right}\nHolm p = {row.across_categories_holm_p:.3f}; {int(row.events)} events"
            ax.text(.02, i+.16, label, transform=ax.get_yaxis_transform(), va="top", fontsize=10.5)
        ax.axvline(0, color="#7F8894", lw=1.2, ls="--", zorder=0)
        ax.set_title(titles[comparison], pad=20, fontsize=16)
        ax.set_xlabel("Brier difference × 100\n← favors left model", labelpad=12)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="#E4E8ED", zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=14)
    axes[0].set_yticks(np.arange(len(categories)), categories, fontsize=14)
    axes[0].set_ylim(len(categories)-.25, -.55)
    fig.suptitle("The same forecasting test across categories", fontsize=23, x=.08, ha="left", y=.98)
    fig.text(.08, .91, "75% of scheduled lifetime • top-volume decile • held-out test events", fontsize=14, color="#495568")
    fig.text(.08, .025, f"Points: paired event-average differences. Bars: original 95% event bootstrap intervals. "
             f"P-values: Holm correction across all {len(frame)} displayed comparisons.", fontsize=10.5, color="#495568")
    fig.subplots_adjust(left=.16, right=.98, top=.73, bottom=.22, wspace=.25)
    fig.savefig(destination/"category-comparison.pdf", bbox_inches="tight")
    fig.savefig(destination/"category-comparison.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", action="append", type=Path, required=True)
    parser.add_argument("--expected-category", action="append", required=True,
                        help="Exact study category name; repeat for the entire fixed family (at least three)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.output, args.expected_category)
