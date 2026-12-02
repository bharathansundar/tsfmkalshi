"""Render the unchanged study layout with category-specific, evidence-based copy.

This adapter changes reporting text only. It imports the category checkout's
original presentation module and preserves its 24-page template, figures, page
order, statistical estimates and inference. Run only after analysis/figures exist.

python scripts/category_presentation.py --source . --root studies/economics
Add --check-copy to audit generated sentences without creating a presentation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import sys
import tomllib


def interval_statement(lo, hi, positive="a gain", negative="a loss"):
    """Describe interval signs without treating non-rejection as equivalence."""
    if not (math.isfinite(float(lo)) and math.isfinite(float(hi))):
        return "The interval is unavailable."
    if lo > 0:
        return f"The 95% interval supports {positive}."
    if hi < 0:
        return f"The 95% interval supports {negative}."
    return "The 95% interval includes zero."


def report_copy(study, presentation):
    """Read saved analysis tables only; no model or statistical refitting."""
    import pandas as pd

    def read(name):
        return pd.read_csv(study.RESULTS / f"{name}.csv")

    selected = json.loads((study.RESULTS / "selection.json").read_text())
    comparisons = read("comparisons").set_index("comparison")
    c1, c2, c3 = (comparisons.loc[k] for k in ["C1", "C2", "C3"])
    fm, best = selected["best_foundation"], selected["best_path"]
    recal = read("recalibration")
    r3 = recal.set_index("model").loc[best]
    prices = read("price-test")
    first = prices.loc[
        (prices.model == fm) & (prices.horizon == study.CFG["price_horizons"][0])
    ].iloc[0]
    ci = presentation.ci
    origin = study.CFG["origins"][1]

    finite = prices[["slope_lo", "slope_hi"]].apply(
        lambda c: c.map(lambda x: math.isfinite(float(x)))
    ).all(axis=1)
    slopes = prices[finite]
    outside = int(((slopes.slope_lo > 0) | (slopes.slope_hi < 0)).sum())
    drift_copy = f"{outside}/{len(slopes)} drift intervals exclude zero (unadjusted)."

    if math.isfinite(float(c1.holm_p)) and c1.holm_p < 0.05:
        if c1.value < 0:
            conclusion = (
                f"At {origin}%, {fm} improves on the current midquote "
                f"under the three-comparison Holm correction (p = {c1.holm_p:.3f})."
            )
        else:
            conclusion = (
                f"At {origin}%, the current midquote outperforms {fm} "
                f"under the three-comparison Holm correction (p = {c1.holm_p:.3f})."
            )
    else:
        conclusion = (
            f"At {origin}%, the primary test does not establish that {fm} "
            f"improves on the current midquote (Holm p = {c1.holm_p:.3f})."
        )

    notes = {
        4: (
            f"At {origin}%, {fm} minus market: {ci(c1)} Brier points. "
            f"GBC minus {fm}: {ci(c3)}. Holm p: C1 {c1.holm_p:.3f}, C3 {c3.holm_p:.3f}."
        ),
        16: (
            f"{fm} at {origin}%: {ci(c1)} vs market and {ci(c2)} vs recalibrated price. "
            f"Across-origin test p = {selected['horizon_p']:.3f}."
        ),
        17: (
            f"After recalibration, {best} gained {r3.after:.2f} Brier points "
            f"(95% CI {r3.after_lo:.2f} to {r3.after_hi:.2f}). "
            + interval_statement(r3.after_lo, r3.after_hi)
        ),
        18: (
            f"{fm} one-step skill: {first.value:.1%} "
            f"(95% CI {first.lo:.1%} to {first.hi:.1%}). "
            f"{drift_copy} Only fresh future books enter the score."
        ),
        19: (
            f"GBC minus {fm}: {ci(c3)} Brier points at {origin}%. "
            f"C3 Holm p = {c3.holm_p:.3f}. Negative differences favor GBC."
        ),
        22: conclusion,
    }
    available_recal = recal.dropna(subset=["raw", "after"])
    flips = int((available_recal.raw * available_recal.after < 0).sum())
    counts = prices.groupby("horizon").events.agg(["min", "max"])
    if (counts["min"] == counts["max"]).all():
        sample_copy = ", ".join(
            f"{int(counts.loc[h, 'min'])} at {h} {'step' if h == 1 else 'steps'}"
            for h in study.CFG["price_horizons"] if h in counts.index
        )
        future_text = f"Matched R4 event counts: {sample_copy}. Models use identical observed targets."
    else:
        raise ValueError("R4 event counts differ across models; report requires paired samples")
    paragraphs = {
        (6, "State-dependent noise"): (
            "The plot compares hourly price variation with the diffusion reference "
            "across starting prices."
        ),
        (21, "Validation recalibration"): (
            f"{flips} of {len(available_recal)} model gain estimates changed sign after "
            "recalibration. The correction uses the validation sample."
        ),
        (21, "Available future prices"): future_text,
        (21, "What is left"): (
            "Further categories and future events remain untested. "
            "Proper scores do not measure net-of-spread trading returns."
        ),
    }
    return notes, paragraphs


def preflight(study):
    files = [
        study.ROOT / "slides/main-template.pdf",
        study.DATA / "contracts.csv.gz",
        study.RESULTS / "selection.json",
        *[study.RESULTS / f"{name}.csv" for name in [
            "comparisons", "mz-calibration", "sample-counts", "recalibration", "price-test"
        ]],
        *[study.FIGS / f"{name}.pdf" for name in [
            "category-accuracy", "typical-paths", "increment-scale", "reliability-market",
            "primary-forest", "murphy-decomposition", "recalibration", "price-test",
            "prior-vs-scale-forest"
        ]],
    ]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError("Finish category analysis and figures first:\n" + "\n".join(missing))


def patch_template_labels(presentation, category):
    """Update two static template labels that the original builder does not touch."""
    def label(page, box, words, size, bold=False, color=presentation.INK):
        # The original builder already subset StudySans/StudyBold. Fresh resource
        # names ensure these additional labels embed the complete font glyphs.
        font = presentation.FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        spare = page.insert_textbox(
            presentation.pdf.Rect(box), words, fontsize=size,
            fontname="CategoryBold" if bold else "CategorySans", fontfile=str(font),
            color=color, align=0, lineheight=1.22,
        )
        if spare < 0:
            raise ValueError(f"Page {page.number + 1}: category label exceeds its box by {-spare:.1f}: {words}")

    target = presentation.SLIDES / "presentation.pdf"
    with presentation.pdf.open(target) as doc:
        assert len(doc) == 24, "Main-deck page count changed"
        # Physical page 3 / numbered slide 1: the third left-hand bullet.
        presentation.clear(doc[2], (35, 121, 251, 172))
        label(
            doc[2], (37, 123, 248, 172),
            f"Kalshi lists prediction markets across multiple categories. "
            f"This replication uses only the {category} category.",
            8.8,
        )
        # Physical page 6 / numbered slide 4: retain title rail and separator.
        presentation.clear(doc[5], (15, 7, 443, 26))
        label(
            doc[5], (17, 8.5, 440, 26), f"Data: Kalshi {category} markets",
            11.5, bold=True, color=presentation.RED,
        )
        metadata = dict(doc.metadata)
        metadata["title"] = f"{metadata.get('title', '')} - {category}"
        metadata["subject"] = f"Exact category replication: {category}; main slides through 19/19"
        doc.set_metadata(metadata)
        temporary = target.with_suffix(".category.part")
        doc.subset_fonts()
        doc.save(temporary, garbage=4, deflate=True)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Shared original source package root; defaults to this repository")
    parser.add_argument("--deps", type=Path, action="append", default=[])
    parser.add_argument("--check-copy", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    for dependency in reversed(args.deps):
        sys.path.insert(0, str(dependency.resolve()))
    sys.path.insert(0, str(args.source.resolve()))
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/matplotlib"))
    study = importlib.import_module("marketstudy")
    # Resolve paths before importing presentation or its statistical dependencies.
    # This supports one shared unchanged source package for all category studies.
    study.ROOT = root
    study.CFG = tomllib.loads((root / "study.toml").read_text(encoding="utf-8"))
    study.DATA, study.RESULTS, study.FIGS = (root / name for name in ["data", "results", "figs"])
    presentation = importlib.import_module("marketstudy.presentation")
    preflight(study)
    notes, paragraphs = report_copy(study, presentation)
    category = study.CFG["category"]
    manifest = {
        "category": category,
        "pages": 24,
        "template_sha256": hashlib.sha256((root / "slides/main-template.pdf").read_bytes()).hexdigest(),
        "original_presentation_source_sha256": hashlib.sha256(Path(presentation.__file__).read_bytes()).hexdigest(),
        "note_copy_by_zero_based_page": notes,
        "paragraph_copy": [dict(page=p, heading=h, body=body) for (p, h), body in paragraphs.items()],
        "analysis_changed": False,
    }
    if args.check_copy:
        print(json.dumps(manifest, indent=2, ensure_ascii=True))
        return

    original_note = presentation.note
    original_paragraph = presentation.paragraph
    original_text = presentation.text

    def note(page, words, y=204):
        return original_note(page, notes.get(page.number, words), y)

    def paragraph(page, x, y, w, heading, body, h=43, size=8):
        body = paragraphs.get((page.number, heading), body)
        return original_paragraph(page, x, y, w, heading, body, h=h, size=size)

    def text(page, box, words, size=8, bold=False, color=presentation.INK, align=0):
        if page.number == 0 and words.startswith("Analysis through "):
            words = f"{category}. {words}"
        return original_text(page, box, words, size=size, bold=bold, color=color, align=align)

    presentation.note = note
    presentation.paragraph = paragraph
    presentation.text = text
    presentation.build()
    patch_template_labels(presentation, category)
    dest = presentation.SLIDES / "presentation.pdf"
    manifest["presentation_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    (presentation.SLIDES / "reporting-adapter-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(str(dest))


if __name__ == "__main__":
    main()
