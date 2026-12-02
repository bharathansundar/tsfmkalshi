"""Build the combined talk from the original PDF template and saved results.

No forecasts, fits, bootstrap samples or statistical tests are rerun. The original
Science and Technology presentation builder fills a temporary template copy.
This adapter adds three category-comparison pages and one Science and Technology
volatility page, and updates interpretation, navigation and numbering. Original
source, data and individual decks stay intact.

Run from prediction-markets-tsfm: python scripts/multicategory_presentation.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf as pdf

RED = (0.51, 0.015, 0.035)
INK = (0.12, 0.15, 0.17)
GRAY = (0.42, 0.45, 0.47)
LABELS = ["Science and Tech", "Economics", "Politics", "Climate and Weather"]
SLUGS = [None, "economics", "politics", "climate-and-weather"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_volatility(root):
    """Validate the separate task's saved results before writing its narrative."""
    study = root / "studies/science-tech-volatility"
    paths = [study / "results" / name for name in (
        "selected-comparisons.csv", "all-scores.csv", "validation-selection.json",
        "targets.csv", "audit.json",
    )]
    paths += [study / "protocol.json", root / "figs/science-tech-volatility/slide-summary.pdf"]
    sources = [{"path": path.relative_to(root).as_posix(), "sha256": sha(path)} for path in paths]
    comparisons = pd.read_csv(paths[0])
    selected = json.loads(paths[2].read_text())
    primary = comparisons[comparisons.horizon == 6].set_index("family")
    models = ["Brownian", "Chronos-2", "TabPFN-TS", "GBC"]
    if set(primary.index) != set(models) or len(primary) != len(models):
        raise ValueError("Volatility slide requires all four original model families")
    primary = primary.loc[models]
    if primary.events.nunique() != 1 or primary.contracts.nunique() != 1:
        raise ValueError("Volatility models must share the same primary test sample")
    if not set(models).issubset(selected["chosen"]):
        raise ValueError("Missing validation-frozen volatility model choices")
    adjusted_column = next((name for name in ("holm_p", "holm12") if name in primary), None)
    if adjusted_column is None:
        raise ValueError("Expected four-model, three-horizon adjusted volatility tests")
    supported = primary[(primary.gain_qlike > 0) & (primary[adjusted_column] < .05)]
    return {
        "events": int(primary.events.iloc[0]),
        "contracts": int(primary.contracts.iloc[0]),
        "benchmark": selected["chosen"]["benchmark"].split(" / ")[0],
        "supported": list(supported.index),
        "min_adjusted_p": float(primary[adjusted_column].min()),
        "sources": sources,
    }


def load_results(root):
    roots = [root if slug is None else root / "studies" / slug for slug in SLUGS]
    comparisons, scores, counts, sources = [], [], [], []
    for label, study in zip(LABELS, roots, strict=True):
        for filename in ["comparisons.csv", "proper-scores.csv", "sample-counts.csv", "selection.json"]:
            path = study / "results" / filename
            sources.append({"path": path.relative_to(root).as_posix(), "sha256": sha(path)})
        c = pd.read_csv(study / "results/comparisons.csv")
        c["category"] = label
        comparisons.append(c)
        s = pd.read_csv(study / "results/proper-scores.csv")
        s["category"] = label
        scores.append(s)
        n = pd.read_csv(study / "results/sample-counts.csv")
        n["category"] = label
        counts.append(n)
        selected = json.loads((study / "results/selection.json").read_text())
        if selected["best_foundation"] != "Chronos-2":
            raise ValueError("Update the narrative: validation selection has changed")
    comp = pd.concat(comparisons, ignore_index=True)
    extension = root / "results/category-summary/category-comparisons.csv"
    ext = pd.read_csv(extension)
    sources.append({"path": extension.relative_to(root).as_posix(), "sha256": sha(extension)})
    # Keep the originally defined test families. Do not silently combine or
    # selectively reduce the family when displaying the reference alongside it.
    for idx, row in comp.iterrows():
        if row.category == LABELS[0]:
            comp.loc[idx, "display_adjusted_p"] = row.holm_p
            comp.loc[idx, "test_family"] = "Original C1-C3 (Holm3)"
        else:
            match = ext[(ext.category == row.category) & (ext.comparison == row.comparison)]
            if len(match) != 1:
                raise ValueError(f"Missing paired category summary: {row.category}/{row.comparison}")
            item = match.iloc[0]
            for field in ["value", "lo", "hi", "p_value", "events"]:
                if not np.isclose(float(item[field]), float(row[field]), rtol=1e-11, atol=1e-12):
                    raise ValueError(f"Stale category summary: {row.category}/{field}")
            comp.loc[idx, "display_adjusted_p"] = item.across_categories_holm_p
            comp.loc[idx, "test_family"] = "Three added categories, C1-C3 (Holm9)"
    if len(comp) != 12 or set(comp.comparison) != {"C1", "C2", "C3"}:
        raise ValueError("Expected all twelve original headline contrasts")
    all_scores = pd.concat(scores, ignore_index=True)
    all_counts = pd.concat(counts, ignore_index=True)
    return comp, all_scores, all_counts, sources


def figures(root, comp, scores, counts):
    destination = root / "figs/multicategory"
    destination.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
        "axes.labelsize": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#b4b9bd", "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    })

    def save(fig, name):
        for suffix in ["pdf", "png"]:
            fig.savefig(destination / f"{name}.{suffix}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    test = counts[counts.split == "Test"].set_index("category").loc[LABELS]
    fig, ax = plt.subplots(figsize=(9.4, 3.5))
    y = np.arange(4)
    ax.barh(y, test.events, height=.48, color=[RED, "#596e7c", "#596e7c", "#596e7c"])
    for i, row in enumerate(test.itertuples()):
        ax.text(row.events + 7, i, f"{int(row.events)} events / {int(row.contracts)} contracts", va="center", fontsize=10)
    ax.set(yticks=y, yticklabels=LABELS, xlim=(0, 475), xlabel="Test events at the primary 75% origin")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.16)
    fig.tight_layout()
    save(fig, "test-samples")

    primary = comp[comp.comparison == "C1"].set_index("category").loc[LABELS]
    fig, ax = plt.subplots(figsize=(9.5, 3.9))
    ax.axvline(0, color="#747c80", linewidth=1)
    for i, (label, row) in enumerate(primary.iterrows()):
        color = RED if i == 0 else "#356978"
        ax.errorbar(row.value, i, xerr=[[row.value-row.lo], [row.hi-row.value]], fmt="o", color=color, capsize=4, markersize=6, lw=2)
        ax.text(4.05, i, f"{row.value:+.2f} [{row.lo:+.2f}, {row.hi:+.2f}]", fontsize=9.5, va="center")
        ax.text(8.35, i, f"{row.display_adjusted_p:.3f}", fontsize=9.5, va="center", ha="right")
    ax.text(4.05, -.62, "Difference [95% CI]", fontsize=9.5, weight="bold")
    ax.text(8.35, -.62, "Adj. p*", fontsize=9.5, weight="bold", ha="right")
    ax.set(yticks=y, yticklabels=[f"{label} (n={int(primary.loc[label, 'events'])})" for label in LABELS], xlim=(-3.6, 8.6), ylim=(3.55, -1.0), xticks=[-3,-2,-1,0,1,2,3])
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines["bottom"].set_bounds(-3.5, 3.6)
    ax.set_xlabel("Chronos-2 minus current price, Brier score × 100\nNegative favors Chronos-2", x=.31)
    fig.tight_layout()
    save(fig, "foundation-vs-price")

    climate = scores[(scores.category == LABELS[3]) & (scores.split == "test") & (scores.origin == 75)].set_index("model")
    names = ["Market", "Chronos-2", "Recalibrated"]
    values = climate.loc[names, "brier_q"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.bar(np.arange(3), values, color=["#89949a", "#356978", RED], width=.55)
    for i, val in enumerate(values):
        ax.text(i, val+.006, f"{val:.4f}", ha="center", fontsize=12, weight="bold")
    ax.set(xticks=np.arange(3), xticklabels=["Current\nprice", "Chronos-2", "Recalibrated\nprice"], ylim=(0,.28), ylabel="Event-weighted Brier score (lower is better)")
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    save(fig, "climate-calibration")
    # Source values travel with the presentation figures.
    comp.to_csv(destination / "headline-comparisons.csv", index=False)
    test.reset_index().to_csv(destination / "test-samples.csv", index=False)
    climate.loc[names].reset_index().to_csv(destination / "climate-calibration.csv", index=False)
    return destination


def build(root):
    comp, scores, counts, sources = load_results(root)
    volatility = load_volatility(root)
    sources.extend(volatility["sources"])
    figure_dir = figures(root, comp, scores, counts)
    original = importlib.import_module("marketstudy.presentation")
    template = root / "slides/main-template.pdf"
    sources.append({"path": "slides/main-template.pdf", "sha256": sha(template)})
    sources.append({"path": "marketstudy/presentation.py", "sha256": sha(Path(original.__file__))})
    original_slides = original.SLIDES
    # Regenerate the anchor directly from the untouched template and unchanged
    # original builder, without overwriting slides/presentation.pdf.
    with tempfile.TemporaryDirectory(prefix="combined-talk-") as temp:
        original.SLIDES = Path(temp)
        shutil.copy2(template, original.SLIDES / "main-template.pdf")
        try:
            original.build()
            source = pdf.open(original.SLIDES / "presentation.pdf")
        finally:
            original.SLIDES = original_slides

        doc = pdf.open()
        mapping = list(range(20)) + [None, None, None, None] + list(range(20,24))
        for source_page in mapping:
            doc.insert_pdf(source, from_page=21 if source_page is None else source_page, to_page=21 if source_page is None else source_page)
        source.close()

    def clear(page, box=(10,32,444,240)):
        original.clear(page, box)

    def text(page, box, words, size=8, bold=False, color=INK, align=0):
        # Fresh names are essential after importing a PDF whose original fonts
        # were subset. Reusing those resource names can erase newly added glyphs.
        font = original.FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
        spare = page.insert_textbox(pdf.Rect(box), words, fontsize=size,
            fontname="CombinedBold" if bold else "CombinedSans", fontfile=str(font),
            color=color, align=align, lineheight=1.22)
        if spare < 0:
            raise ValueError(f"Page {page.number+1}: text overflow {spare:.2f}: {words}")

    def title(page, words):
        clear(page, (14,5,444,27))
        text(page, (17,7.5,442,27), words, 11.5, True, RED)

    def note(page, words, y=204, size=7.8):
        clear(page, (11,y-1,443,240))
        bottom=min(y+34,238)
        page.draw_rect((13,y,441,bottom), color=None, fill=RED)
        text(page, (19,y+4,435,bottom-1), words, size, True, (1,1,1))

    def paragraph(page,x,y,w,heading,body,h=60,size=8):
        text(page,(x,y,x+w,y+14),heading,8.5,True,RED)
        text(page,(x,y+15,x+w,y+h),body,size)

    def figure(page,name,rect):
        with pdf.open(figure_dir / f"{name}.pdf") as exhibit:
            page.show_pdf_page(pdf.Rect(rect),exhibit,0)

    # Original plain title, author list and university remain in place.
    clear(doc[0],(12,158,441,231))
    text(doc[0],(17,162,438,181),"Science and Technology, with evidence from three additional categories",8.5,True,RED)
    text(doc[0],(17,187,438,204),"Resolved December 1, 2025 through November 30, 2026 (UTC)",8)
    text(doc[0],(17,209,438,226),"Economics, Politics, and Climate and Weather",8)
    clear(doc[2],(35,121,251,172))
    text(doc[2],(37,123,248,172),"We begin with Science and Technology. We then repeat the same analysis in Economics, Politics, and Climate and Weather.",8.5)

    # State the distinction between a point forecast and a distributional null.
    clear(doc[3],(17,209,440,238))
    text(doc[3],(19,211,436,238),"Settlement accuracy and future-price distributions answer different questions. The secondary CRPS test uses a Brownian-based martingale distribution.",8)
    clear(doc[3],(231,141,438,179))
    doc[3].draw_rect((231,141,438,179),color=None,fill=(.965,.934,.938))
    text(doc[3],(233,143,436,179),"A gain challenges the sufficiency of current price. It may reflect calibration or information in history.",8.5)
    note(doc[4],"Science and Tech: no supported primary gain. Across categories, Climate shows why recalibrated price is an essential benchmark.",177)

    # Avoid inferring a universal mechanism from one illustrative diagnostic.
    clear(doc[6],(162,172,301,238))
    paragraph(doc[6],164,173,130,"State-dependent noise","Hourly variation depends on the starting price. The curves show the diffusion reference.",h=63,size=7.4)
    clear(doc[7],(241,165,438,213))
    doc[7].draw_rect((241,165,438,213),color=None,fill=(.965,.934,.938))
    text(doc[7],(244,167,435,212),"Quantiles map back to [0, 1]. Integrate probabilities over the predictive distribution. Under the martingale null, price is a martingale but its logit need not be.",8)

    # Temper an overstrong causal interpretation inherited from the template.
    clear(doc[9],(10,196,444,239))
    text(doc[9],(18,199,437,235),"Recalibration uses the current price alone. A gain over raw price can reflect bias correction. Comparing history models with recalibrated price asks whether they add forecast value beyond that correction.",8)
    clear(doc[10],(17,196,216,238))
    text(doc[10],(20,199,212,237),"A gain over raw price alone does not establish added information in the path. Recalibration is the stronger price-only benchmark.",7.8)
    clear(doc[10],(16,162,214,191))
    text(doc[10],(18,164,211,191),"Calibration null: (a, b) = (0, 1).\nSlope > 1: favourite-longshot bias.",7.8)
    title(doc[13],"One evaluation protocol, repeated across categories")
    clear(doc[13],(14,197,440,239))
    text(doc[13],(17,199,101,236),"Scope",7.8,True,RED)
    text(doc[13],(104,199,436,237),"Original Science/Tech study plus three retrospective category replications. Keep C1-C3 Holm3 for the reference and Holm9 across all nine added-category headline tests.",7.8)

    title(doc[15],"R1  Science and Tech: calibration remains uncertain")
    title(doc[16],"R2  Science and Tech: no supported primary gain")
    title(doc[17],"R3  Does a gain survive recalibration?")
    title(doc[18],"R4  Science and Tech: future-price forecasts")
    title(doc[19],"R5  Does the market-specific prior help?")

    c1 = comp[(comp.category==LABELS[0]) & (comp.comparison=="C1")].iloc[0]
    c2 = comp[(comp.category==LABELS[0]) & (comp.comparison=="C2")].iloc[0]
    note(doc[16],f"At 75%, Chronos minus price: {c1.value:+.2f} [{c1.lo:+.2f}, {c1.hi:+.2f}]. Versus recalibrated price: {c2.value:+.2f} [{c2.lo:+.2f}, {c2.hi:+.2f}]. Brier × 100, 95% intervals.")

    p=doc[20]
    clear(p)
    title(p,"Science and Tech: forecasting volatility")
    text(p,(17,37,438,53),"New target: sum of squared hourly price changes over the next 6 hours",8)
    reference=volatility["benchmark"].replace("EWMA 48h","EWMA (48h half-life)")
    text(p,(17,53,438,66),f"Reference: recent market volatility, {reference}, scaled on validation",7.3)
    with pdf.open(root / "figs/science-tech-volatility/slide-summary.pdf") as exhibit:
        p.show_pdf_page(pdf.Rect(13,66,441,184),exhibit,0)
    text(p,(17,187,438,202),f"{volatility['events']} test events / {volatility['contracts']} contracts. Pointwise 95% bootstrap intervals; Holm12 paired t-tests across four models × three horizons.",6.7)
    if not volatility["supported"]:
        volatility_takeaway=f"No 6-hour QLIKE gain survives correction (smallest adjusted p = {volatility['min_adjusted_p']:.3f}). The volatility extension remains exploratory."
        volatility_summary="The Science and Tech volatility extension also finds no supported primary gain."
    else:
        winners=", ".join(volatility["supported"])
        volatility_takeaway=f"{winners} improves primary QLIKE against the validation-selected reference. Raw-reference sensitivity matters before claiming a general volatility advantage."
        volatility_summary="The separate volatility experiment requires its own benchmark and calibration checks."
    note(p,volatility_takeaway,size=7.5)

    p=doc[21]
    clear(p)
    title(p,"Same protocol, different amounts of evidence")
    text(p,(17,39,438,60),"Primary settlement comparison at 75% of scheduled life",8.5)
    figure(p,"test-samples",(14,63,440,177))
    text(p,(18,180,437,201),"Top 10% by volume within each category, followed by the same maturity and quote filters. Equal event weights within each category.",7.6)
    note(p,"The extension broadens the setting. Smaller samples leave wide uncertainty, and a common filter does not make category composition identical.")

    p=doc[22]
    clear(p)
    title(p,"No robust foundation-model gain over current price")
    text(p,(17,39,438,61),"Chronos-2 wins validation selection in all four categories",8.5)
    figure(p,"foundation-vs-price",(13,61,441,187))
    text(p,(17,187,439,203),"* S&T: original Holm3. Added categories: Holm9. Event-bootstrap 95% intervals are pointwise, not simultaneous.",6.6)
    note(p,"Climate favors Chronos on the point estimate. Its gain over price does not survive the nine-test correction (adjusted p = 0.283).")

    p=doc[23]
    clear(p)
    title(p,"Climate: recalibration sets a stronger benchmark")
    text(p,(17,39,438,59),"338 test events at the primary 75% origin",8.5)
    figure(p,"climate-calibration",(11,62,285,201))
    climate=scores[(scores.category==LABELS[3]) & (scores.split=="test") & (scores.origin==75)].set_index("model")
    market=float(climate.loc["Market","brier_q"])
    fm_skill=100*(1-float(climate.loc["Chronos-2","brier_q"])/market)
    recal_skill=100*(1-float(climate.loc["Recalibrated","brier_q"])/market)
    cc2=comp[(comp.category==LABELS[3]) & (comp.comparison=="C2")].iloc[0]
    paragraph(p,293,66,141,"Observed Brier reduction",f"Chronos-2: {fm_skill:.1f}%\nRecalibrated price: {recal_skill:.1f}%\nRelative to raw price.",h=65,size=8)
    paragraph(p,293,137,141,"Paired C2 comparison",f"Chronos minus recalibrated:\n{cc2.value:+.2f} [{cc2.lo:+.2f}, {cc2.hi:+.2f}]\nBrier × 100, 95% CI\nHolm9 p = {cc2.display_adjusted_p:.3f}",h=64,size=7.5)
    recal_path=root/"studies/climate-and-weather/results/recalibration.csv"
    recal=pd.read_csv(recal_path).set_index("model").loc["Chronos-2"]
    note(p,f"After recalibrating both forecasts, Chronos gains only {recal.after:+.2f} Brier points (95% CI {recal.after_lo:+.2f} to {recal.after_hi:+.2f}). Additional history value remains unestablished.",size=7.5)

    p=doc[25]
    clear(p)
    title(p,"What the evidence can and cannot establish")
    paragraph(p,17,45,200,"Selected cohorts","Lifetime volume and valid books at all origins select liquid, surviving contracts. These are retrospective cohorts.",h=56)
    paragraph(p,17,111,200,"Unequal support","Science/Tech, Economics and Politics have 31-37 primary test events. Climate has 338, but only five in its one-step price test.",h=65)
    paragraph(p,17,187,200,"Model assumptions","The Brownian and GBC results depend on their observation model and simulation prior.",h=50,size=7.8)
    paragraph(p,235,45,199,"No equivalence claim","An inconclusive comparison can allow meaningful gains and losses. It does not prove market efficiency.",h=56)
    paragraph(p,235,111,199,"Calibration and history","A raw-price win may come from calibration. Compare with a price-only correction before crediting history.",h=65)
    paragraph(p,235,187,199,"Exploratory extension","Volatility uses the previously studied Science/Tech cohort. It is not a fresh confirmatory test; new events would strengthen replication.",h=50,size=7.3)

    p=doc[26]
    clear(p)
    title(p,"Original questions, plus a volatility extension")
    answers=[
        ("Calibration", "Climate's recalibrated price beats Chronos (Holm9 p = 0.025). Bias correction is an essential benchmark.", "R1, R3"),
        ("Outcome history", "No selected-foundation gain over current price survives the relevant headline correction in any tested category.", "R2"),
        ("Price changes", "Science/Tech shows no supported CRPS or drift improvement. Other categories show some unadjusted horizon-specific signals.", "R4"),
        ("Market-specific prior", "GBC has no supported primary advantage over Chronos after correction. Its point-estimate ranking changes by category.", "R5"),
    ]
    for i,(heading,body,ref) in enumerate(answers):
        y=45+i*39
        text(p,(17,y,119,y+32),heading,8.2,True,RED)
        text(p,(124,y,394,y+36),body,8)
        text(p,(404,y,438,y+25),ref,7.2,True)
    note(p,"Price remains a demanding benchmark. "+volatility_summary,y=207,size=7.3)
    clear(doc[27],(12,102,443,166))
    text(doc[27],(20,113,434,139),"Code, frozen inputs, forecasts and figures accompany this presentation",8,align=1)

    # Preserve template section transitions while adding the comparison section.
    roadmaps={1:0,8:1,14:2,24:4}
    sections=["Question and data","Models and protocol","Science and Tech results","Cross-category comparison","Conclusions"]
    for page_index, active in roadmaps.items():
        p=doc[page_index]
        clear(p)
        for i,name in enumerate(sections):
            text(p,(17,60+i*28,438,82+i*28),f"{i+1}. {name}",9.2,color=RED if i==active else (.70,.62,.63))
    # Original nineteen, three category comparisons, one volatility extension.
    numbered=0
    toc=[]
    for i,p in enumerate(doc):
        if i==0:
            continue
        if i<=7: section=sections[0]
        elif i<=13: section=sections[1]
        elif i<=20: section=sections[2]
        elif i<=23: section=sections[3]
        else: section=sections[4]
        clear(p,(294,243,448,255))
        text(p,(296,245,417,255),section,4.6,color=GRAY,align=2)
        if i not in roadmaps:
            numbered+=1
            text(p,(420,245,446,255),f"{numbered} / 23",4.6,color=GRAY,align=2)
        if i in [2,9,15,21,25]:
            toc.append([1,section,i+1])
    assert numbered==23 and len(doc)==28
    doc.set_toc(toc)
    doc.set_metadata({"title":"Learning from Prediction-Market Dynamics: Science and Technology with Cross-Category Evidence",
        "author":"Basia Karwowska, Bharathan Sundar, Tongtong Jin, Vincent Drenth",
        "subject":"Original model families. Four-category evidence and a Science and Technology volatility extension."})
    target=root/"slides/multicategory-presentation.pdf"
    doc.subset_fonts()
    doc.save(target,garbage=4,deflate=True)
    doc.close()
    # All source and generated figures remain individually available.
    for folder, pattern in [(root/"results","*.csv"),(root/"figs","*.pdf"),(root/"data","*.gz")]:
        for path in sorted(folder.glob(pattern)):
            sources.append({"path":path.relative_to(root).as_posix(),"sha256":sha(path)})
    for path in [root/"study.toml",recal_path]:
        sources.append({"path":path.relative_to(root).as_posix(),"sha256":sha(path)})
    sources=list({row["path"]:row for row in sources}.values())
    manifest={"template": "slides/main-template.pdf", "pages":28,"numbered_slides":23,
        "source_template_pages_zero_based":mapping,"added_pages_one_based":[21,22,23,24],
        "volatility_page_one_based":21,"category_comparison_pages_one_based":[22,23,24],
        "inference":"Original S&T Holm3; three added categories Holm9; separate volatility Holm12; pointwise bootstrap intervals",
        "scope":"Original model families; Science/Tech volatility extension; no backup analyses or kitchen-sink challengers",
        "sources":sources,"builder_sha256":sha(Path(__file__)),"presentation_sha256":sha(target)}
    (root/"slides/multicategory-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    write_speaker_notes(root,volatility)
    print(json.dumps({"presentation":str(target),"pages":28,"numbered_slides":23,"sha256":sha(target)}))


def write_speaker_notes(root,volatility):
    """Portable notes for the PDF talk; timings sum to 25 minutes plus Q&A."""
    volatility_result=(f"No primary QLIKE gain passes Holm12; the smallest adjusted p is {volatility['min_adjusted_p']:.3f}. "
        if not volatility["supported"] else "Interpret any supported primary result alongside the raw-reference sensitivity. ")
    cues=[
        (20,"Opening","The current price already combines information from traders. We ask whether its history improves forecasts of settlement. Science and Technology is our main case, followed by three category replications.","slides/main-template.pdf"),
        (10,"Roadmap","Explain the method once, then move from the main case to the cross-category comparison.",""),
        (50,"The question","A contract pays one dollar if its event occurs. Clarify that we forecast probabilities, not trading profit. Additional categories broaden the evaluation without changing the models.","docs/methods.md"),
        (60,"Two tests","Distinguish binary settlement prediction from the distribution of a future quote. A martingale fixes the conditional mean, not an entire predictive distribution. The CRPS reference adds the Brownian model's distributional assumptions.","docs/methods.md, Scores and uncertainty"),
        (30,"Research questions","R2 is primary. Calibration, future-price forecasts and the simulation prior provide context. Cross-category replication repeats these questions.","results/comparisons.csv"),
        (55,"Main sample","After all filters, Science and Technology has 135 contracts from 82 events, including 37 test events. The 10% rank is over lifetime contract volume before maturity and quote filters. Contracts within one event share information, so events are the inference unit.","results/sample-counts.csv; docs/methods.md"),
        (40,"Unusual time series","Explain boundedness and resolution. Raw-scale intervals often violate probability boundaries; this motivates logits. The diagnostic plot is descriptive, not a formal test of a diffusion model.","figs/typical-paths.pdf; figs/increment-scale.pdf; results/selection.json"),
        (45,"Forecast clock","Every prediction sees only the prefix available at its origin. Scheduled life gives a common clock. The primary forecast starts at 75%, with 50% and 90% as secondary origins.","study.toml; docs/methods.md"),
        (10,"Models transition","Introduce the original model ladder.",""),
        (45,"Model ladder","Market uses one quote. Recalibration learns a correction from validation outcomes. Brownian, foundation models and GBC use paths. Only the recalibration map learns from actual settlement labels in the original study.","docs/methods.md, Models"),
        (55,"Benchmarks","Explain why raw price is a strong starting point and recalibrated price is a more demanding control for calibration. The Brownian filter uses spread as observation noise.","marketstudy/brownian.py; docs/methods.md"),
        (60,"Foundation models","Chronos-2 uses past spread and log volume with time remaining. TabPFN-TS uses clock features and past prices as in-context examples. Both checkpoints stay frozen. Outcome probabilities integrate the last pre-resolution predictive distribution.","marketstudy/foundations.py; docs/methods.md"),
        (65,"Simulated prior","GBC learns from one million simulated markets. Explain the prior, simulator and quantile network using the original diagram. We reuse exactly the same checkpoint across categories.","marketstudy/gbc.py; results/gbc.pt"),
        (55,"Evaluation","Selection uses validation only. Test events are kept together and weighted equally. Primary comparisons are C1-C3, with a separate original Holm3 family and Holm9 for the three added categories. This extension was designed after seeing the reference results and is retrospective.","results/category-summary/category-comparisons.csv; study.toml"),
        (10,"Results transition","All following R1-R5 pages show Science and Technology until the cross-category section.",""),
        (75,"R1 calibration","At the primary origin, the calibration joint test is inconclusive. The unadjusted 90% diagnostic has p=.031, but avoid claiming a stable bias across origins. Limited validation and test events leave wide uncertainty.","results/mz-calibration.csv; figs/reliability-market.pdf"),
        (105,"R2 primary result","Walk through the zero line and interval direction. Chronos was selected before test evaluation. Its primary difference is +0.21 Brier points, with a wide interval. TabPFN's better observed primary score is descriptive; choosing it after seeing test outcomes would alter the rule. The cross-origin test p=.528 is also inconclusive.","results/comparisons.csv; results/proper-scores.csv; results/selection.json"),
        (85,"R3 calibration versus history","The Brownian model is the validation-selected path model. After both forecasts receive the validation calibration procedure, its gain is +0.41 Brier points with an interval including zero. The decomposition is descriptive; it does not identify a causal mechanism.","results/recalibration.csv; results/murphy.csv"),
        (70,"R4 future prices","Science and Tech provides no clear foundation-model CRPS gain or directional drift result. One-step Chronos skill is -1.8%, CI -15.5% to 8.5%. Do not generalize this to every horizon in other categories. The null is a distributional benchmark, not a single flat-price forecast.","results/price-test.csv"),
        (60,"R5 prior versus scale","GBC minus Chronos is -0.54 Brier points, with an interval from -2.86 to +1.75. This leaves both improvement and deterioration plausible. Simulation-specific assumptions limit what the comparison says about Bayesian methods generally.","results/comparisons.csv"),
        (75,"Science and Tech volatility",f"This is a separate target: summed squared hourly midpoint changes. Six hours is primary; twelve and twenty-four hours are secondary. There are {volatility['events']} primary test events and {volatility['contracts']} contracts. Chronos-2 and TabPFN-TS forecast new realized-variance histories. Brownian simulates joint hourly quotes with spread noise. GBC retrains the original network on one million simulated paths for the variance target. These are new task forecasts, not uncertainty extracted from saved price forecasts. The reference is recent-market volatility, selected and scaled using validation only. Positive QLIKE gain favors the model. Pointwise bootstrap intervals and Holm12 paired t-tests can differ. "+volatility_result+"Raw references and all horizons remain in the full results: calibration and the large validation-to-test variance shift limit a general superiority claim. The same cohort was already inspected, so this extension remains exploratory rather than an independent confirmation.","studies/science-tech-volatility/protocol.json; studies/science-tech-volatility/results/selected-comparisons.csv; studies/science-tech-volatility/results/all-scores.csv; figs/science-tech-volatility/slide-summary.pdf"),
        (45,"Category support","Keep the axes on event counts. Climate dominates sample size but is not pooled with the smaller categories. Same methods do not guarantee identical populations. Elections and World could not support the unchanged filters; Commodities was deferred for acquisition cost before model comparisons.","figs/multicategory/test-samples.csv; docs/provenance/category-selection.md"),
        (100,"Cross-category primary result","Start at Science and Tech, then compare the three replication intervals. Climate's unadjusted interval excludes zero, but its adjusted p=.283 does not support a family-wide claim of improvement. Intervals are pointwise while the displayed p-values adjust the declared families. We did not test whether category effects differ.","figs/multicategory/headline-comparisons.csv"),
        (100,"Climate and calibration","The observed Brier scores are .235892 for price, .227302 for Chronos and .209089 for recalibrated price. Relative reductions are 3.6% and 11.4%. The supported headline test is raw Chronos versus recalibrated price: +1.82 Brier points, CI +0.64 to +2.95, Holm9 p=.0254. Recalibrated versus raw price is outside that headline family. R3 gives both forecasts their own validation recalibration: Chronos' remaining gain is +0.16 Brier points, CI -0.28 to +0.63. This is the more direct control for calibration, and does not establish added history value.","figs/multicategory/climate-calibration.csv; results/category-summary/category-comparisons.csv; studies/climate-and-weather/results/recalibration.csv"),
        (10,"Conclusions transition","Return to the four original research questions and distinguish the added volatility task.",""),
        (65,"Limits","Point to the sample and design limitations that constrain generalization. Inconclusive is not equivalent. Lifetime-volume selection is retrospective. The secondary Climate one-step sample is only five events. Fees and risk premia matter for any trading interpretation.","docs/methods.md; studies/climate-and-weather/results/price-test.csv"),
        (80,"Four answers","The main contribution is a disciplined benchmark comparison across settings. Calibration can matter, but the selected foundation model did not establish a robust settlement advantage. No corrected GBC advantage appears either. Price-path results vary by horizon and category; secondary unadjusted signals do not overturn the primary outcome result.","results/comparisons.csv; results/category-summary/category-comparisons.csv; studies/*/results/price-test.csv"),
        (0,"Questions","Reserve five minutes for questions. Keep the per-category full decks and saved tables available for reference; they are not appended as backup slides.","README.md"),
    ]
    total=sum(row[0] for row in cues)
    # A small explicit cushion remains for transitions in a 25-minute delivery.
    assert total <= 1500 and len(cues)==28, total
    lines=["# Presenter notes: Science and Technology with cross-category evidence", "",
        f"Budget: {total//60}:{total%60:02d} of speaking cues, {(1500-total)} seconds of transition cushion, then 5 minutes of questions (30 minutes total).", "",
        "The PDF retains the original template's cover, authors, section layout and original question order. Three category comparisons and one Science/Tech volatility slide extend the main deck to 23 numbered slides (28 physical pages including the cover and roadmaps). The volatility slide follows R5 and uses the same four model families. There are no backup analyses or kitchen-sink challengers.", "",
        "Rebuild from the repository's `prediction-markets-tsfm` directory with `python scripts/multicategory_presentation.py`. Values come from saved original-model results. The builder does not rerun statistical tests or select models.", ""]
    elapsed=0
    for page,(seconds,heading,body,source) in enumerate(cues,1):
        lines.extend([f"## PDF page {page}: {heading}", "", f"Target: {seconds} seconds. Start around {elapsed//60}:{elapsed%60:02d}.", "", body, ""])
        if source:
            lines.extend(["Sources: "+source+".", ""])
        elapsed+=seconds
    (root/"slides/multicategory-speaker-notes.md").write_text("\n".join(lines),encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args()
    if args.root.resolve()!=ROOT:
        parser.error("Run the copy of this script inside the project root you want to build")
    build(ROOT)
