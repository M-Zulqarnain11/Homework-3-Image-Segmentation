"""Build tables, figures and the PDF report from REAL result files (nothing is hard-coded).

Needs (produced by segment.py): results/metrics_test.json, results/summary_test.csv,
results/summary_val_lambda_{010,025,050}.csv, results/environment.json.
Usage: python src/make_report.py --data /content/BSR/BSDS500/data --repo "https://github.com/<user>/<repo>"
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import segment as S

SID, LAM = "VR565475", 0.50
METHODS = {"kmeans": "K-means", "minibatch": "MiniBatch K-means", "gmm": "GMM (diag)"}
FEATS = {"color": "Color only (Lab)", "color_xy": "Color + position"}
METRICS = ["mIoU", "ARI", "boundary_F"]

def best_variant(summary):
    r = summary.sort_values("mIoU", ascending=False).iloc[0]
    return r["method"], r["features"]

def make_figures(df, summary, data_root, figdir):
    figdir.mkdir(parents=True, exist_ok=True)
    # 1) bar chart of the three metrics for every variant
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    labels = [f"{METHODS[m]}\n{'+xy' if f=='color_xy' else 'color'}" for m, f in zip(summary.method, summary.features)]
    for a, met in zip(ax, METRICS):
        a.bar(range(len(summary)), summary[met], color=["#4C72B0" if f == "color" else "#DD8452" for f in summary.features])
        a.set_xticks(range(len(summary))); a.set_xticklabels(labels, fontsize=6, rotation=45, ha="right")
        a.set_title(met.replace("_", " ")); a.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(figdir / "fig_metrics.png", dpi=150); plt.close(fig)

    method, feat = best_variant(summary)
    sub = df[(df.method == method) & (df.features == feat)].sort_values("mIoU").reset_index(drop=True)
    picks = [("worst", sub.iloc[i].image) for i in (0, 1)] + [("best", sub.iloc[-i].image) for i in (1, 2)]
    # 2) correct / incorrect examples of the best variant (re-computed with the same fixed seed)
    fig, ax = plt.subplots(len(picks), 3, figsize=(7.5, 2.1 * len(picks)))
    for r, (kind, name) in enumerate(picks):
        path = data_root / "images" / "test" / name
        im, refs = S.load_pair(path, data_root, "test")
        S.seed_all(); pred = S.cluster(S.features(im, feat == "color_xy", LAM), method).reshape(im.shape[:2])
        sc = sub[sub.image == name].iloc[0]
        for c, (img, t, cm) in enumerate([(im, f"{name} ({kind})", None), (refs[0], "human ref #1", "nipy_spectral"),
                                           (pred, f"pred mIoU={sc.mIoU:.2f}", "nipy_spectral")]):
            ax[r, c].imshow(img, cmap=cm); ax[r, c].set_title(t, fontsize=7); ax[r, c].axis("off")
    fig.suptitle(f"Best variant: {METHODS[method]}, {FEATS[feat]} - 2 worst / 2 best test images by mIoU", fontsize=8)
    fig.tight_layout(); fig.savefig(figdir / "fig_examples.png", dpi=130); plt.close(fig)
    # 3) one median image, all six variants
    med = df[(df.method == method) & (df.features == feat)].sort_values("mIoU").iloc[len(sub) // 2].image
    im, refs = S.load_pair(data_root / "images" / "test" / med, data_root, "test")
    fig, ax = plt.subplots(2, 4, figsize=(8, 4.2))
    ax[0, 0].imshow(im); ax[0, 0].set_title("Input", fontsize=7); ax[1, 0].imshow(refs[0], cmap="nipy_spectral"); ax[1, 0].set_title("Human ref #1", fontsize=7)
    for k, (m, f) in enumerate([(m, f) for f in ("color", "color_xy") for m in METHODS]):
        S.seed_all(); p = S.cluster(S.features(im, f == "color_xy", LAM), m).reshape(im.shape[:2])
        a = ax[k // 3, 1 + k % 3]; a.imshow(p, cmap="nipy_spectral"); a.set_title(f"{METHODS[m]} {'+xy' if f=='color_xy' else 'color'}", fontsize=7)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle(f"All variants on {med}", fontsize=8); fig.tight_layout(); fig.savefig(figdir / "fig_variants.png", dpi=130); plt.close(fig)
    return method, feat

def paired_stats(df):
    rows = []
    for m in METHODS:
        a = df[(df.method == m) & (df.features == "color")].set_index("image")
        b = df[(df.method == m) & (df.features == "color_xy")].set_index("image")
        d = (b.mIoU - a.mIoU).dropna()
        rows.append(dict(method=m, mean_diff_mIoU=d.mean(), std=d.std(), frac_images_improved=(d > 0).mean(), n=len(d)))
    return pd.DataFrame(rows)

def build_pdf(args, summary, val, paired, best, df, env, out):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib import colors
    ss = getSampleStyleSheet(); B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=11.5)
    H = ParagraphStyle("h", parent=ss["Heading2"], fontSize=11, spaceBefore=6, spaceAfter=3)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8*cm, rightMargin=1.8*cm, topMargin=1.6*cm, bottomMargin=1.6*cm)
    el = []; P = lambda t, s=B: el.append(Paragraph(t, s))
    def tbl(data, widths=None):
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 7.5), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("ALIGN", (2, 1), (-1, -1), "CENTER")]))
        el.append(t); el.append(Spacer(1, 4))
    def img(p, w):
        from PIL import Image as PI
        iw, ih = PI.open(p).size; el.append(Image(str(p), width=w, height=w * ih / iw))
    n = df.image.nunique()
    P("Homework 3: Unsupervised Image Segmentation on BSDS500", ss["Title"])
    P(f"Computer Vision, Fall 2026 &nbsp;|&nbsp; Student ID: <b>{SID}</b> &nbsp;|&nbsp; Code: {args.repo}")
    P("1. Introduction", H)
    P("We segment BSDS500 images into a fixed number of regions with unsupervised pixel clustering and compare "
      "<b>colour-only</b> features against <b>colour + normalised position</b> features, using three clustering approaches "
      "(K-means, MiniBatch K-means, diagonal-covariance Gaussian mixture). Ground-truth annotations are never used during segmentation, "
      "only for evaluation. The optional graph-cut part of the assignment was not implemented.")
    P("2. Methodology", H)
    P(f"<b>Preprocessing.</b> Images are resized so the longest side is at most {S.MAX_SIDE} px (anti-aliased); reference maps are resized with "
      "nearest-neighbour interpolation; the same policy is applied to all splits. RGB is converted to CIE Lab and scaled to about [0,1] "
      "(L/100, (a+128)/255, (b+128)/255). <b>Features.</b> Colour-only: 3-D Lab vector. Colour+position: 5-D vector (Lab, "
      f"&lambda;&middot;x/(W-1), &lambda;&middot;y/(H-1)) where &lambda; is the spatial weight. <b>Clustering.</b> k = {S.K} for every image and method; "
      "each cluster label is one region (no connected-component splitting, so a region may be spatially disconnected). "
      "K-means: k-means++, 5 inits, 100 iterations. MiniBatch K-means: 3 inits, batch 2048. GMM: diagonal covariance, 2 inits, reg 1e-5. "
      "All pixels are used (no subsampling); seed " + str(S.SEED) + ".")
    P("<b>Evaluation.</b> Each prediction is scored against <i>every</i> human annotation of the image and the scores are averaged "
      "(per-image mean over annotators, then mean over images). <b>mIoU</b>: predicted and reference regions are matched one-to-one with the "
      "Hungarian algorithm maximising overlap; IoU is averaged over matched pairs (surplus unmatched regions are not scored). "
      f"<b>ARI</b>: pixel-wise adjusted Rand index. <b>Boundary F-score</b>: boundary precision/recall with {S.TOL}-pixel tolerance. "
      "<b>Runtime</b>: seconds of clustering per image (excludes loading/evaluation), on the Colab CPU.")
    P("3. Experimental setup", H)
    P(f"Official BSDS500 split: 200 train / 100 validation / 200 test; the train split was not needed because there is no learned model. "
      f"The spatial weight &lambda; was chosen on the 100 validation images only (candidates 0.10, 0.25, 0.50), and the test split was then run "
      f"once with &lambda; = {LAM:.2f} ({n} test images). Software: Python {env['python']}, NumPy {env['numpy']}, scikit-learn {env['sklearn']}, "
      f"SciPy {env['scipy']}, scikit-image {env['skimage']}.")
    vt = [["Method", "Features", "lam=0.10", "lam=0.25", "lam=0.50"]]
    for m in METHODS:
        for f in ("color", "color_xy"):
            row = [METHODS[m], FEATS[f]]
            for l in ("010", "025", "050"):
                d = val[l]; row.append(f"{d[(d.method == m) & (d.features == f)].mIoU.iloc[0]:.3f}")
            vt.append(row)
    P("<b>Table 1.</b> Validation mIoU (100 images) vs. spatial weight. Colour-only rows do not depend on &lambda;. &lambda;=0.50 had the highest "
      "validation mIoU for all three clustering methods and was selected; 0.50 is the edge of the grid searched, so a larger value was not tested.")
    tbl(vt, [3.6*cm, 4*cm, 2.2*cm, 2.2*cm, 2.2*cm])
    P("4. Results", H)
    tt = [["Method", "Features", "mIoU", "ARI", "Boundary F", "Runtime (s/img)"]]
    for _, r in summary.iterrows():
        tt.append([METHODS[r.method], FEATS[r.features], f"{r.mIoU:.3f}", f"{r.ARI:.3f}", f"{r.boundary_F:.3f}", f"{r.runtime_sec:.3f}"])
    P(f"<b>Table 2.</b> Held-out test results ({n} images, &lambda;={LAM:.2f}, k={S.K}; mean over images and annotators).")
    tbl(tt, [3.6*cm, 3.6*cm, 2*cm, 2*cm, 2.4*cm, 2.8*cm])
    pt = [["Method", "Mean mIoU gain (+xy - colour)", "Std over images", "% images improved"]]
    for _, r in paired.iterrows():
        pt.append([METHODS[r.method], f"{r.mean_diff_mIoU:+.3f}", f"{r['std']:.3f}", f"{100*r.frac_images_improved:.0f}%"])
    P("<b>Table 3.</b> Paired per-image effect of adding position features on test mIoU.")
    tbl(pt, [4*cm, 5*cm, 3.2*cm, 3.2*cm])
    img(args.figdir / "fig_metrics.png", 15*cm)
    P("<b>Figure 1.</b> Test metrics per variant (blue: colour only, orange: colour + position).")
    img(args.figdir / "fig_variants.png", 13.5*cm)
    P("<b>Figure 2.</b> The same test image segmented by all six variants (colours are arbitrary label ids).")
    img(args.figdir / "fig_examples.png", 11.5*cm)
    P(f"<b>Figure 3.</b> Best variant ({METHODS[best[0]]}, {FEATS[best[1]]}): the two worst and two best test images by mIoU.")
    P("5. Discussion", H)
    top = summary.sort_values("mIoU", ascending=False).iloc[0]; fast = summary.sort_values("runtime_sec").iloc[0]
    gain = paired.set_index("method")
    P(f"<b>Best method.</b> By mIoU the best variant is {METHODS[top.method]} with {FEATS[top.features].lower()} (mIoU {top.mIoU:.3f}, ARI {top.ARI:.3f}, "
      f"boundary F {top.boundary_F:.3f}); the fastest is {METHODS[fast.method]} with {FEATS[fast.features].lower()} ({fast.runtime_sec:.3f} s/img). "
      f"Mean runtimes per image (colour-only): " + ", ".join(
          f"{METHODS[m]} {summary[(summary.method == m) & (summary.features == 'color')].runtime_sec.iloc[0]:.3f} s" for m in METHODS) + ".")
    P("<b>Effect of colour and position.</b> " + " ".join(
        f"{METHODS[m]}: {gain.loc[m,'mean_diff_mIoU']:+.3f} mIoU on average, improving {100*gain.loc[m,'frac_images_improved']:.0f}% of images."
        for m in METHODS) +
      " Colour-only clustering groups pixels of similar colour wherever they lie, so it fragments objects with texture or shading and merges distant "
      "regions that share a colour (e.g. sky and water). Adding position acts as spatial regularisation that favours compact, contiguous regions, "
      "which tends to match human partitions better, but too large a weight turns the result into a grid-like tessellation that ignores object borders. "
      "We did not run an ablation separating these effects, and &lambda; was only searched on three values, so these are plausible explanations rather than tested claims.")
    P("<b>Errors and limitations.</b> Typical failure causes for pixel clustering are strong texture, illumination change, and a mismatch between "
      "the fixed k=8 and the number of regions humans drew; read the worst examples in Figure 3 with these in mind. A fixed k cannot adapt to image complexity. Clusters ignore pixel "
      "connectivity, so regions can be disconnected. Human annotations are ambiguous and differ in granularity, so even a perfect algorithm cannot reach "
      "1.0 against every annotator; boundary F with a tolerance partly mitigates this. Our mIoU averages only over matched region pairs, which is lenient "
      "when the numbers of predicted and reference regions differ. Differences of about 0.01 between variants should not be over-interpreted given the "
      f"{n} test images and large per-image spread (see Table 3 std); the paired per-image comparison is more informative than the difference of means.")
    P("6. Conclusion", H)
    P(f"On {n} held-out BSDS500 test images, {METHODS[top.method]} with {FEATS[top.features].lower()} gave the best mIoU ({top.mIoU:.3f}). Position features "
      "changed mIoU as in Table 3. All numbers are produced by the code in the repository and can be regenerated with the README commands.")
    P("References", H)
    P("Arbelaez, Maire, Fowlkes, Malik. Contour Detection and Hierarchical Image Segmentation. IEEE TPAMI 33(5), 2011. "
      "Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.")
    doc.build(el)
    return doc.page

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--results", default="results")
    ap.add_argument("--repo", default="https://github.com/<your-username>/<your-repo>")
    ap.add_argument("--out", default=f"HW3_Report_{SID}.pdf")
    args = ap.parse_args(); res = Path(args.results); args.figdir = Path("figures") / "report"
    df = pd.DataFrame(json.load(open(res / "metrics_test.json")))
    summary = pd.read_csv(res / "summary_test.csv"); env = json.load(open(res / "environment.json"))
    val = {l: pd.read_csv(res / f"summary_val_lambda_{l}.csv") for l in ("010", "025", "050")}
    best = make_figures(df, summary, Path(args.data), args.figdir)
    paired = paired_stats(df); paired.to_csv(res / "paired_spatial_effect_test.csv", index=False)
    pages = build_pdf(args, summary, val, paired, best, df, env, Path(args.out))
    print(f"Wrote {args.out}: {pages} pages (limit 3-5 excluding references)")
    print(summary.to_string(index=False)); print(paired.to_string(index=False))

if __name__ == "__main__":
    main()
