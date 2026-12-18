# Homework 3 - Unsupervised Image Segmentation on BSDS500
**Student ID:** VR565475

Colour-only vs colour+position clustering (K-means, MiniBatch K-means, diagonal GMM), k = 8 regions,
evaluated with mIoU (Hungarian matching), ARI, Boundary F-score (2 px tolerance) and runtime.
Ground truth is used only for evaluation, never for segmentation. The optional graph-cut part was not implemented.

## Layout
```
segment.py        load data, segment, evaluate, save per-image metrics + figures
make_report.py    builds report tables/figures/PDF from the result files
results/              summary_*.csv, metrics_*.json, environment.json (validation + test)
figures/report/       figures used in the report
HW3_Report_VR565475.pdf
```

## Data (not included in the repository)
Download BSDS500 (`BSR_bsds500.tgz`) from the Berkeley Segmentation Dataset page, extract it, and use
`BSR/BSDS500/data` as `--data` (it must contain `images/{train,val,test}` and `groundTruth/{train,val,test}`).
Official split: 200 train / 100 val / 200 test.

## Install
```
pip install -r requirements.txt
```

## Reproduce
Validation (choose the spatial weight lambda; test labels are not touched):
```
python src/segment.py --data BSR/BSDS500/data --split val --lambda 0.10 --output .
cp results/summary_val.csv results/summary_val_lambda_010.csv
python src/segment.py --data BSR/BSDS500/data --split val --lambda 0.25 --output .
cp results/summary_val.csv results/summary_val_lambda_025.csv
python src/segment.py --data BSR/BSDS500/data --split val --lambda 0.50 --output .
cp results/summary_val.csv results/summary_val_lambda_050.csv
```
Final test run, once, with the validation-selected lambda = 0.50 (the script refuses to overwrite an existing test result unless `--force`):
```
python src/segment.py --data BSR/BSDS500/data --split test --lambda 0.50 --output .
```
Report tables, figures and PDF from the real result files:
```
python make_report.py --data BSR/BSDS500/data --repo https://github.com/M-Zulqarnain11/Homework-3-Image-Segmentation
```

## Fixed settings
- k = 8 for every image and method; seed 565475 (Python, NumPy and each estimator).
- Longest side resized to <= 160 px; references resized with nearest-neighbour interpolation.
- RGB -> CIE Lab, scaled to ~[0,1]; spatial features = normalised x,y times lambda.
- K-means: k-means++, 5 inits, 100 iters. MiniBatch: 3 inits, batch 2048. GMM: diag covariance, 2 inits, reg 1e-5.
- Each score is computed against every human annotation and averaged per image, then averaged over images.
- mIoU: Hungarian one-to-one matching, mean IoU over matched pairs. ARI: pixel-wise. Boundary F: 2 px tolerance.
- Runtime = clustering time per image only.

## Reproducibility notes
Library versions are written to `results/environment.json`. Clustering is seeded, but runtimes depend on hardware, and
tiny numerical differences may occur across library versions. Per-image figures (`figures/*.png`, ~1200 files per split) are
generated locally and only a selection is committed.
