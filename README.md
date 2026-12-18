# Homework 3 - Unsupervised Image Segmentation on BSDS500

**Student ID:** VR565475

Colour-only vs colour+position clustering using K-means, MiniBatch K-means, and diagonal GMM with k = 8 regions.

Evaluation metrics: mIoU (Hungarian matching), ARI, Boundary F-score (2 px tolerance), and runtime. Ground-truth annotations are used only for evaluation, never for segmentation. The optional graph-cut part was not implemented.

## Repository Layout

```text
segment.py
make_report.py
requirements.txt
README.md
results/
    summary_test.csv
    summary_val.csv
    summary_val_lambda_010.csv
    summary_val_lambda_025.csv
    summary_val_lambda_050.csv
    metrics_test.json
    metrics_val.json
    environment.json
figures/report/          # report figures, if generated/committed
HW3_Report_VR565475.pdf
```

`segment.py` performs segmentation and evaluation. `make_report.py` builds report tables, figures, and the PDF from saved result files. The dataset and the full set of per-image figures are not included in the repository.

## Dataset (Not Included)

Download BSDS500 (`BSR_bsds500.tgz`) from the Berkeley Segmentation Dataset page, extract it, and use `BSR/BSDS500/data` as `--data`. It must contain `images/{train,val,test}` and `groundTruth/{train,val,test}`.

Official split: 200 train / 100 validation / 200 test images.

## Installation

```bash
pip install -r requirements.txt
```

## Reproduce

Run the validation experiments to select the spatial weight lambda. These commands assume the dataset is available at `BSR/BSDS500/data` and that the commands are run from the repository root.

```bash
python segment.py --data BSR/BSDS500/data --split val --lambda 0.10 --output .
cp results/summary_val.csv results/summary_val_lambda_010.csv

python segment.py --data BSR/BSDS500/data --split val --lambda 0.25 --output .
cp results/summary_val.csv results/summary_val_lambda_025.csv

python segment.py --data BSR/BSDS500/data --split val --lambda 0.50 --output .
cp results/summary_val.csv results/summary_val_lambda_050.csv
```

The selected value is **lambda = 0.50**, based on validation results.

Run the final test evaluation once:

```bash
python segment.py --data BSR/BSDS500/data --split test --lambda 0.50 --output .
```

The script refuses to overwrite an existing test result unless `--force` is provided.

Generate report tables, figures, and the PDF from the saved result files:

```bash
python make_report.py --data BSR/BSDS500/data --repo https://github.com/M-Zulqarnain11/Homework-3-Image-Segmentation
```

## Fixed Settings

- k = 8 for every image and method; seed 565475 (Python, NumPy, and each estimator).
- Longest image side resized to at most 160 px; references resized with nearest-neighbour interpolation.
- RGB converted to CIE Lab and scaled approximately to [0,1].
- Spatial features use normalised x,y coordinates multiplied by lambda.
- K-means: k-means++ initialisation, 5 initialisations, 100 iterations.
- MiniBatch K-means: 3 initialisations, batch size 2048.
- GMM: diagonal covariance, 2 initialisations, regularisation 1e-5.

## Evaluation Protocol

Each segmentation is evaluated against every available human annotation. Scores are averaged per image and then across images.

- **mIoU:** Hungarian one-to-one label matching, followed by mean IoU over matched pairs.
- **ARI:** pixel-wise Adjusted Rand Index.
- **Boundary F-score:** boundary evaluation with a 2-pixel tolerance.
- **Runtime:** clustering time per image only.

## Reproducibility Notes

Library versions are recorded in `results/environment.json`. Clustering is seeded, but runtimes depend on hardware and small numerical differences may occur across library versions. Per-image figures are generated locally; only selected examples are included in the report/repository.
