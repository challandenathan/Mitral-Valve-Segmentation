# AML 2026 — Project 2: Mitral Valve Segmentation

Workspace for ETH Zurich AML 2026 Task 2 (binary segmentation of the mitral valve in echocardiography videos).

## Project Structure

```text
.
├── AML_2026_Project_2.pdf   # Course slides & rules
├── data.py                  # Kaggle dataset download script
├── data/                    # Raw Kaggle files (git-ignored)
│   ├── train.pkl            # 65 training videos (19 expert, 46 amateur)
│   ├── test.pkl             # 20 test videos (all expert)
│   ├── sample.csv           # Reference submission format
│   └── task3.ipynb          # Course helper notebook
├── notebooks/
│   ├── 01_eda.ipynb         # Data exploration & visualization
│   └── 02_baseline.ipynb    # Modeling, CV evaluation & submission template
├── src/                     # Lightweight helpers imported by notebooks
│   ├── data_io.py           # Pickle I/O, frame extraction, fast RLE submission writer
│   ├── metrics.py           # Frame-level & median Jaccard Index (IoU)
│   └── viz.py               # Echo frame, mask & ROI box plotting
├── checkpoints/             # Saved model weights (git-ignored)
├── submissions/             # Generated Kaggle CSVs (git-ignored)
└── outputs/                 # Figures and intermediate artifacts (git-ignored)
```

## Quick Start

Launch Jupyter from the project root:

```bash
jupyter lab
# or
jupyter notebook
```

Then open [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) to explore the dataset, and [notebooks/02_baseline.ipynb](notebooks/02_baseline.ipynb) to start experimenting.

## Key Task Rules & Facts

- **Metric:** Median Jaccard Index (IoU) over 3 expert-labelled frames per test video.
- **Public 4.0 baseline:** Median IoU = `0.40`.
- **No pretrained models** and **no external data** — train everything from scratch on the provided data.
- **Validation tip:** All 20 test videos come from the high-resolution `expert` dataset, so always track validation Median IoU on held-out `expert` videos (split by video, never by frame).
