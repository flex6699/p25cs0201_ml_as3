# ML Assignment 3: MLPs, CNNs, Autoencoders, SVMs and Clustering on CIFAR-10

Aniruddha Bohra, roll number `p25cs0201`. **Split seed = 250201**: the digits of the roll number, in order (`config.py`).

All code here is plain PyTorch and scikit-learn written for this assignment. It uses no pretrained weights, no external data and no architecture search. The official test set is evaluated only after every choice has been fixed on the 5,000-image validation split.

The report is in `report/main.pdf`. Its source is `report/main.tex`, and `report/build.sh` rebuilds it.

## Environment

```bash
conda env create -f environment.yml     # Python 3.11, PyTorch 2.15, scikit-learn 1.9
conda activate ml3
```

or `pip install -r requirements.txt`. CIFAR-10 downloads itself into `./data` on the first run.

## Reproduce every number in the report

Run the questions in this order. q2 and q3 load the Q1(a) models from `results/shared/`, and q4 loads the representation exported by q3.

```bash
python q1.py --mode full
python q2.py --mode full
python q3.py --mode full
python q4.py --mode full --svm-max-iter 2000000
```

`python run_all.py --mode full` runs the same four commands in sequence. The final logs of the reported run are in `logs/` (`q1.log` to `q4.log`, each ending in `exit 0`). `logs/q3_firstpass.log` is an earlier q3 pass with identical models, made before the hole-only rows were added to Q3(b).

Other flags:
- `--force` retrains instead of loading cached checkpoints.
- `--no-lr-search` uses lr=0.05.
- `--mode quick` and `--mode smoke` run with reduced budgets. Smoke numbers are meaningless.
- `ML3_FAKE_DATA=1` runs on random data without downloading CIFAR-10.

Rough cost on one RTX A6000: Q1 about 1.5 h, Q2 under 5 min (it reuses Q1's models), Q3 about 30 min, Q4 about 20 min.

## Figure scripts

- Each `q*.py` writes its own figures into `results/qN/`. The plotting helpers are `plot_histories`, `plot_image_grid` and `plot_matrix` in `common.py`.
- `report/make_q4b_figures.py` regenerates the Q4(b) pair figures (full and compact) in seconds. It refits the selected SVM on the saved 20k subset, and stops with an error unless it reproduces the reported test accuracy exactly.
- `report/build.sh` copies the figures used in the paper into `report/figs/` and compiles `report/main.pdf`. It needs [tectonic](https://tectonic-typesetting.github.io): `conda install -c conda-forge tectonic`.

## What is reused where

| Artefact | Introduced in | Reused by |
|---|---|---|
| 45k/5k stratified split, seed 250201 (`results/shared/split_indices.npz`) | setup | every question |
| `mlp_matched_clean`, `mlp_matched_perm` (1.15 M params) | Q1(a) | Q2(a,b,c) |
| `cnn_matched_clean` (1.15 M params) | Q1(a) | Q2(a,c), Q3(b) fixed classifier, Q3(c), Q4 |
| `cnn_matched_perm` | Q1(a) | Q2(b) |
| AEs with bottleneck 16 / 64 / 256 | Q3(a) | Q3(b) baseline, Q3(c) |
| Denoising (masking) AE | Q3(b) | Q3(c) |
| Fixed representation `features_q4.npz` (best validation probe: CNN penultimate features) | Q3(c) | Q4(a,b,c) |

## Where each deliverable lands

**Q1** (`results/q1/`)
- `a_models_table.csv`: model specification, parameter count, train/val/test accuracy.
- `a_capacity_curves.png`, `a_permutation_curves.png`: train and validation curves.
- `b_labelnoise_history.csv`: per-epoch validation accuracy, clean-half accuracy, and corrupted-half accuracy against the assigned and the true labels.
- `b_randomlabel_history.csv`, `b_memorisation.png`, `b_memorisation_summary.json`.

**Q2** (`results/q2/`)
- `ab_model_table.csv`, `ab_curves.png`, `ab_results.json`. The fairness criterion is recorded before the results.
- Q2(c), area-matched centre vs border occlusion: `c_occlusion_table.csv`, `c_paired_centre_vs_border.csv`, `c_occlusion_curves.png`, `c_confidence_hist.png`, `c_confusion_*.png`, `c_per_class_occlusion.csv`, `c_confident_errors_centre.png`, `c_results.json`.

**Q3** (`results/q3/`)
- `a_autoencoder_table.csv`, `a_ae_curves.png`, `a_reconstructions.png`, `a_results.json`.
- `b_denoising_table.csv`: fixed CNN on masked images, on clean-AE and denoising-AE reconstructions, and on hole-only composites.
- `b_denoising_examples.png`, `b_results.json`.
- `c_probe_table.csv`, `c_recon_vs_probe.png`, `c_results.json`.

**Q4** (`results/q4/`)
- `a_svm_sweep.csv`: 6 values of C × 4 kernels, with train accuracy, validation accuracy and SV fraction.
- `a_svm_sweep.png`, `a_svm_confusion.png`, `a_results.json`.
- `b_hard_pairs.csv`, `b_pair_*.png` (support vectors and near-boundary test images with decision values), `b_decision_values.png`, `b_results.json`.
- `c_cluster_selection.csv`, `c_contingency.png`, `c_svm_vs_cluster_pairs.csv`, `c_svm_vs_cluster.png`, `c_results.json`.

`results/ALL_RESULTS.json` merges the four per-question summaries. `python collect_results.py` zips all numbers and figures, without checkpoints.

## Earlier run (kept for transparency)

`results_v1/` holds the numbers and figures from the first complete run, before Q2(c), Q3(b) and the Q4 representation were redesigned. Its README lists the differences. Q1 and Q2(a,b) are identical in both runs.

## Protocol notes

- **Fairness (Q1/Q2):**
  - The parameter counts are matched: MLP 1,149,901 vs CNN 1,148,874.
  - The optimiser, schedule, epochs and batch size are identical.
  - Augmentation is identical and is applied before any pixel transform.
  - The learning rate is chosen per model family from the same grid on the same validation split.
- **Fixed transforms:** pixel permutations, occlusions and masks are built once from seeds, and the same transformation is applied to the corresponding test images.
- **Q1(b):** no augmentation, dropout or weight decay, so that the regulariser does not decide when memorisation happens.
- **Q4 subsets:** the SVM sweep uses a fixed stratified 10,000-code training subset (`BUDGET["full"]["svm_train_n"]`). The selected SVM is refitted once on a fixed 20,000-code subset. Both subsets are drawn before model selection.
