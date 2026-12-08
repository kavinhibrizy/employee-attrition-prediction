# Predicting Employee Attrition

**Tabular Binary Classification · Residual GBDTs + Spline/Step Backbone + Neural Ensemble**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OOF ROC AUC](https://img.shields.io/badge/10--Fold%20OOF%20AUC-0.836765-success)](#model-performance--progression)
[![Public LB](https://img.shields.io/badge/V1%20Public%20LB-0.83758-blue)](#model-performance--progression)
[![LogLoss](https://img.shields.io/badge/OOF%20LogLoss-0.349992-informational)](#model-performance--progression)

An end-to-end, statistically gated tabular machine learning pipeline for predicting employee attrition (`attrition` ∈ `{Yes, No}`, evaluated by **ROC AUC**). Starting from a `0.835088` LightGBM baseline, systematic EDA, integer-threshold discovery, residual gradient boosting over a leak-free `PlainBB` spline/step backbone, PyTorch Wide & Deep diversity, and nested 10-fold stacking lift out-of-fold performance to **`0.836765` ROC AUC** (`0.349992` LogLoss) — right at the dataset's irreducible Bernoulli noise ceiling.

---

## Table of Contents

- [Problem Statement & Dataset](#problem-statement--dataset)
- [Key EDA Discoveries & Modeling Architecture](#key-eda-discoveries--modeling-architecture)
- [Model Performance & Progression](#model-performance--progression)
- [Experimental Rigor: Paired Gating (`T0–T6`)](#experimental-rigor-paired-gating-t0t6)
- [Repository Structure](#repository-structure)
- [Notebooks Guide](#notebooks-guide)
- [Reproducing Locally](#reproducing-locally)

---

## Problem Statement & Dataset

Given HR, compensation, workload, and behavioral survey features for employees, the objective is to output calibrated probabilities `P(attrition = "Yes")` evaluated using **Area Under the ROC Curve (ROC AUC)**.

| Property | Value |
|---|---|
| **Training set** | `699,689` rows × `29` columns (`id`, `27` predictors, `attrition`) |
| **Test set** | `299,867` rows × `28` columns (`id`, `27` predictors) |
| **Target positive rate** | `17.79%` (`124,487` positive / `699,689` total) |
| **Train / Test split** | Clean IID split (adversarial validation AUC `0.50043`, zero missing values, zero ID leakage) |
| **Cross-validation** | Locked 10-fold `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` |

**Feature Schema (`27` predictors):**
- **7 Categorical features:** `gender`, `marital_status`, `education_level`, `department`, `job_role`, `work_mode`, `uses_ai_tools_at_work`
- **20 Numeric / Ordinal features:** `age`, `job_level`, `monthly_income`, `stock_option_level`, `salary_hike_pct`, `years_at_company`, `total_working_years`, `years_since_promotion`, `num_prior_companies`, `commute_minutes`, `overtime_hours_per_week`, `business_travel_days_per_year`, `training_hours`, `manager_support_score`, `burnout_score`, `engagement_score`, `work_life_balance_score`, `performance_rating`, `last_review_score`, `perceived_ai_job_risk`

---

## Key EDA Discoveries & Modeling Architecture

### 1. Integer-Threshold Step Discontinuities
Continuous behavioral scores (`burnout_score`, `engagement_score`, `work_life_balance_score`, `manager_support_score`, `perceived_ai_job_risk`, `years_since_promotion`, `salary_hike_pct`) exhibit **sharp step discontinuities exactly at integer boundaries** (`2.0, 3.0, ..., 9.0`) rather than smooth curves:
- `burnout_score`: attrition nearly doubles from `3.80%` at `2.9` to `7.41%` at `3.0`, and jumps by **+9.59 percentage points** in a single 0.1 increment from `4.9` (`23.70%`) to `5.0` (`33.29%`).
- `engagement_score`: drops sharply from `43.31%` at `4.9` to `36.71%` at `5.0`, and from `12.45%` at `6.9` to `8.13%` at `7.0`.
- `work_life_balance_score`: drops from `13.17%` at `6.9` to `8.38%` at `7.0`.

![Integer-Threshold Step Discontinuities](assets/integer_step_thresholds.png)

Because the underlying signal is dominated by additive 1D step functions plus low-order interactions, **shallow heavily-regularized trees** (`max_depth=2..4`, `num_leaves=6`, `min_child_weight=400..500`, `reg_lambda=35..60`) substantially outperform deeper trees (`0.835088` baseline `num_leaves=63`).

### 2. Sample-Size Scaling (`Learning Curve`)
A Fold-0 learning curve on `XGB_d2` showed validation performance continuing to improve monotonically from `60%` (`0.83509`) to `80%` (`0.83517`) and `90%` (`0.83530` AUC / `0.35107` LogLoss). This motivated moving from 5-fold CV (80% training data per fold) to **10-fold CV (90% training data per fold)** paired with **50/50 logit blending of 10-fold test averages and 100%-data refits**.

![XGB_d2 Learning Curve](assets/learning_curve.png)

### 3. The `PlainBB` Backbone, Residual GBDTs, & `WideDeepBB`
To capture both smooth continuous trends and sharp integer cutoffs without leakage, we built `PlainBB` (`src/features_v3.py`), fit strictly inside each fold:
1. **`SplineTransformer(n_knots=12, degree=3, knots="quantile")`** on 10 continuous features (`age`, `monthly_income`, `commute_minutes`, etc.).
2. **`OneHotEncoder(floor(x))`** on 13 integer-stepped scores & ordinals plus 7 raw categoricals.
3. **Explicit threshold indicators (`x >= k`)** across discovered cutoffs (`STEP_CUTS`).
4. **Within-bin linear slope (`wb = x - floor(x)`)** and **exact-integer regime flag (`is0 = |wb| ≈ 0`)** scaled via `StandardScaler`.

This `PlainBB` representation feeds three complementary model families:
- **`PlainBB_LR` (`0.835591` OOF AUC):** Logistic Regression (`C=0.1`) whose **4-fold inner-OOF logits** provide leak-free `base_margin` / `init_score` / `baseline` offsets.
- **Residual GBDTs (`XGB_bm_d3`, `XGB_bm_d2`, `LGB_bm_nl6`, `CB_bm_d4`):** Shallow trees with high-resolution binning (`max_bin=512` / `511`) trained on `PlainBB_LR` residuals, reaching up to **`0.836583` OOF AUC**, paired with two un-margined raw GBDTs (`XGB_d2_raw`, `CB_d4_raw`) for diversity.
- **`WideDeepBB` (`0.836217` OOF AUC):** A 3-seed PyTorch residual network (`Linear(d, 1) + SiLU MLP(128 -> 64 -> 1)` with `Dropout=0.35`, `AdamW`, cosine annealing, and `EMA=0.995` in `src/nn_v3.py`) trained on `PlainBB`. Despite lower standalone AUC than residual GBDTs, `WideDeepBB` provides strong functional diversity and earns the **largest positive meta-weight** in the unconstrained logit stacker.

---

## Model Performance & Progression

| Stage / Model | Description | CV Setup | OOF ROC AUC | OOF LogLoss | Notes |
|---|---|---|---|---|---|
| **Baseline LightGBM** | Default-style `num_leaves=63` | 5-Fold | `0.835088` | `0.351511` | Overfits noise |
| **V1 Ensemble** | 8 shallow GBDTs + Step LR/MLP | 5-Fold | `0.836442` | `0.350284` | **Public LB `0.83758`** |
| `PlainBB_LR` | Spline + Floor-OHE + Step + WB | 10-Fold | `0.835591` | `0.351050` | Inner-OOF `base_margin` |
| `WideDeepBB` | 3-seed PyTorch Linear+MLP EMA | 10-Fold | `0.836217` | `0.350470` | Largest stacker weight |
| `CB_d4_raw` | CatBoost GPU (`depth=4`, raw) | 10-Fold | `0.836284` | `0.350434` | Raw diversity |
| `XGB_d2_raw` | XGBoost CUDA (`depth=2`, raw) | 10-Fold | `0.836380` | `0.350351` | Raw diversity |
| `CB_bm_d4` | CatBoost GPU (`depth=4`, `bm`) | 10-Fold | `0.836437` | `0.350278` | Residual GBDT |
| `LGB_bm_nl6` | LightGBM (`nl=6`, `max_bin=511`) | 10-Fold | `0.836494` | `0.350239` | Residual GBDT |
| `XGB_bm_d2` | XGBoost CUDA (`d=2`, `max_bin=512`) | 10-Fold | `0.836530` | `0.350207` | Residual GBDT |
| `XGB_bm_d3` | XGBoost CUDA (`d=3`, `max_bin=512`) | 10-Fold | `0.836583` | `0.350158` | Best single model |
| **Candidate B (`T3-c2`)** | Non-Negative Delta Stacker (`L2=1e-3`) | 10-Fold Nested | `0.836716` | `0.350036` | Lowest fold std (`0.0046`) |
| **Candidate A (`T3-a`, Final)** | **Free Logit LR (`C=0.5`) Stacker** | **10-Fold Nested** | **`0.836765`** | **`0.349992`** | **`+0.000323` vs V1 (`t=-9.96`)** |

![10-Fold OOF Performance Comparison](assets/model_comparison_oof_auc.png)

> **Bayes-Optimal Noise Ceiling:** Residual forensics on the final ensemble (`R² = -0.000846`, zero anomalous 2-way cells beyond chance) and Monte Carlo simulation (`0.836028 ± 0.000535` simulated Bayes AUC) confirm that `~0.8368` sits directly at the dataset's irreducible Bernoulli label-noise ceiling.

---

## Experimental Rigor: Paired Gating (`T0–T6`)

Every candidate change in V3 (`notebooks/attrition_v3_pipeline.ipynb`) had to pass a **strict statistical gate** (`src/utils_paired.py`) rather than chasing noisy AUC decimals:
- **Full 10-Fold Gate:** Paired row-wise LogLoss difference **`t < -3.0`** (`N = 699,689`).
- **Fold-0 Screening Gate:** Paired row-wise LogLoss difference **`t < -2.0`** (`N = 69,969`).

| Task | Experiment | Target Reference | Outcome (`t-stat` / OOF AUC) | Verdict |
|---|---|---|---|---|
| **T0** | Reproducibility verification | V2 10-Fold Stacker | Exact match: `0.836765` / `0.349992` | **VERIFIED** |
| **T1** | Career Clip flags (`clip_at20/ty1/ys0` × `spline`) | `PlainBB_LR` | `cell_z` in `[-0.66, +0.10]`; `t = -0.46`, `0.835595` | **DISCARD** |
| **T2-A/B/C** | Boundary flags (`is1`, `is9`) & local sigmoid ramps | `PlainBB_LR` | Best `T2-A` `t = -2.38`, `0.835630` (misses `t < -3`) | **DISCARD** |
| **T3** | Stackers (`Free LR`, `NonNeg Delta`, `Delta LR`, `Caruana`, `Simplex`) | `T3-a Free LR` | `T3-a` (`0.836765`) & `T3-b` (`0.836765`, `t=-0.42`) pass | **KEEP `T3-a` (A) & `T3-c2` (B)** |
| **T4** | Neural variants (`8-seed WD`, `TabM_k16`, `MultiIndexBB`, `WideShallowBB`) | `WideDeepBB` (F0) | Best `TabM_k16` `t = -1.24` (misses `t < -2`) | **DISCARD** |
| **T5** | `XGB d=2, d=3` with 4-fold inner `WideDeepBB` `base_margin` | `XGB_bm_d3` (F0) | `t = +0.47` (`d=2`), `t = +0.13` (`d=3`) | **DISCARD** |
| **T6** | Final 50/50 `(test10 + refit100)` assembly & calibration | V2 Stacker | `corr_v2 = 1.000000` (A), `0.999776` (B) | **KEEP** |

### Why `T1`, `T2`, `T4`, and `T5` Were Dropped
- **`T1` (Career Clips):** `cell_z` across `clip × floor(age/TWY/YAC)` showed zero unexplained residual signal (`|z| < 0.7`), and adding clip × spline terms failed to improve LogLoss (`t = -0.46`).
- **`T2` (Boundary `is1/is9` & Ramps):** Although ensemble residuals by decimal digit (`round(10x) % 10`) showed a localized spike at digit `.1` of `overtime_hours_per_week` (`z > +3`), explicit `.1`/`.9` indicators and smooth sigmoid boundary ramps did not clear the `t < -3.0` gate on 10 folds (`t = -2.38` to `-1.20`) and were discarded to prevent overfitting.
- **`T4` (Alternative NN Architectures):** 8-seed averaging, Rank-1 BatchEnsemble (`TabM_k16`), multi-index projections (`MultiIndexBB`), and wide shallow MLPs (`WideShallowBB`) all scored `t > -1.25` on Fold 0, not justifying 10-fold retraining cost.
- **`T5` (`WideDeepBB` as GBDT `base_margin`):** Replacing `PlainBB_LR` with neural `base_margin` degraded tree performance (`t = +0.13` to `+0.47`), confirming that trees extract stronger nonlinear interactions directly atop the linear `PlainBB` offset.

<p align="center">
  <img src="assets/digit_residual_zscores.png" width="49%" alt="Decimal Digit Residual Z-Scores" />
  <img src="assets/calibration_curve.png" width="49%" alt="Calibration Curve and Probability Separation" />
</p>

### Meta-Stacker Weight Stability (`T3-a` vs. `T3-c2`)
Comparing meta-weights across the 10 CV folds highlights the bias–variance tradeoff:
- **Candidate A (`T3-a Free LR C=0.5`):** Achieves the best OOF score (`0.836765`, LL `0.349992`) with negative shrinkage weight on collinear `PlainBB_LR` (`mean_std = 0.0123`).
- **Candidate B (`T3-c2 NonNeg Delta L2=1e-3`):** Reparameterizes `m - PlainBB_LR` with non-negativity (`w >= 0`) and L2 regularization, slashing fold weight variance by **2.6×** (`mean_std = 0.0046`) at a minor OOF tradeoff (`0.836716`).

![Stacker Weight Stability](assets/stacker_weight_stability.png)

Full numerical logs for every experiment are recorded in [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Repository Structure

```text
employee-attrition/
├── assets/                                  # Generated diagnostic figures for documentation
│   ├── model_comparison_oof_auc.png
│   ├── integer_step_thresholds.png
│   ├── learning_curve.png
│   ├── digit_residual_zscores.png
│   ├── stacker_weight_stability.png
│   └── calibration_curve.png
├── docs/
│   └── RESULTS.md                           # Full V3 T0–T6 experimental decision log
├── notebooks/
│   ├── attrition_v3_pipeline.ipynb          # Unified T0–T6 evaluation, diagnostics & submission assembly
│   └── archive/
│       └── v2_10fold_training.ipynb         # Archived V2 10-fold + 100%-refit training pipeline
├── src/
│   ├── __init__.py
│   ├── utils_paired.py                      # paired_ll, paired_auc bootstrap, cell_z, logit transforms
│   ├── features_v3.py                       # PlainBB builder, clip flags, boundary/ramp builders
│   ├── nn_v3.py                             # WideDeepBB, TabM_k16, MultiIndexBB, WideShallowBB + EMA
│   ├── stack_v3.py                          # Nested 10-fold stackers (Free LR, NonNeg Delta, Caruana, Simplex)
│   └── visualize.py                         # Reproducible script to regenerate all assets/*.png charts
├── .gitignore                               # Excludes datasets, .venv, saved .npy/.npz logits & submissions
├── requirements.txt                         # Core pinned Python dependencies
└── README.md
```

> **Note:** Raw competition datasets (`train.csv`, `test.csv`, `sample_submission.csv`), generated predictions (`submission*.csv`), and cached fold logits (`artifacts_v3/`) are intentionally excluded via `.gitignore`.

---

## Notebooks Guide

### 1. [`notebooks/attrition_v3_pipeline.ipynb`](notebooks/attrition_v3_pipeline.ipynb)
The unified reproducible research, diagnostics, and submission assembly notebook covering **T0–T6**:
- **`T0`:** Verifies locked 10-fold indices (`fold_ids_10fold.npy`), loads the 8 base model logits, and asserts exact V2 stacker reproduction (`0.836765` AUC / `0.349992` LL).
- **`T1`:** Runs `cell_z` forensics and 10-fold `PlainBB_LR` ablation for career-clipping interactions.
- **`T2`:** Evaluates boundary indicators (`is1`, `is9`) and local sigmoid ramps over 10 folds, plus plots decimal-digit residual `z`-scores.
- **`T3`:** Benchmarks 6 nested 10-fold stacker formulations and compares 10-fold meta-weight stability (`T3-a` vs `T3-c2`).
- **`T4 & T5`:** Evaluates Fold-0 screening results for alternative PyTorch architectures (`TabM_k16`, `MultiIndexBB`, `WideShallowBB`, 8-seed `WideDeepBB`) and neural `base_margin` GBDTs.
- **`T6`:** Blends 10-fold test averages with 100%-refit logits (50/50 in logit space), saves `submission_v3_A.csv` & `submission_v3_B.csv`, validates all submission invariants (shape `299,867 × 2`, ID alignment, monotonic logit ordering, `< 1e-9` exact agreement against `t6_summary.npz`), prints the master **KEEP / DISCARD** table, and plots the final calibration curve.
- **Execution Modes:**
  - `FAST_ASSEMBLY_ONLY = False, RUN_HEAVY = False` *(default)*: Loads cached `.npy`/`.npz` predictions from `artifacts_v3/` and runs full paired statistics, bootstrap AUCs (`B=300`), nested stacking, diagnostic plots, and invariant checks on CPU in **~9–10 minutes**.
  - `FAST_ASSEMBLY_ONLY = True`: Skips loading `train.csv` and skips `T1–T5` + slow bootstrap checks to regenerate and verify `submission_v3_A.csv` & `submission_v3_B.csv` directly from `artifacts_v3/` in **~1.5 minutes**.
  - `RUN_HEAVY = True`: Re-fits all 10-fold `PlainBB_LR` ablations (`T1`, `T2`) from `train.csv` directly.

### 2. [`notebooks/archive/v2_10fold_training.ipynb`](notebooks/archive/v2_10fold_training.ipynb)
Archived reference notebook containing the full 10-fold GPU/CPU training loops (`PlainBB_LR` with 4-fold inner OOF `base_margin`, 3-seed PyTorch `WideDeepBB`, `XGBoost` CUDA, `LightGBM`, `CatBoost` GPU) and 100%-data refits that produced the cached base-model predictions.

---

## Reproducing Locally

### 1. Environment Setup
```bash
git clone <your-repo-url>
cd employee-attrition

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```
*(For CUDA 12.4 PyTorch GPU acceleration used during neural network training: `pip install torch==2.6.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124`.)*

### 2. Place Data & Artifacts
Place `train.csv`, `test.csv`, `sample_submission.csv`, and (for fast evaluation without full GPU retraining) `artifacts_v3/` in the repository root.

### 3. Execute Notebook & Regenerate Visuals
```bash
# Full T0–T6 evaluation, paired gating, diagnostics & submission verification (~9–10 min)
# (Set FAST_ASSEMBLY_ONLY = True in Cell 1 for ~1.5 min submission assembly only)
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/attrition_v3_pipeline.ipynb

# Regenerate README charts in assets/
python -m src.visualize
```
