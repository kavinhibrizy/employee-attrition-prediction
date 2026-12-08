# V3 Experiment Log

> **Navigation:** [Main README](../README.md) · [Main Pipeline Notebook](../notebooks/attrition_v3_pipeline.ipynb) · [Archived V2 Training Notebook](../notebooks/archive/v2_10fold_training.ipynb)
>
> **Statistical Gating Rules:**
> - **Full 10-Fold OOF Gate:** Paired LogLoss `t < -3.0` vs reference model (`N = 699,689`)
> - **Fold-0 Screening Gate:** Paired LogLoss `t < -2.0` vs reference model (`N = 69,969`)

## V2 Baseline Reference (Locked Fold Assignment: `StratifiedKFold(n_splits=10, random_state=42)`)
- `PlainBB_LR` (10-fold OOF): AUC = `0.835591`, LL = `0.351050`
- `XGB_bm_d3` (10-fold OOF): AUC = `0.836583`, LL = `0.350158`
- `XGB_bm_d2` (10-fold OOF): AUC = `0.836530`, LL = `0.350207`
- `LGB_bm_nl6` (10-fold OOF): AUC = `0.836494`, LL = `0.350239`
- `CB_bm_d4` (10-fold OOF): AUC = `0.836437`, LL = `0.350278`
- `XGB_d2_raw` (10-fold OOF): AUC = `0.836380`, LL = `0.350351`
- `CB_d4_raw` (10-fold OOF): AUC = `0.836284`, LL = `0.350434`
- `WideDeepBB` (10-fold OOF, 3-seed EMA): AUC = `0.836217`, LL = `0.350470`
- **V2 Nested 10-Fold Stacker**: **AUC = `0.836765`, LL = `0.349992`**

---

## Experiment Results Table

| Task | Experiment | Recipe Summary | Fold-0 Result | 10-Fold OOF AUC / LL | Paired dLL, t (vs Ref) | Bootstrap dAUC ± std | Verdict |
|---|---|---|---|---|---|---|---|
| T0 | Inventory & Verification | Exact V2 reproduction (`final_10fold_preds.npz` + `fold_ids_10fold.npy`) | — | `0.836765` / `0.349992` | `0.0` (exact ref) | — | **VERIFIED** |
| T1 | Clip x Spline + cell_z | `clip_at20/ty1/ys0` `cell_z` (`-0.664/+0.095/-0.027`); `PlainBB + clip + clip*spline(age/TWY)` 10F | `0.834589` / `0.351770` (`dLL=-0.000004, t=-0.12`) | `0.835595` / `0.351045` | `-0.000004`, `t=-0.46` (vs `PlainBB_LR`) | `+0.000005 ± 0.000012` | **DISCARD** (closed) |
| T2-A | Boundary `is1 + is9` | Add `is9` & `is1` on 8 step-score cols to `PlainBB_LR` (10F) | `0.834635` / `0.351724` (`dLL=-0.000050, t=-0.93`) | `0.835630` / `0.351014` | `-0.000036`, `t=-2.38` (vs `PlainBB_LR`) | `+0.000038 ± 0.000018` | **DISCARD** |
| T2-B | Boundary `is19 + rampVar` | T2-A + shared local ramp `σ((x-k)/0.10)-I(x>=k)` per var (10F) | `0.834648` / `0.351721` (`dLL=-0.000053, t=-0.96`) | `0.835622` / `0.351022` | `-0.000028`, `t=-1.64` (vs `PlainBB_LR`) | `+0.000028 ± 0.000020` | **DISCARD** |
| T2-C | Boundary `is19 + rampK` | T2-A + per-cutoff ramp `σ((x-k)/0.10)-I(x>=k)` for `k=3..8` (10F) | `0.834589` / `0.351776` (`dLL=+0.000002, t=+0.03`) | `0.835617` / `0.351027` | `-0.000023`, `t=-1.20` (vs `PlainBB_LR`) | `+0.000024 ± 0.000023` | **DISCARD** |
| T3-a | Stacker Free LR (`C=0.5`) | Nested `LogisticRegression(C=0.5)` on raw 8 logits (`mean_std=0.0123`) | — | `0.836765` / `0.349992` | `0.0` (ref) | `0.0` | **KEEP (winner by stability)** |
| T3-b | Stacker NonNeg Delta | `w >= 0` L-BFGS-B on `[PlainBB_LR, Δ_m, raw]` (`mean_std=0.0198`) | — | `0.836765` / `0.349991` | `-0.000001`, `t=-0.42` (vs T3-a) | `+0.000001 ± 0.000003` | **KEEP (tied OOF, non-neg)** |
| T3-c1 | Stacker Delta LR (`C=0.05`) | `LogisticRegression(C=0.05)` on delta basis (`mean_std=0.0119`) | — | `0.836754` / `0.350002` | `+0.000010`, `t=+1.85` (vs T3-a) | `-0.000011 ± 0.000007` | **DISCARD** (`t>=+1`) |
| T3-c2 | Stacker NonNeg Delta + L2 | `w >= 0` + `l2=1e-3` on delta basis (`mean_std=0.0046`) | — | `0.836716` / `0.350036` | `+0.000044`, `t=+3.78` (vs T3-a) | `-0.000048 ± 0.000014` | **DISCARD** (`t>=+1`) |
| T3-d | Caruana Forward (50 iters) | Greedy forward selection on raw logits (`mean_std=0.0127`) | — | `0.836678` / `0.350065` | `+0.000073`, `t=+4.97` (vs T3-a) | `-0.000087 ± 0.000017` | **DISCARD** (`t>=+1`) |
| T3-e | Simplex + L2 (`l2=1e-3`) | SLSQP `sum(w)=1, w>=0` + bias (`mean_std=0.0050`) | — | `0.836666` / `0.350075` | `+0.000083`, `t=+5.30` (vs T3-a) | `-0.000098 ± 0.000018` | **DISCARD** (`t>=+1`) |
| T4-Base | `WideDeepBB` (3 seeds) | Baseline NN (`PlainBB`, `h=128/64, p=0.35, EMA=0.995`, Fold-0 ref) | `0.835196` / `0.351219` | `0.836217` / `0.350470` (V2) | `0.0` (Fold-0 NN ref) | `0.0` | **REF** (`>=0.8362`) |
| T4-V1 | `WideDeepBB` (8 seeds) | 8 seeds (`42..707`) EMA logit avg on Fold 0 | `0.835221` / `0.351204` | — (F0 screen only) | `-0.000015`, `t=-0.74` (vs T4-Base F0) | `+0.000024 ± 0.000022` | **DISCARD** (`t>=-2`) |
| T4-V2 | `TabM_k16` (3 seeds) | Rank-1 BatchEnsemble (`k=16, h=128`) on `PlainBB` + cat embs (Fold 0) | `0.835270` / `0.351145` | — (F0 screen only) | `-0.000074`, `t=-1.24` (vs T4-Base F0) | `+0.000071 ± 0.000069` | **DISCARD** (`t>=-2`) |
| T4-V3 | `MultiIndexBB` (3 seeds) | `WideDeepBB` + 4-index `sum g_m(u_m^T x)` (`wd=0.04`, Fold 0) | `0.835243` / `0.351177` | — (F0 screen only) | `-0.000041`, `t=-1.02` (vs T4-Base F0) | `+0.000049 ± 0.000046` | **DISCARD** (`t>=-2`) |
| T4-V4 | `WideShallowBB` (3 seeds) | `h=512`, 2 layers, `dropout=0.20, batch=4096, 20 ep` (Fold 0) | `0.835141` / `0.351250` | — (F0 screen only) | `+0.000032`, `t=+0.60` (vs T4-Base F0) | `-0.000054 ± 0.000069` | **DISCARD** (`t>=-2`) |
| T5-d2 | `XGB_nn_d2` (Fold 0) | `XGB d=2, mb=512` with 4-inner-fold `WideDeepBB` OOF `base_margin` | `0.835557` / `0.350868` | — (F0 screen only) | `+0.000047`, `t=+0.47` (vs `XGB_bm_d3` F0) | `-0.000084 ± 0.000111` | **DISCARD** (`t>=-2`) |
| T5-d3 | `XGB_nn_d3` (Fold 0) | `XGB d=3, mb=512` with 4-inner-fold `WideDeepBB` OOF `base_margin` | `0.835601` / `0.350833` | — (F0 screen only) | `+0.000011`, `t=+0.13` (vs `XGB_bm_d3` F0) | `-0.000046 ± 0.000100` | **DISCARD** (`t>=-2`) |
| T6-A | Candidate A (Best OOF) | `T3_a Free LR (C=0.5)` on 8 KEPT models + 50/50 `(test10, refit100)` logits | — | `0.836765` / `0.349992` | `-0.000000`, `t=-2.21` (vs V2 stack) | `-0.000000 ± 0.000000` | **KEEP (`submission_v3_A.csv`)** |
| T6-B | Candidate B (Conservative) | `T3_c2 NonNeg Delta (L2=1e-3)` (`mean_std=0.0046`), 50/50 `(test10, refit100)` | — | `0.836716` / `0.350036` | `+0.000044`, `t=+3.78` (vs V2 stack) | `-0.000048 ± 0.000014` | **KEEP (`submission_v3_B.csv`)** |
