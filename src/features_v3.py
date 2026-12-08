"""Reusable feature builders and PlainBB pipeline for V3 experiments."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
try:
    from .utils_paired import clip_prob, prob_to_logit
except ImportError:
    from utils_paired import clip_prob, prob_to_logit

CAT_COLS = [
    "gender", "marital_status", "education_level",
    "department", "job_role", "work_mode", "uses_ai_tools_at_work"
]

CONT_SPLINE_COLS = [
    "age", "monthly_income", "commute_minutes", "training_hours",
    "business_travel_days_per_year", "overtime_hours_per_week",
    "salary_hike_pct", "years_at_company", "total_working_years", "years_since_promotion"
]

FLOOR_OHE_COLS = [
    "burnout_score", "engagement_score", "manager_support_score",
    "work_life_balance_score", "perceived_ai_job_risk", "last_review_score",
    "years_since_promotion", "salary_hike_pct", "overtime_hours_per_week",
    "job_level", "stock_option_level", "performance_rating", "num_prior_companies"
]

WITHIN_BIN_COLS = [
    "burnout_score", "engagement_score", "manager_support_score",
    "work_life_balance_score", "perceived_ai_job_risk", "last_review_score",
    "years_since_promotion", "salary_hike_pct", "overtime_hours_per_week"
]

BOUNDARY_SCORE_COLS = [
    "burnout_score", "engagement_score", "manager_support_score",
    "work_life_balance_score", "perceived_ai_job_risk",
    "years_since_promotion", "salary_hike_pct", "overtime_hours_per_week"
]

STEP_CUTS = {
    "burnout_score": [2, 3, 4, 5, 6, 7, 8, 9],
    "engagement_score": [2, 3, 4, 5, 6, 7, 8, 9],
    "manager_support_score": [2, 3, 4, 5, 6, 7, 8, 9],
    "work_life_balance_score": [2, 3, 4, 5, 6, 7, 8, 9],
    "perceived_ai_job_risk": [2, 3, 4, 5, 6, 7, 8, 9],
    "last_review_score": [5, 6, 7, 8, 9, 10],
    "salary_hike_pct": [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
    "years_since_promotion": [1, 2, 3, 4, 5, 6, 7],
    "overtime_hours_per_week": [1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 14, 16, 18, 20],
    "commute_minutes": [1, 5, 10, 15, 20, 30, 40, 50, 60],
}


def build_plainbb_df(df: pd.DataFrame, add_boundary_is19: bool = False,
                     add_ramp_mode: str = "none") -> pd.DataFrame:
    """Build deterministic PlainBB dataframe columns cleanly without fragmentation."""
    cols = {}
    for c in df.columns:
        if c not in ("id", "attrition"):
            cols[c] = df[c].values
    for c in FLOOR_OHE_COLS:
        cols[f"fl_{c}"] = np.floor(df[c].values).astype(np.int32).astype(str)
    for c in WITHIN_BIN_COLS:
        wb = (df[c].values - np.floor(df[c].values)).astype(np.float32)
        cols[f"wb_{c}"] = wb
        cols[f"is0_{c}"] = np.isclose(wb, 0.0).astype(np.float32)
    if add_boundary_is19:
        for c in BOUNDARY_SCORE_COLS:
            wb = (df[c].values - np.floor(df[c].values)).astype(np.float32)
            cols[f"is9_{c}"] = np.isclose(wb, 0.9).astype(np.float32)
            cols[f"is1_{c}"] = np.isclose(wb, 0.1).astype(np.float32)
    if add_ramp_mode in ("per_var", "per_k"):
        for c in BOUNDARY_SCORE_COLS:
            v = df[c].values.astype(np.float64)
            cuts = [k for k in range(3, 9) if k in STEP_CUTS.get(c, [])]
            if add_ramp_mode == "per_var":
                ramp_sum = np.zeros(len(v), dtype=np.float32)
                for k in cuts:
                    z = np.clip((v - k) / 0.10, -40.0, 40.0)
                    sig = 1.0 / (1.0 + np.exp(-z))
                    ramp_sum += (sig - (v >= k).astype(np.float64)).astype(np.float32)
                cols[f"ramp_{c}"] = ramp_sum
            else:
                for k in cuts:
                    z = np.clip((v - k) / 0.10, -40.0, 40.0)
                    sig = 1.0 / (1.0 + np.exp(-z))
                    cols[f"ramp_{c}_{k}"] = (sig - (v >= k).astype(np.float64)).astype(np.float32)
    for c, cuts in STEP_CUTS.items():
        v = df[c].values
        for k in cuts:
            cols[f"ge_{c}_{k}"] = (v >= k).astype(np.float32)
    return pd.DataFrame(cols, index=df.index)


def get_plainbb_column_groups(df_bb: pd.DataFrame):
    wb_cols = [f"wb_{c}" for c in WITHIN_BIN_COLS] + [f"is0_{c}" for c in WITHIN_BIN_COLS]
    wb_cols += [col for col in df_bb.columns if col.startswith("is9_") or col.startswith("is1_") or col.startswith("ramp_")]
    ge_cols = [col for col in df_bb.columns if col.startswith("ge_")]
    fl_cat_cols = [f"fl_{c}" for c in FLOOR_OHE_COLS] + CAT_COLS
    return wb_cols, ge_cols, fl_cat_cols


def make_plainbb_transformer(df_bb: pd.DataFrame, extra_spline_cols=None, extra_scale_cols=None):
    wb_cols, ge_cols, fl_cat_cols = get_plainbb_column_groups(df_bb)
    sp_cols = list(CONT_SPLINE_COLS) + (list(extra_spline_cols) if extra_spline_cols else [])
    sc_cols = list(wb_cols) + (list(extra_scale_cols) if extra_scale_cols else [])
    return ColumnTransformer([
        ("sp", SplineTransformer(n_knots=12, degree=3, knots="quantile", include_bias=False), sp_cols),
        ("fl_ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False), fl_cat_cols),
        ("wb", StandardScaler(), sc_cols),
        ("ge", "passthrough", ge_cols),
    ])


def compute_clip_flags(df: pd.DataFrame):
    age = df["age"].values.astype(np.float64)
    twy = df["total_working_years"].values.astype(np.float64)
    yac = df["years_at_company"].values.astype(np.float64)
    ysp = df["years_since_promotion"].values.astype(np.float64)
    clip_at20 = (np.abs(age - twy - 20.0) < 1e-3).astype(np.int8)
    clip_ty1 = (np.abs(twy - yac - 1.0) < 1e-3).astype(np.int8)
    clip_ys0 = (np.abs(yac - ysp) < 1e-3).astype(np.int8)
    return clip_at20, clip_ty1, clip_ys0


def eval_10fold_plainbb_lr(df_bb, y, fold_ids, extra_builder=None, C=0.1, folds_to_run=None):
    """Run leak-free PlainBB LogisticRegression over specified folds (default all 10)."""
    if folds_to_run is None:
        folds_to_run = sorted(np.unique(fold_ids).tolist())
    oof_p = np.zeros(len(y), dtype=np.float64)
    for f in folds_to_run:
        tr_idx = np.where(fold_ids != f)[0]
        va_idx = np.where(fold_ids == f)[0]
        ct = make_plainbb_transformer(df_bb)
        X_tr = ct.fit_transform(df_bb.iloc[tr_idx]).astype(np.float32)
        X_va = ct.transform(df_bb.iloc[va_idx]).astype(np.float32)
        if extra_builder is not None:
            ex_tr, ex_va = extra_builder(tr_idx, va_idx)
            X_tr = np.hstack([X_tr, ex_tr]).astype(np.float32)
            X_va = np.hstack([X_va, ex_va]).astype(np.float32)
        lr = LogisticRegression(C=C, max_iter=400, tol=2e-4)
        lr.fit(X_tr, y[tr_idx])
        oof_p[va_idx] = clip_prob(lr.predict_proba(X_va)[:, 1], eps=1e-6)
    return oof_p, prob_to_logit(oof_p, eps=1e-6)
