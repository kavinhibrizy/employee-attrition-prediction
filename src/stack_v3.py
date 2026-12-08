"""Reusable nested stacking, delta decomposition, Caruana, and simplex stackers for V3."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
try:
    from . import utils_paired as up
except ImportError:
    import utils_paired as up


def build_delta_matrix(oof_logits_dict, base_key="PlainBB_LR",
                       residual_keys=("XGB_bm_d3", "XGB_bm_d2", "LGB_bm_nl6", "CB_bm_d4", "WideDeepBB"),
                       raw_keys=("XGB_d2_raw", "CB_d4_raw")):
    """Build orthogonalized [base, Delta_m, raw] feature matrix and column names."""
    z_base = np.asarray(oof_logits_dict[base_key], dtype=np.float64)
    cols = [z_base]
    names = [base_key]
    for k in residual_keys:
        if k in oof_logits_dict:
            cols.append(np.asarray(oof_logits_dict[k], dtype=np.float64) - z_base)
            names.append(f"d_{k}")
    for k in raw_keys:
        if k in oof_logits_dict:
            cols.append(np.asarray(oof_logits_dict[k], dtype=np.float64))
            names.append(k)
    return np.column_stack(cols), names


def _fit_nonneg_logistic(X, y, l2_reg=0.0):
    n, p = X.shape
    def obj(params):
        w = np.maximum(params[:-1], 0.0)
        b = params[-1]
        z = X @ w + b
        # Stable BCE
        loss = np.logaddexp(0.0, z) - y * z
        val = float(loss.mean()) + 0.5 * l2_reg * float((w ** 2).sum())
        sig = expit(z)
        err = (sig - y) / n
        grad_w = X.T @ err + l2_reg * w
        grad_b = float(err.sum())
        return val, np.append(grad_w, grad_b)

    init = np.full(p + 1, 1.0 / max(p, 1), dtype=np.float64)
    init[-1] = 0.0
    bounds = [(0.0, 2.5)] * p + [(-3.0, 3.0)]
    res = minimize(obj, init, jac=True, method="L-BFGS-B", bounds=bounds)
    return np.maximum(res.x[:-1], 0.0), float(res.x[-1])


def _fit_simplex_logistic(X, y, l2_reg=1e-3):
    n, p = X.shape
    def obj(params):
        w = params[:-1]
        b = params[-1]
        z = X @ w + b
        loss = np.logaddexp(0.0, z) - y * z
        val = float(loss.mean()) + 0.5 * l2_reg * float((w ** 2).sum())
        sig = expit(z)
        err = (sig - y) / n
        grad_w = X.T @ err + l2_reg * w
        grad_b = float(err.sum())
        return val, np.append(grad_w, grad_b)

    init = np.full(p + 1, 1.0 / p, dtype=np.float64)
    init[-1] = 0.0
    bounds = [(0.0, 1.0)] * p + [(-3.0, 3.0)]
    cons = {"type": "eq", "fun": lambda params: float(np.sum(params[:-1]) - 1.0),
            "jac": lambda params: np.append(np.ones(p), 0.0)}
    res = minimize(obj, init, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 300, "ftol": 1e-10})
    w = np.maximum(res.x[:-1], 0.0)
    w = w / (w.sum() + 1e-12)
    return w, float(res.x[-1])


def _fit_caruana(X, y, n_iters=50):
    n, p = X.shape
    counts = np.zeros(p, dtype=np.int32)
    cur_sum = np.zeros(n, dtype=np.float64)
    for step in range(1, n_iters + 1):
        best_j, best_ll = -1, 1e9
        for j in range(p):
            cand_z = (cur_sum + X[:, j]) / step
            ll = float((np.logaddexp(0.0, cand_z) - y * cand_z).mean())
            if ll < best_ll:
                best_ll, best_j = ll, j
        counts[best_j] += 1
        cur_sum += X[:, best_j]
    w = counts / float(n_iters)
    # Fit bias/scale calibration on blended logit? Keep direct simplex w + intercept=0
    return w, 0.0


def run_nested_stacker(X, y, fold_ids, method="free_lr", C=0.5, l2_reg=1e-3,
                       n_caruana=50, X_test=None):
    """Run nested 10-fold evaluation of a stacker method; returns oof_p, test_p, weights_matrix."""
    folds = sorted(np.unique(fold_ids).tolist())
    oof_p = np.zeros(len(y), dtype=np.float64)
    test_p = np.zeros(len(X_test), dtype=np.float64) if X_test is not None else None
    ws, bs = [], []

    for f in folds:
        tr_i = fold_ids != f
        va_i = fold_ids == f
        if method in ("free_lr", "delta_lr"):
            m = LogisticRegression(C=C, max_iter=1000)
            m.fit(X[tr_i], y[tr_i])
            w, b = m.coef_[0].copy(), float(m.intercept_[0])
        elif method == "nonneg_delta":
            w, b = _fit_nonneg_logistic(X[tr_i], y[tr_i], l2_reg=l2_reg)
        elif method == "simplex_l2":
            w, b = _fit_simplex_logistic(X[tr_i], y[tr_i], l2_reg=l2_reg)
        elif method == "caruana":
            w, b = _fit_caruana(X[tr_i], y[tr_i], n_iters=n_caruana)
        else:
            raise ValueError(f"Unknown method: {method}")

        oof_p[va_i] = up.logit_to_prob(X[va_i] @ w + b)
        if X_test is not None:
            test_p += up.logit_to_prob(X_test @ w + b) / len(folds)
        ws.append(w)
        bs.append(b)

    return oof_p, test_p, np.vstack(ws), np.array(bs)


def fit_full_stacker(X, y, method="free_lr", C=0.5, l2_reg=1e-3, n_caruana=50):
    """Fit stacker on full OOF matrix (used for 100%-refit test logits)."""
    if method in ("free_lr", "delta_lr"):
        m = LogisticRegression(C=C, max_iter=1000).fit(X, y)
        return m.coef_[0].copy(), float(m.intercept_[0])
    if method == "nonneg_delta":
        return _fit_nonneg_logistic(X, y, l2_reg=l2_reg)
    if method == "simplex_l2":
        return _fit_simplex_logistic(X, y, l2_reg=l2_reg)
    if method == "caruana":
        return _fit_caruana(X, y, n_iters=n_caruana)
    raise ValueError(f"Unknown method: {method}")
