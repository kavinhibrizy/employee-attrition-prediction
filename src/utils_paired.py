"""Reusable paired evaluation, cell-z, and artifact utilities for V3."""
import numpy as np
from scipy.special import logit, expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, log_loss


def clip_prob(p, eps=1e-7):
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def prob_to_logit(p, eps=1e-7):
    return logit(clip_prob(p, eps=eps))


def logit_to_prob(z):
    return clip_prob(expit(np.asarray(z, dtype=np.float64)), eps=1e-7)


def paired_ll(y, pa, pb):
    """Per-row logloss difference (pa - pb). Negative mean & t < -3 => a better than b."""
    y = np.asarray(y, dtype=np.float64)
    pa = clip_prob(pa)
    pb = clip_prob(pb)
    d = (-(y * np.log(pa) + (1.0 - y) * np.log(1.0 - pa))
         + (y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb)))
    mean_d = float(d.mean())
    se = float(d.std() / np.sqrt(len(d)))
    return mean_d, float(mean_d / (se + 1e-15))


def _fast_auc(y, scores):
    y_b = y == 1
    n_pos = int(y_b.sum())
    n_neg = len(y) - n_pos
    r = rankdata(scores, method="average")
    return float((r[y_b].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def paired_auc(y, sa, sb, B=300, seed=0):
    """Paired bootstrap mean and std of ROC AUC difference (sa - sb)."""
    y = np.asarray(y)
    sa = np.asarray(sa, dtype=np.float64)
    sb = np.asarray(sb, dtype=np.float64)
    r = np.random.default_rng(seed)
    n = len(y)
    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = r.integers(0, n, n)
        out[b] = _fast_auc(y[idx], sa[idx]) - _fast_auc(y[idx], sb[idx])
    return float(out.mean()), float(out.std())


def cell_z(keys, y, p):
    """Overall chi-square z-score over grouped cells (n > 200)."""
    keys = np.asarray(keys, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    n = np.bincount(keys)
    r = np.bincount(keys, weights=y - p)
    v = np.bincount(keys, weights=p * (1.0 - p))
    m = (n > 200) & (v > 1e-8)
    if m.sum() == 0:
        return 0.0, 0
    chi2 = (r[m] ** 2 / v[m]).sum()
    df = int(m.sum())
    return float((chi2 - df) / np.sqrt(2.0 * df)), df
