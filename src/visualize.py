"""Generate publication-quality visual diagnostics for README and documentation."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, log_loss

try:
    from . import stack_v3 as sv3
    from . import utils_paired as up
except ImportError:
    import stack_v3 as sv3
    import utils_paired as up


MODEL_NAMES = [
    "PlainBB_LR",
    "XGB_bm_d3",
    "XGB_bm_d2",
    "LGB_bm_nl6",
    "CB_bm_d4",
    "XGB_d2_raw",
    "CB_d4_raw",
    "WideDeepBB",
]

MODEL_FAMILIES = {
    "XGB_bm_d3": "Residual GBDT (PlainBB margin)",
    "XGB_bm_d2": "Residual GBDT (PlainBB margin)",
    "LGB_bm_nl6": "Residual GBDT (PlainBB margin)",
    "CB_bm_d4": "Residual GBDT (PlainBB margin)",
    "XGB_d2_raw": "Raw GBDT (27 features)",
    "CB_d4_raw": "Raw GBDT (27 features)",
    "WideDeepBB": "Neural Backbone (PyTorch EMA)",
    "PlainBB_LR": "Linear Backbone (PlainBB)",
}

FAMILY_PALETTE = {
    "Nested Stacker (T3-a)": "#d62728",
    "Residual GBDT (PlainBB margin)": "#1f77b4",
    "Raw GBDT (27 features)": "#2ca02c",
    "Neural Backbone (PyTorch EMA)": "#9467bd",
    "Linear Backbone (PlainBB)": "#7f7f7f",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "grid.color": "#e6e6e6",
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "font.family": "DejaVu Sans",
    })


def plot_oof_auc_comparison(
    y: np.ndarray,
    oof_dict: dict,
    oof_stack: np.ndarray,
    out_path: Path,
) -> None:
    """Plot 10-Fold OOF ROC AUC and LogLoss comparison across components and stacker."""
    rows = [
        {
            "Model": m,
            "OOF_AUC": roc_auc_score(y, up.logit_to_prob(oof_dict[m])),
            "OOF_LL": log_loss(y, up.logit_to_prob(oof_dict[m])),
            "Family": MODEL_FAMILIES[m],
        }
        for m in MODEL_NAMES
    ]
    rows.append({
        "Model": "Nested Stacker (T3-a)",
        "OOF_AUC": roc_auc_score(y, oof_stack),
        "OOF_LL": log_loss(y, oof_stack),
        "Family": "Nested Stacker (T3-a)",
    })
    df = pd.DataFrame(rows).sort_values("OOF_AUC", ascending=True)

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    colors = [FAMILY_PALETTE[f] for f in df["Family"]]
    bars = ax.barh(df["Model"], df["OOF_AUC"], color=colors, height=0.64, edgecolor="none", alpha=0.92)

    ax.axvline(0.835088, color="#8c564b", linestyle=":", linewidth=1.3, zorder=1, label="Baseline LGB nl=63 (5F): 0.835088")
    ax.axvline(0.836442, color="#ff7f0e", linestyle="--", linewidth=1.3, zorder=1, label="V1 Ensemble (5F, LB 0.83758): 0.836442")

    for bar, (_, row) in zip(bars, df.iterrows()):
        ax.text(
            row["OOF_AUC"] + 0.00003,
            bar.get_y() + bar.get_height() / 2.0,
            f"{row['OOF_AUC']:.6f}  (LL {row['OOF_LL']:.6f})",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if row["Model"].startswith("Nested") else "normal",
            color="#222222",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
            zorder=3,
        )

    ax.set_xlim(0.8348, 0.83755)
    ax.set_xlabel("10-Fold Out-of-Fold ROC AUC")
    ax.set_title("10-Fold OOF Performance: Base Components vs. Nested Logit Stacker")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, fontsize=8.5)
    sns.despine(ax=ax, top=True, right=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_integer_step_thresholds(train_df: pd.DataFrame, y: np.ndarray, out_path: Path) -> None:
    """Plot empirical attrition rate across top integer-step behavioral scores."""
    score_cols = [
        "burnout_score",
        "engagement_score",
        "work_life_balance_score",
        "manager_support_score",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    for ax, col in zip(axes.ravel(), score_cols):
        grp = train_df.assign(y=y).groupby(col)["y"].agg(["count", "mean"])
        grp = grp[grp["count"] >= 200]
        ax.plot(grp.index, grp["mean"] * 100.0, marker="o", markersize=3.2, linewidth=1.6, color="#1f77b4")
        for k in range(2, 10):
            ax.axvline(k, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.35)
        ax.set_title(f"Attrition Rate vs. {col}")
        ax.set_xlabel(col)
        ax.set_ylabel("Mean Attrition Rate (%)")
        ax.grid(True, alpha=0.45)
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        "Integer-Threshold Step Discontinuities in Key Behavioral Scores (n >= 200 per bin)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_learning_curve(lc_path: Path, out_path: Path) -> None:
    """Plot XGB_d2 Fold-0 learning curve (AUC and LogLoss vs training data fraction)."""
    lc = np.load(lc_path)
    pct = lc["fracs"] * 100.0
    rows_k = lc["rows"] / 1000.0

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(pct, lc["aucs"], marker="o", linewidth=2.2, color="#1f77b4")
    for x_p, r_k, val in zip(pct, rows_k, lc["aucs"]):
        axes[0].annotate(
            f"{val:.5f}\n({r_k:.0f}k)",
            (x_p, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axes[0].set_title("XGB_d2 Fold-0 Learning Curve — ROC AUC")
    axes[0].set_xlabel("Training Data Fraction (% of Dataset)")
    axes[0].set_ylabel("Validation ROC AUC")
    axes[0].set_ylim(lc["aucs"].min() - 0.00045, lc["aucs"].max() + 0.00065)

    axes[1].plot(pct, lc["lls"], marker="s", linewidth=2.2, color="#2ca02c")
    for x_p, r_k, val in zip(pct, rows_k, lc["lls"]):
        axes[1].annotate(
            f"{val:.5f}",
            (x_p, val),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=8,
        )
    axes[1].set_title("XGB_d2 Fold-0 Learning Curve — LogLoss")
    axes[1].set_xlabel("Training Data Fraction (% of Dataset)")
    axes[1].set_ylabel("Validation LogLoss")
    axes[1].set_ylim(lc["lls"].min() - 0.00035, lc["lls"].max() + 0.00050)

    for ax in axes:
        ax.set_xticks(pct)
        ax.set_xticklabels([f"{p:.0f}%" for p in pct])
        sns.despine(ax=ax, top=True, right=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_digit_residuals(train_df: pd.DataFrame, y: np.ndarray, p_stack: np.ndarray, out_path: Path) -> None:
    """Plot V2/V3 ensemble residual z-scores across decimal digits round(10x) % 10."""
    res = y - p_stack
    var = np.clip(p_stack * (1.0 - p_stack), 1e-4, 0.25)
    cols = ["overtime_hours_per_week", "work_life_balance_score", "burnout_score", "last_review_score"]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.0))
    for ax, col in zip(axes.ravel(), cols):
        dig = np.round(train_df[col].values * 10).astype(int) % 10
        grp = (
            pd.DataFrame({"d": dig, "r": res, "v": var})
            .groupby("d")
            .agg(cnt=("r", "count"), rm=("r", "mean"), vs=("v", "sum"))
        )
        grp["z"] = grp["rm"] / (np.sqrt(grp["vs"]) / grp["cnt"])
        bar_colors = ["#d62728" if abs(z) > 3.0 else "#3b75af" for z in grp["z"]]
        ax.bar(grp.index, grp["z"], color=bar_colors, width=0.68, alpha=0.9)
        ax.axhline(0.0, color="#222222", linewidth=0.9)
        ax.axhline(3.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.55)
        ax.axhline(-3.0, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.55)
        ax.set_xticks(range(10))
        ax.set_title(col)
        ax.set_xlabel("Decimal Digit")
        ax.set_ylabel("Residual z-score")
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        "Ensemble Residual z-score by Decimal Digit round(10x) % 10 (Red = |z| > 3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_stacker_weight_stability(
    y: np.ndarray,
    fold_ids: np.ndarray,
    oof_dict: dict,
    out_path: Path,
) -> None:
    """Plot 10-fold meta-weight stability boxplots for T3-a (Free LR) vs T3-c2 (NonNeg Delta L2)."""
    X_raw = np.column_stack([oof_dict[m] for m in MODEL_NAMES])
    X_delta, delta_names = sv3.build_delta_matrix(oof_dict)

    _, _, ws_a, _ = sv3.run_nested_stacker(X_raw, y, fold_ids, method="free_lr", C=0.5)
    _, _, ws_b, _ = sv3.run_nested_stacker(X_delta, y, fold_ids, method="nonneg_delta", l2_reg=1e-3)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for ax, ws, cnames, title in [
        (
            axes[0],
            ws_a,
            MODEL_NAMES,
            f"T3-a Free LR (C=0.5) — Mean Fold Std: {ws_a.std(axis=0).mean():.4f}",
        ),
        (
            axes[1],
            ws_b,
            delta_names,
            f"T3-c2 NonNeg Delta (L2=1e-3) — Mean Fold Std: {ws_b.std(axis=0).mean():.4f}",
        ),
    ]:
        df_w = pd.DataFrame(ws, columns=cnames)
        sns.boxplot(data=df_w, ax=ax, orient="h", color="#4c8cbf", width=0.55, fliersize=3.5)
        ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.0, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Meta-Learner Weight Across 10 Folds")
        sns.despine(ax=ax, top=True, right=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_calibration_and_separation(y: np.ndarray, oof_a: np.ndarray, out_path: Path) -> None:
    """Plot 20-quantile calibration curve and OOF predicted probability distributions."""
    cal_df = pd.DataFrame({"y": y, "p": oof_a})
    cal_df["bin"] = pd.qcut(cal_df["p"], 20)
    cal_stats = cal_df.groupby("bin", observed=False).mean()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    axes[0].plot(cal_stats["p"], cal_stats["y"], "o-", color="#1f77b4", linewidth=2.0, markersize=5, label="Candidate A (OOF)")
    axes[0].plot([0, 0.85], [0, 0.85], "k--", alpha=0.55, label="Perfect Calibration")
    axes[0].set_title("Reliability Curve (20 Quantile Bins)")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Observed Attrition Rate")
    axes[0].legend(frameon=True, fontsize=9)
    sns.despine(ax=axes[0], top=True, right=True)

    axes[1].hist(oof_a[y == 0], bins=50, density=True, alpha=0.55, color="#3b75af", label="No Attrition (y=0)")
    axes[1].hist(oof_a[y == 1], bins=50, density=True, alpha=0.55, color="#d62728", label="Attrition (y=1)")
    axes[1].set_title("10-Fold OOF Probability Separation")
    axes[1].set_xlabel("Predicted Attrition Probability")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=True, fontsize=9)
    sns.despine(ax=axes[1], top=True, right=True)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def generate_all_assets(base_dir: Path | None = None) -> None:
    """Generate all README PNG assets from local dataset and saved artifacts."""
    root = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent.parent
    artifacts = root / "artifacts_v3"
    assets = root / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    _configure_style()

    y = np.load(artifacts / "y_train.npy")
    fold_ids = np.load(artifacts / "fold_ids_10fold.npy")
    oof_dict = {m: np.load(artifacts / f"v2_{m}_oof_logit.npy").astype(np.float64) for m in MODEL_NAMES}
    t6 = np.load(artifacts / "t6_summary.npz")
    oof_a = t6["oof_A"]
    train_df = pd.read_csv(root / "train.csv")

    plot_oof_auc_comparison(y, oof_dict, oof_a, assets / "model_comparison_oof_auc.png")
    plot_integer_step_thresholds(train_df, y, assets / "integer_step_thresholds.png")
    plot_learning_curve(artifacts / "learning_curve_v3.npz", assets / "learning_curve.png")
    plot_digit_residuals(train_df, y, oof_a, assets / "digit_residual_zscores.png")
    plot_stacker_weight_stability(y, fold_ids, oof_dict, assets / "stacker_weight_stability.png")
    plot_calibration_and_separation(y, oof_a, assets / "calibration_curve.png")

    for png in sorted(assets.glob("*.png")):
        print(f"Generated {png.name}: {png.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    generate_all_assets()
