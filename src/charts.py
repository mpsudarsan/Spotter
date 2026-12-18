from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CLEAN_RPM_MAX,
    CLEAN_RPM_MIN,
    FIGURES_DIR,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    REPORTS_DIR,
    TRAIN_FILE,
    VALIDATION_FILE,
)


def generate_report_figures() -> None:
    """Generate clean, high-resolution figures for the PDF assessment report."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VALIDATION_FILE)
    train_df["date_dt"] = pd.to_datetime(train_df["date"])
    val_df["date_dt"] = pd.to_datetime(val_df["date"])
    train_df["rpm"] = train_df["posted_rate"] / train_df["distance"]

    # 1. EDA: Monthly RPM vs Market Index + Quote Signal Regime Instability
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=180)
    clean = train_df[(train_df["rpm"] >= CLEAN_RPM_MIN) & (train_df["rpm"] <= CLEAN_RPM_MAX)].copy()
    m_tr = clean.groupby(clean["date_dt"].dt.to_period("M")).agg(
        rpm=("rpm", "mean"), mkt=("market_index", "mean")
    )
    m_va = val_df.groupby(val_df["date_dt"].dt.to_period("M")).agg(mkt=("market_index", "mean"))
    x_tr = np.arange(len(m_tr))
    x_va = np.arange(len(m_tr), len(m_tr) + len(m_va))
    labels = [str(p) for p in m_tr.index] + [str(p) for p in m_va.index]

    ax1 = axes[0]
    ax1_r = ax1.twinx()
    l1 = ax1.plot(x_tr, m_tr["rpm"], color="#064A56", marker="o", linewidth=2.2, label="Clean Mean RPM ($/mi)")
    l2 = ax1_r.plot(
        np.concatenate([x_tr, x_va]),
        np.concatenate([m_tr["mkt"], m_va["mkt"]]),
        color="#D97706",
        marker="s",
        linestyle="--",
        linewidth=2.0,
        label="Mean Market Index",
    )
    ax1.axvline(len(m_tr) - 0.5, color="#6B7280", linestyle=":", linewidth=1.4)
    ax1.text(len(m_tr) - 0.35, ax1.get_ylim()[1] * 0.99, "Val (Nov-Dec)", fontsize=8.5, color="#374151", va="top")
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=40, fontsize=8)
    ax1.set_ylabel("Clean Mean Rate per Mile ($/mi)", color="#064A56")
    ax1_r.set_ylabel("Mean Market Index", color="#D97706")
    ax1.set_title("Monthly Rate per Mile & Market Index (2025)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=8.5)

    # Panel B: quote_signal correlation with distance & RPM by month
    ax2 = axes[1]
    qs_rows = []
    for m, g in train_df.groupby(train_df["date_dt"].dt.to_period("M")):
        qs_rows.append((str(m), g["rpm"].corr(g["quote_signal"]), g["quote_signal"].corr(g["distance"])))
    for m, g in val_df.groupby(val_df["date_dt"].dt.to_period("M")):
        qs_rows.append((str(m), np.nan, g["quote_signal"].corr(g["distance"])))
    qs_df = pd.DataFrame(qs_rows, columns=["month", "corr_rpm_qs", "corr_qs_dist"])
    x_all = np.arange(len(qs_df))
    ax2.bar(x_all - 0.18, qs_df["corr_qs_dist"], width=0.36, color="#3B82F6", label="corr(quote_signal, distance)")
    ax2.bar(x_tr + 0.18, qs_df["corr_rpm_qs"].iloc[: len(x_tr)], width=0.36, color="#064A56", label="corr(quote_signal, RPM)")
    ax2.axhline(0.0, color="#111827", linewidth=0.9)
    ax2.axvline(len(m_tr) - 0.5, color="#6B7280", linestyle=":", linewidth=1.4)
    ax2.set_xticks(x_all)
    ax2.set_xticklabels(qs_df["month"], rotation=40, fontsize=8)
    ax2.set_ylabel("Pearson Correlation")
    ax2.set_title("quote_signal Regime Shifts (Noise in Aug, Nov, Dec)", fontsize=11, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=8.5)
    ax2.grid(axis="y", color="#E5E7EB", linewidth=0.7)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_temporal_and_quote_signal.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Model Comparison Chart (3-fold CV Mean All MAE & Clean MAE)
    comp_path = REPORTS_DIR / "model_comparison.csv"
    if comp_path.is_file():
        comp = pd.read_csv(comp_path).sort_values("cv_mean_all_mae", ascending=True)
        fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=180)
        y_pos = np.arange(len(comp))
        h = 0.38
        ax.barh(y_pos + h / 2, comp["cv_mean_all_mae"], height=h, color="#064A56", label="3-Fold OOT Mean MAE (All Loads)")
        ax.barh(y_pos - h / 2, comp["cv_mean_clean_mae"], height=h, color="#5EEAD4", label="3-Fold OOT Mean MAE (Clean Loads)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp["model"], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Mean Absolute Error ($)")
        ax.set_title("Chronological 3-Fold CV Performance Across Candidate Models", fontsize=12, fontweight="bold")
        ax.grid(axis="x", color="#E5E7EB", linewidth=0.7)
        ax.spines[["top", "right"]].set_visible(False)
        for idx, (_, row) in enumerate(comp.iterrows()):
            ax.text(row["cv_mean_all_mae"] + 6, idx + h / 2, f"${row['cv_mean_all_mae']:.1f}", va="center", fontsize=7.5)
            ax.text(row["cv_mean_clean_mae"] + 6, idx - h / 2, f"${row['cv_mean_clean_mae']:.1f}", va="center", fontsize=7.5)
        ax.set_xlim(0, comp["cv_mean_all_mae"].max() * 1.18)
        ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "model_comparison.png", bbox_inches="tight")
        plt.close(fig)

    # 3. Feature Importance Chart (from model_metadata.json)
    if MODEL_METADATA_PATH.is_file():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        imp = meta.get("stage2_lgbm_split_importances", {})
        if imp:
            top_items = list(imp.items())[:15]
            names = [k for k, _ in top_items]
            vals = [v for _, v in top_items]
            fig, ax = plt.subplots(figsize=(9.5, 4.5), dpi=180)
            y_pos = np.arange(len(names))
            ax.barh(y_pos, vals, color="#064A56")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlabel("LightGBM Split Importance Count (Stage-2 Residual Model)")
            ax.set_title("Top 15 Residual Features (Spatial, Distance, Equipment & Quarter-End)", fontsize=11.5, fontweight="bold")
            ax.grid(axis="x", color="#E5E7EB", linewidth=0.7)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            fig.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
            plt.close(fig)

    # 4. OOT Sep-Oct Diagnostic: Predicted vs Actual & Quarter-End Surge Capture
    if MODEL_ARTIFACT_PATH.is_file():
        from sklearn.base import clone
        model = clone(joblib.load(MODEL_ARTIFACT_PATH))
        tr_sub = train_df[train_df["date_dt"] < "2025-09-01"].copy()
        va_sub = train_df[train_df["date_dt"] >= "2025-09-01"].copy()
        model.fit(tr_sub)
        va_sub["pred_rate"] = model.predict(va_sub)
        va_sub["pred_rpm"] = va_sub["pred_rate"] / va_sub["distance"]
        va_clean = va_sub[(va_sub["rpm"] >= CLEAN_RPM_MIN) & (va_sub["rpm"] <= CLEAN_RPM_MAX)].copy()

        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=180)
        axes[0].scatter(va_clean["posted_rate"], va_clean["pred_rate"], s=5, alpha=0.25, color="#064A56")
        lim = max(va_clean["posted_rate"].max(), va_clean["pred_rate"].max()) * 1.02
        axes[0].plot([0, lim], [0, lim], color="#DC2626", linestyle="--", linewidth=1.4, label="Ideal y = x")
        axes[0].set_xlabel("Actual Posted Rate ($)")
        axes[0].set_ylabel("Predicted Rate ($)")
        axes[0].set_title("Sep-Oct Out-of-Time: Actual vs Predicted (Clean Loads)", fontsize=11, fontweight="bold")
        axes[0].legend(fontsize=8.5)
        axes[0].grid(color="#E5E7EB", linewidth=0.6)

        daily_va = va_clean.groupby("date_dt")[["rpm", "pred_rpm"]].mean()
        axes[1].plot(daily_va.index, daily_va["rpm"], color="#111827", linewidth=1.8, label="Actual Daily Mean RPM")
        axes[1].plot(daily_va.index, daily_va["pred_rpm"], color="#064A56", linewidth=2.0, linestyle="--", label="Predicted Daily Mean RPM")
        axes[1].set_title("Sep-Oct Out-of-Time: Daily Mean RPM & Q3-End Surge", fontsize=11, fontweight="bold")
        axes[1].set_ylabel("Rate per Mile ($/mi)")
        axes[1].tick_params(axis="x", rotation=35)
        axes[1].legend(fontsize=8.5)
        axes[1].grid(color="#E5E7EB", linewidth=0.6)

        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "oot_sep_oct_diagnostics.png", bbox_inches="tight")
        plt.close(fig)

    print(f"Generated report figures in {FIGURES_DIR}")
