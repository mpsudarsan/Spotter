from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CHRONOLOGICAL_FOLDS,
    CLEAN_RPM_MAX,
    CLEAN_RPM_MIN,
    PRIMARY_OOT_FOLD,
    RANDOM_STATE,
    REPORTS_DIR,
)
from src.models import FreightRateModel, build_candidate_models


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression metrics on posted_rate."""
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6)) * 100.0)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape_pct": mape,
    }


def evaluate_model_chronological_cv(
    model_template: FreightRateModel,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate a model across 3 expanding-window chronological folds."""
    dt = pd.to_datetime(df["date"])
    fold_records: List[Dict[str, Any]] = []
    total_fit_time = 0.0

    for fold_name, val_start, val_end in CHRONOLOGICAL_FOLDS:
        tr = df[dt < val_start].copy()
        va = df[(dt >= val_start) & (dt < val_end)].copy()
        y_va = va["posted_rate"].to_numpy(dtype=float)
        rpm_va = y_va / va["distance"].to_numpy(dtype=float)
        clean_va = (rpm_va >= CLEAN_RPM_MIN) & (rpm_va <= CLEAN_RPM_MAX)

        model = clone(model_template)
        t0 = time.perf_counter()
        model.fit(tr)
        fit_sec = time.perf_counter() - t0
        total_fit_time += fit_sec

        pred_va = model.predict(va)
        m_all = compute_regression_metrics(y_va, pred_va)
        m_cln = compute_regression_metrics(y_va[clean_va], pred_va[clean_va])
        bias_cln = float(np.mean(pred_va[clean_va] - y_va[clean_va]))

        fold_records.append(
            {
                "fold": fold_name,
                "n_train": int(len(tr)),
                "n_val": int(len(va)),
                "fit_sec": round(fit_sec, 2),
                "all_mae": m_all["mae"],
                "all_rmse": m_all["rmse"],
                "all_r2": m_all["r2"],
                "all_mape_pct": m_all["mape_pct"],
                "clean_mae": m_cln["mae"],
                "clean_rmse": m_cln["rmse"],
                "clean_r2": m_cln["r2"],
                "clean_bias": bias_cln,
            }
        )

    primary = next(r for r in fold_records if r["fold"] == PRIMARY_OOT_FOLD)
    return {
        "model": model_template.name,
        "cv_mean_all_mae": float(np.mean([r["all_mae"] for r in fold_records])),
        "cv_mean_all_rmse": float(np.mean([r["all_rmse"] for r in fold_records])),
        "cv_mean_all_r2": float(np.mean([r["all_r2"] for r in fold_records])),
        "cv_mean_clean_mae": float(np.mean([r["clean_mae"] for r in fold_records])),
        "cv_mean_clean_rmse": float(np.mean([r["clean_rmse"] for r in fold_records])),
        "cv_mean_clean_r2": float(np.mean([r["clean_r2"] for r in fold_records])),
        "oot_sep_oct_all_mae": primary["all_mae"],
        "oot_sep_oct_all_rmse": primary["all_rmse"],
        "oot_sep_oct_all_r2": primary["all_r2"],
        "oot_sep_oct_clean_mae": primary["clean_mae"],
        "oot_sep_oct_clean_rmse": primary["clean_rmse"],
        "oot_sep_oct_clean_r2": primary["clean_r2"],
        "oot_sep_oct_clean_bias": primary["clean_bias"],
        "total_fit_sec": round(total_fit_time, 2),
        "folds": fold_records,
    }


def run_model_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Benchmark all candidate models on chronological CV."""
    candidates = build_candidate_models()
    results = []
    for candidate in candidates:
        print(f"Evaluating: {candidate.name} ...")
        res = evaluate_model_chronological_cv(candidate, df)
        results.append(res)
        print(
            f"  -> 3-Fold Mean MAE={res['cv_mean_all_mae']:.2f} (Clean={res['cv_mean_clean_mae']:.2f}) | "
            f"Sep-Oct OOT MAE={res['oot_sep_oct_all_mae']:.2f}, RMSE={res['oot_sep_oct_all_rmse']:.2f}, "
            f"R2={res['oot_sep_oct_all_r2']:.4f} (Clean MAE={res['oot_sep_oct_clean_mae']:.2f}, R2={res['oot_sep_oct_clean_r2']:.4f})"
        )

    summary_cols = [
        "model",
        "cv_mean_all_mae",
        "cv_mean_all_rmse",
        "cv_mean_all_r2",
        "cv_mean_clean_mae",
        "cv_mean_clean_rmse",
        "cv_mean_clean_r2",
        "oot_sep_oct_all_mae",
        "oot_sep_oct_all_rmse",
        "oot_sep_oct_all_r2",
        "oot_sep_oct_clean_mae",
        "oot_sep_oct_clean_rmse",
        "oot_sep_oct_clean_r2",
        "oot_sep_oct_clean_bias",
        "total_fit_sec",
    ]
    comp_df = pd.DataFrame([{k: r[k] for k in summary_cols} for r in results]).sort_values(
        "cv_mean_all_mae", ascending=True
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    (REPORTS_DIR / "experiment_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return comp_df


def tune_hybrid_lightgbm(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform focused hyperparameter optimization on Hybrid Huber + LightGBM (L1)."""
    param_grid = [
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 63, "min_child_samples": 30, "colsample_bytree": 0.85, "subsample": 0.85, "reg_lambda": 0.0},
        {"n_estimators": 800, "learning_rate": 0.04, "num_leaves": 63, "min_child_samples": 25, "colsample_bytree": 0.85, "subsample": 0.85, "reg_lambda": 1.0},
        {"n_estimators": 800, "learning_rate": 0.04, "num_leaves": 95, "min_child_samples": 25, "colsample_bytree": 0.85, "subsample": 0.85, "reg_lambda": 1.0},
        {"n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 20, "colsample_bytree": 0.90, "subsample": 0.90, "reg_lambda": 1.0},
        {"n_estimators": 1000, "learning_rate": 0.03, "num_leaves": 95, "min_child_samples": 20, "colsample_bytree": 0.80, "subsample": 0.85, "reg_lambda": 2.0},
        {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 45, "min_child_samples": 35, "colsample_bytree": 0.85, "subsample": 0.85, "reg_lambda": 1.0},
    ]

    tuning_rows = []
    best_res = None
    best_params = None

    for idx, params in enumerate(param_grid, start=1):
        candidate = FreightRateModel(
            name=f"Hybrid Huber + LightGBM (L1) [trial {idx}]",
            stage1_estimator=Pipeline(
                [("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]
            ),
            estimator=LGBMRegressor(
                objective="regression_l1",
                subsample_freq=1,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
                **params,
            ),
        )
        res = evaluate_model_chronological_cv(candidate, df)
        row = {**params, **{k: res[k] for k in ["cv_mean_all_mae", "cv_mean_all_rmse", "cv_mean_clean_mae", "oot_sep_oct_all_mae", "oot_sep_oct_clean_mae", "oot_sep_oct_clean_r2"]}}
        tuning_rows.append(row)
        print(
            f"  Trial {idx}/{len(param_grid)} {params} -> "
            f"CV Mean MAE={res['cv_mean_all_mae']:.2f} (Clean={res['cv_mean_clean_mae']:.2f}), "
            f"Sep-Oct MAE={res['oot_sep_oct_all_mae']:.2f}"
        )
        if best_res is None or res["cv_mean_all_mae"] < best_res["cv_mean_all_mae"]:
            best_res = res
            best_params = params

    tuning_df = pd.DataFrame(tuning_rows).sort_values("cv_mean_all_mae")
    tuning_df.to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    return {"best_params": best_params, "best_cv_result": best_res}


def evaluate_unseen_city_generalization(df: pd.DataFrame, best_params: Dict[str, Any]) -> Dict[str, Any]:
    """Verify spatial generalization when 8 cities are held out from training."""
    dt = pd.to_datetime(df["date"])
    tr_full = df[dt < "2025-09-01"].copy()
    va = df[dt >= "2025-09-01"].copy()

    rng = np.random.default_rng(RANDOM_STATE)
    all_cities = sorted(tr_full["pickup"].unique())
    held_out_cities = sorted(rng.choice(all_cities, size=8, replace=False).tolist())

    # Remove all loads involving those 8 cities from the training split
    tr_masked = tr_full[
        (~tr_full["pickup"].isin(held_out_cities)) & (~tr_full["delivery"].isin(held_out_cities))
    ].copy()
    va_unseen = va[
        (va["pickup"].isin(held_out_cities)) | (va["delivery"].isin(held_out_cities))
    ].copy()
    va_seen = va[
        (~va["pickup"].isin(held_out_cities)) & (~va["delivery"].isin(held_out_cities))
    ].copy()

    model = FreightRateModel(
        name="Hybrid Huber + LightGBM (L1) [Unseen-City Test]",
        stage1_estimator=Pipeline(
            [("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]
        ),
        estimator=LGBMRegressor(
            objective="regression_l1",
            subsample_freq=1,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
            **best_params,
        ),
    )
    model.fit(tr_masked)

    results = {"held_out_cities": held_out_cities}
    for label, sub in [("seen_city_loads", va_seen), ("unseen_city_loads", va_unseen)]:
        y_true = sub["posted_rate"].to_numpy(dtype=float)
        y_pred = model.predict(sub)
        rpm_true = y_true / sub["distance"].to_numpy(dtype=float)
        cln = (rpm_true >= CLEAN_RPM_MIN) & (rpm_true <= CLEAN_RPM_MAX)
        results[label] = {
            "n": int(len(sub)),
            "all": compute_regression_metrics(y_true, y_pred),
            "clean": compute_regression_metrics(y_true[cln], y_pred[cln]),
        }

    (REPORTS_DIR / "unseen_city_generalization.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results
