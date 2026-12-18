from __future__ import annotations

import json
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TRAIN_FILE,
)
from src.data_audit import run_data_audit
from src.models import FreightRateModel
from src.validation import (
    evaluate_unseen_city_generalization,
    run_model_comparison,
    tune_hybrid_lightgbm,
)


def train_and_select(skip_cv: bool = False) -> FreightRateModel:
    """Run data audit, chronological CV model comparison, tuning, and final fit."""
    print("Step 1/5: Auditing development & validation datasets...")
    audit = run_data_audit(save_json=True)
    print(f"  -> Train shape: {audit['shapes']['train_test']}, Validation shape: {audit['shapes']['validation']}")

    train_df = pd.read_csv(TRAIN_FILE)

    best_params = {
        "n_estimators": 800,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 25,
        "colsample_bytree": 0.85,
        "subsample": 0.85,
        "reg_lambda": 1.0,
    }
    comp_df = None
    unseen_res = None

    if not skip_cv:
        print("\nStep 2/5: Running 3-fold expanding chronological CV across all model families...")
        comp_df = run_model_comparison(train_df)
        print("\nModel Comparison Summary (sorted by 3-Fold Mean MAE):")
        print(
            comp_df[
                [
                    "model",
                    "cv_mean_all_mae",
                    "cv_mean_clean_mae",
                    "oot_sep_oct_all_mae",
                    "oot_sep_oct_all_rmse",
                    "oot_sep_oct_all_r2",
                    "oot_sep_oct_clean_mae",
                    "oot_sep_oct_clean_r2",
                ]
            ].to_string(index=False)
        )

        print("\nStep 3/5: Hyperparameter optimization for Hybrid Huber + LightGBM (L1)...")
        tuning = tune_hybrid_lightgbm(train_df)
        best_params = tuning["best_params"]
        print(f"  -> Best hyperparameters: {best_params}")

        print("\nStep 4/5: Verifying unseen-city spatial generalization (8 held-out cities)...")
        unseen_res = evaluate_unseen_city_generalization(train_df, best_params)
        print(
            f"  -> Seen cities (n={unseen_res['seen_city_loads']['n']}): "
            f"ALL MAE={unseen_res['seen_city_loads']['all']['mae']:.2f}, "
            f"CLEAN MAE={unseen_res['seen_city_loads']['clean']['mae']:.2f}"
        )
        print(
            f"  -> Unseen cities (n={unseen_res['unseen_city_loads']['n']}): "
            f"ALL MAE={unseen_res['unseen_city_loads']['all']['mae']:.2f}, "
            f"CLEAN MAE={unseen_res['unseen_city_loads']['clean']['mae']:.2f}"
        )

    print("\nStep 5/5: Fitting final selected model on full 48,000 development records...")
    final_model = FreightRateModel(
        name="Hybrid Huber + LightGBM (L1, Tuned)",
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
    final_model.fit(train_df)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_ARTIFACT_PATH)

    # Extract feature importances & Stage-1 linear coefficients for documentation
    stage1_reg = final_model.stage1_estimator.named_steps["reg"]
    stage1_coefs = {
        col: float(coef)
        for col, coef in sorted(
            zip(final_model.linear_cols_, stage1_reg.coef_),
            key=lambda x: abs(x[1]),
            reverse=True,
        )
    }
    stage2_importances = {
        col: int(imp)
        for col, imp in sorted(
            zip(final_model.tree_cols_, final_model.estimator.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    }

    metadata = {
        "selected_model": final_model.name,
        "hyperparameters": best_params,
        "train_rows": int(len(train_df)),
        "linear_features": final_model.linear_cols_,
        "tree_features": final_model.tree_cols_,
        "stage1_intercept": float(stage1_reg.intercept_),
        "stage1_standardized_coefficients": stage1_coefs,
        "stage2_lgbm_split_importances": stage2_importances,
        "unseen_city_check": unseen_res,
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved model artifact: {MODEL_ARTIFACT_PATH}")
    print(f"Saved model metadata: {MODEL_METADATA_PATH}")
    return final_model


if __name__ == "__main__":
    train_and_select(skip_cv=False)
