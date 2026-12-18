from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import HuberRegressor, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import CLEAN_RPM_MAX, CLEAN_RPM_MIN, RANDOM_STATE
from src.features import FreightFeaturePipeline


class FreightRateModel(BaseEstimator, RegressorMixin):
    """Unified wrapper handling feature engineering, RPM scaling, and rate output.

    All models predict `rate_per_mile` (`posted_rate / distance`) unless
    `direct_target=True`, then reconstruct `posted_rate = max(1.0, pred_rpm * distance)`.
    For hybrid models (`stage1_linear` + `stage2_tree`), Stage 1 fits a robust linear
    model (`HuberRegressor`) including `days_since_start` to extrapolate the linear
    temporal trend cleanly into future months, while Stage 2 fits a tree ensemble with
    L1 loss on Stage-1 residuals (excluding `days_since_start` so tree splits do not
    clamp at the training date boundary).
    """

    def __init__(
        self,
        name: str,
        estimator: Optional[BaseEstimator] = None,
        stage1_estimator: Optional[BaseEstimator] = None,
        direct_target: bool = False,
        clean_stage1_only: bool = True,
        clean_all_only: bool = False,
        include_trend: bool = True,
        include_quarter: bool = True,
        include_geo: bool = True,
        include_doy_harmonics: bool = False,
        include_quote_signal: bool = False,
        drop_tree_trend: bool = True,
    ) -> None:
        self.name = name
        self.estimator = estimator
        self.stage1_estimator = stage1_estimator
        self.direct_target = direct_target
        self.clean_stage1_only = clean_stage1_only
        self.clean_all_only = clean_all_only
        self.include_trend = include_trend
        self.include_quarter = include_quarter
        self.include_geo = include_geo
        self.include_doy_harmonics = include_doy_harmonics
        self.include_quote_signal = include_quote_signal
        self.drop_tree_trend = drop_tree_trend

        self.feature_pipeline_: Optional[FreightFeaturePipeline] = None
        self.linear_cols_: list[str] = []
        self.tree_cols_: list[str] = []
        self.baseline_rpm_: float = 2.15

    def fit(self, df: pd.DataFrame, y: Optional[pd.Series] = None) -> "FreightRateModel":
        target_rate = df["posted_rate"].to_numpy(dtype=float) if y is None else np.asarray(y, dtype=float)
        dist = df["distance"].to_numpy(dtype=float)
        rpm = target_rate / dist
        clean_mask = (rpm >= CLEAN_RPM_MIN) & (rpm <= CLEAN_RPM_MAX)

        self.feature_pipeline_ = FreightFeaturePipeline(
            include_trend=self.include_trend,
            include_quarter=self.include_quarter,
            include_geo=self.include_geo,
            include_doy_harmonics=self.include_doy_harmonics,
            include_quote_signal=self.include_quote_signal,
        )
        X_feat = self.feature_pipeline_.fit_transform(df)
        self.linear_cols_ = [c for c in X_feat.columns if c not in ("dow", "dom")]
        self.tree_cols_ = (
            [c for c in X_feat.columns if c != "days_since_start"]
            if self.drop_tree_trend
            else list(X_feat.columns)
        )

        # Baseline-only mode
        if self.estimator is None and self.stage1_estimator is None:
            self.baseline_rpm_ = float(np.median(rpm))
            return self

        train_target = target_rate if self.direct_target else rpm
        fit_mask = clean_mask if self.clean_all_only else np.ones(len(df), dtype=bool)

        if self.stage1_estimator is not None:
            s1_mask = clean_mask if self.clean_stage1_only else np.ones(len(df), dtype=bool)
            self.stage1_estimator.fit(X_feat.loc[s1_mask, self.linear_cols_], train_target[s1_mask])
            s1_pred = self.stage1_estimator.predict(X_feat[self.linear_cols_])
            residuals = train_target - s1_pred
            if self.estimator is not None:
                self.estimator.fit(X_feat.loc[fit_mask, self.tree_cols_], residuals[fit_mask])
        else:
            cols = self.linear_cols_ if isinstance(self.estimator, (Pipeline, LinearRegression, Ridge, HuberRegressor)) else self.tree_cols_
            self.estimator.fit(X_feat.loc[fit_mask, cols], train_target[fit_mask])

        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.feature_pipeline_ is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        X_feat = self.feature_pipeline_.transform(df)
        dist = df["distance"].to_numpy(dtype=float)

        if self.estimator is None and self.stage1_estimator is None:
            pred = self.baseline_rpm_ * dist
            return np.clip(pred, 1.0, None)

        if self.stage1_estimator is not None:
            pred_raw = self.stage1_estimator.predict(X_feat[self.linear_cols_])
            if self.estimator is not None:
                pred_raw = pred_raw + self.estimator.predict(X_feat[self.tree_cols_])
        else:
            cols = self.linear_cols_ if isinstance(self.estimator, (Pipeline, LinearRegression, Ridge, HuberRegressor)) else self.tree_cols_
            pred_raw = self.estimator.predict(X_feat[cols])

        pred = pred_raw if self.direct_target else pred_raw * dist
        return np.clip(pred, 1.0, None)


def build_candidate_models() -> list[FreightRateModel]:
    """Construct the full suite of baseline, standalone, and hybrid models."""
    return [
        FreightRateModel(
            name="Baseline (Median RPM x Distance)",
            estimator=None,
            stage1_estimator=None,
        ),
        FreightRateModel(
            name="Linear Regression (RPM)",
            estimator=Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]),
            clean_all_only=True,
        ),
        FreightRateModel(
            name="Ridge Regression (alpha=10)",
            estimator=Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))]),
            clean_all_only=True,
        ),
        FreightRateModel(
            name="Huber Regression (alpha=10)",
            estimator=Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]),
            clean_all_only=True,
        ),
        FreightRateModel(
            name="Random Forest (RPM, clean-fit)",
            estimator=RandomForestRegressor(
                n_estimators=120, max_depth=18, min_samples_leaf=8, n_jobs=-1, random_state=RANDOM_STATE
            ),
            clean_all_only=True,
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="Extra Trees (RPM, clean-fit)",
            estimator=ExtraTreesRegressor(
                n_estimators=120, max_depth=20, min_samples_leaf=6, n_jobs=-1, random_state=RANDOM_STATE
            ),
            clean_all_only=True,
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="Gradient Boosting (L1, standalone)",
            estimator=GradientBoostingRegressor(
                loss="absolute_error",
                n_estimators=250,
                learning_rate=0.06,
                max_depth=5,
                subsample=0.85,
                random_state=RANDOM_STATE,
            ),
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="HistGradientBoosting (L1, standalone)",
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=30,
                random_state=RANDOM_STATE,
            ),
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="XGBoost (L1, standalone)",
            estimator=XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="LightGBM (L1, standalone)",
            estimator=LGBMRegressor(
                objective="regression_l1",
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=30,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
            drop_tree_trend=False,
        ),
        FreightRateModel(
            name="Hybrid Huber + HistGB (L1)",
            stage1_estimator=Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]),
            estimator=HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=400,
                learning_rate=0.05,
                max_leaf_nodes=63,
                min_samples_leaf=30,
                random_state=RANDOM_STATE,
            ),
        ),
        FreightRateModel(
            name="Hybrid Huber + XGBoost (L1)",
            stage1_estimator=Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]),
            estimator=XGBRegressor(
                objective="reg:absoluteerror",
                n_estimators=500,
                learning_rate=0.05,
                max_depth=7,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=2.0,
                tree_method="hist",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        FreightRateModel(
            name="Hybrid Huber + LightGBM (L1)",
            stage1_estimator=Pipeline([("scaler", StandardScaler()), ("reg", HuberRegressor(max_iter=500, alpha=10.0))]),
            estimator=LGBMRegressor(
                objective="regression_l1",
                n_estimators=600,
                learning_rate=0.05,
                num_leaves=63,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_samples=30,
                n_jobs=-1,
                random_state=RANDOM_STATE,
                verbose=-1,
            ),
        ),
    ]
