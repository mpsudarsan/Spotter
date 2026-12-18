from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import EQUIPMENT_CATEGORIES


def haversine_miles(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Great-circle distance in statute miles."""
    earth_radius_miles = 3958.8
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * earth_radius_miles * np.arcsin(np.sqrt(a))


def bearing_radians(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Initial forward azimuth from pickup to delivery in radians."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.arctan2(y, x)


class FreightFeaturePipeline(BaseEstimator, TransformerMixin):
    """Leakage-free feature engineering & training-only imputation pipeline.

    Fits all statistics solely on the training dataframe:
      1. Equipment-grouped median of |weight| (fallback: global median).
      2. Temporal Ridge model for market_index using day-of-week + annual harmonics.
      3. City -> (lat, lon) lookup table from training data for inputs lacking coordinates
         (e.g., december_chart_inputs.csv).
      4. Start date anchor for linear temporal drift (`days_since_start`).

    Excludes `load_id`, `posted_rate`, and `quote_signal` (by default) because
    `quote_signal` switches regimes across months and degrades to pure uncorrelated
    noise in August and November-December.
    """

    def __init__(
        self,
        include_trend: bool = True,
        include_quarter: bool = True,
        include_geo: bool = True,
        include_doy_harmonics: bool = False,
        include_quote_signal: bool = False,
    ) -> None:
        self.include_trend = include_trend
        self.include_quarter = include_quarter
        self.include_geo = include_geo
        self.include_doy_harmonics = include_doy_harmonics
        self.include_quote_signal = include_quote_signal

        self.weight_medians_: Dict[str, float] = {}
        self.global_weight_median_: float = 31500.0
        self.mkt_model_: Optional[Pipeline] = None
        self.city_coords_: Dict[str, tuple[float, float]] = {}
        self.min_date_: Optional[pd.Timestamp] = None

    @staticmethod
    def _mkt_date_features(dt: pd.Series) -> pd.DataFrame:
        doy = dt.dt.dayofyear.astype(float)
        return pd.DataFrame(
            {
                "dow": dt.dt.dayofweek.astype(int),
                "sin_doy1": np.sin(2.0 * np.pi * doy / 365.25),
                "cos_doy1": np.cos(2.0 * np.pi * doy / 365.25),
                "sin_doy2": np.sin(4.0 * np.pi * doy / 365.25),
                "cos_doy2": np.cos(4.0 * np.pi * doy / 365.25),
            },
            index=dt.index,
        )

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "FreightFeaturePipeline":
        dt = pd.to_datetime(X["date"])
        self.min_date_ = dt.min()

        # Weight imputation fitted strictly on training |weight|
        abs_w = X["weight"].abs()
        self.global_weight_median_ = float(abs_w.median())
        self.weight_medians_ = (
            X.groupby("equipment")["weight"]
            .apply(lambda s: float(s.abs().median()))
            .to_dict()
        )

        # City coordinate lookup from training data (used when lat/lon absent)
        self.city_coords_ = {}
        if {"pickup", "pickup_lat", "pickup_lon"}.issubset(X.columns):
            for city, grp in X.groupby("pickup"):
                self.city_coords_[str(city)] = (
                    float(grp["pickup_lat"].iloc[0]),
                    float(grp["pickup_lon"].iloc[0]),
                )
        if {"delivery", "delivery_lat", "delivery_lon"}.issubset(X.columns):
            for city, grp in X.groupby("delivery"):
                self.city_coords_.setdefault(
                    str(city),
                    (float(grp["delivery_lat"].iloc[0]), float(grp["delivery_lon"].iloc[0])),
                )

        # Temporal market_index imputer fitted strictly on observed training rows
        obs = X["market_index"].notna()
        db = self._mkt_date_features(dt[obs])
        pre = ColumnTransformer(
            [
                ("dow", OneHotEncoder(handle_unknown="ignore"), ["dow"]),
                ("num", "passthrough", ["sin_doy1", "cos_doy1", "sin_doy2", "cos_doy2"]),
            ]
        )
        self.mkt_model_ = Pipeline([("pre", pre), ("ridge", Ridge(alpha=1.0))])
        self.mkt_model_.fit(db, X.loc[obs, "market_index"])
        return self

    def _resolve_coords(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if {"pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"}.issubset(df.columns):
            return (
                df["pickup_lat"].to_numpy(dtype=float),
                df["pickup_lon"].to_numpy(dtype=float),
                df["delivery_lat"].to_numpy(dtype=float),
                df["delivery_lon"].to_numpy(dtype=float),
            )
        p_coords = df["pickup"].astype(str).map(self.city_coords_)
        d_coords = df["delivery"].astype(str).map(self.city_coords_)
        if p_coords.isna().any() or d_coords.isna().any():
            missing_p = set(df.loc[p_coords.isna(), "pickup"].astype(str))
            missing_d = set(df.loc[d_coords.isna(), "delivery"].astype(str))
            raise ValueError(f"Missing coordinates for cities: pickup={missing_p}, delivery={missing_d}")
        p_lat = np.array([c[0] for c in p_coords], dtype=float)
        p_lon = np.array([c[1] for c in p_coords], dtype=float)
        d_lat = np.array([c[0] for c in d_coords], dtype=float)
        d_lon = np.array([c[1] for c in d_coords], dtype=float)
        return p_lat, p_lon, d_lat, d_lon

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.mkt_model_ is None or self.min_date_ is None:
            raise RuntimeError("FreightFeaturePipeline must be fitted before transform().")

        dt = pd.to_datetime(X["date"])
        out = pd.DataFrame(index=X.index)

        # 1. Weight cleaning (recover sign-flipped negatives) and equipment-median imputation
        w_raw = X["weight"].astype(float)
        out["weight_missing"] = w_raw.isna().astype(float)
        out["weight_was_negative"] = (w_raw < 0).astype(float)
        abs_w = w_raw.abs()
        fill_vals = X["equipment"].map(self.weight_medians_).fillna(self.global_weight_median_)
        out["weight_clean"] = abs_w.fillna(fill_vals)

        # 2. Market index imputation from training-fitted temporal model
        db = self._mkt_date_features(dt)
        pred_mkt = pd.Series(self.mkt_model_.predict(db), index=X.index)
        if "market_index" in X.columns:
            out["market_index_missing"] = X["market_index"].isna().astype(float)
            out["market_index"] = X["market_index"].fillna(pred_mkt)
        else:
            out["market_index_missing"] = 1.0
            out["market_index"] = pred_mkt

        # 3. Distance nonlinear transforms
        dist = X["distance"].to_numpy(dtype=float)
        out["distance"] = dist
        out["log_distance"] = np.log(dist)
        out["inv_distance"] = 1.0 / dist
        out["sqrt_distance"] = np.sqrt(dist)

        # 4. Equipment encoding
        for eq in EQUIPMENT_CATEGORIES:
            out[f"eq_{eq.lower().replace(' ', '_')}"] = (X["equipment"] == eq).astype(float)

        # 5. Weight-distance interactions
        out["weight_per_10k"] = out["weight_clean"] / 10_000.0
        out["weight_x_dist"] = out["weight_per_10k"] * dist
        out["weight_per_mile"] = out["weight_clean"] / dist

        # 6. Coordinates and spatial route geometry (generalizes to unseen cities)
        p_lat, p_lon, d_lat, d_lon = self._resolve_coords(X)
        out["pickup_lat"] = p_lat
        out["pickup_lon"] = p_lon
        out["delivery_lat"] = d_lat
        out["delivery_lon"] = d_lon

        if self.include_geo:
            hav = haversine_miles(p_lat, p_lon, d_lat, d_lon)
            out["haversine_dist"] = hav
            out["circuity_ratio"] = dist / np.maximum(hav, 1.0)
            out["dlat"] = d_lat - p_lat
            out["dlon"] = d_lon - p_lon
            out["abs_dlat"] = np.abs(out["dlat"])
            out["abs_dlon"] = np.abs(out["dlon"])
            out["mid_lat"] = 0.5 * (p_lat + d_lat)
            out["mid_lon"] = 0.5 * (p_lon + d_lon)
            brg = bearing_radians(p_lat, p_lon, d_lat, d_lon)
            out["bearing_sin"] = np.sin(brg)
            out["bearing_cos"] = np.cos(brg)

        # 7. Temporal features
        dow = dt.dt.dayofweek.astype(float)
        doy = dt.dt.dayofyear.astype(float)
        out["dow"] = dow
        out["is_weekend"] = (dow >= 5).astype(float)
        out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        out["dom"] = dt.dt.day.astype(float)

        if self.include_doy_harmonics:
            out["doy_sin1"] = np.sin(2.0 * np.pi * doy / 365.25)
            out["doy_cos1"] = np.cos(2.0 * np.pi * doy / 365.25)
            out["doy_sin2"] = np.sin(4.0 * np.pi * doy / 365.25)
            out["doy_cos2"] = np.cos(4.0 * np.pi * doy / 365.25)

        if self.include_trend:
            out["days_since_start"] = (dt - self.min_date_).dt.days.astype(float)

        if self.include_quarter:
            month = dt.dt.month
            q_end = dt.dt.to_period("Q").dt.end_time.dt.normalize()
            q_start = dt.dt.to_period("Q").dt.start_time.dt.normalize()
            days_to_qend = (q_end - dt).dt.days.astype(float)
            q_len = (q_end - q_start).dt.days.astype(float) + 1.0
            out["is_quarter_end_month"] = (month % 3 == 0).astype(float)
            out["days_to_quarter_end"] = days_to_qend
            out["quarter_progress"] = 1.0 - (days_to_qend / q_len)
            out["qend_ramp_14d"] = np.clip((14.0 - days_to_qend) / 14.0, 0.0, 1.0)
            out["qend_ramp_25d"] = np.clip((25.0 - days_to_qend) / 25.0, 0.0, 1.0)
            m_end = dt.dt.to_period("M").dt.end_time.dt.normalize()
            out["days_to_month_end"] = (m_end - dt).dt.days.astype(float)

        if self.include_quote_signal and "quote_signal" in X.columns:
            out["quote_signal"] = X["quote_signal"].to_numpy(dtype=float)

        return out
