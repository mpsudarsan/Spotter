from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_RPM_MAX,
    CLEAN_RPM_MIN,
    DECEMBER_INPUT_FILE,
    REPORTS_DIR,
    TEMPLATE_FILE,
    TRAIN_FILE,
    VALIDATION_FILE,
)
from src.features import haversine_miles


def run_data_audit(save_json: bool = True) -> Dict[str, Any]:
    """Audit all supplied datasets and record quality, regime, and drift statistics."""
    train = pd.read_csv(TRAIN_FILE)
    val = pd.read_csv(VALIDATION_FILE)
    tmpl = pd.read_csv(TEMPLATE_FILE)
    dec = pd.read_csv(DECEMBER_INPUT_FILE)

    train["date_dt"] = pd.to_datetime(train["date"])
    val["date_dt"] = pd.to_datetime(val["date"])
    train["rpm"] = train["posted_rate"] / train["distance"]

    train_hav = haversine_miles(
        train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"]
    )
    val_hav = haversine_miles(
        val["pickup_lat"], val["pickup_lon"], val["delivery_lat"], val["delivery_lon"]
    )

    clean_mask = (train["rpm"] >= CLEAN_RPM_MIN) & (train["rpm"] <= CLEAN_RPM_MAX)
    clean = train[clean_mask].copy()

    # Negative weight correlations
    neg_w = clean[clean["weight"] < 0]
    pos_w = clean[clean["weight"] > 0]

    # Monthly quote_signal regime breakdown
    qs_monthly = []
    for m, g in train.groupby(train["date_dt"].dt.to_period("M")):
        abs_diff = (g["rpm"] - g["quote_signal"]).abs()
        qs_monthly.append(
            {
                "month": str(m),
                "n": int(len(g)),
                "mean_rpm": float(g["rpm"].mean()),
                "mean_qs": float(g["quote_signal"].mean()),
                "mean_market_index": float(g["market_index"].mean()),
                "corr_rpm_qs": float(g["rpm"].corr(g["quote_signal"])),
                "corr_qs_distance": float(g["quote_signal"].corr(g["distance"])),
                "frac_abs_diff_lt_0_1": float((abs_diff < 0.1).mean()),
            }
        )

    val_qs_monthly = []
    for m, g in val.groupby(val["date_dt"].dt.to_period("M")):
        val_qs_monthly.append(
            {
                "month": str(m),
                "n": int(len(g)),
                "mean_qs": float(g["quote_signal"].mean()),
                "std_qs": float(g["quote_signal"].std()),
                "mean_market_index": float(g["market_index"].mean()),
                "corr_qs_distance": float(g["quote_signal"].corr(g["distance"])),
                "corr_qs_market_index": float(g["quote_signal"].corr(g["market_index"])),
            }
        )

    unseen_pickup = sorted(set(val["pickup"].unique()) - set(train["pickup"].unique()))
    unseen_delivery = sorted(set(val["delivery"].unique()) - set(train["delivery"].unique()))

    summary: Dict[str, Any] = {
        "shapes": {
            "train_test": list(train.shape),
            "validation": list(val.shape),
            "template": list(tmpl.shape),
            "december_chart_inputs": list(dec.shape),
        },
        "duplicates": {
            "train_exact_rows": int(train.duplicated().sum()),
            "train_duplicate_load_id": int(train["load_id"].duplicated().sum()),
            "val_exact_rows": int(val.duplicated().sum()),
            "val_duplicate_load_id": int(val["load_id"].duplicated().sum()),
            "template_order_matches_val": bool((val["load_id"].values == tmpl["load_id"].values).all()),
        },
        "missing_values": {
            "train": {col: int(cnt) for col, cnt in train.isna().sum().items() if cnt > 0},
            "validation": {col: int(cnt) for col, cnt in val.isna().sum().items() if cnt > 0},
        },
        "date_ranges": {
            "train_min": str(train["date_dt"].min().date()),
            "train_max": str(train["date_dt"].max().date()),
            "train_unique_days": int(train["date_dt"].nunique()),
            "val_min": str(val["date_dt"].min().date()),
            "val_max": str(val["date_dt"].max().date()),
            "val_unique_days": int(val["date_dt"].nunique()),
        },
        "data_quality_findings": {
            "negative_weights_train_count": int((train["weight"] < 0).sum()),
            "negative_weights_val_count": int((val["weight"] < 0).sum()),
            "corr_rpm_pos_weight": float(pos_w["rpm"].corr(pos_w["weight"])),
            "corr_rpm_neg_weight_raw": float(neg_w["rpm"].corr(neg_w["weight"])),
            "corr_rpm_neg_weight_abs": float(neg_w["rpm"].corr(neg_w["weight"].abs())),
            "target_outliers_count": int((~clean_mask).sum()),
            "target_outliers_pct": float((~clean_mask).mean() * 100.0),
            "target_outliers_low_rpm_lt_1": int((train["rpm"] < CLEAN_RPM_MIN).sum()),
            "target_outliers_high_rpm_gt_4": int((train["rpm"] > CLEAN_RPM_MAX).sum()),
            "train_circuity_median": float((train["distance"] / train_hav).median()),
            "val_circuity_median": float((val["distance"] / val_hav).median()),
            "unseen_pickup_cities_in_val": unseen_pickup,
            "unseen_delivery_cities_in_val": unseen_delivery,
        },
        "target_summary_train": {
            "posted_rate_mean": float(train["posted_rate"].mean()),
            "posted_rate_median": float(train["posted_rate"].median()),
            "posted_rate_std": float(train["posted_rate"].std()),
            "posted_rate_min": float(train["posted_rate"].min()),
            "posted_rate_max": float(train["posted_rate"].max()),
            "rpm_clean_mean": float(clean["rpm"].mean()),
            "rpm_clean_median": float(clean["rpm"].median()),
        },
        "equipment_clean_rpm": {
            eq: {
                "count": int(len(grp)),
                "mean_rpm": float(grp["rpm"].mean()),
                "median_rpm": float(grp["rpm"].median()),
            }
            for eq, grp in clean.groupby("equipment")
        },
        "quote_signal_monthly_train": qs_monthly,
        "quote_signal_monthly_val": val_qs_monthly,
    }

    if save_json:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / "eda_summary.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary
