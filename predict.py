from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_INPUT_FILE,
    MODEL_ARTIFACT_PATH,
    OUTPUT_DECEMBER_FILE,
    OUTPUT_PREDICTIONS_FILE,
    OUTPUTS_DIR,
    ROOT_PREDICTIONS_FILE,
    TEMPLATE_FILE,
    VALIDATION_FILE,
)


def generate_predictions() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load trained model and produce validation and December predictions."""
    if not MODEL_ARTIFACT_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found at {MODEL_ARTIFACT_PATH}. Run train.py first.")

    model = joblib.load(MODEL_ARTIFACT_PATH)
    val_df = pd.read_csv(VALIDATION_FILE)
    tmpl_df = pd.read_csv(TEMPLATE_FILE)
    dec_df = pd.read_csv(DECEMBER_INPUT_FILE)

    # Verify template IDs align with validation.csv
    val_preds = model.predict(val_df)
    pred_map = dict(zip(val_df["load_id"].astype(str), val_preds))

    out_val = tmpl_df.copy()
    out_val["predicted_rate"] = np.round(out_val["load_id"].astype(str).map(pred_map).to_numpy(dtype=float), 2)

    if out_val["predicted_rate"].isna().any() or not np.isfinite(out_val["predicted_rate"]).all():
        raise ValueError("Validation predictions contain NaN or non-finite values.")
    if (out_val["predicted_rate"] <= 0).any():
        raise ValueError("Validation predictions contain non-positive values.")

    dec_preds = model.predict(dec_df)
    out_dec = dec_df.copy()
    out_dec["predicted_rate"] = np.round(dec_preds, 2)

    if out_dec["predicted_rate"].isna().any() or not np.isfinite(out_dec["predicted_rate"]).all():
        raise ValueError("December predictions contain NaN or non-finite values.")
    if (out_dec["predicted_rate"] <= 0).any():
        raise ValueError("December predictions contain non-positive values.")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_val.to_csv(ROOT_PREDICTIONS_FILE, index=False)
    out_val.to_csv(OUTPUT_PREDICTIONS_FILE, index=False)
    out_dec.to_csv(OUTPUT_DECEMBER_FILE, index=False)

    print(f"Wrote {len(out_val):,} validation predictions -> {ROOT_PREDICTIONS_FILE}")
    print(f"Wrote {len(out_val):,} validation predictions -> {OUTPUT_PREDICTIONS_FILE}")
    print(f"Wrote {len(out_dec):,} December predictions   -> {OUTPUT_DECEMBER_FILE}")
    print(
        f"Validation predicted_rate summary: min=${out_val['predicted_rate'].min():.2f}, "
        f"median=${out_val['predicted_rate'].median():.2f}, mean=${out_val['predicted_rate'].mean():.2f}, "
        f"max=${out_val['predicted_rate'].max():.2f}"
    )
    print(
        f"December predicted_rate summary: min=${out_dec['predicted_rate'].min():.2f}, "
        f"median=${out_dec['predicted_rate'].median():.2f}, mean=${out_dec['predicted_rate'].mean():.2f}, "
        f"max=${out_dec['predicted_rate'].max():.2f}"
    )
    return out_val, out_dec


if __name__ == "__main__":
    generate_predictions()
