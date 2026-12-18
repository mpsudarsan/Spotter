# Spotter Freight Rate Prediction — ML Engineering Assessment

End-to-end, reproducible machine learning solution for predicting spot truckload freight rates (`posted_rate`) across out-of-time November–December 2025 loads.

## Project Structure

```text
freight-rate-prediction/
├── data/                        # Original assessment CSVs (gitignored, unmodified)
├── src/
│   ├── config.py                # Paths, constants, and chronological CV fold definitions
│   ├── data_audit.py            # Automated dataset inspection & quality audit
│   ├── features.py              # Leakage-free feature engineering & training-only imputers
│   ├── models.py                # Baseline, linear, tree, and hybrid Huber+GBM wrappers
│   ├── validation.py            # 3-fold expanding chronological CV, tuning, unseen-city test
│   ├── charts.py                # Diagnostic EDA, model comparison, and importance figures
│   └── report_builder.py        # Automated PDF report generator (ReportLab)
├── models/                      # Saved model artifact (.joblib) & metadata (.json)
├── reports/
│   ├── figures/                 # Generated diagnostic charts
│   ├── eda_summary.json         # Audited dataset statistics
│   ├── model_comparison.csv     # 13-model chronological CV comparison table
│   ├── tuning_results.csv       # Hyperparameter optimization results
│   ├── experiment_results.json  # Per-fold evaluation metrics
│   ├── unseen_city_generalization.json
│   ├── loom_presentation_script.md
│   └── Spotter_Freight_Rate_ML_Assessment_Report.pdf
├── outputs/                     # Generated prediction CSVs
├── scorer_results/              # Official score.py output chart (candidate_december.png)
├── train.py                     # Full training, CV benchmarking, tuning & artifact export
├── predict.py                   # Inference on validation.csv & december_chart_inputs.csv
├── main.py                      # End-to-end orchestrator (train -> predict -> score -> figures)
├── score.py                     # Supplied unmodified Spotter validation & charting script
├── requirements.txt             # Python dependencies
└── .gitignore
```

## Setup & Reproduction

1. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```

2. **Place the private assessment data files in `data/`:**
   - `data/train_test.csv` (48,000 labeled development loads, Jan–Oct 2025)
   - `data/validation.csv` (12,000 unlabeled evaluation loads, Nov–Dec 2025)
   - `data/validation_predictions_template.csv`
   - `data/december_chart_inputs.csv`

3. **Run the complete pipeline (CV benchmarking + tuning + training + prediction + `score.py` + figures):**
   ```bash
   python main.py
   ```
   *(To skip the 13-model CV benchmark and fit the selected tuned model directly, run `python main.py --skip-cv`.)*

4. **Run training, inference, validation, or the Chrome Web Dashboard individually:**
   ```bash
   python train.py
   python predict.py
   python score.py --predictions validation_predictions.csv --december-predictions outputs/december_predictions.csv
   python -m src.report_builder
   python app.py   # Opens interactive dashboard at http://127.0.0.1:5000 in Chrome
   ```

## Key Methodology Highlights

- **Target Normalization:** Models predict rate per mile (`posted_rate / distance`) and reconstruct `posted_rate = max(1.0, pred_rpm * distance)`, stabilizing variance across 70–3,440 mile hauls.
- **Data-Quality & Leakage Prevention:**
  - Recovered 292 (train) and 145 (validation) sign-flipped negative `weight` values via `|weight|` + binary indicator.
  - Imputed missing `weight` with training-fold equipment medians and missing `market_index` with a training-fitted Ridge temporal model (day-of-week + annual harmonics).
  - Excluded `load_id` and `quote_signal` after discovering that `quote_signal` flips correlation sign across months and collapses into uncorrelated noise in August and Nov–Dec validation.
  - Replaced city string IDs with continuous route geometry (`haversine_dist`, `circuity_ratio`, coordinate deltas, midpoints, bearing) so predictions generalize to the 8 unseen cities in `validation.csv`.
- **Chronological Validation & Model Selection:**
  - Evaluated 13 models on 3-fold expanding-window chronological CV (Jul–Aug, Aug–Sep, Sep–Oct) strictly within Jan–Oct 2025.
  - Selected **Hybrid Huber + LightGBM (L1)**: Stage-1 `HuberRegressor` (fitted on clean RPM loads `1.0 <= RPM <= 4.0`) captures and extrapolates linear temporal drift (`days_since_start`), while Stage-2 `LightGBM` (`regression_l1`, excluding `days_since_start`) learns nonlinear spatial, weight, equipment, and quarter-end effects without tree boundary clamping.
- **Measured Performance (Hybrid Huber + LightGBM, L1, Tuned):**
  - **3-Fold Chronological CV Mean:** All-load MAE = `$86.90`, Clean-load MAE = `$33.94`
  - **Primary Sep–Oct Out-of-Time Holdout:** All-load MAE = `$90.31`, All-load RMSE = `$629.49`, All-load R² = `0.8298`; Clean-load MAE = `$34.22`, Clean-load RMSE = `$48.77`, Clean-load R² = `0.9987`
  - **Unseen-City Holdout (8 held-out cities):** Clean-load MAE = `$38.12` (Clean R² = `0.9985`) vs. `$33.85` on seen cities.
