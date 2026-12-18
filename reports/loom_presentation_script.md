# Loom Presentation Script (2–3 Minutes, Camera On)

**Target Duration:** ~2 minutes 40 seconds (~390 words at a natural speaking pace).

---

## Screen-Recording Sequence

1. **0:00 – 0:25 | VS Code / Terminal (`README.md` & `eda_temporal_and_quote_signal.png`)**
   - Camera on, show project structure and Figure 1 (monthly RPM/market_index and `quote_signal` correlation shift).
2. **0:25 – 0:55 | `src/features.py` (Data Cleaning & Feature Engineering)**
   - Briefly scroll through `FreightFeaturePipeline.fit` and `transform` (lines handling `|weight|`, Ridge `market_index` imputer, spatial geometry, and quarter-end features).
3. **0:55 – 1:35 | `src/validation.py` & `reports/figures/model_comparison.png`**
   - Show the 3-fold expanding chronological splits (`CHRONOLOGICAL_FOLDS`) and the 13-model comparison chart.
4. **1:35 – 2:15 | `src/models.py` (`FreightRateModel`) & `reports/figures/oot_sep_oct_diagnostics.png`**
   - Highlight the two-stage `Hybrid Huber + LightGBM (L1)` architecture and the Sep–Oct actual-vs-predicted & Q3-end surge plot.
5. **2:15 – 2:40 | Terminal (`score.py` output) & `scorer_results/candidate_december.png`**
   - Show `score.py` validation passing 12,000 + 31 rows and finish on `candidate_december.png`.

---

## Spoken Script

> Hi, I'm Sudarsan, and here is a walkthrough of my freight-rate prediction solution for the Spotter Machine Learning Engineer assessment.
>
> **[Slide/View 1 — EDA & Data Quality]**
> Starting with the data: `train_test.csv` has 48,000 loads from January to October 2025, and `validation.csv` has 12,000 loads for November and December, including 8 cities that never appear in training. Exploring the data uncovered four key patterns. First, rate per mile declines nonlinearly with distance and varies clearly across Dry Van, Flatbed, and Reefer. Second, rates follow a weekly cycle tracked by `market_index`, an upward 2025 trend, and sharp quarter-end surges in late March, June, and September.
>
> Third, we found three data-quality issues: 292 training rows and 145 validation rows had sign-flipped negative weights down to minus 47,500 pounds; about 1.4 percent of training targets had corrupted 0.2x to 5x rate spikes; and `quote_signal` switched correlation regimes across months before collapsing into pure uncorrelated noise in August and November–December. Including `quote_signal` hurt August holdout MAE from 81 dollars to 145 dollars, so I excluded it.
>
> **[Slide/View 2 — Preprocessing & Feature Engineering (`src/features.py`)]**
> In `src/features.py`, all preprocessing fits strictly on training folds. I recovered negative weights using absolute values plus a missing/negative indicator, imputed missing weights using training equipment medians, and imputed missing `market_index` values with a Ridge model using day-of-week and annual harmonics. To generalize to the 8 unseen cities, I replaced city names with continuous spatial geometry—haversine distance, circuity ratio, coordinate deltas, midpoints, and bearing—alongside nonlinear distance transforms and quarter-end countdown features.
>
> **[Slide/View 3 — Validation Strategy & Model Comparison (`src/validation.py`)]**
> Because the test period is November–December, random splitting would leak future market regimes. Instead, I used a 3-fold expanding-window chronological split inside January–October—validating on July–August, August–September, and September–October—plus an unseen-city spatial holdout.
>
> **[Slide/View 4 — Selected Model & Results (`src/models.py`)]**
> Across 13 benchmarked models, standalone tree models underpredicted future months because trees cannot extrapolate monotonic time drift past the training boundary. My selected model is a two-stage **Hybrid Huber + LightGBM** predicting rate-per-mile: Stage 1 fits a `HuberRegressor` on clean loads with `days_since_start` to extrapolate the linear trend safely, and Stage 2 fits an L1-loss LightGBM on the residuals without `days_since_start`. After tuning, it achieved a 3-fold chronological MAE of 86.90 dollars across all loads—and 33.94 dollars, R-squared 0.9987, on clean loads—with unseen-city clean MAE of 38.12 dollars.
>
> **[Slide/View 5 — Final Output & `score.py`]**
> Finally, running `predict.py` and the unmodified `score.py` validated all 12,000 validation rows and 31 December rows, generating `candidate_december.png`, which cleanly captures the weekly cycle and late-December quarter-end ramp. Thank you!
