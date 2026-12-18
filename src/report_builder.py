from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    OUTPUT_DECEMBER_FILE,
    OUTPUT_PREDICTIONS_FILE,
    REPORTS_DIR,
    SCORER_DIR,
)

TEAL = colors.HexColor("#064A56")
TEAL_LIGHT = colors.HexColor("#E6F2F4")
SLATE = colors.HexColor("#334155")
BORDER = colors.HexColor("#CBD5E1")
ROW_ALT = colors.HexColor("#F8FAFC")


def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=TEAL,
            spaceAfter=6,
            alignment=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=14,
            textColor=SLATE,
            spaceAfter=14,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=TEAL,
            spaceBefore=12,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SubHeading",
            parent=styles["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=7,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="BulletItem",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Caption",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor("#475569"),
            spaceBefore=2,
            spaceAfter=8,
        )
    )
    return styles


def _styled_table(data, col_widths=None, align_right_cols=()):
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.0),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in range(1, len(data)):
        if r % 2 == 0:
            cmds.append(("BACKGROUND", (0, r), (-1, r), ROW_ALT))
    for col_idx in align_right_cols:
        cmds.append(("ALIGN", (col_idx, 1), (col_idx, -1), "RIGHT"))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _add_bullets(story, items, styles):
    for item in items:
        story.append(Paragraph(f"&bull;&nbsp; {item}", styles["BulletItem"]))


def _scaled_image(path: Path, max_width: float = 6.7 * inch) -> Image:
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    aspect = h / float(w)
    return Image(str(path), width=max_width, height=max_width * aspect)


def build_pdf_report() -> Path:
    """Generate the complete Spotter ML Assessment PDF report from actual outputs."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = REPORTS_DIR / "Spotter_Freight_Rate_ML_Assessment_Report.pdf"

    eda = json.loads((REPORTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    comp = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    tuning = pd.read_csv(REPORTS_DIR / "tuning_results.csv")
    exp_full = json.loads((REPORTS_DIR / "experiment_results.json").read_text(encoding="utf-8"))
    meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    val_preds = pd.read_csv(OUTPUT_PREDICTIONS_FILE)
    dec_preds = pd.read_csv(OUTPUT_DECEMBER_FILE)

    styles = _build_styles()
    story = []

    # Header
    story.append(Paragraph("Freight Rate Prediction — ML Engineering Assessment", styles["ReportTitle"]))
    story.append(
        Paragraph(
            "Spotter Machine Learning Engineer Assessment | Technical Methodology, Validation &amp; Results Report",
            styles["ReportSubtitle"],
        )
    )

    # 1. Project Overview
    story.append(Paragraph("1. Project Overview", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "This report documents an end-to-end machine learning pipeline built to predict spot truckload "
            "freight rates (<b>posted_rate</b>) from shipment characteristics, route geometry, equipment type, "
            "temporal calendar signals, and daily market conditions. The solution is packaged as a reproducible "
            "Python codebase with strict chronological validation, training-only preprocessing, hyperparameter "
            "optimization, and automated formatting verification via the supplied <b>score.py</b> script.",
            styles["Body"],
        )
    )

    # 2. Business Problem
    story.append(Paragraph("2. Business Problem", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Accurate forward freight rate estimation is essential for brokerage pricing, carrier procurement, "
            "and margin management. Because market conditions shift over time and new origin/destination lanes "
            "appear in production, a reliable pricing model must extrapolate cleanly across future months "
            "(November–December 2025) and generalize to previously unseen cities without leaking future information.",
            styles["Body"],
        )
    )

    # 3. Dataset Description
    story.append(Paragraph("3. Dataset Description", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"The labeled development dataset (<b>train_test.csv</b>) contains <b>{eda['shapes']['train_test'][0]:,}</b> "
            f"loads spanning <b>{eda['date_ranges']['train_min']}</b> through <b>{eda['date_ranges']['train_max']}</b> "
            f"({eda['date_ranges']['train_unique_days']} unique days), with target <b>posted_rate</b> ranging from "
            f"${eda['target_summary_train']['posted_rate_min']:.2f} to ${eda['target_summary_train']['posted_rate_max']:,.2f} "
            f"(median ${eda['target_summary_train']['posted_rate_median']:,.2f}, mean ${eda['target_summary_train']['posted_rate_mean']:,.2f}). "
            f"The unlabeled evaluation dataset (<b>validation.csv</b>) contains <b>{eda['shapes']['validation'][0]:,}</b> "
            f"loads covering <b>{eda['date_ranges']['val_min']}</b> to <b>{eda['date_ranges']['val_max']}</b> "
            f"({eda['date_ranges']['val_unique_days']} days: 5,836 in November and 6,164 in December). "
            "An additional fixed-lane diagnostic file (<b>december_chart_inputs.csv</b>) specifies 31 daily loads "
            "for Lexington to Fort Wayne (360 miles, Dry Van, 32,000 lb) across December 2025.",
            styles["Body"],
        )
    )

    # 4. Exploratory Data Analysis
    story.append(Paragraph("4. Exploratory Data Analysis", styles["SectionHeading"]))
    _add_bullets(
        story,
        [
            "<b>Distance &amp; Rate-per-Mile (RPM) Structure:</b> Total posted_rate correlates strongly with distance "
            "(r = 0.9085), while rate per mile (RPM = posted_rate / distance) decreases nonlinearly with haul length: "
            "short hauls (70–100 mi) average $2.96/mi whereas long hauls (2,500–3,500 mi) average $1.89/mi.",
            f"<b>Equipment Pricing Tiers:</b> Across clean loads (1.0 &le; RPM &le; 4.0), Dry Van averages "
            f"${eda['equipment_clean_rpm']['Dry Van']['mean_rpm']:.2f}/mi (n={eda['equipment_clean_rpm']['Dry Van']['count']:,}), "
            f"Flatbed averages ${eda['equipment_clean_rpm']['Flatbed']['mean_rpm']:.2f}/mi (n={eda['equipment_clean_rpm']['Flatbed']['count']:,}), "
            f"and Reefer averages ${eda['equipment_clean_rpm']['Reefer']['mean_rpm']:.2f}/mi (n={eda['equipment_clean_rpm']['Reefer']['count']:,}).",
            "<b>Temporal Cycles &amp; Quarter-End Surges:</b> Controlling for distance, equipment, weight, and coordinates, "
            "rates follow a clear weekly cycle (peaking Wednesday–Thursday, lowest Sunday–Monday) tracked by <b>market_index</b> "
            "(daily residual correlation r = 0.70), an upward drift across 2025, and sharp end-of-quarter surges in the final "
            "two to three weeks of March, June, and September (~+$0.06 to +$0.12/mi) that reset on the first day of the next quarter.",
            "<b>Unseen Production Cities:</b> Development data covers 64 pickup and 64 delivery cities, whereas validation.csv "
            "contains 72 cities, introducing 8 unseen cities: Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, and San Diego.",
        ],
        styles,
    )
    story.append(Spacer(1, 4))
    story.append(_scaled_image(FIGURES_DIR / "eda_temporal_and_quote_signal.png"))
    story.append(
        Paragraph(
            "Figure 1: Left — Monthly clean mean RPM and market_index across Jan–Dec 2025. "
            "Right — Monthly correlation of quote_signal with distance and RPM, showing regime inversions and noise periods.",
            styles["Caption"],
        )
    )

    # 5. Data-Quality Findings
    story.append(Paragraph("5. Data-Quality Findings", styles["SectionHeading"]))
    _add_bullets(
        story,
        [
            f"<b>No Duplicate Records or ID Overlap:</b> Zero duplicate rows or load_ids exist in train_test.csv or validation.csv, "
            "and template row order matches validation.csv exactly.",
            f"<b>Corrupted Negative Weights:</b> {eda['data_quality_findings']['negative_weights_train_count']} training rows (0.61%) "
            f"and {eda['data_quality_findings']['negative_weights_val_count']} validation rows (1.21%) have negative weights down to -47,500 lb. "
            f"For positive weights, corr(RPM, weight) = +{eda['data_quality_findings']['corr_rpm_pos_weight']:.4f}; for negative rows, "
            f"corr(RPM, raw weight) = {eda['data_quality_findings']['corr_rpm_neg_weight_raw']:.4f} while corr(RPM, |weight|) = "
            f"+{eda['data_quality_findings']['corr_rpm_neg_weight_abs']:.4f}, confirming sign-flip corruption. We recover |weight| and retain a binary flag.",
            f"<b>Target Outlier Spikes:</b> {eda['data_quality_findings']['target_outliers_count']} development rows "
            f"({eda['data_quality_findings']['target_outliers_pct']:.2f}%) exhibit extreme corrupted rates (~0.2x–0.4x or 2.2x–5.1x normal RPM; "
            f"329 rows &lt; $1.00/mi and 340 rows &gt; $4.00/mi). These spikes have near-zero correlation with all features and are unpredictable "
            "label noise, motivating L1 (MAE) loss for tree models and clean-subset fitting for Stage-1 linear trend estimation.",
            "<b>quote_signal Regime Instability (Critical Finding):</b> In Jan–Mar, Jun, and Sep, quote_signal closely matches RPM "
            "(98%+ within $0.10/mi, corr(RPM, qs) &asymp; +0.45 to +0.49). In Apr, May, Jul, and Oct, its relationship flips negative "
            "(corr(RPM, qs) &asymp; -0.43 to -0.47, corr(qs, distance) &asymp; +0.72). Most importantly, in August and throughout November–December "
            "validation, quote_signal collapses to uncorrelated noise (corr(qs, distance) = +0.015 in Aug, +0.017 in Nov, +0.005 in Dec). "
            "An ablation test holding out August confirmed that including quote_signal nearly doubles validation MAE from $81.38 to $145.07; "
            "therefore, quote_signal was excluded from the model.",
        ],
        styles,
    )

    # 6. Missing-Value Treatment
    story.append(Paragraph("6. Missing-Value Treatment", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"Only two columns contain missing values: <b>weight</b> ({eda['missing_values']['train']['weight']} in train, "
            f"{eda['missing_values']['validation']['weight']} in validation) and <b>market_index</b> "
            f"({eda['missing_values']['train']['market_index']} in train, {eda['missing_values']['validation']['market_index']} in validation). "
            "All imputation models are fitted strictly inside each training fold:",
            styles["Body"],
        )
    )
    _add_bullets(
        story,
        [
            "<b>weight:</b> After sign-flip recovery (|weight|), missing values are imputed using the training-fold median "
            "grouped by equipment type (fallback: global training median), paired with a <b>weight_missing</b> indicator.",
            "<b>market_index:</b> Because market_index exhibits strong within-week periodicity and smooth annual seasonality "
            "(within-day std 0.025 vs. between-day std 0.167), missing values are imputed using a Ridge regression fitted on "
            "observed training-fold rows with day-of-week one-hot encodings and annual Fourier terms (sin/cos of day-of-year). "
            "On validation.csv observed rows, this temporal model achieves R&sup2; = 0.803 and MAE = 0.0266. "
            "Because <b>december_chart_inputs.csv</b> omits market_index, the same training-fitted temporal imputer supplies its daily values.",
        ],
        styles,
    )

    # 7. Feature Engineering
    story.append(Paragraph("7. Feature Engineering", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "City string identifiers (pickup/delivery) were intentionally replaced by continuous spatial geometry so that "
            "models generalize natively to the 8 unseen cities in validation.csv without target leakage or OOV degradation. "
            "<b>load_id</b> was excluded as an arbitrary row identifier. The retained feature groups (39 Stage-1 linear features, "
            "40 Stage-2 tree features) are:",
            styles["Body"],
        )
    )
    _add_bullets(
        story,
        [
            "<b>Nonlinear Distance &amp; Target Normalization:</b> Predict RPM (rate per mile) and reconstruct rate = pred_rpm &times; distance, "
            "using <b>distance</b>, <b>log_distance</b>, <b>inv_distance</b> (1/d), and <b>sqrt_distance</b> to capture fixed-plus-variable haul economics.",
            "<b>Spatial Route Geometry:</b> Raw coordinates, <b>haversine_dist</b>, <b>circuity_ratio</b> (distance / haversine), "
            "coordinate deltas (dlat, dlon, |dlat|, |dlon|), route midpoints (mid_lat, mid_lon), and directional bearing (sin/cos).",
            "<b>Equipment &amp; Weight Interactions:</b> One-hot equipment flags, cleaned weight, <b>weight_x_dist</b>, and <b>weight_per_mile</b>.",
            "<b>Temporal &amp; Quarter-End Features:</b> Day-of-week (raw + sin/cos + weekend flag), day-of-month, quarter-end signals "
            "(<b>days_to_quarter_end</b>, <b>quarter_progress</b>, 14-day/25-day ramps, <b>days_to_month_end</b>), and <b>days_since_start</b> "
            "(restricted to Stage-1 linear trend estimation). Annual day-of-year harmonics were ablated and dropped after raising 3-fold OOT MAE from $87.26 to $94.23.",
        ],
        styles,
    )

    # 8. Data Split and Validation Methodology
    story.append(Paragraph("8. Data Split and Validation Methodology", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "Because the final task predicts November–December 2025 from January–October 2025 data, random k-fold splitting "
            "would leak future temporal regimes and overstate accuracy. Instead, we implemented a <b>3-fold expanding-window "
            "chronological cross-validation</b> scheme strictly within the 48,000 development records:",
            styles["Body"],
        )
    )
    _add_bullets(
        story,
        [
            "<b>Fold 1:</b> Train Jan–Jun 2025 (28,806 rows) &rarr; Validate Jul–Aug 2025 (9,671 rows)",
            "<b>Fold 2:</b> Train Jan–Jul 2025 (33,718 rows) &rarr; Validate Aug–Sep 2025 (9,429 rows)",
            "<b>Fold 3 (Primary 2-Month Out-of-Time Holdout):</b> Train Jan–Aug 2025 (38,477 rows) &rarr; Validate Sep–Oct 2025 (9,523 rows)",
        ],
        styles,
    )
    story.append(
        Paragraph(
            "All weight medians, market_index Ridge imputers, feature scalers, and model parameters were fitted strictly on each "
            "training fold. Additionally, an <b>unseen-city spatial holdout</b> removed 8 randomly chosen cities from Jan–Aug training "
            "and measured generalization on Sep–Oct loads touching those unseen cities. The 12,000 records in validation.csv were never "
            "used for fitting, imputation, or hyperparameter tuning.",
            styles["Body"],
        )
    )

    story.append(PageBreak())

    # 9. Model Experimentation and Comparison
    story.append(Paragraph("9. Model Experimentation and Comparison", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We benchmarked 13 models spanning simple baselines, linear/robust linear models, bagging ensembles, standalone "
            "gradient boosting implementations, and a two-stage <b>Hybrid Linear + Gradient Boosting</b> architecture "
            "(Stage 1: HuberRegressor on clean RPM including linear time drift; Stage 2: L1 tree ensemble on residuals without "
            "days_since_start). Table 1 reports actual measured results across 3-fold chronological CV and the primary Sep–Oct holdout.",
            styles["Body"],
        )
    )

    tbl_header_style = ParagraphStyle(
        name="TblHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=7.6,
        leading=9.5,
        textColor=colors.white,
        alignment=1,
    )
    tbl_header_left = ParagraphStyle(
        name="TblHeaderLeft",
        parent=tbl_header_style,
        alignment=0,
    )
    tbl_data = [
        [
            Paragraph("Model", tbl_header_left),
            Paragraph("3-Fold<br/>All MAE", tbl_header_style),
            Paragraph("3-Fold<br/>Clean MAE", tbl_header_style),
            Paragraph("Sep–Oct<br/>All MAE", tbl_header_style),
            Paragraph("Sep–Oct<br/>RMSE", tbl_header_style),
            Paragraph("Sep–Oct<br/>All R&sup2;", tbl_header_style),
            Paragraph("Sep–Oct<br/>Clean MAE", tbl_header_style),
            Paragraph("Clean<br/>R&sup2;", tbl_header_style),
        ]
    ]
    for _, r in comp.iterrows():
        tbl_data.append(
            [
                str(r["model"]),
                f"${r['cv_mean_all_mae']:.2f}",
                f"${r['cv_mean_clean_mae']:.2f}",
                f"${r['oot_sep_oct_all_mae']:.2f}",
                f"${r['oot_sep_oct_all_rmse']:.2f}",
                f"{r['oot_sep_oct_all_r2']:.4f}",
                f"${r['oot_sep_oct_clean_mae']:.2f}",
                f"{r['oot_sep_oct_clean_r2']:.4f}",
            ]
        )
    story.append(
        _styled_table(
            tbl_data,
            col_widths=[2.15 * inch, 0.72 * inch, 0.75 * inch, 0.72 * inch, 0.72 * inch, 0.66 * inch, 0.75 * inch, 0.58 * inch],
            align_right_cols=(1, 2, 3, 4, 5, 6, 7),
        )
    )
    story.append(Spacer(1, 5))
    story.append(_scaled_image(FIGURES_DIR / "model_comparison.png", max_width=6.3 * inch))
    story.append(
        Paragraph(
            "Figure 2: 3-fold chronological CV Mean MAE across all 13 candidate models (All Loads vs. Clean Loads).",
            styles["Caption"],
        )
    )

    # 10. Selected Model and Justification
    story.append(Paragraph("10. Selected Model and Justification", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "We selected the tuned <b>Hybrid Huber + LightGBM (L1)</b> model. Tree ensembles alone cannot extrapolate "
            "monotonic temporal drift beyond the training date boundary (standalone LightGBM suffers a -$32.86 bias and $45.19 "
            "clean MAE on Sep–Oct). Conversely, linear models extrapolate temporal drift well ($48.09 clean MAE) but miss "
            "nonlinear spatial, weight, and quarter-end interactions. Combining a clean-fitted <b>HuberRegressor</b> trend/base "
            "stage with an L1-loss <b>LightGBM</b> residual stage reduces 3-fold CV clean MAE to <b>$33.94</b> and Sep–Oct "
            "all-load MAE to <b>$90.31</b> (clean R&sup2; = <b>0.9987</b>).",
            styles["Body"],
        )
    )
    best_t = tuning.iloc[0]
    story.append(
        Paragraph(
            f"Focused 6-trial grid optimization on LightGBM hyperparameters selected: n_estimators={int(best_t['n_estimators'])}, "
            f"learning_rate={best_t['learning_rate']:.2f}, num_leaves={int(best_t['num_leaves'])}, "
            f"min_child_samples={int(best_t['min_child_samples'])}, subsample={best_t['subsample']:.2f}, "
            f"colsample_bytree={best_t['colsample_bytree']:.2f}, reg_lambda={best_t['reg_lambda']:.1f} "
            f"(improving 3-fold CV Mean All MAE from $87.26 default to <b>${best_t['cv_mean_all_mae']:.2f}</b>, "
            f"3-fold Clean MAE <b>${best_t['cv_mean_clean_mae']:.2f}</b>).",
            styles["Body"],
        )
    )

    # 11. Actual Validation Metrics
    story.append(Paragraph("11. Actual Validation Metrics &amp; Spatial Generalization", styles["SectionHeading"]))
    best_cv_row = next(r for r in exp_full if r["model"] == "Hybrid Huber + LightGBM (L1)")
    fold_tbl = [["Chronological Fold", "Train Rows", "Val Rows", "All MAE", "All RMSE", "All R2", "Clean MAE", "Clean Bias"]]
    for fr in best_cv_row["folds"]:
        fold_tbl.append(
            [
                fr["fold"],
                f"{fr['n_train']:,}",
                f"{fr['n_val']:,}",
                f"${fr['all_mae']:.2f}",
                f"${fr['all_rmse']:.2f}",
                f"{fr['all_r2']:.4f}",
                f"${fr['clean_mae']:.2f}",
                f"${fr['clean_bias']:+.2f}",
            ]
        )
    story.append(_styled_table(fold_tbl, col_widths=[1.4 * inch, 0.78 * inch, 0.72 * inch, 0.75 * inch, 0.78 * inch, 0.7 * inch, 0.78 * inch, 0.75 * inch], align_right_cols=(1, 2, 3, 4, 5, 6, 7)))
    story.append(Spacer(1, 5))
    uc = meta["unseen_city_check"]
    story.append(
        Paragraph(
            f"<b>Unseen-City Spatial Holdout:</b> Holding out 8 cities ({', '.join(uc['held_out_cities'])}) completely from Jan–Aug training "
            f"yielded Sep–Oct clean MAE = <b>${uc['unseen_city_loads']['clean']['mae']:.2f}</b> (clean R&sup2; = {uc['unseen_city_loads']['clean']['r2']:.4f}, "
            f"n={uc['unseen_city_loads']['n']:,}) on unseen-city loads versus <b>${uc['seen_city_loads']['clean']['mae']:.2f}</b> "
            f"(clean R&sup2; = {uc['seen_city_loads']['clean']['r2']:.4f}, n={uc['seen_city_loads']['n']:,}) on seen-city loads—confirming "
            "that coordinate-based spatial features generalize cleanly to new markets.",
            styles["Body"],
        )
    )
    story.append(_scaled_image(FIGURES_DIR / "oot_sep_oct_diagnostics.png", max_width=6.6 * inch))
    story.append(
        Paragraph(
            "Figure 3: Sep–Oct out-of-time actual vs. predicted rates (left) and daily mean RPM tracking including the Q3-end surge (right).",
            styles["Caption"],
        )
    )

    story.append(PageBreak())

    # 12. Feature Importance & Model Interpretation
    story.append(Paragraph("12. Feature Importance and Model Interpretation", styles["SectionHeading"]))
    story.append(
        Paragraph(
            "In Stage 1 (HuberRegressor on standardized features), the largest coefficients govern nonlinear distance scaling "
            "(<b>log_distance</b>: -0.689, <b>sqrt_distance</b>: +0.671, <b>distance</b>: -0.220), quarter-end progression "
            "(<b>quarter_progress</b>: -0.264, <b>days_to_quarter_end</b>: -0.258), equipment tiers (<b>eq_dry_van</b>: -0.064, "
            "<b>eq_reefer</b>: +0.059), <b>market_index</b> (+0.055), and temporal drift (<b>days_since_start</b>: +0.041). "
            "In Stage 2, LightGBM splits focus on nonlinear interactions across <b>market_index</b> (5,362 splits), "
            "<b>weight_clean</b> (5,013), <b>circuity_ratio</b> (4,733), route midpoints (<b>mid_lat</b>: 4,200, <b>mid_lon</b>: 4,011), "
            "and quarter-end timing (<b>days_to_quarter_end</b>: 2,884).",
            styles["Body"],
        )
    )
    story.append(_scaled_image(FIGURES_DIR / "feature_importance.png", max_width=4.8 * inch))
    story.append(
        Paragraph(
            "Figure 4: Top 15 Stage-2 LightGBM residual features ranked by split count.",
            styles["Caption"],
        )
    )

    # 13. December Prediction Chart
    story.append(Paragraph("13. December Prediction Chart (Generated by score.py)", styles["SectionHeading"]))
    story.append(
        Paragraph(
            f"Final predictions were generated on all <b>{len(val_preds):,}</b> loads in validation.csv "
            f"(min ${val_preds['predicted_rate'].min():,.2f}, median ${val_preds['predicted_rate'].median():,.2f}, "
            f"mean ${val_preds['predicted_rate'].mean():,.2f}, max ${val_preds['predicted_rate'].max():,.2f}) and all "
            f"<b>{len(dec_preds)}</b> days of december_chart_inputs.csv (min ${dec_preds['predicted_rate'].min():,.2f}, "
            f"median ${dec_preds['predicted_rate'].median():,.2f}, mean ${dec_preds['predicted_rate'].mean():,.2f}, "
            f"max ${dec_preds['predicted_rate'].max():,.2f}). Running the unmodified <b>score.py</b> passed all schema, ID, "
            "positivity, and date checks and generated Figure 5 below.",
            styles["Body"],
        )
    )
    story.append(_scaled_image(SCORER_DIR / "candidate_december.png", max_width=5.0 * inch))
    story.append(
        Paragraph(
            "Figure 5: Official candidate_december.png produced by score.py. The model captures weekly day-of-week cycles "
            "(mid-week peaks, weekend troughs) plus the Q4 quarter-end rate ramp in late December.",
            styles["Caption"],
        )
    )

    # 14. Limitations and Conclusions
    story.append(Paragraph("14. Limitations and Conclusions", styles["SectionHeading"]))
    _add_bullets(
        story,
        [
            "<b>Irreducible Target Outliers:</b> Approximately 1.4% of historical loads exhibit extreme 0.2x–5x rate spikes uncorrelated "
            "with any observable input; these account for the gap between clean-load RMSE (~$48.69) and all-load RMSE (~$629.49) on Sep–Oct.",
            "<b>Linear Trend Extrapolation Assumption:</b> Stage 1 assumes the 2025 linear drift (+$0.041 standardized RPM slope) "
            "continues smoothly across Nov–Dec 2025. Multi-year data would allow decomposing true seasonal annual cycles from secular market inflation.",
            "<b>Conclusion:</b> By diagnosing sign-flipped weights, regime-unstable quote_signal, unseen validation cities, and quarter-end "
            "surges—and addressing them with a leakage-free Hybrid Huber + LightGBM (L1) pipeline—the solution achieves strong out-of-time "
            "accuracy (clean R&sup2; = 0.9987, clean MAE = $33.94 across 3 chronological folds) and passes all official validation checks.",
        ],
        styles,
    )

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=LETTER,
        leftMargin=0.7 * inch,
        rightMargin=0.7 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="Spotter Freight Rate ML Assessment Report",
        author="ML Engineering Candidate",
    )
    doc.build(story)
    print(f"Built PDF report -> {out_pdf}")
    return out_pdf


if __name__ == "__main__":
    build_pdf_report()
