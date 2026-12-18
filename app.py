from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request, send_from_directory

from src.config import (
    EQUIPMENT_CATEGORIES,
    MODEL_ARTIFACT_PATH,
    MODEL_METADATA_PATH,
    OUTPUT_DECEMBER_FILE,
    OUTPUT_PREDICTIONS_FILE,
    PROJECT_ROOT,
    REPORTS_DIR,
    SCORER_DIR,
    TRAIN_FILE,
    VALIDATION_FILE,
)
from src.features import haversine_miles

app = Flask(__name__)

# Load trained model & reference data at startup
MODEL = joblib.load(MODEL_ARTIFACT_PATH)
METADATA = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
COMP_DF = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
DEC_DF = pd.read_csv(OUTPUT_DECEMBER_FILE)
VAL_PREDS_DF = pd.read_csv(OUTPUT_PREDICTIONS_FILE)


def _load_city_coords() -> dict[str, tuple[float, float]]:
    coords: dict[str, tuple[float, float]] = dict(MODEL.feature_pipeline_.city_coords_)
    if VALIDATION_FILE.is_file():
        vdf = pd.read_csv(VALIDATION_FILE, usecols=["pickup", "pickup_lat", "pickup_lon", "delivery", "delivery_lat", "delivery_lon"])
        for city, grp in vdf.groupby("pickup"):
            coords.setdefault(str(city), (float(grp["pickup_lat"].iloc[0]), float(grp["pickup_lon"].iloc[0])))
        for city, grp in vdf.groupby("delivery"):
            coords.setdefault(str(city), (float(grp["delivery_lat"].iloc[0]), float(grp["delivery_lon"].iloc[0])))
    return dict(sorted(coords.items()))


CITY_COORDS = _load_city_coords()
CITIES = list(CITY_COORDS.keys())

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Spotter Freight Rate Predictor</title>
  <style>
    :root {
      --teal: #064A56;
      --teal-dark: #04353E;
      --teal-soft: #E6F2F4;
      --bg: #F4F7F8;
      --card: #FFFFFF;
      --text: #0F172A;
      --muted: #475569;
      --border: #CBD5E1;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: var(--teal);
      color: #fff;
      padding: 20px 28px;
      box-shadow: 0 2px 6px rgba(0,0,0,0.08);
    }
    header h1 { margin: 0; font-size: 1.45rem; }
    header p { margin: 4px 0 0; opacity: 0.9; font-size: 0.92rem; }
    main {
      max-width: 1120px;
      margin: 22px auto;
      padding: 0 18px 40px;
      display: grid;
      gap: 20px;
    }
    .grid-2 {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 20px;
    }
    @media (max-width: 860px) { .grid-2 { grid-template-columns: 1fr; } }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .card h2 {
      margin: 0 0 12px;
      font-size: 1.08rem;
      color: var(--teal);
      border-bottom: 1px solid #E2E8F0;
      padding-bottom: 8px;
    }
    .kpis {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
    }
    @media (max-width: 760px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
    .kpi {
      background: var(--teal-soft);
      border-radius: 8px;
      padding: 12px 14px;
    }
    .kpi .label { font-size: 0.78rem; color: var(--muted); }
    .kpi .val { font-size: 1.25rem; font-weight: 700; color: var(--teal-dark); }
    form .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px;
      margin-bottom: 10px;
    }
    label { display: block; font-size: 0.82rem; font-weight: 600; margin-bottom: 4px; color: var(--muted); }
    select, input {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
      font-size: 0.92rem;
    }
    button {
      background: var(--teal);
      color: #fff;
      border: none;
      padding: 10px 16px;
      border-radius: 6px;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
      width: 100%;
      margin-top: 6px;
    }
    button:hover { background: var(--teal-dark); }
    .result-box {
      margin-top: 14px;
      padding: 14px;
      border-radius: 8px;
      background: var(--teal-soft);
      border-left: 4px solid var(--teal);
      display: none;
    }
    .result-box .rate { font-size: 1.6rem; font-weight: 700; color: var(--teal-dark); }
    .result-box .sub { font-size: 0.85rem; color: var(--muted); margin-top: 2px; }
    img.chart { width: 100%; border-radius: 6px; border: 1px solid #E2E8F0; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #E2E8F0; text-align: left; }
    th { background: var(--teal); color: #fff; font-weight: 600; }
    td.num, th.num { text-align: right; }
    tr:nth-child(even) td { background: #F8FAFC; }
  </style>
</head>
<body>
  <header>
    <h1>Spotter Freight Rate Prediction Dashboard</h1>
    <p>Model: {{ model_name }} | Trained on 48,000 Jan–Oct 2025 loads | 12,000 Nov–Dec predictions validated</p>
  </header>

  <main>
    <section class="kpis">
      <div class="kpi"><div class="label">3-Fold CV Clean MAE</div><div class="val">$33.94</div></div>
      <div class="kpi"><div class="label">Sep–Oct OOT Clean R&sup2;</div><div class="val">0.9987</div></div>
      <div class="kpi"><div class="label">3-Fold CV All-Load MAE</div><div class="val">$86.90</div></div>
      <div class="kpi"><div class="label">Validation Loads Predicted</div><div class="val">{{ val_count }}</div></div>
    </section>

    <section class="grid-2">
      <div class="card">
        <h2>Live Freight Rate Calculator</h2>
        <form id="predictForm">
          <div class="row">
            <div>
              <label for="pickup">Pickup City</label>
              <select id="pickup" name="pickup">
                {% for c in cities %}
                  <option value="{{ c }}" {% if c == "Lexington" %}selected{% endif %}>{{ c }}</option>
                {% endfor %}
              </select>
            </div>
            <div>
              <label for="delivery">Delivery City</label>
              <select id="delivery" name="delivery">
                {% for c in cities %}
                  <option value="{{ c }}" {% if c == "Fort Wayne" %}selected{% endif %}>{{ c }}</option>
                {% endfor %}
              </select>
            </div>
          </div>
          <div class="row">
            <div>
              <label for="distance">Road Distance (miles)</label>
              <input id="distance" name="distance" type="number" step="0.1" min="10" value="360" required />
            </div>
            <div>
              <label for="equipment">Equipment Type</label>
              <select id="equipment" name="equipment">
                {% for eq in equipment_list %}
                  <option value="{{ eq }}" {% if eq == "Dry Van" %}selected{% endif %}>{{ eq }}</option>
                {% endfor %}
              </select>
            </div>
          </div>
          <div class="row">
            <div>
              <label for="weight">Load Weight (lb)</label>
              <input id="weight" name="weight" type="number" step="100" min="1000" max="60000" value="32000" required />
            </div>
            <div>
              <label for="date">Pickup Date</label>
              <input id="date" name="date" type="date" value="2025-12-15" required />
            </div>
          </div>
          <div class="row">
            <div>
              <label for="market_index">Market Index (optional, auto-imputed if blank)</label>
              <input id="market_index" name="market_index" type="number" step="0.01" placeholder="Auto (temporal imputer)" />
            </div>
            <div style="display:flex;align-items:flex-end;">
              <button type="submit">Predict Freight Rate</button>
            </div>
          </div>
        </form>
        <div id="resultBox" class="result-box">
          <div class="rate" id="predRate">$0.00</div>
          <div class="sub" id="predSub"></div>
        </div>
      </div>

      <div class="card">
        <h2>December 2025 Fixed-Lane Forecast (score.py)</h2>
        <img class="chart" src="/assets/scorer/candidate_december.png" alt="December 2025 Predicted Load Rate" />
        <p style="font-size:0.84rem;color:var(--muted);margin:8px 0 0;">
          Lexington &rarr; Fort Wayne | 360 mi | Dry Van | 32,000 lb | Min: ${{ "%.2f"|format(dec_min) }} | Mean: ${{ "%.2f"|format(dec_mean) }} | Max: ${{ "%.2f"|format(dec_max) }}
        </p>
      </div>
    </section>

    <section class="grid-2">
      <div class="card">
        <h2>Model Comparison (3-Fold Chronological CV)</h2>
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th class="num">3-Fold All MAE</th>
              <th class="num">3-Fold Clean MAE</th>
              <th class="num">Sep–Oct Clean R&sup2;</th>
            </tr>
          </thead>
          <tbody>
            {% for row in comp_rows %}
            <tr>
              <td>{{ row.model }}</td>
              <td class="num">${{ "%.2f"|format(row.cv_mean_all_mae) }}</td>
              <td class="num">${{ "%.2f"|format(row.cv_mean_clean_mae) }}</td>
              <td class="num">{{ "%.4f"|format(row.oot_sep_oct_clean_r2) }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
      </div>

      <div class="card">
        <h2>Sample Validation Predictions (validation_predictions.csv)</h2>
        <table>
          <thead>
            <tr>
              <th>Load ID</th>
              <th class="num">Predicted Rate</th>
            </tr>
          </thead>
          <tbody>
            {% for row in val_sample %}
            <tr>
              <td>{{ row.load_id }}</td>
              <td class="num">${{ "%.2f"|format(row.predicted_rate) }}</td>
            </tr>
            {% endfor %}
          </tbody>
        </table>
        <p style="font-size:0.84rem;color:var(--muted);margin:10px 0 0;">
          Full 12,000 predictions summary: Min ${{ "%.2f"|format(val_min) }} | Median ${{ "%.2f"|format(val_med) }} | Max ${{ "%.2f"|format(val_max) }}
        </p>
      </div>
    </section>
  </main>

  <script>
    const cityCoords = {{ city_coords_json|safe }};
    function haversineMiles(lat1, lon1, lat2, lon2) {
      const R = 3958.8, toRad = d => d * Math.PI / 180;
      const dLat = toRad(lat2 - lat1), dLon = toRad(lon2 - lon1);
      const a = Math.sin(dLat/2)**2 + Math.cos(toRad(lat1))*Math.cos(toRad(lat2))*Math.sin(dLon/2)**2;
      return 2 * R * Math.asin(Math.sqrt(a));
    }
    function updateEstimatedDistance() {
      const p = document.getElementById("pickup").value;
      const d = document.getElementById("delivery").value;
      if (p === d) {
        document.getElementById("distance").value = 70;
        return;
      }
      if (cityCoords[p] && cityCoords[d]) {
        const hav = haversineMiles(cityCoords[p][0], cityCoords[p][1], cityCoords[d][0], cityCoords[d][1]);
        document.getElementById("distance").value = Math.max(70, Math.round(hav * 1.182 * 10) / 10);
      }
    }
    document.getElementById("pickup").addEventListener("change", updateEstimatedDistance);
    document.getElementById("delivery").addEventListener("change", updateEstimatedDistance);

    document.getElementById("predictForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const payload = {
        pickup: document.getElementById("pickup").value,
        delivery: document.getElementById("delivery").value,
        distance: parseFloat(document.getElementById("distance").value),
        equipment: document.getElementById("equipment").value,
        weight: parseFloat(document.getElementById("weight").value),
        date: document.getElementById("date").value,
        market_index: document.getElementById("market_index").value ? parseFloat(document.getElementById("market_index").value) : null
      };
      const resp = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      const data = await resp.json();
      const box = document.getElementById("resultBox");
      box.style.display = "block";
      if (resp.ok) {
        document.getElementById("predRate").textContent = "$" + data.predicted_rate.toFixed(2);
        document.getElementById("predSub").textContent =
          `Rate per mile: $${data.predicted_rpm.toFixed(3)}/mi | Used market_index: ${data.used_market_index.toFixed(4)}`;
      } else {
        document.getElementById("predRate").textContent = "Error";
        document.getElementById("predSub").textContent = data.error || "Prediction failed";
      }
    });
  </script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        HTML_TEMPLATE,
        model_name=METADATA["selected_model"],
        val_count=f"{len(VAL_PREDS_DF):,}",
        cities=CITIES,
        equipment_list=EQUIPMENT_CATEGORIES,
        city_coords_json=json.dumps(CITY_COORDS),
        dec_min=float(DEC_DF["predicted_rate"].min()),
        dec_mean=float(DEC_DF["predicted_rate"].mean()),
        dec_max=float(DEC_DF["predicted_rate"].max()),
        comp_rows=COMP_DF.head(8).to_dict(orient="records"),
        val_sample=VAL_PREDS_DF.head(10).to_dict(orient="records"),
        val_min=float(VAL_PREDS_DF["predicted_rate"].min()),
        val_med=float(VAL_PREDS_DF["predicted_rate"].median()),
        val_max=float(VAL_PREDS_DF["predicted_rate"].max()),
    )


@app.route("/assets/scorer/<path:filename>")
def scorer_asset(filename: str):
    return send_from_directory(SCORER_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(force=True)
    pickup = str(body.get("pickup", "Lexington"))
    delivery = str(body.get("delivery", "Fort Wayne"))
    if pickup not in CITY_COORDS or delivery not in CITY_COORDS:
        return jsonify({"error": "Unknown pickup or delivery city"}), 400

    p_lat, p_lon = CITY_COORDS[pickup]
    d_lat, d_lon = CITY_COORDS[delivery]
    distance = float(body.get("distance", 360.0))
    equipment = str(body.get("equipment", "Dry Van"))
    weight = float(body.get("weight", 32000.0))
    dt_str = str(body.get("date", date.today().isoformat()))
    mkt_val = body.get("market_index", None)
    market_index = float(mkt_val) if mkt_val is not None else np.nan

    row = pd.DataFrame(
        [
            {
                "pickup": pickup,
                "delivery": delivery,
                "pickup_lat": p_lat,
                "pickup_lon": p_lon,
                "delivery_lat": d_lat,
                "delivery_lon": d_lon,
                "distance": distance,
                "equipment": equipment,
                "weight": weight,
                "date": dt_str,
                "market_index": market_index,
            }
        ]
    )
    pred_rate = float(MODEL.predict(row)[0])
    feat_row = MODEL.feature_pipeline_.transform(row)
    used_mkt = float(feat_row["market_index"].iloc[0])
    return jsonify(
        {
            "predicted_rate": round(pred_rate, 2),
            "predicted_rpm": round(pred_rate / max(distance, 1.0), 4),
            "used_market_index": round(used_mkt, 4),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
