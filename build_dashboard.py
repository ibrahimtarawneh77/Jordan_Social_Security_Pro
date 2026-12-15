"""Build a single portable, offline browser application with fitted text models."""

import csv
import json
from pathlib import Path

import pandas as pd

from data_generation import LABELS, ROOT
from sentiment import experiment

ASSETS = ROOT / "dashboard"
FIELDS = [
    "record_id",
    "year",
    "sector",
    "governorate",
    "age",
    "monthly_salary_jod",
    "engagement_score",
    "sentiment_label",
    "sentiment_computed",
    "comment_text",
    "timestamp",
]
QUANT = ["age", "monthly_salary_jod", "engagement_score"]


def build(frame: pd.DataFrame, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    models, evaluation, details = experiment()
    with (folder / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    correlations = frame[QUANT].corr(method="pearson", min_periods=3)
    correlations.to_csv(folder / "correlations.csv", encoding="utf-8-sig", float_format="%.8f")
    (folder / "model_scores.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    geo = json.loads((ASSETS / "jordan.geojson").read_text(encoding="utf-8"))
    polygons = {
        f["properties"]["shapeName"]: f["geometry"]["coordinates"][0] for f in geo["features"]
    }
    if not set(frame.governorate).issubset(polygons):
        raise ValueError("Unknown governorate in input. Check spelling against jordan.geojson.")
    raw = frame[FIELDS].copy()
    raw["timestamp"] = pd.to_datetime(raw.timestamp).dt.strftime("%Y-%m-%d %H:%M")
    payload = dict(
        labels=LABELS,
        rows=raw.values.tolist(),
        fields=FIELDS,
        geometry=polygons,
        models=models,
        evaluation=evaluation,
        details=details,
    )
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = (ASSETS / "layout.html").read_text(encoding="utf-8")
    page = page.replace("/* STYLE */", (ASSETS / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/* SCRIPT */", (ASSETS / "main.js").read_text(encoding="utf-8"))
    page = page.replace("/* DATA */", serialized.replace("<", r"\u003c"))
    (folder / "START.html").write_text(page, encoding="utf-8")
    return evaluation, correlations


if __name__ == "__main__":
    build(pd.read_csv(ROOT / "jordan_ss_cleaned.csv", encoding="utf-8-sig"), ROOT)
