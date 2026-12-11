"""python -m src.train. Selection folds precede an untouched October audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

from src.model import FreightModel

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, p) -> dict:
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(root_mean_squared_error(y, p)),
        "mape_pct": float(mean_absolute_percentage_error(y, p) * 100),
        "bias_pct": float(np.mean((p - y) / y) * 100),
    }


def validate_input(frame: pd.DataFrame, labelled: bool) -> None:
    if frame.load_id.isna().any() or frame.load_id.duplicated().any():
        raise ValueError("Load IDs must be present and unique")
    columns = [
        "distance",
        "quote_signal",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
    ]
    if labelled:
        columns += ["posted_rate"]
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError("Required numeric inputs must be finite")
    if (frame.distance <= 0).any() or (labelled and (frame.posted_rate <= 0).any()):
        raise ValueError("Distances and labelled rates must be positive")
    pd.to_datetime(frame.date, errors="raise")


def complete_december(chart, train, validation):
    # The official chart lacks four coordinates and two market signals. Recover
    # coordinates from labelled data, then use training-only lane/equipment medians.
    # Do not borrow November/December outcomes or assume their daily mean quote
    # describes this fixed lane. This is a conditional scenario, not a market forecast.
    cities = (
        pd.concat(
            [
                train[["pickup", "pickup_lat", "pickup_lon"]].rename(
                    columns={"pickup": "city", "pickup_lat": "lat", "pickup_lon": "lon"}
                ),
                train[["delivery", "delivery_lat", "delivery_lon"]].rename(
                    columns={
                        "delivery": "city",
                        "delivery_lat": "lat",
                        "delivery_lon": "lon",
                    }
                ),
            ]
        )
        .groupby("city")[["lat", "lon"]]
        .median()
    )
    result = chart.copy()
    for side in ["pickup", "delivery"]:
        result[side + "_lat"] = result[side].map(cities.lat)
        result[side + "_lon"] = result[side].map(cities.lon)
    lane = train[
        (train.pickup == chart.pickup.iloc[0])
        & (train.delivery == chart.delivery.iloc[0])
        & (train.equipment == chart.equipment.iloc[0])
    ]
    reference = (
        lane if len(lane) >= 5 else train[train.equipment == chart.equipment.iloc[0]]
    )
    for column in ["quote_signal", "market_index"]:
        result[column] = float(reference[column].median())
    return result, {
        "reference_rows": len(reference),
        "reference": "training lane/equipment median"
        if len(lane) >= 5
        else "training equipment median",
        "quote_signal": float(result.quote_signal.iloc[0]),
        "market_index": float(result.market_index.iloc[0]),
    }


def main():
    out = ROOT / "artifacts"
    out.mkdir(exist_ok=True)
    train = pd.read_csv(ROOT / "data/train-test.csv")
    final = pd.read_csv(ROOT / "data/validation.csv")
    validate_input(train, True)
    validate_input(final, False)
    train = train.sort_values(["date", "load_id"]).reset_index(drop=True)
    diagnostics = {
        "development_rows": len(train),
        "prediction_rows": len(final),
        "development_dates": [train.date.min(), train.date.max()],
        "prediction_dates": [final.date.min(), final.date.max()],
        "negative_weights_train": int((train.weight < 0).sum()),
        "missing_weights_train": int(train.weight.isna().sum()),
        "missing_market_train": int(train.market_index.isna().sum()),
        "negative_weights_validation": int((final.weight < 0).sum()),
        "missing_weights_validation": int(final.weight.isna().sum()),
        "missing_market_validation": int(final.market_index.isna().sum()),
        "unseen_cities": sorted(
            (set(final.pickup) | set(final.delivery))
            - (set(train.pickup) | set(train.delivery))
        ),
        "duplicate_feature_rows": int(
            train.drop(columns=["load_id", "posted_rate"]).duplicated().sum()
        ),
        "input_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "data").glob("*.csv")
        },
    }
    (out / "data_audit.json").write_text(json.dumps(diagnostics, indent=2))
    configurations = {
        "quote_baseline": ("quote_baseline", False),
        "robust_spline": ("robust_spline", False),
        "spline_market": ("robust_spline", True),
        "catboost": ("catboost", False),
        "catboost_market": ("catboost", True),
    }
    folds = [
        ("selection_1", "2025-06-01", "2025-08-01"),
        ("selection_2", "2025-08-01", "2025-10-01"),
    ]
    rows, saved_predictions = [], []
    for fold, start, end in folds:
        fit, test = (
            train[train.date < start],
            train[(train.date >= start) & (train.date < end)],
        )
        predictions = {}
        for name, (kind, market) in configurations.items():
            model = FreightModel(kind, market).fit(fit)
            predictions[name] = model.predict(test)
        predictions["blend"] = np.sqrt(
            predictions["robust_spline"] * predictions["catboost"]
        )
        for name, p in predictions.items():
            row = {
                "fold": fold,
                "model": name,
                "train_rows": len(fit),
                "test_rows": len(test),
                "train_end": fit.date.max(),
                "test_start": start,
                "test_end_exclusive": end,
                **metrics(test.posted_rate.to_numpy(), p),
            }
            rows.append(row)
            print(row, flush=True)
    results = pd.DataFrame(rows)
    # Fix the winner using selection folds only, then run October once.
    scores = results.groupby("model").mae.mean().sort_values()
    winner = scores.index[0]
    print("LOCKED WINNER", winner, scores.to_dict(), flush=True)
    audit_fit, audit = (
        train[train.date < "2025-10-01"],
        train[train.date >= "2025-10-01"],
    )
    names = list(dict.fromkeys(["quote_baseline", winner]))
    audit_models = {}
    for name in names:
        if name == "blend":
            audit_models[name] = [
                FreightModel("robust_spline").fit(audit_fit),
                FreightModel("catboost").fit(audit_fit),
            ]
            p = np.sqrt(
                audit_models[name][0].predict(audit)
                * audit_models[name][1].predict(audit)
            )
        else:
            kind, market = configurations[name]
            audit_models[name] = FreightModel(kind, market).fit(audit_fit)
            p = audit_models[name].predict(audit)
        rows.append(
            {
                "fold": "october_audit",
                "model": name,
                "train_rows": len(audit_fit),
                "test_rows": len(audit),
                "train_end": audit_fit.date.max(),
                "test_start": "2025-10-01",
                "test_end_exclusive": "2025-11-01",
                **metrics(audit.posted_rate.to_numpy(), p),
            }
        )
        if name == winner:
            audit_predictions = audit[
                ["load_id", "distance", "equipment", "date", "posted_rate"]
            ].copy()
            audit_predictions["predicted_rate"] = p
            audit_predictions.to_csv(out / "october_predictions.csv", index=False)
            for label, mask in [
                ("short_haul", audit.distance < 500),
                ("long_haul", audit.distance >= 1500),
                (
                    "unseen_lane",
                    ~pd.MultiIndex.from_frame(audit[["pickup", "delivery"]]).isin(
                        pd.MultiIndex.from_frame(audit_fit[["pickup", "delivery"]])
                    ),
                ),
                *[(e, audit.equipment == e) for e in sorted(audit.equipment.unique())],
            ]:
                saved_predictions.append(
                    {
                        "slice": label,
                        "n": int(np.sum(mask)),
                        **metrics(audit.posted_rate.to_numpy()[mask], p[mask]),
                    }
                )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(saved_predictions).to_csv(out / "audit_slices.csv", index=False)
    models = (
        [FreightModel("robust_spline"), FreightModel("catboost")]
        if winner == "blend"
        else [FreightModel(*configurations[winner])]
    )
    for m in models:
        m.fit(train)

    def predict(frame):
        return np.exp(np.mean([np.log(m.predict(frame)) for m in models], axis=0))

    template = pd.read_csv(ROOT / "data/validation-predictions-template.csv")
    predictions = pd.DataFrame(
        {"load_id": final.load_id, "predicted_rate": predict(final)}
    )
    template = template[["load_id"]].merge(
        predictions, on="load_id", validate="one_to_one", how="left"
    )
    template.to_csv(
        ROOT / "validation_predictions.csv", index=False, float_format="%.2f"
    )
    chart = pd.read_csv(ROOT / "data/december-chart-inputs.csv")
    augmented, assumptions = complete_december(chart, train, final)
    chart["predicted_rate"] = predict(augmented)
    chart.to_csv(ROOT / "december_predictions.csv", index=False, float_format="%.2f")
    joblib.dump(
        {"models": models, "winner": winner, "columns": list(final.columns)},
        out / "model.joblib",
    )
    summary = {
        "selected_model": winner,
        "selection_rule": "lowest mean all-row dollar MAE on the two selection folds; October excluded",
        "selection_mae": scores.to_dict(),
        "december_assumptions": assumptions,
        "december_min": float(chart.predicted_rate.min()),
        "december_max": float(chart.predicted_rate.max()),
        "validation_min": float(template.predicted_rate.min()),
        "validation_max": float(template.predicted_rate.max()),
        "seed": 2026,
        "label_policy": "all positive finite labelled rows retained; robust losses downweight extreme residuals",
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
    monthly = (
        train.assign(month=train.date.str[:7], rpm=train.posted_rate / train.distance)
        .groupby("month")[["rpm", "quote_signal", "market_index"]]
        .median()
    )
    monthly[["rpm", "quote_signal"]].plot(
        ax=axes[0],
        color=["#0f766e", "#e78b35"],
        title="Monthly medians: rate per mile and quote",
    )
    monthly.market_index.plot(
        ax=axes[1], color="#4358ab", title="Market index changes regime"
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "data_overview.png", dpi=170)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
