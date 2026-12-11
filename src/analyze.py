"""Post-selection diagnostics. These results never alter the selected model."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.train import ROOT, metrics


def lane_baseline(fit, test):
    rpm = fit.assign(rpm=fit.posted_rate / fit.distance)
    medians = rpm.groupby(["pickup", "delivery", "equipment"]).rpm.median()
    equipment = rpm.groupby("equipment").rpm.median()
    lookup = pd.MultiIndex.from_frame(test[["pickup", "delivery", "equipment"]])
    values = pd.Series(medians.reindex(lookup).to_numpy(), index=test.index)
    values = values.fillna(test.equipment.map(equipment)).fillna(
        float(rpm.rpm.median())
    )
    return values.to_numpy() * test.distance.to_numpy()


def main():
    train = pd.read_csv(ROOT / "data/train-test.csv")
    validation = pd.read_csv(ROOT / "data/validation.csv")
    audit = pd.read_csv(ROOT / "artifacts/october_predictions.csv")
    rows = []
    for fold, start, end in [
        ("selection_1", "2025-06-01", "2025-08-01"),
        ("selection_2", "2025-08-01", "2025-10-01"),
        ("october_audit", "2025-10-01", "2025-11-01"),
    ]:
        fit, test = (
            train[train.date < start],
            train[(train.date >= start) & (train.date < end)],
        )
        rows.append(
            {
                "fold": fold,
                "model": "lane_equipment_median (post-selection benchmark)",
                **metrics(test.posted_rate.to_numpy(), lane_baseline(fit, test)),
            }
        )
    pd.DataFrame(rows).to_csv(ROOT / "artifacts/lane_benchmark.csv", index=False)
    model = joblib.load(ROOT / "artifacts/model.joblib")["models"][0]
    if model.kind == "catboost":
        importance = pd.Series(
            model.estimator.feature_importances_, index=model.columns
        ).sort_values(ascending=False)
        importance.rename("importance").to_csv(
            ROOT / "artifacts/feature_importance.csv"
        )
        fig, ax = plt.subplots(figsize=(7, 3.6), constrained_layout=True)
        importance.head(9).sort_values().plot.barh(ax=ax, color="#19776d")
        ax.set_xlabel("CatBoost prediction-value-change importance (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
        fig.savefig(ROOT / "artifacts/feature_importance.png", dpi=170)
    audit["absolute_error"] = (audit.posted_rate - audit.predicted_rate).abs()
    audit["ape"] = (audit.posted_rate / audit.predicted_rate - 1).abs()
    daily = audit.groupby("date").absolute_error.agg(["sum", "count"])
    rng = np.random.default_rng(2026)
    indices = rng.integers(0, len(daily), size=(3000, len(daily)))
    resamples = daily["sum"].to_numpy()[indices].sum(axis=1) / daily[
        "count"
    ].to_numpy()[indices].sum(axis=1)
    interval = np.quantile(resamples, [0.025, 0.975])
    ratio = audit.posted_rate / audit.predicted_rate
    diagnostics = {
        "october_mae_day_bootstrap_95pct": [float(v) for v in interval],
        "bootstrap_replicates": 3000,
        "october_days": len(daily),
        "october_large_residual_rows": int(((ratio < 0.5) | (ratio > 2)).sum()),
        "october_median_absolute_error": float(audit.absolute_error.median()),
        "october_error_p90": float(audit.absolute_error.quantile(0.9)),
        "october_error_p99": float(audit.absolute_error.quantile(0.99)),
        "validation_unseen_city_rows": int(
            (
                ~validation.pickup.isin(train.pickup)
                | ~validation.delivery.isin(train.delivery)
            ).sum()
        ),
        "development_median_rpm": float((train.posted_rate / train.distance).median()),
    }
    (ROOT / "artifacts/diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
