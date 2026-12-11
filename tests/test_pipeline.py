import importlib.util
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.model import FreightModel
from src.train import ROOT, complete_december, validate_input


@pytest.fixture(scope="module")
def labelled():
    return pd.read_csv(ROOT / "data/train-test.csv")


def test_fitted_imputation_never_reads_inference_distribution(labelled):
    model = FreightModel("quote_baseline").fit(labelled.iloc[:1000])
    context = model.weights.copy()
    test = labelled.iloc[1000:1010].copy()
    test["weight"] = np.nan
    prepared = model.prepare(test)
    expected = (
        test.equipment.map(context).fillna(model.default_weight).to_numpy() / 40000
    )
    assert np.allclose(prepared.weight, expected)
    assert prepared.weight_missing.eq(1).all()
    assert model.weights == context


def test_ids_and_targets_do_not_enter_design(labelled):
    m = FreightModel("quote_baseline").fit(labelled.iloc[:1000])
    a = labelled.iloc[1000:1010].copy()
    before = m.prepare(a)
    a["load_id"] = "not-an-id"
    a["posted_rate"] = 1e9
    pd.testing.assert_frame_equal(before, m.prepare(a))
    assert not {
        "load_id",
        "posted_rate",
        "date",
        "pickup",
        "delivery",
        "market_index",
    } & set(before.columns)


def test_negative_weight_policy_and_unknown_equipment(labelled):
    m = FreightModel("quote_baseline").fit(labelled.iloc[:1000])
    a = labelled.iloc[1000:1002].copy()
    a["weight"] = [-32000, np.nan]
    a["equipment"] = "new-equipment"
    p = m.prepare(a)
    assert p.weight.iloc[0] == 0.8
    assert p.weight.iloc[1] == m.default_weight / 40000


def test_invalid_input_is_rejected(labelled):
    a = labelled.iloc[:2].copy()
    a.loc[0, "distance"] = 0
    with pytest.raises(ValueError):
        validate_input(a, True)
    a = labelled.iloc[:2].copy()
    a.loc[1, "load_id"] = a.loc[0, "load_id"]
    with pytest.raises(ValueError):
        validate_input(a, True)


def test_final_artifact_matches_predictions_and_all_ids():
    final = pd.read_csv(ROOT / "data/validation.csv")
    submitted = pd.read_csv(ROOT / "validation_predictions.csv")
    assert list(submitted.columns) == ["load_id", "predicted_rate"]
    assert len(submitted) == 12000
    assert submitted.load_id.equals(final.load_id)
    saved = joblib.load(ROOT / "artifacts/model.joblib")
    first = final.iloc[:50]
    values = np.exp(
        np.mean([np.log(m.predict(first)) for m in saved["models"]], axis=0)
    )
    assert np.allclose(values, submitted.predicted_rate.iloc[:50], atol=0.0051, rtol=0)
    assert (
        np.isfinite(submitted.predicted_rate).all()
        and submitted.predicted_rate.gt(0).all()
    )


def test_december_recovery_preserves_fixed_inputs(labelled):
    chart = pd.read_csv(ROOT / "data/december-chart-inputs.csv")
    complete, assumptions = complete_december(chart, labelled, pd.DataFrame())
    assert complete.quote_signal.nunique() == 1
    assert assumptions["reference_rows"] == 21
    assert (
        complete[["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]]
        .notna()
        .all()
        .all()
    )
    pd.testing.assert_frame_equal(chart, complete[chart.columns])


def test_official_scorer_accepts_both_outputs():
    spec = importlib.util.spec_from_file_location(
        "official_scorer", Path(ROOT / "evaluation/score.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_predictions(pd.read_csv(ROOT / "validation_predictions.csv"))
    module.validate_december(pd.read_csv(ROOT / "december_predictions.csv"))


def test_chronological_boundaries_and_locked_selection():
    results = pd.read_csv(ROOT / "artifacts/metrics.csv")
    assert (results.train_end < results.test_start).all()
    selection = (
        results[results.fold.str.startswith("selection")].groupby("model").mae.mean()
    )
    assert joblib.load(ROOT / "artifacts/model.joblib")["winner"] == selection.idxmin()
