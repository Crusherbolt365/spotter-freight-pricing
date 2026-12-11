"""Fit preprocessing on labelled training rows only; no ID or calendar trend features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

NUMERIC = [
    "log_distance",
    "quote_signal",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "log_air_miles",
    "circuity",
]
CATEGORICAL = ["equipment", "weekday"]


class FreightModel:
    def __init__(self, kind: str = "robust_spline", market: bool = False):
        self.kind, self.market = kind, market

    def prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        x = frame.copy()
        weight = x.weight.abs()
        x["weight_missing"] = weight.isna().astype(float)
        x["weight"] = (
            weight.fillna(x.equipment.map(self.weights)).fillna(self.default_weight)
            / 40000
        )
        x["log_distance"] = np.log(x.distance.clip(lower=1))
        a, b = np.radians(x.pickup_lat), np.radians(x.delivery_lat)
        dlat = b - a
        dlon = np.radians(x.delivery_lon - x.pickup_lon)
        h = np.sin(dlat / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(dlon / 2) ** 2
        air = 3958.7613 * 2 * np.arcsin(np.sqrt(h.clip(0, 1)))
        x["log_air_miles"] = np.log(np.maximum(air, 1))
        x["circuity"] = (x.distance / np.maximum(air, 1)).clip(1, 3)
        x["weekday"] = pd.to_datetime(x.date).dt.dayofweek.astype(str)
        if self.market:
            x["market_index"] = x.market_index.fillna(self.market_median)
        return x[self.columns].reset_index(drop=True)

    def fit(self, frame: pd.DataFrame) -> FreightModel:
        self.weights = frame.weight.abs().groupby(frame.equipment).median().to_dict()
        self.default_weight = float(frame.weight.abs().median())
        self.market_median = float(frame.market_index.median())
        self.columns = (
            NUMERIC
            + ["weight_missing"]
            + CATEGORICAL
            + (["market_index"] if self.market else [])
        )
        x = self.prepare(frame)
        y = np.log(frame.posted_rate.to_numpy() / frame.distance.to_numpy())
        if self.kind == "quote_baseline":
            self.correction = float(np.median(np.exp(y) / frame.quote_signal))
        elif self.kind == "catboost":
            self.estimator = CatBoostRegressor(
                iterations=650,
                depth=6,
                learning_rate=0.055,
                loss_function="MAE",
                l2_leaf_reg=8,
                random_seed=2026,
                thread_count=4,
                verbose=False,
                allow_writing_files=False,
            )
            self.estimator.fit(x, y, cat_features=CATEGORICAL)
        else:
            nums = NUMERIC + (["market_index"] if self.market else [])
            self.transformer = ColumnTransformer(
                [
                    (
                        "smooth",
                        make_pipeline(
                            SplineTransformer(
                                n_knots=6, degree=2, extrapolation="linear"
                            ),
                            StandardScaler(),
                        ),
                        nums,
                    ),
                    (
                        "category",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        CATEGORICAL,
                    ),
                    ("missing", "passthrough", ["weight_missing"]),
                ]
            )
            design = self.transformer.fit_transform(x)
            self.estimator = Ridge(alpha=6)
            sample_weight = np.ones(len(y))
            # Iteratively reweighted ridge: Huber influence limits label corruption.
            # Every row remains in the fit; there is no hand-labelled clean test subset.
            for _ in range(12):
                self.estimator.fit(design, y, sample_weight=sample_weight)
                residual = y - self.estimator.predict(design)
                scale = max(
                    0.008, 1.4826 * np.median(np.abs(residual - np.median(residual)))
                )
                sample_weight = np.minimum(
                    1, 1.5 * scale / np.maximum(np.abs(residual), 1e-9)
                )
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.kind == "quote_baseline":
            return (
                frame.distance.to_numpy()
                * frame.quote_signal.to_numpy()
                * self.correction
            )
        x = self.prepare(frame)
        prediction = self.estimator.predict(
            x if self.kind == "catboost" else self.transformer.transform(x)
        )
        return np.exp(np.clip(prediction, -3, 4)) * frame.distance.to_numpy()
