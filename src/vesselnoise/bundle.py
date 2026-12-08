"""Save and reload a trained model so predictions do not need the full pipeline.

A bundle is a list of parts whose predictions are averaged (one part for a single
model, two for ``ensemble_gb_cnn``). Each part has ``predict(X, meta)``.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import predict_clipped


@dataclass
class TabularPart:
    """A feature-based model: FeatureBuilder -> columns -> regressor (None = excess baseline)."""

    features: object
    cols: list
    model: object = None

    def predict(self, X, meta):
        if getattr(self.features, "station_aware", False) and "station" not in meta:
            raise ValueError("this model was trained with station features; the windows to predict need a station column")
        F = self.features.transform(X, meta)
        if self.model is None:
            return F["excess_share"].to_numpy()
        return predict_clipped(self.model, F[self.cols])


@dataclass
class CNNPart:
    cnn: object

    def predict(self, X, meta=None):
        return self.cnn.predict(X)


@dataclass
class ModelBundle:
    name: str
    parts: list
    info: dict = field(default_factory=dict)

    def predict(self, X, meta):
        return np.clip(np.mean([p.predict(X, meta) for p in self.parts], axis=0), 0.0, 1.0)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "ModelBundle":
        with open(path, "rb") as f:
            return pickle.load(f)
