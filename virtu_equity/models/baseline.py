"""
virtu_equity.models.baseline
===============================
Regularized linear baseline. Deliberately simple and deliberately first:
in factor research, a model that can't beat a sane linear baseline isn't
earning the extra complexity, and you can't know that without building
the baseline and actually comparing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


class RidgeFactorModel:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self._model = Ridge(alpha=alpha)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeFactorModel":
        self._model.fit(X.values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.values)

    @property
    def coefficients(self) -> pd.Series:
        return pd.Series(self._model.coef_, index=self._feature_names_) if hasattr(self, "_feature_names_") else None

    def fit_with_names(self, X: pd.DataFrame, y: pd.Series) -> "RidgeFactorModel":
        self._feature_names_ = list(X.columns)
        return self.fit(X, y)
