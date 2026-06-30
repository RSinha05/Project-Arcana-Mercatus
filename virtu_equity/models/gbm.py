"""
virtu_equity.models.gbm
==========================
Gradient boosting candidate. The original NIFTY50_XGBoost_Model.xlsx
result (LOO-CV R^2 = 0.92) came from a deep-ish tree ensemble with no
visible regularization discipline, fit on 50 rows with 19 features and
allowed to lean almost entirely on lagged market-cap-level features. With
~300-400 training rows in the walk-forward setup here (still a small
dataset by ML standards) and explicitly NO market-cap-level feature in
the input (only z-scored fundamentals), this configuration is kept
shallow and heavily regularized on purpose -- the goal is a model that
generalizes across fiscal years, not one that maximizes a single in-
sample fit statistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor


class GBMFactorModel:
    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 2,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 2.0,
        random_state: int = 42,
    ):
        self._model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_lambda=reg_lambda,
            random_state=random_state,
            verbosity=0,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GBMFactorModel":
        self._model.fit(X.values, y.values)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X.values)

    def feature_importance(self, feature_names: list[str]) -> pd.Series:
        return pd.Series(self._model.feature_importances_, index=feature_names).sort_values(ascending=False)
