"""Naive baseline model, kept in its own module so saved models load from anywhere."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class NaiveBaseline(BaseEstimator, RegressorMixin):
    """Predict next-30-day revenue as the last 28 days' revenue scaled to 30 days."""

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(X["previous_28"], dtype=float) * 30.0 / 28.0
