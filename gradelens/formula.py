"""Recover the hand-written formula that appears to have produced the scores."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

BOOSTED = 5     # points above the formula; real gaps are under 1 or above 14


@dataclass(frozen=True)
class Formula:
    weights: pd.Series
    constant: float

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.floor(features[self.weights.index] @ self.weights + self.constant + 0.5).to_numpy()


def trimmed_fit(a: np.ndarray, y: np.ndarray, cutoff: float = 1.5) -> np.ndarray:
    """Least squares that repeatedly sets aside rows it misses by over `cutoff`."""
    keep = np.ones(len(y), bool)
    for _ in range(50):
        beta = np.linalg.lstsq(a[keep], y[keep], rcond=None)[0]
        updated = np.abs(y - a @ beta) < cutoff
        if (updated == keep).all():
            break
        keep = updated
    return beta


def recover(features: pd.DataFrame, y: pd.Series, step: float = 0.05) -> Formula:
    """Fit, then snap each weight to a multiple of `step`, as a person would choose."""
    target = y.to_numpy(float)
    beta = trimmed_fit(np.column_stack([np.ones(len(features)), features]), target)
    weights = pd.Series(np.round(np.round(beta[1:] / step) * step, 10), features.columns)
    weights = weights[weights != 0]
    # With rounded weights fixed, pick the constant that gets most scores exactly right.
    near = float(np.median(target - features[weights.index] @ weights))
    options = [Formula(weights, round(near + shift, 2)) for shift in np.arange(-1, 1.01, 0.05)]
    return max(options, key=lambda f: (f.predict(features) == target).mean())
