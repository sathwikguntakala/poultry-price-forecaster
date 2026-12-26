"""Has the market moved away from what the model was trained on?

Two independent signals:
- PSI compares the recent distribution of each feature with training data.
  The usual fixed limit of 0.25 doesn't work here: prices trend for weeks, so
  almost any 90-day window differs from the long-run average. Each feature
  gets its own limit instead, taken from how much past windows differed.
- Error ratio compares the live model's recent error with its error at training time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW_DAYS = 90
MIN_DRIFTED_SHARE = 0.3   # alert when this share of features is unusual
ERROR_RATIO_ALERT = 1.5
# Calendar features cycle through the year, so a 90-day window always "drifts".
SKIP = {"year_sin", "year_cos", "dow"}


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using quantile bins of the training data."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)[1:-1]))
    e = np.bincount(np.searchsorted(edges, expected, side="right"), minlength=len(edges) + 1) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual, side="right"), minlength=len(edges) + 1) / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def window_scores(reference: pd.DataFrame, window: pd.DataFrame, cols: list[str]) -> dict[str, float]:
    return {c: psi(reference[c].to_numpy(), window[c].to_numpy()) for c in cols if c not in SKIP}


def calibrate(panel: pd.DataFrame, reference: pd.DataFrame, cols: list[str], quantile: float = 0.95) -> dict[str, float]:
    """Per-feature PSI limit: the 95th percentile over past 90-day windows."""
    days = (panel["date"] - panel["date"].min()).dt.days // WINDOW_DAYS
    full = days < days.max()  # the last window is usually incomplete
    scores = pd.DataFrame([window_scores(reference, w, cols) for _, w in panel[full].groupby(days[full])])
    return scores.quantile(quantile).to_dict()


def check(reference: pd.DataFrame, recent: pd.DataFrame, limits: dict[str, float],
          trained_mae: float, recent_mae: float) -> dict:
    scores = window_scores(reference, recent, list(limits))
    drifted = sorted((c for c, v in scores.items() if v > limits[c]), key=lambda c: scores[c] / limits[c], reverse=True)
    share = len(drifted) / len(scores)
    ratio = recent_mae / trained_mae
    return {
        "feature_drift": share >= MIN_DRIFTED_SHARE,
        "error_drift": ratio > ERROR_RATIO_ALERT,
        "alert": share >= MIN_DRIFTED_SHARE or ratio > ERROR_RATIO_ALERT,
        "drifted_share": round(share, 3),
        "error_ratio": round(ratio, 3),
        "top_drifted": {c: {"psi": round(scores[c], 3), "limit": round(limits[c], 3)} for c in drifted[:5]},
    }
