"""Features known at the end of day t, and targets at t+h.

Everything is expressed as log returns or ratios, not rupees, because the price
level drifts upward over the years and tree models can't extrapolate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZONS, LEAD_MARKET

RETURN_WINDOWS = (1, 2, 3, 7, 14, 30, 60)


def market_features(prices: pd.DataFrame, market: str) -> pd.DataFrame:
    log = np.log(prices)
    p, r = log[market], log[market].diff()
    f = pd.DataFrame(index=prices.index)
    for w in RETURN_WINDOWS:
        f[f"ret_{w}"] = p.diff(w)
    for lag in (1, 2, 3, 6):
        f[f"ret_1_lag_{lag}"] = r.shift(lag)
    for w in (7, 30, 90):
        f[f"vs_mean_{w}"] = p - p.rolling(w).mean()
    f["vol_14"] = r.rolling(14).std()
    f["vol_60"] = r.rolling(60).std()

    # NECC often holds a price for days, so time since the last change matters.
    changed = r.fillna(0).ne(0)
    f["days_flat"] = changed.groupby(changed.cumsum()).cumcount()

    # What the same market did over the following days one year earlier.
    for h in HORIZONS:
        f[f"last_year_next_{h}"] = p.shift(365 - h) - p.shift(365)

    if LEAD_MARKET in prices and market != LEAD_MARKET:
        lead = log[LEAD_MARKET]
        for w in (1, 3, 7):
            f[f"lead_ret_{w}"] = lead.diff(w)
        gap = lead - p
        f["lead_gap"] = gap - gap.rolling(180).mean()

    day = 2 * np.pi * prices.index.dayofyear / 365.25
    f["year_sin"], f["year_cos"] = np.sin(day), np.cos(day)
    f["dow"] = prices.index.dayofweek
    return f


def build_panel(prices: pd.DataFrame, with_targets: bool = True) -> pd.DataFrame:
    """Stack all target markets into one table so a single model learns from all."""
    parts = []
    for market in [m for m in prices.columns if m != LEAD_MARKET]:
        f = market_features(prices, market)
        f.insert(0, "market", market)
        f.insert(1, "price", prices[market])
        if with_targets:
            log = np.log(prices[market])
            for h in HORIZONS:
                f[f"y_{h}"] = log.shift(-h) - log
        parts.append(f)
    panel = pd.concat(parts).rename_axis("date").reset_index()
    return panel.dropna(subset=["price"] + feature_columns(panel)).reset_index(drop=True)


def feature_columns(panel: pd.DataFrame) -> list[str]:
    return [c for c in panel.columns if c not in ("date", "market", "price") and not c.startswith("y_")]
