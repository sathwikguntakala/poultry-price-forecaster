"""Walk-forward backtest: train on the past, predict the next block, repeat.

    python -m forecaster.backtest
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import HORIZONS, RESULTS_DIR, SEED, TEST, VALIDATION
from .features import build_panel
from .models import LSTM, TARGETS, XGB, LastYear, Naive
from .sources import load

CONTEXT_DAYS = 90  # earlier rows handed to predict() so the LSTM has a full window


def known_by(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Training rows as they looked on `cutoff`.

    A row dated t has its h-day target only on t+h. Targets that fall on or
    after the cutoff are blanked, otherwise the model would train on test prices.
    """
    train = panel[panel["date"] < cutoff].copy()
    for h, t in zip(HORIZONS, TARGETS):
        train.loc[train["date"] + pd.Timedelta(days=h) >= cutoff, t] = np.nan
    return train


def walk_forward(panel: pd.DataFrame, factories: dict, start: str, end: str, step_months: int = 6) -> pd.DataFrame:
    """Refit every `step_months` and collect out-of-sample predictions."""
    edges = list(pd.date_range(start, end, freq=pd.DateOffset(months=step_months)))
    stop = pd.Timestamp(end) + pd.Timedelta(days=1)
    out = []
    for lo, hi in zip(edges, edges[1:] + [stop]):
        train = known_by(panel, lo)
        ctx = panel[(panel["date"] >= lo - pd.Timedelta(days=CONTEXT_DAYS)) & (panel["date"] < hi)]
        ctx = ctx.reset_index(drop=True)
        keep = (ctx["date"] >= lo).to_numpy()
        for name, make in factories.items():
            pred = make().fit(train).predict(ctx)[keep]
            block = ctx.loc[keep, ["date", "market", "price", *TARGETS]].copy()
            block["model"] = name
            for j, h in enumerate(HORIZONS):
                block[f"p_{h}"] = pred[:, j]
            out.append(block)
        print(f"  trained to {lo.date()} on {len(train):,} rows, scored to {(hi - pd.Timedelta(days=1)).date()}", flush=True)
    df = pd.concat(out, ignore_index=True)
    base = {k: v for k, v in df.groupby("model")}
    if "xgboost" in base and "lstm" in base:
        avg = base["xgboost"].copy()
        for h in HORIZONS:
            avg[f"p_{h}"] = (base["xgboost"][f"p_{h}"].to_numpy() + base["lstm"][f"p_{h}"].to_numpy()) / 2
        df = pd.concat([df, avg.assign(model="xgb+lstm")], ignore_index=True)
    return df


def abs_error(df: pd.DataFrame, h: int) -> pd.Series:
    """Absolute error in rupees."""
    return (df["price"] * (np.exp(df[f"p_{h}"]) - np.exp(df[f"y_{h}"]))).abs()


def score(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby("model"):
        for h in HORIZONS:
            e = abs_error(g, h)
            actual = g["price"] * np.exp(g[f"y_{h}"])
            moved = g[f"y_{h}"].notna() & (g[f"y_{h}"] != 0)
            called = moved & (g[f"p_{h}"] != 0)
            hit = (np.sign(g[f"p_{h}"]) == np.sign(g[f"y_{h}"]))[called].mean() if called.any() else np.nan
            rows.append({"model": name, "horizon": h, "mae": e.mean(), "mape": (e / actual).mean() * 100,
                         "direction_acc": hit * 100})
    t = pd.DataFrame(rows)
    naive = t[t["model"] == "naive"].set_index("horizon")["mae"]
    t["vs_naive_pct"] = (1 - t["mae"] / t["horizon"].map(naive)) * 100
    return t


def improvement_ci(df: pd.DataFrame, model: str, h: int, n: int = 2000, block: int = 30) -> tuple[float, float]:
    """95% interval for the MAE improvement over naive, by block bootstrap.

    Errors on nearby days and across markets move together, so whole 30-day
    blocks of dates are resampled instead of single rows.
    """
    def daily(name: str) -> pd.Series:
        g = df[df["model"] == name]
        return abs_error(g, h).groupby(g["date"]).mean()

    pair = pd.concat([daily(model), daily("naive")], axis=1).dropna().to_numpy()
    starts = np.random.default_rng(SEED).integers(0, len(pair) - block, size=(n, len(pair) // block))
    rows = pair[(starts[..., None] + np.arange(block)).reshape(n, -1)]
    m = rows.mean(1)
    lo, hi = np.percentile((1 - m[:, 0] / m[:, 1]) * 100, [2.5, 97.5])
    return float(lo), float(hi)


def pick_champion(val: pd.DataFrame) -> str:
    """Lowest average MAE relative to naive over all horizons, on validation."""
    return val.groupby("model")["vs_naive_pct"].mean().idxmax()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="csv", choices=["csv", "firestore"])
    prices = load(p.parse_args().source)
    panel = build_panel(prices)
    factories = {"naive": Naive, "last_year": LastYear, "xgboost": XGB, "lstm": LSTM}

    print("validation")
    val_pred = walk_forward(panel, factories, *VALIDATION)
    val = score(val_pred)
    champion = pick_champion(val)
    print("test")
    test_pred = walk_forward(panel, factories, *TEST)
    test = score(test_pred)

    RESULTS_DIR.mkdir(exist_ok=True)
    val.round(3).to_csv(RESULTS_DIR / "validation_scores.csv", index=False)
    test.round(3).to_csv(RESULTS_DIR / "test_scores.csv", index=False)
    ci = {str(h): [round(x, 1) for x in improvement_ci(test_pred, champion, h)] for h in HORIZONS} if champion != "naive" else {}
    g = test_pred[test_pred["model"] == champion]
    by_market = {m: {str(h): round(float(abs_error(x, h).mean()), 2) for h in HORIZONS} for m, x in g.groupby("market")}
    summary = {"champion": champion, "chosen_on": VALIDATION, "tested_on": TEST,
               "test_improvement_ci95_pct": ci, "test_mae_by_market": by_market}
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    test_pred[test_pred["model"].isin(["naive", champion])].to_csv(RESULTS_DIR / "test_predictions.csv.gz", index=False)
    print(val.round(2).to_string(index=False), "\n\n", test.round(2).to_string(index=False), "\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
