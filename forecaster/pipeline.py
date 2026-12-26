"""Scheduled job: drift check, retraining, promotion and fresh forecasts.

    python -m forecaster.pipeline retrain    # train a challenger, promote it if it wins
    python -m forecaster.pipeline drift      # exit code 3 means drift was found
    python -m forecaster.pipeline forecast   # write results/forecast.csv
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from . import drift, models
from .backtest import CONTEXT_DAYS, abs_error, known_by
from .config import HORIZONS, MIN_HISTORY_DAYS, MODEL_DIR, RESULTS_DIR
from .features import build_panel, feature_columns
from .models import TARGETS
from .sources import load

LIVE = MODEL_DIR / "live.pkl"
HOLDOUT_DAYS = 180


def check_history(prices: pd.DataFrame) -> None:
    if len(prices) < MIN_HISTORY_DAYS:
        sys.exit(f"only {len(prices)} days of prices; at least {MIN_HISTORY_DAYS} are needed to train. "
                 "Keep the scraper running and use the naive forecast until then.")


def predict_since(model, panel: pd.DataFrame, since: pd.Timestamp) -> pd.DataFrame:
    ctx = panel[panel["date"] >= since - pd.Timedelta(days=CONTEXT_DAYS)].reset_index(drop=True)
    pred = model.predict(ctx)
    for j, h in enumerate(HORIZONS):
        ctx[f"p_{h}"] = pred[:, j]
    return ctx[ctx["date"] >= since].reset_index(drop=True)


def relative_mae(df: pd.DataFrame) -> float:
    """MAE relative to naive, averaged over horizons. Below 1 beats naive."""
    zero = df.assign(**{f"p_{h}": 0.0 for h in HORIZONS})
    return float(np.mean([abs_error(df, h).mean() / abs_error(zero, h).mean() for h in HORIZONS]))


def mean_mape(df: pd.DataFrame) -> float:
    return float(np.mean([(abs_error(df, h) / (df["price"] * np.exp(df[f"y_{h}"]))).mean() for h in HORIZONS]))


def retrain(panel: pd.DataFrame, name: str) -> dict:
    """Compare challenger, live model and naive on the latest holdout window.

    The live model is refitted on the same data cut before scoring. Comparing
    its saved weights would be unfair: they may have seen the holdout already.
    """
    last = panel["date"].max()
    cut = last - pd.Timedelta(days=HOLDOUT_DAYS)
    train = known_by(panel, cut)

    live_name = models.load(LIVE)["name"] if LIVE.exists() else None
    scores, holdouts = {"naive": 1.0}, {}
    for n in dict.fromkeys(filter(None, [name, live_name])):
        if n == "naive":
            continue
        holdouts[n] = predict_since(models.REGISTRY[n]().fit(train), panel, cut)
        scores[n] = relative_mae(holdouts[n])
    winner = min(scores, key=scores.get)
    if winner == "naive":
        holdouts["naive"] = predict_since(models.Naive(), panel, cut)

    # Ranges come from holdout errors: 80% of past misses fell inside them.
    h_df = holdouts[winner]
    bands = {}
    for h, t in zip(HORIZONS, TARGETS):
        resid = (h_df[t] - h_df[f"p_{h}"]).dropna()
        bands[h] = [float(q) for q in resid.quantile([0.1, 0.9])]

    final = models.REGISTRY[winner]().fit(known_by(panel, last + pd.Timedelta(days=1)))
    cols = feature_columns(panel)
    reference = panel[cols].sample(min(5000, len(panel)), random_state=0)
    models.save({"name": winner, "model": final, "bands": bands, "mape": mean_mape(h_df),
                 "trained_to": str(last.date()), "reference": reference,
                 "limits": drift.calibrate(panel, reference, cols)}, LIVE)
    report = {"previous": live_name, "promoted": winner, "trained_to": str(last.date()),
              "holdout_mae_relative_to_naive": {k: round(v, 4) for k, v in scores.items()}}
    MODEL_DIR.joinpath("last_retrain.json").write_text(json.dumps(report, indent=2))
    return report


def check_drift(panel: pd.DataFrame) -> dict:
    live = models.load(LIVE)
    recent = predict_since(live["model"], panel, panel["date"].max() - pd.Timedelta(days=drift.WINDOW_DAYS))
    return drift.check(live["reference"], recent, live["limits"], live["mape"], mean_mape(recent))


def forecast(panel: pd.DataFrame) -> pd.DataFrame:
    live = models.load(LIVE)
    today = panel["date"].max()
    now = predict_since(live["model"], panel, today)
    rows = []
    for _, r in now.iterrows():
        for h in HORIZONS:
            lo, hi = live["bands"][h]
            rows.append({"market": r["market"], "as_of": today.date(), "date": (today + pd.Timedelta(days=h)).date(),
                         "days_ahead": h, "price_now": r["price"],
                         "forecast": round(r["price"] * np.exp(r[f"p_{h}"]), 1),
                         "low_80": round(r["price"] * np.exp(r[f"p_{h}"] + lo), 1),
                         "high_80": round(r["price"] * np.exp(r[f"p_{h}"] + hi), 1)})
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["retrain", "drift", "forecast"])
    p.add_argument("--source", default="csv", choices=["csv", "firestore"])
    p.add_argument("--model", default="xgb+lstm", choices=list(models.REGISTRY),
                   help="challenger for retrain; the default is the backtest champion")
    a = p.parse_args()

    prices = load(a.source)
    check_history(prices)
    panel = build_panel(prices)
    if a.command == "retrain":
        print(json.dumps(retrain(panel, a.model), indent=2))
        return
    if not LIVE.exists():
        sys.exit("no trained model yet; run: python -m forecaster.pipeline retrain")
    if a.command == "drift":
        report = check_drift(panel)
        print(json.dumps(report, indent=2))
        sys.exit(3 if report["alert"] else 0)
    RESULTS_DIR.mkdir(exist_ok=True)
    f = forecast(panel)
    f.to_csv(RESULTS_DIR / "forecast.csv", index=False)
    print(f.to_string(index=False))


if __name__ == "__main__":
    main()
