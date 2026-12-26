"""Serve the latest forecasts.  uvicorn forecaster.api:app"""
import pandas as pd
from fastapi import FastAPI, HTTPException

from .config import RESULTS_DIR

app = FastAPI(title="Poultry price forecaster")


def _read() -> pd.DataFrame:
    path = RESULTS_DIR / "forecast.csv"
    if not path.exists():
        raise HTTPException(503, "no forecast yet; run: python -m forecaster.pipeline forecast")
    return pd.read_csv(path)


@app.get("/markets")
def markets() -> list[str]:
    return sorted(_read()["market"].unique())


@app.get("/forecast/{market}")
def forecast(market: str) -> dict:
    df = _read()
    df = df[df["market"].str.lower() == market.lower()]
    if df.empty:
        raise HTTPException(404, f"unknown market: {market}")
    first = df.iloc[0]
    return {"market": first["market"], "as_of": first["as_of"], "price_now": float(first["price_now"]),
            "forecasts": df[["date", "days_ahead", "forecast", "low_80", "high_80"]].to_dict("records")}
