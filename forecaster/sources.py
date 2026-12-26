"""Load daily prices as a wide table: one row per day, one column per market."""
from __future__ import annotations

import base64
import json
import os
import warnings
from pathlib import Path

import pandas as pd

from .config import DATA_CSV

# cw-scraper writes these numbers when the source website can't be reached.
# They look like real prices in Firestore, so they must not reach a model.
SCRAPER_FALLBACK = {"Telangana": 144.0, "Andhra Pradesh": 140.0}
# Every other district is one of these two plus a fixed offset, so the 59
# districts carry only two independent series.
BASE_DISTRICT = {"ts_hyderabad": "Telangana", "ap_ntr": "Andhra Pradesh"}


def clean(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Put prices on a complete daily calendar and fill short gaps forward.

    Only past values are used to fill, so no future price leaks backwards.
    """
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError("duplicate dates in price data")
    if (df <= 0).any().any():
        raise ValueError("prices must be positive")
    return df.asfreq("D").ffill(limit=max_gap)


def from_csv(path: str | Path = DATA_CSV) -> pd.DataFrame:
    return clean(pd.read_csv(path, parse_dates=["date"], index_col="date").astype(float))


def records_to_wide(records: list[dict]) -> pd.DataFrame:
    """Turn cw-scraper's Firestore documents into the two real price series."""
    rows = [
        {"date": r["date"][:10], "market": BASE_DISTRICT[r["districtId"]],
         "price": float(r["wholesale_live_bird"])}
        for r in records
        if r.get("districtId") in BASE_DISTRICT and r.get("wholesale_live_bird") is not None
    ]
    if not rows:
        raise ValueError("no usable chicken_rates records found")
    wide = pd.DataFrame(rows).pivot_table(index="date", columns="market", values="price", aggfunc="last")
    wide.index = pd.to_datetime(wide.index)

    markets = [m for m in SCRAPER_FALLBACK if m in wide]
    hits = pd.DataFrame({m: wide[m] == SCRAPER_FALLBACK[m] for m in markets})
    outage = hits.all(axis=1) if len(markets) == 2 else pd.Series(False, index=wide.index)
    if outage.any():
        warnings.warn(f"dropped {int(outage.sum())} day(s) where both states equal the scraper's fallback prices")
        wide = wide[~outage]
    single = hits[~outage].sum().sum()
    if single:
        warnings.warn(f"{int(single)} price(s) equal a fallback value in one state only; kept, but worth checking")
    return clean(wide)


def from_firestore(collection: str = "chicken_rates") -> pd.DataFrame:
    """Read chicken prices stored by cw-scraper. Needs FIREBASE_SERVICE_ACCOUNT."""
    import firebase_admin
    from firebase_admin import credentials, firestore

    raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
    if not raw:
        raise RuntimeError("set FIREBASE_SERVICE_ACCOUNT to the service account JSON (plain or base64)")
    try:
        info = json.loads(raw)
    except json.JSONDecodeError:
        info = json.loads(base64.b64decode(raw))
    if not firebase_admin._apps:
        firebase_admin.initialize_app(credentials.Certificate(info))
    query = firestore.client().collection(collection).where("districtId", "in", list(BASE_DISTRICT))
    return records_to_wide([d.to_dict() for d in query.stream()])


def load(source: str = "csv", path: str | Path = DATA_CSV) -> pd.DataFrame:
    if source == "csv":
        return from_csv(path)
    if source == "firestore":
        return from_firestore()
    raise ValueError(f"unknown source: {source}")
