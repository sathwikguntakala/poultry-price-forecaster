import numpy as np
import pandas as pd
import pytest

from forecaster import drift, models, pipeline, sources
from forecaster.backtest import improvement_ci, known_by, pick_champion, score, walk_forward
from forecaster.config import HORIZONS
from forecaster.features import build_panel, feature_columns


# ---------- leakage ----------

def test_features_never_use_future_prices(prices):
    """Changing every price after day t must not change any feature up to t."""
    t = prices.index[1000]
    tampered = prices.copy()
    tampered.loc[tampered.index > t] *= 3
    a, b = build_panel(prices, with_targets=False), build_panel(tampered, with_targets=False)
    assert not a.equals(b)
    pd.testing.assert_frame_equal(a[a["date"] <= t].reset_index(drop=True), b[b["date"] <= t].reset_index(drop=True))


def test_targets_are_the_actual_future_return(prices):
    row = build_panel(prices).query("market == 'A'").iloc[100]
    future = prices.loc[row["date"] + pd.Timedelta(days=7), "A"]
    assert row["y_7"] == pytest.approx(np.log(future / row["price"]))


def test_training_rows_hide_targets_past_the_cutoff(prices):
    cut = prices.index[1000]
    train = known_by(build_panel(prices), cut)
    assert train["date"].max() < cut
    for h in HORIZONS:
        used = train[train[f"y_{h}"].notna()]["date"].max()
        assert used + pd.Timedelta(days=h) < cut


# ---------- data ----------

def test_short_gaps_are_filled_from_the_past_only():
    idx = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-20"])
    out = sources.clean(pd.DataFrame({"A": [100.0, 110.0, 120.0]}, index=idx))
    assert out.loc["2024-01-02", "A"] == 100.0
    assert out.loc["2024-01-06", "A"] == 110.0
    assert np.isnan(out.loc["2024-01-07", "A"])


def test_bad_prices_are_rejected():
    with pytest.raises(ValueError):
        sources.clean(pd.DataFrame({"A": [100.0, 0.0]}, index=pd.date_range("2024-01-01", periods=2)))


def _doc(day, district, price):
    return {"date": f"2026-10-{day:02d}T00:00:00.000Z", "districtId": district, "wholesale_live_bird": price}


def test_scraper_outage_days_are_dropped():
    docs = [_doc(1, "ts_hyderabad", 170), _doc(1, "ap_ntr", 165), _doc(1, "ts_warangal", 173),
            _doc(2, "ts_hyderabad", 144), _doc(2, "ap_ntr", 140),
            _doc(3, "ts_hyderabad", 172), _doc(3, "ap_ntr", 166)]
    with pytest.warns(UserWarning, match="dropped 1 day"):
        wide = sources.records_to_wide(docs)
    assert list(wide.columns) == ["Andhra Pradesh", "Telangana"]
    assert 144 not in wide["Telangana"].to_numpy()


def test_bundled_data_loads():
    df = sources.from_csv()
    assert len(df) > 6000 and "Vijayawada" in df


# ---------- models ----------

@pytest.mark.parametrize("make", [
    lambda: models.XGB(n_estimators=60),
    lambda: models.LSTM(window=15, hidden=16, epochs=10),
])
def test_models_beat_naive_when_there_is_signal(prices, make):
    panel = build_panel(prices)
    df = walk_forward(panel, {"naive": models.Naive, "m": make}, "2020-01-01", "2020-10-31")
    s = score(df).set_index(["model", "horizon"])
    assert s.loc[("m", 3), "vs_naive_pct"] > 5
    assert improvement_ci(df, "m", 3, n=200)[0] > 0
    assert pick_champion(score(df)) == "m"


def test_lstm_predictions_do_not_depend_on_row_order(prices):
    panel = build_panel(prices)
    m = models.LSTM(window=10, hidden=8, epochs=1).fit(panel)
    shuffled = panel.sample(frac=1, random_state=0)
    np.testing.assert_allclose(m.predict(panel)[shuffled.index], m.predict(shuffled), atol=1e-6)


# ---------- drift, retraining, API ----------

def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert drift.psi(a, rng.normal(size=2000)) < 0.05
    assert drift.psi(a, rng.normal(2, 1, size=2000)) > 1


def test_drift_alert_on_errors(prices):
    panel = build_panel(prices)
    limits = drift.calibrate(panel, panel, feature_columns(panel))
    assert not drift.check(panel, panel, limits, 0.02, 0.02)["alert"]
    assert drift.check(panel, panel, limits, 0.02, 0.05)["error_drift"]


def test_drift_limits_are_calibrated(prices):
    """Far fewer false alarms than a fixed 0.25 limit, but a volatility shock is still caught."""
    panel = build_panel(prices)
    limits = drift.calibrate(panel, panel, feature_columns(panel))
    windows = [w for _, w in panel.groupby(panel["date"].dt.to_period("Q")) if len(w) > 150]
    rate = lambda lim: np.mean([drift.check(panel, w, lim, 1, 1)["feature_drift"] for w in windows])
    assert rate(limits) < 0.25 < 0.75 < rate(dict.fromkeys(limits, 0.25))
    shocked = prices.copy()
    shocked.iloc[-90:] *= np.exp(np.random.default_rng(0).normal(0, 0.08, (90, 1)))
    assert drift.check(panel, build_panel(shocked, with_targets=False).groupby("market").tail(90), limits, 1, 1)["feature_drift"]


def test_retrain_forecast_and_api(prices, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from forecaster import api

    monkeypatch.setattr(pipeline, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "LIVE", tmp_path / "live.pkl")
    monkeypatch.setattr(api, "RESULTS_DIR", tmp_path)
    client = TestClient(api.app)
    assert client.get("/markets").status_code == 503

    panel = build_panel(prices)
    report = pipeline.retrain(panel, "xgboost")
    assert report["promoted"] == "xgboost" and report["previous"] is None
    assert "alert" in pipeline.check_drift(panel)

    f = pipeline.forecast(panel)
    assert len(f) == 2 * len(HORIZONS)
    assert (f["low_80"] <= f["high_80"]).all()
    f.to_csv(tmp_path / "forecast.csv", index=False)
    assert client.get("/markets").json() == ["A", "B"]
    assert len(client.get("/forecast/a").json()["forecasts"]) == len(HORIZONS)
    assert client.get("/forecast/nowhere").status_code == 404


def test_naive_stays_live_when_nothing_beats_it(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "LIVE", tmp_path / "live.pkl")
    rng = np.random.default_rng(1)
    idx = pd.date_range("2018-01-01", periods=1200, name="date")
    noise = pd.DataFrame({"A": 400 * np.exp(np.cumsum(rng.normal(0, 0.01, 1200)))}, index=idx)
    assert pipeline.retrain(build_panel(noise), "last_year")["promoted"] == "naive"


def test_too_little_history_stops_with_a_clear_message(prices):
    with pytest.raises(SystemExit, match="at least 730"):
        pipeline.check_history(prices.iloc[:100])
