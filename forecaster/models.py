"""Forecasters with one shared interface.

fit(panel) learns from rows whose targets are known. predict(panel) returns
expected log returns with shape (rows, horizons).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .config import HORIZONS, SEED
from .features import feature_columns

TARGETS = [f"y_{h}" for h in HORIZONS]


class Naive:
    """Tomorrow equals today. Hard to beat, and the bar every model must clear."""

    name = "naive"

    def fit(self, panel: pd.DataFrame):
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        return np.zeros((len(panel), len(HORIZONS)))


class LastYear:
    """Repeat the move the same market made one year ago."""

    name = "last_year"

    def fit(self, panel: pd.DataFrame):
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        return panel[[f"last_year_next_{h}" for h in HORIZONS]].to_numpy()


class XGB:
    """One gradient-boosted tree model per horizon, pooled over markets."""

    name = "xgboost"

    def __init__(self, **params):
        self.params = dict(n_estimators=400, learning_rate=0.03, max_depth=5, min_child_weight=30,
                           subsample=0.8, colsample_bytree=0.7, reg_lambda=5.0,
                           objective="reg:absoluteerror", tree_method="hist",
                           random_state=SEED, n_jobs=-1) | params

    def fit(self, panel: pd.DataFrame):
        from xgboost import XGBRegressor

        self.cols = feature_columns(panel)
        self.models = []
        for t in TARGETS:
            known = panel[t].notna()
            m = XGBRegressor(**self.params)
            m.fit(panel.loc[known, self.cols], panel.loc[known, t])
            self.models.append(m)
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        return np.column_stack([m.predict(panel[self.cols]) for m in self.models])


class LSTM:
    """Reads the last `window` days of features and predicts all horizons at once."""

    name = "lstm"

    def __init__(self, window=45, hidden=48, epochs=8, lr=2e-3, batch=512):
        self.window, self.hidden, self.epochs, self.lr, self.batch = window, hidden, epochs, lr, batch

    def _net(self, n_in: int):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.rnn = nn.LSTM(n_in, self.hidden, batch_first=True)
                s.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.hidden, len(HORIZONS)))

            def forward(s, x):
                return s.head(s.rnn(x)[0][:, -1])

        return Net()

    def _sequences(self, panel: pd.DataFrame):
        """Indices of the `window` rows ending at each row, within one market.

        Early rows without a full window repeat their market's first row.
        """
        x = ((panel[self.cols] - self.mean) / self.std).clip(-6, 6).to_numpy(np.float32)
        pos = np.arange(len(panel))
        first = pd.Series(pos).groupby(panel["market"].to_numpy()).transform("min").to_numpy()
        steps = np.arange(-self.window + 1, 1)
        return x, np.maximum(pos[:, None] + steps, first[:, None])

    def fit(self, panel: pd.DataFrame):
        import torch

        torch.manual_seed(SEED)
        panel = panel.sort_values(["market", "date"]).reset_index(drop=True)
        self.cols = feature_columns(panel)
        self.mean, self.std = panel[self.cols].mean(), panel[self.cols].std().replace(0, 1)
        self.scale = panel[TARGETS].std().to_numpy(np.float32)
        x, idx = self._sequences(panel)
        y = panel[TARGETS].to_numpy(np.float32) / self.scale
        rows = np.flatnonzero(~np.isnan(y).any(1))

        x_t, y_t = torch.from_numpy(x), torch.from_numpy(y)
        net = self._net(len(self.cols))
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-2)
        steps = self.epochs * (len(rows) // self.batch + 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=steps)
        rng = np.random.default_rng(SEED)
        for _ in range(self.epochs):
            order = rng.permutation(rows)
            for i in range(0, len(order), self.batch):
                b = order[i : i + self.batch]
                loss = (net(x_t[torch.from_numpy(idx[b])]) - y_t[torch.from_numpy(b)]).abs().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
        self.state = {k: v.numpy() for k, v in net.state_dict().items()}
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        """`panel` should include `window` days of context before the rows you need."""
        import torch

        order = panel.reset_index(drop=True).sort_values(["market", "date"]).index.to_numpy()
        x, idx = self._sequences(panel.iloc[order].reset_index(drop=True))
        net = self._net(len(self.cols))
        net.load_state_dict({k: torch.from_numpy(v) for k, v in self.state.items()})
        net.eval()
        with torch.no_grad():
            preds = [net(torch.from_numpy(x[idx[i : i + 4096]])).numpy() for i in range(0, len(x), 4096)]
        out = np.empty((len(panel), len(HORIZONS)))
        out[order] = np.concatenate(preds) * self.scale
        return out


class Average:
    """Mean of several models' predictions."""

    name = "xgb+lstm"

    def __init__(self, models=None):
        self.models = models or [XGB(), LSTM()]

    def fit(self, panel: pd.DataFrame):
        for m in self.models:
            m.fit(panel)
        return self

    def predict(self, panel: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(panel) for m in self.models], axis=0)


REGISTRY = {"naive": Naive, "last_year": LastYear, "xgboost": XGB, "lstm": LSTM, "xgb+lstm": Average}


def save(bundle: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(bundle))


def load(path: Path) -> dict:
    """Only load model files you created: pickle can run code from the file."""
    return pickle.loads(path.read_bytes())
