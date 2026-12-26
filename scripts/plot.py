"""Draw the test-set comparison and one market's forecasts.  python scripts/plot.py"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from forecaster.config import HORIZONS, RESULTS_DIR

BLUE, ORANGE, GREY, DARK = "#2a6fbb", "#d9782d", "#b8bec6", "#3a3f45"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
champ = json.loads((RESULTS_DIR / "summary.json").read_text())["champion"]
s = pd.read_csv(RESULTS_DIR / "test_scores.csv")
pred = pd.read_csv(RESULTS_DIR / "test_predictions.csv.gz", parse_dates=["date"])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained", width_ratios=[1, 1.35])
x = np.arange(len(HORIZONS))
for off, m, c in ((-0.2, "naive", GREY), (0.2, champ, BLUE)):
    v = s[s["model"] == m].set_index("horizon").loc[list(HORIZONS), "mae"]
    ax[0].bar_label(ax[0].bar(x + off, v, 0.38, color=c, label=m), fmt="%.1f", padding=2, fontsize=10)
ax[0].set_xticks(x, [f"{h} day{'s' * (h > 1)}" for h in HORIZONS])
ax[0].set(title="Average error on the test period", ylabel="₹ per 100 eggs", xlabel="Days ahead")
ax[0].legend(frameon=False, loc="upper left")

g = pred[(pred["model"] == champ) & (pred["market"] == "Vijayawada")].set_index("date").tail(365)
target = g.index + pd.Timedelta(days=7)
ax[1].plot(target, g["price"] * np.exp(g["y_7"]), color=DARK, lw=2, label="Actual price")
ax[1].plot(target, g["price"] * np.exp(g["p_7"]), color=ORANGE, lw=1.6, label="Forecast made 7 days earlier")
ax[1].set(title="Vijayawada, last 12 months of the test period", ylabel="₹ per 100 eggs")
ax[1].legend(frameon=False)
ax[1].xaxis.set_major_formatter(matplotlib.dates.ConciseDateFormatter(ax[1].xaxis.get_major_locator()))
fig.savefig(RESULTS_DIR / "test.png", dpi=150)
print("saved results/test.png")
