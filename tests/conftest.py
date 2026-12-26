import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def prices():
    """Three made-up markets where momentum is real, so a model can learn it."""
    rng = np.random.default_rng(0)
    n = 4000
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.9 * r[i - 1] + rng.normal(0, 0.004)
    lead = 400 * np.exp(np.cumsum(r - r.mean()))
    idx = pd.date_range("2010-01-01", periods=n, name="date")
    return pd.DataFrame({"A": lead * np.exp(rng.normal(0, 0.001, n)), "B": lead * 1.1, "Namakkal": lead}, index=idx)
