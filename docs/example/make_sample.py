"""Makes data/pump.parquet, a small table of invented sensor readings: python docs/example/make_sample.py"""

from pathlib import Path

import numpy as np
import pandas as pd

Path("data").mkdir(exist_ok=True)
rng = np.random.default_rng(7)
hours = pd.date_range("2025-01-01", periods=6000, freq="h")
load = 60 + 15 * np.sin(np.arange(6000) / 24) + rng.normal(0, 4, 6000)
ambient = 18 + 8 * np.sin(np.arange(6000) * 2 * np.pi / 24) + rng.normal(0, 1, 6000)
flow = 100 + rng.normal(0, 6, 6000)
temperature = 20 + 0.5 * load + 0.6 * ambient - 0.1 * flow + rng.normal(0, 1, 6000)
pd.DataFrame(
    {"time": hours, "load": load, "ambient": ambient, "flow": flow, "temperature": temperature}
).to_parquet("data/pump.parquet")
