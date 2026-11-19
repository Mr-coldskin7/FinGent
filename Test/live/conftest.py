from __future__ import annotations

import numpy as np
import pandas as pd


def make_frame(
    closes, start="2025-01-01", volume: float | np.ndarray = 1_000.0, opens=None
) -> pd.DataFrame:
    idx = pd.bdate_range(start, periods=len(closes)).date
    closes = np.asarray(closes, dtype=float)
    opens = closes if opens is None else np.asarray(opens, dtype=float)
    df = pd.DataFrame(
        {
            "open": opens,
            "high": np.maximum(opens, closes),
            "low": np.minimum(opens, closes),
            "close": closes,
            "volume": volume,
        },
        index=pd.Index(idx, name="date"),
    )
    return df
