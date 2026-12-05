"""Price data for the dashboard's Markets section (cached, downsampled)."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pandas as pd

from .data import _read_any

RANGES = {"1D": pd.Timedelta(days=1), "1W": pd.Timedelta(days=7), "1M": pd.Timedelta(days=31),
          "3M": pd.Timedelta(days=92), "1Y": pd.Timedelta(days=365), "ALL": None}

_cache: dict[str, tuple[float, pd.DataFrame]] = {}
_lock = threading.Lock()


def _frame(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    mt = path.stat().st_mtime
    with _lock:
        hit = _cache.get(str(path))
        if hit and hit[0] == mt:
            return hit[1]
    ohlc, dt = _read_any(path)
    ohlc = ohlc.apply(pd.to_numeric, errors="coerce")
    df = ohlc.copy()
    df.index = dt if dt is not None else pd.RangeIndex(len(df))
    df = df[df.notna().all(axis=1)]
    if dt is not None:
        df = df[df.index.notna()].sort_index()
    with _lock:
        _cache[str(path)] = (mt, df)
    return df


def _change(df: pd.DataFrame, delta: pd.Timedelta) -> float | None:
    if not isinstance(df.index, pd.DatetimeIndex) or len(df) < 2:
        return None
    past = df[df.index <= df.index[-1] - delta]
    if past.empty:
        return None
    return float(df["c"].iloc[-1] / past["c"].iloc[-1] - 1) * 100


def _downsample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    if len(df) <= n:
        return df
    step = int(np.ceil(len(df) / n))
    g = np.arange(len(df)) // step
    out = df.groupby(g).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    out.index = df.index[::step][: len(out)]
    return out


def _ms(idx) -> list:
    if isinstance(idx, pd.DatetimeIndex):
        return ((idx - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).astype("int64").tolist()
    return list(range(len(idx)))


def overview(catalog: dict, data_file, in_run: set[str]) -> list[dict]:
    out = []
    for name, mk in catalog["markets"].items():
        df = _frame(data_file(name))
        row = {"name": name, "label": mk.get("label", name), "group": mk.get("group", "Other"),
               "training": name in in_run, "has_data": df is not None and len(df) > 0}
        if row["has_data"]:
            last = df.index[-1]
            spark = df[df.index >= last - RANGES["1M"]] if isinstance(df.index, pd.DatetimeIndex) else df.tail(500)
            spark = _downsample(spark, 80)
            row.update({
                "last": float(df["c"].iloc[-1]), "bars": int(len(df)),
                "last_time": str(last)[:16] if isinstance(df.index, pd.DatetimeIndex) else "",
                "chg_1d": _change(df, RANGES["1D"]), "chg_1w": _change(df, RANGES["1W"]),
                "chg_1m": _change(df, RANGES["1M"]),
                "spark": [round(float(x), 6) for x in spark["c"]],
                "spread": mk.get("spread", {}).get("standard"), "pip": mk.get("pip", 1),
            })
        out.append(row)
    return out


def series(path: Path, rng: str = "1M", points: int = 420) -> dict | None:
    df = _frame(path)
    if df is None or df.empty:
        return None
    delta = RANGES.get(rng.upper(), RANGES["1M"])
    if delta is not None and isinstance(df.index, pd.DatetimeIndex):
        df = df[df.index >= df.index[-1] - delta]
    d = _downsample(df, points)
    return {"t": _ms(d.index), "o": d["o"].round(6).tolist(), "h": d["h"].round(6).tolist(),
            "l": d["l"].round(6).tolist(), "c": d["c"].round(6).tolist(), "range": rng.upper(),
            "first": float(df["c"].iloc[0]), "last": float(df["c"].iloc[-1]),
            "change_pct": float(df["c"].iloc[-1] / df["c"].iloc[0] - 1) * 100,
            "high": float(df["h"].max()), "low": float(df["l"].min()), "bars": int(len(df))}
