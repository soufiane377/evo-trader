"""Load price data (MT5 / MT4 exports or any OHLC CSV), add indicators, split by time."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

WARMUP = 60  # bars needed before a season starts so indicators are ready

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


@dataclass
class Market:
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    hour: np.ndarray | None
    weekday: np.ndarray | None
    ema20: np.ndarray
    ema50: np.ndarray
    rsi: np.ndarray
    atr: np.ndarray
    hi50: np.ndarray
    lo50: np.ndarray
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    name: str = "market"
    spread: float = 0.0
    spec: dict | None = None  # broker conditions for this market (contract, quote, leverage, swaps...)

    def __len__(self) -> int:
        return len(self.c)


def _norm(col) -> str:
    return re.sub(r"[<>\s_]", "", str(col)).lower()


def _is_number(x) -> bool:
    try:
        float(str(x).replace(",", ""))
        return True
    except ValueError:
        return False


DT_FORMATS = [
    "%Y.%m.%d %H:%M:%S", "%Y.%m.%d %H:%M", "%Y.%m.%d",            # MetaTrader
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S",
    "%d.%m.%Y %H:%M:%S.%f", "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M",  # Dukascopy and similar
    "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M", "%Y%m%d %H%M%S", "%Y%m%d %H:%M:%S",
]


def _parse_dt(s: pd.Series) -> pd.Series:
    import warnings
    s = s.astype(str).str.strip()
    sample = s.head(200)
    for fmt in DT_FORMATS:
        if pd.to_datetime(sample, format=fmt, errors="coerce").notna().mean() > 0.95:
            return pd.to_datetime(s, format=fmt, errors="coerce")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(s, errors="coerce")


def _read_any(path: Path) -> tuple[pd.DataFrame, pd.Series | None]:
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    cols = {_norm(c): c for c in df.columns}

    if all(k in cols for k in ("open", "high", "low", "close")):
        ohlc = df[[cols["open"], cols["high"], cols["low"], cols["close"]]].copy()
        ohlc.columns = ["o", "h", "l", "c"]
        dt = None
        if "date" in cols and "time" in cols:  # MT5 export: <DATE> <TIME>
            dt = _parse_dt(df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str))
        else:
            for key in ("datetime", "timestamp", "gmttime", "localtime", "date", "time"):
                if key in cols:
                    dt = _parse_dt(df[cols[key]])
                    break
        return ohlc, dt

    # No usable header (e.g. MT4 export): 2024.01.02,00:00,1.1,1.2,1.0,1.1,123
    df = pd.read_csv(path, sep=None, engine="python", header=None, encoding="utf-8-sig")
    first = df.iloc[0].tolist()
    numeric = [_is_number(v) and ":" not in str(v) and str(v).count(".") <= 1 for v in first]
    start = next((i for i in range(len(first) - 3) if all(numeric[i:i + 4])), None)
    if start is None:
        raise ValueError(f"Could not find Open/High/Low/Close columns in {path}")
    ohlc = df.iloc[:, start:start + 4].copy()
    ohlc.columns = ["o", "h", "l", "c"]
    dt = None
    if start > 0:
        dt = _parse_dt(df.iloc[:, :start].astype(str).agg(" ".join, axis=1))
    return ohlc, dt


def _ema(x: np.ndarray, n: int) -> np.ndarray:
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def _rsi(c: np.ndarray, n: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50).to_numpy()


def _atr(h, l, c, n: int = 14) -> np.ndarray:
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def load_market(path: str | Path, split=(0.70, 0.15, 0.15), name: str | None = None,
                spread: float = 0.0, spec: dict | None = None) -> Market:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}\n"
            "Export bars from MetaTrader (or run: python make_sample_data.py) and set data_file in config.yaml."
        )
    ohlc, dt = _read_any(path)
    ohlc = ohlc.apply(lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce"))
    keep = ohlc.notna().all(axis=1).to_numpy()
    ohlc = ohlc[keep].reset_index(drop=True)
    if dt is not None:
        dt = dt[keep].reset_index(drop=True)
        if dt.notna().all() and not dt.is_monotonic_increasing:  # newest-first exports
            order = np.argsort(dt.to_numpy(), kind="stable")
            ohlc, dt = ohlc.iloc[order].reset_index(drop=True), dt.iloc[order].reset_index(drop=True)

    o, h, l, c = (ohlc[k].to_numpy(dtype=float) for k in ("o", "h", "l", "c"))
    h = np.maximum.reduce([h, o, c])
    l = np.minimum.reduce([l, o, c])

    hour = weekday = None
    if dt is not None and dt.notna().mean() > 0.95:
        hour = dt.dt.hour.fillna(0).astype(int).to_numpy()
        weekday = dt.dt.weekday.fillna(0).astype(int).to_numpy()

    n = len(c)
    a, b = int(n * split[0]), int(n * (split[0] + split[1]))
    m = Market(
        o=o, h=h, l=l, c=c, hour=hour, weekday=weekday,
        ema20=_ema(c, 20), ema50=_ema(c, 50), rsi=_rsi(c), atr=_atr(h, l, c),
        hi50=pd.Series(h).rolling(50, min_periods=1).max().to_numpy(),
        lo50=pd.Series(l).rolling(50, min_periods=1).min().to_numpy(),
        train=(0, a), val=(a, b), test=(b, n),
        name=name or path.stem, spread=float(spread), spec=spec or {},
    )
    return m


def load_markets_file(root: Path, cfg: dict) -> dict:
    """markets.yaml (broker + markets) plus exact overrides from data/broker_specs.json if present."""
    import json
    import yaml
    f = Path(cfg.get("markets_file", "markets.yaml"))
    f = f if f.is_absolute() else root / f
    mf = yaml.safe_load(f.read_text(encoding="utf-8"))
    over = root / "data" / "broker_specs.json"
    if over.exists():
        for name, ov in json.loads(over.read_text(encoding="utf-8")).items():
            if name in mf["markets"]:
                mf["markets"][name].update(ov)
    return mf


def market_specs(cfg: dict, root: Path) -> list[dict]:
    """Markets to trade: cfg['train_markets'] (names in markets.yaml), or the older 'markets' / 'data_file' style."""
    if cfg.get("train_markets"):
        mf = load_markets_file(root, cfg)
        acct = cfg.get("account_type", "standard")
        out = []
        for name in cfg["train_markets"]:
            if name not in mf["markets"]:
                raise ValueError(f"Market '{name}' is not in markets.yaml.")
            mk = dict(mf["markets"][name])
            if "spread_price" in mk:  # exact current spread from MT5
                spread = float(mk["spread_price"])
            else:
                spreads = mk.get("spread", {})
                spread = float(spreads.get(acct, spreads.get("standard", 0.0))) * float(mk.get("pip", 1.0))
            mk["name"] = name
            out.append({"path": root / "data" / f"{name}_H1.csv", "spread": spread, "name": name,
                        "spec": mk, "broker": mf["broker"]})
        return out
    specs = cfg.get("markets") or [{"file": cfg["data_file"], "spread": cfg.get("spread", 0.0)}]
    out = []
    for sp in specs:
        f = Path(sp["file"])
        out.append({"path": f if f.is_absolute() else root / f, "spread": float(sp.get("spread", 0.0)),
                    "name": sp.get("name") or f.stem.split("_")[0], "spec": {}, "broker": {}})
    return out


def load_markets(cfg: dict, root: Path) -> list[Market]:
    out = []
    for sp in market_specs(cfg, root):
        spec = dict(sp["spec"])
        spec["_broker"] = sp["broker"]
        out.append(load_market(sp["path"], tuple(cfg["split"]), sp["name"], sp["spread"], spec))
    return out


def sample_window(m: Market, rng: np.random.Generator, bars: int) -> tuple[int, int]:
    lo, hi = m.train[0] + WARMUP, m.train[1] - bars
    if hi <= lo:
        raise ValueError(
            f"Not enough training data: the train part has {m.train[1] - m.train[0]} bars but a season "
            f"needs {bars + WARMUP}. Use a longer data file or lower window_bars in config.yaml."
        )
    s = int(rng.integers(lo, hi))
    return s, s + bars


def segment(m: Market, which: str, max_bars: int | None = None) -> tuple[int, int]:
    a, b = getattr(m, which)
    s = a + WARMUP
    e = b if max_bars is None else min(b, s + max_bars)
    if e - s < 50:
        raise ValueError(f"The {which} part of the data is too short. Use a longer data file.")
    return s, e
