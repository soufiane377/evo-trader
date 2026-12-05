"""Collect hourly chart data (and, from MT5, your broker's exact trading conditions) into data/.

  python fetch_data.py                 Yahoo Finance, last ~2 years of H1 for every market in markets.yaml
  python fetch_data.py EURUSD XAUUSD   only these
  python fetch_data.py --mt5           your MetaTrader 5 terminal (Windows, MT5 open and logged in to e.g. XM):
                                       years of H1 history PLUS data/broker_specs.json with that account's real
                                       contract sizes, swaps, current spreads and leverage per symbol

Bars are saved in MT5 export format, so the rest of the project treats every source the same way.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_markets() -> dict:
    return yaml.safe_load((ROOT / "markets.yaml").read_text(encoding="utf-8"))["markets"]


MARKETS = load_markets()


def save(name: str, df: pd.DataFrame, source: str, out_dir: Path = DATA) -> Path:
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[~df.index.duplicated(keep="last")].sort_index()
    flat = (df["high"] == df["low"]).mean()
    out = Path(out_dir) / f"{name}_H1.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame({
        "<DATE>": df.index.strftime("%Y.%m.%d"), "<TIME>": df.index.strftime("%H:%M:%S"),
        "<OPEN>": df["open"].values, "<HIGH>": df["high"].values,
        "<LOW>": df["low"].values, "<CLOSE>": df["close"].values,
    }).to_csv(tmp, sep="\t", index=False)
    tmp.replace(out)
    print(f"{name:7s} {len(df):6,} bars  {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}  "
          f"({source}{', %.0f%% flat bars' % (flat * 100) if flat > 0.02 else ''}) -> {out.name}", flush=True)
    return out


def from_yahoo(names: list[str], out_dir: Path = DATA) -> list[Path]:
    import yfinance as yf
    written = []
    for name in names:
        try:
            df = yf.download(MARKETS[name]["yahoo"], interval="1h", period="730d", progress=False, auto_adjust=False)
        except Exception as e:  # one bad ticker shouldn't stop the rest
            print(f"{name}: download failed ({e})", flush=True)
            continue
        if df is None or df.empty:
            print(f"{name}: no data returned (Yahoo may be rate-limiting, try again in a minute)", flush=True)
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(None)  # UTC
        written.append(save(name, df, "Yahoo, UTC", out_dir))
    return written


def from_mt5(names: list[str], bars: int, out_dir: Path = DATA) -> list[Path]:
    import MetaTrader5 as mt5  # pip install MetaTrader5 (Windows only)
    if not mt5.initialize():
        raise SystemExit(f"Could not connect to MetaTrader 5 (is it open and logged in?): {mt5.last_error()}")
    written, specs = [], {}
    try:
        info = mt5.account_info()
        acct_lev = float(getattr(info, "leverage", 0) or 0)
        print(f"Connected: {getattr(info, 'company', '?')}, account leverage 1:{acct_lev:g}, "
              f"currency {getattr(info, 'currency', '?')}")
        for name in names:
            sym = MARKETS[name]["mt5"]
            if not mt5.symbol_select(sym, True):
                print(f"{name}: symbol '{sym}' not found at your broker (names vary, e.g. {sym}# or {sym}.r). "
                      f"Change 'mt5:' for {name} in markets.yaml. Skipped.")
                continue
            rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_H1, 0, bars)
            if rates is None or len(rates) == 0:
                print(f"{name}: no bars returned: {mt5.last_error()}")
                continue
            df = pd.DataFrame(rates)
            df.index = pd.to_datetime(df["time"], unit="s")
            written.append(save(name, df, "MT5, broker server time", out_dir))

            si = mt5.symbol_info(sym)
            tick = mt5.symbol_info_tick(sym)
            if si is None or tick is None:
                continue
            price = float(tick.ask or tick.bid or df["close"].iloc[-1])
            sp = {"contract": float(si.trade_contract_size), "spread_price": float(si.spread) * float(si.point),
                  "mt5_volume_min": float(si.volume_min), "mt5_volume_step": float(si.volume_step)}
            margin = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, sym, 1.0, price)
            profit_1pt = mt5.order_calc_profit(mt5.ORDER_TYPE_BUY, sym, 1.0, price, price + float(si.point))
            if margin and margin > 0 and profit_1pt:
                # value of 1 lot in account currency, from what 1 point is worth -> effective leverage
                notional = profit_1pt / float(si.point) * price
                sp["max_leverage"] = round(notional / margin, 1)
            if si.swap_mode == 1:  # SYMBOL_SWAP_MODE_POINTS
                sp["swap_points"] = {"long": float(si.swap_long), "short": float(si.swap_short), "point": float(si.point)}
            triple = {0: "sun", 1: "mon", 2: "tue", 3: "wed", 4: "thu", 5: "fri", 6: "sat"}.get(int(si.swap_rollover3days))
            if triple:
                sp["triple"] = triple
            specs[name] = sp
            print(f"        spec: contract {sp['contract']:g}, spread {sp['spread_price']:g}, "
                  f"leverage 1:{sp.get('max_leverage', '?')}, swap {sp.get('swap_points', 'n/a')}")
    finally:
        mt5.shutdown()
    if specs:
        f = Path(out_dir) / "broker_specs.json"
        f.write_text(json.dumps(specs, indent=1), encoding="utf-8")
        print(f"Saved your broker's exact conditions for {len(specs)} markets -> {f}")
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt5", action="store_true", help="pull from your MetaTrader 5 terminal instead of Yahoo")
    ap.add_argument("--bars", type=int, default=50000, help="MT5 only: how many H1 bars to pull per symbol")
    ap.add_argument("symbols", nargs="*", default=list(MARKETS), help=f"any of {', '.join(MARKETS)}")
    a = ap.parse_args()
    from_mt5(a.symbols, a.bars) if a.mt5 else from_yahoo(a.symbols)
