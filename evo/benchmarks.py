"""Benchmark traders: simple, free (no Claude calls) yardsticks that every champion must beat.

  buy_hold   go long at the start with 1:1 exposure (position value = account size) and hold
  trend      EMA20/EMA50 trend rule: long above, short below, 1% risk, 2 ATR stop, reverses on a cross
  random     coin-flip entries, 1% risk, 2 ATR stop, 3 ATR target (shows what pure luck looks like)

They trade under exactly the same broker costs as the agents (spread, commission, swaps, margin).
"""
from __future__ import annotations

import numpy as np

from .data import Market
from .sim import Account, fitness, metrics

BENCHMARKS = {"buy_hold": "Buy & hold", "trend": "Trend rule", "random": "Random trader"}


def _buy_hold(acct: Account, m: Market, start: int, end: int) -> int:
    i = start
    mid = m.c[i]
    q = acct.q2usd(mid)
    lots = acct.round_lots(acct.equity(mid) / (acct.contract * mid * q))
    lots = min(lots, acct.round_lots(acct.equity(mid) / acct.margin_per_lot(mid) * 0.98))
    if lots >= max(acct.lot_min, 1e-9):
        units = lots * acct.contract
        acct.pos = {"side": "long", "dir": 1, "entry": mid + acct.spread / 2, "units": units, "lots": lots,
                    "risk": acct.equity(mid) * 0.01, "stop": -1e18, "target": None, "bar": i,
                    "reason": "buy and hold", "comm": lots * acct.commission_side, "swap": 0.0}
        acct.cash -= acct.pos["comm"]
        acct.costs["commission"] += acct.pos["comm"]
        acct.costs["spread"] += units * acct.spread * q
    for k in range(start, end):
        if k > start:
            acct.charge_swap(k, m)
        acct.check_exits(k, m)
        acct.mark(m.c[k])
    return 0


def _rule(acct: Account, m: Market, start: int, end: int, kind: str) -> int:
    rng = np.random.default_rng(start * 7919 + len(m) % 9973)  # reproducible per season
    every = 4
    for k in range(start, end):
        if k > start:
            acct.charge_swap(k, m)
        acct.check_exits(k, m)
        acct.mark(m.c[k])
        if acct.busted:
            acct.curve += [acct.cash] * (end - 1 - k)
            break
        if (k - start) % every or k == end - 1:
            continue
        if kind == "trend":
            want = "long" if m.ema20[k] > m.ema50[k] else "short"
            if acct.pos and acct.pos["side"] != want:
                acct.close(k, m.c[k], "trend flipped")
            if not acct.pos:
                acct.open(want, k, m, 1.0, 2.0, 0.0, "EMA20/50 trend")
        else:
            if not acct.pos and rng.random() < 0.25:
                acct.open("long" if rng.random() < 0.5 else "short", k, m, 1.0, 2.0, 3.0, "coin flip")
    return 0


def run_benchmark(kind: str, m: Market, start: int, end: int, cfg: dict) -> dict:
    acct = Account(cfg, m)
    if kind == "buy_hold":
        _buy_hold(acct, m, start, end)
    else:
        _rule(acct, m, start, end, kind)
    if acct.pos:
        acct.close(end - 1, m.c[end - 1], "season end")
        acct.curve[-1] = max(acct.cash, 0.0)
    mt = metrics(acct)
    mt["decisions"] = 0
    return {"kind": kind, "metrics": mt, "fitness": fitness(mt, {**cfg, "min_trades": 0}, 0)}


def run_all(m: Market, start: int, end: int, cfg: dict) -> dict:
    return {k: run_benchmark(k, m, start, end, cfg) for k in BENCHMARKS}


def exam(markets: list[Market], segs: list[tuple[int, int]], cfg: dict) -> dict:
    """Benchmarks over the same val/test slices as an agent's exam, averaged across markets."""
    out = {}
    for k in BENCHMARKS:
        rs = [run_benchmark(k, mk, s, e, cfg) for mk, (s, e) in zip(markets, segs)]
        out[k] = {"fitness": float(np.mean([r["fitness"] for r in rs])),
                  "return_pct": float(np.mean([r["metrics"]["return_pct"] for r in rs])),
                  "max_dd_pct": float(np.mean([r["metrics"]["max_dd_pct"] for r in rs])),
                  "per_market": {mk.name: round(r["fitness"], 2) for mk, r in zip(markets, rs)}}
    return out


def verdict(fit: float, bench: dict) -> dict:
    best_k = max(bench, key=lambda k: bench[k]["fitness"])
    best = bench[best_k]["fitness"]
    return {"beats_all": bool(fit > best), "best_benchmark": BENCHMARKS[best_k], "best_benchmark_fitness": round(best, 2),
            "margin": round(fit - best, 2)}
