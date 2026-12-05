"""Paper-trading account with realistic broker conditions (modelled on XM by default):
lots and lot steps, spread, commission per lot, leverage and margin, stop-out, overnight swaps
(triple on a set weekday) and negative balance protection. All money is in USD."""
from __future__ import annotations

import math

import numpy as np

from .data import Market

WEEKDAY = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}


class Account:
    def __init__(self, cfg: dict, m: Market):
        spec = m.spec or {}
        broker = spec.get("_broker") or {}
        self.start = self.cash = float(cfg["start_equity"])
        self.spread = m.spread
        self.contract = float(spec.get("contract", 1.0))
        acct = cfg.get("account_type", "standard")
        comm = float(broker.get("account_types", {}).get(acct, {}).get("commission_per_lot_side", 0.0))
        self.commission_side = comm if spec.get("commission", False) else 0.0
        lev = float(cfg.get("leverage", cfg.get("max_leverage", 30)))
        self.leverage = min(lev, float(spec.get("max_leverage", lev)))  # the instrument's own limit can be lower
        self.lot_min = float(broker.get("lot_min", 0.0))
        self.lot_step = float(broker.get("lot_step", 0.0))
        self.stop_out = float(broker.get("stop_out_pct", 0.0))
        self.nbp = bool(broker.get("negative_balance_protection", True))
        self.quote = spec.get("quote", "USD")
        self.swap_pct = spec.get("swap_pct") or {}
        self.swap_points = spec.get("swap_points")  # exact, from MT5: {"long": x, "short": y, "point": p}
        self.rollover = broker.get("rollover_hour_utc")
        self.triple = WEEKDAY.get(str(spec.get("triple", "none")).lower())
        self.pos: dict | None = None
        self.trades: list[dict] = []
        self.curve: list[float] = []
        self.costs = {"spread": 0.0, "commission": 0.0, "swap": 0.0}
        self.stopouts = 0
        self.busted = False
        self.skipped = 0  # trades refused: below minimum lot or not enough margin

    # ---------- money helpers
    def q2usd(self, price: float) -> float:
        if self.quote == "USD":
            return 1.0
        if self.quote == "inverse":
            return 1.0 / price
        return float(self.quote)

    def margin_per_lot(self, price: float) -> float:
        return self.contract * price * self.q2usd(price) / self.leverage

    def round_lots(self, lots: float) -> float:
        if self.lot_step > 0:
            lots = math.floor(lots / self.lot_step + 1e-9) * self.lot_step
        return round(lots, 6)

    # ---------- state
    def unrealized(self, price: float) -> float:
        p = self.pos
        if not p:
            return 0.0
        exit_px = price - p["dir"] * self.spread / 2
        return p["dir"] * (exit_px - p["entry"]) * p["units"] * self.q2usd(price)

    def equity(self, price: float) -> float:
        return self.cash + self.unrealized(price)

    def margin_used(self, price: float) -> float:
        return self.pos["lots"] * self.margin_per_lot(price) if self.pos else 0.0

    def margin_level(self, price: float) -> float | None:
        mu = self.margin_used(price)
        return self.equity(price) / mu * 100 if mu > 0 else None

    def mark(self, price: float) -> None:
        self.curve.append(max(self.equity(price), 0.0) if self.nbp else self.equity(price))

    def drawdown_pct(self) -> float:
        if not self.curve:
            return 0.0
        eq = np.maximum(np.array(self.curve), 1e-9)
        peak = np.maximum.accumulate(eq)
        return float(((peak - eq) / peak).max() * 100)

    # ---------- actions
    def open(self, side: str, i: int, m: Market, risk_pct: float, stop_atr: float,
             target_atr: float, reason: str, size_pct: float | None = None) -> bool:
        """With stop_atr > 0 the size comes from risk_pct; with no stop it comes from size_pct (position value
        as % of equity). Margin and stop-out apply either way."""
        if self.pos or self.busted:
            return False
        atr = m.atr[i]
        if not np.isfinite(atr) or atr <= 0:
            return False
        d = 1 if side == "long" else -1
        mid = m.c[i]
        entry = mid + d * self.spread / 2
        q = self.q2usd(mid)
        eq = self.equity(mid)
        if stop_atr and stop_atr > 0:
            stop_dist = stop_atr * atr
            lots = eq * risk_pct / 100 / (stop_dist * q) / self.contract
        else:
            stop_dist = None
            lots = eq * (size_pct or 100.0) / 100 / (mid * q) / self.contract
        max_lots = eq / self.margin_per_lot(mid)  # can't use more margin than equity
        lots = self.round_lots(min(lots, max_lots * 0.98))
        if lots <= 0 or lots < self.lot_min:
            self.skipped += 1
            return False
        units = lots * self.contract
        comm = lots * self.commission_side
        self.cash -= comm
        self.costs["commission"] += comm
        self.costs["spread"] += units * self.spread * q
        self.pos = {
            "side": side, "dir": d, "entry": entry, "units": units, "lots": lots,
            # without a stop, "1R" is counted as 2 ATR so results stay comparable
            "risk": units * (stop_dist or 2 * atr) * q,
            "stop": entry - d * stop_dist if stop_dist else -d * 1e18,
            "target": entry + d * target_atr * atr if target_atr > 0 else None,
            "bar": i, "reason": reason[:200], "comm": comm, "swap": 0.0,
        }
        return True

    def close(self, i: int, price_mid: float, why: str, raw_fill: float | None = None) -> dict:
        p = self.pos
        fill = raw_fill if raw_fill is not None else price_mid
        exit_px = fill - p["dir"] * self.spread / 2
        gross = p["dir"] * (exit_px - p["entry"]) * p["units"] * self.q2usd(fill)
        comm = p["lots"] * self.commission_side
        self.cash += gross - comm
        self.costs["commission"] += comm
        net = gross - comm - p["comm"] + p["swap"]  # swap was already booked to cash night by night
        t = {
            "side": p["side"], "bars": i - p["bar"], "lots": p["lots"], "pnl": net,
            "R": net / p["risk"] if p["risk"] else 0.0, "exit": why, "reason": p["reason"],
            "swap": p["swap"], "commission": comm + p["comm"],
        }
        self.trades.append(t)
        self.pos = None
        if self.cash <= 0:
            self.busted = True
            if self.nbp:
                self.cash = 0.0  # negative balance protection
        return t

    def tighten_stop(self, i: int, m: Market, new_stop_atr: float) -> bool:
        p = self.pos
        if not p or new_stop_atr <= 0:
            return False
        new_stop = m.c[i] - p["dir"] * new_stop_atr * m.atr[i]
        if (p["dir"] == 1 and new_stop > p["stop"]) or (p["dir"] == -1 and new_stop < p["stop"]):
            p["stop"] = new_stop
            return True
        return False

    def charge_swap(self, i: int, m: Market) -> float:
        """Overnight financing when a position is held through the rollover hour (3x on the triple day)."""
        p = self.pos
        if not p or self.rollover is None or m.hour is None or i == 0:
            return 0.0
        h0, h1, r = m.hour[i - 1], m.hour[i], self.rollover
        crossed = (h0 < r <= h1) if h1 >= h0 else (h0 < r or r <= h1)
        if not crossed:
            return 0.0
        nights = 3 if self.triple is not None and m.weekday[i - 1] == self.triple else 1
        price = m.c[i]
        side = "long" if p["dir"] == 1 else "short"
        if self.swap_points:
            amt = float(self.swap_points.get(side, 0)) * float(self.swap_points.get("point", 0)) \
                * p["units"] * self.q2usd(price)
        else:
            notional = p["units"] * price * self.q2usd(price)
            amt = notional * float(self.swap_pct.get(side, 0.0)) / 100 / 360
        amt *= nights
        self.cash += amt
        p["swap"] += amt
        self.costs["swap"] += amt
        return amt

    def check_stop_out(self, i: int, m: Market) -> dict | None:
        """Force-close when equity / used margin falls to the stop-out level at the bar's worst price."""
        p = self.pos
        if not p or self.stop_out <= 0:
            return None
        worst = m.l[i] if p["dir"] == 1 else m.h[i]
        lvl = self.margin_level(worst)
        if lvl is not None and lvl <= self.stop_out:
            self.stopouts += 1
            return self.close(i, worst, "STOP-OUT (margin)", worst)
        return None

    def check_exits(self, i: int, m: Market) -> dict | None:
        """Called at the start of bar i for a position opened earlier. Stop wins ties (conservative)."""
        p = self.pos
        if not p:
            return None
        o, h, l = m.o[i], m.h[i], m.l[i]
        stop, tgt = p["stop"], p["target"]
        if p["dir"] == 1:
            if o <= stop:
                return self.close(i, o, "stop (gap)", o)
            if l <= stop:
                return self.close(i, stop, "stop", stop)
            if tgt is not None and o >= tgt:
                return self.close(i, o, "target (gap)", o)
            if tgt is not None and h >= tgt:
                return self.close(i, tgt, "target", tgt)
        else:
            if o >= stop:
                return self.close(i, o, "stop (gap)", o)
            if h >= stop:
                return self.close(i, stop, "stop", stop)
            if tgt is not None and o <= tgt:
                return self.close(i, o, "target (gap)", o)
            if tgt is not None and l <= tgt:
                return self.close(i, tgt, "target", tgt)
        return self.check_stop_out(i, m)


def metrics(acct: Account) -> dict:
    eq = acct.curve[-1] if acct.curve else acct.start
    trades = acct.trades
    wins = [t for t in trades if t["pnl"] > 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in trades if t["pnl"] <= 0)
    return {
        "return_pct": (eq / acct.start - 1) * 100,
        "max_dd_pct": acct.drawdown_pct(),
        "trades": len(trades),
        "win_rate": len(wins) / len(trades) if trades else 0.0,
        "avg_R": float(np.mean([t["R"] for t in trades])) if trades else 0.0,
        "profit_factor": gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0),
        "spread_cost": round(acct.costs["spread"], 2),
        "commission": round(acct.costs["commission"], 2),
        "swap": round(acct.costs["swap"], 2),
        "stopouts": acct.stopouts,
        "busted": acct.busted,
        "skipped": acct.skipped,
    }


def fitness(mt: dict, cfg: dict, decisions: int = 0) -> float:
    metabolism = cfg.get("metabolism_per_100_decisions", 0.0) * decisions / 100  # thinking costs energy
    if mt["trades"] == 0 and cfg.get("min_trades", 0) > 0:
        # never trading is not a strategy: rank below any normal trading result (only a wiped-out account is worse)
        return float(cfg.get("zero_trade_fitness", -20.0)) - metabolism
    inactivity = max(0, cfg["min_trades"] - mt["trades"]) * 1.5
    blowup = 25.0 if mt.get("busted") else 0.0  # wiping out the account is the worst possible outcome
    return mt["return_pct"] - cfg["drawdown_penalty"] * mt["max_dd_pct"] - inactivity - metabolism - blowup
