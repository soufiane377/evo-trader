"""Every prompt and tool schema Claude sees. Edit wording here to change how agents think."""
from __future__ import annotations

import json

import numpy as np

from .data import WEEKDAYS, Market
from .genome import Genome

# ---------------------------------------------------------------- tools
DECIDE_TOOL = {
    "name": "decide",
    "description": "Submit your trading decision for this bar.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["buy", "sell", "close", "hold"],
                       "description": "buy/sell opens a position (or reverses an opposite one); close exits; hold does nothing."},
            "risk_pct": {"type": "number", "description": "With a stop: percent of equity to lose if the stop is hit (sets the size)."},
            "stop_atr": {"type": "number", "description": "Optional stop-loss distance in ATR multiples (0.3-10). Leave out or 0 for no stop (then size_pct sets the size)."},
            "size_pct": {"type": "number", "description": "Without a stop: position value as % of equity (e.g. 100 = 1x, 500 = 5x). Margin limits still apply."},
            "target_atr": {"type": "number", "description": "Take-profit distance in ATR multiples (0.5-10). 0 = no fixed target."},
            "new_stop_atr": {"type": "number", "description": "Optional, while in a position: move the stop to this many ATR from the current price (only applied if it tightens risk)."},
            "note_to_self": {"type": "string", "description": "Short memory carried to your next decision (max 200 chars)."},
            "reason": {"type": "string", "description": "One sentence: why."},
        },
        "required": ["action", "reason"],
    },
}

LESSONS_TOOL = {
    "name": "record_lessons",
    "description": "Record what this season taught you.",
    "input_schema": {
        "type": "object",
        "properties": {
            "lessons": {"type": "array", "items": {"type": "string"}, "maxItems": 2,
                        "description": "1-2 concrete, reusable lessons (max 160 chars each). No generic advice."},
        },
        "required": ["lessons"],
    },
}

BREED_TOOL = {
    "name": "create_agents",
    "description": "Create the agents of the next generation.",
    "input_schema": {
        "type": "object",
        "properties": {
            "breeder_notes": {"type": "string", "description": "2-4 sentences: what you saw in the results and your plan for this generation."},
            "agents": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Short memorable nickname, unique in the population."},
                        "origin": {"type": "string", "enum": ["founder", "mutation", "crossover", "wildcard"]},
                        "parents": {"type": "array", "items": {"type": "string"}, "description": "Parent agent ids (1 for mutation, 2 for crossover, none otherwise)."},
                        "playbook": {"type": "string", "description": "The full trading playbook, max 900 chars."},
                        "max_risk_pct": {"type": "number"},
                        "decide_every": {"type": "integer"},
                        "lookback": {"type": "integer"},
                        "change_note": {"type": "string", "description": "What changed vs the parent(s) and why (max 160 chars)."},
                    },
                    "required": ["name", "origin", "parents", "playbook", "max_risk_pct", "decide_every", "lookback", "change_note"],
                },
            },
        },
        "required": ["breeder_notes", "agents"],
    },
}


# ---------------------------------------------------------------- trader
def costs_block(cfg: dict, m: Market, acct) -> str:
    """The broker conditions the agent trades under, in words it can reason about."""
    atr_med = float(np.nanmedian(m.atr[m.train[0]:m.train[1]]))
    spec = m.spec or {}
    broker = spec.get("_broker") or {}
    acct_label = broker.get("account_types", {}).get(cfg.get("account_type", "standard"), {}).get("label", "")
    lines = [f"- Broker: {broker.get('name', 'simulated')} {acct_label}. Account ${cfg['start_equity']:,.0f}, "
             f"leverage 1:{acct.leverage:g} on this market."]
    lines.append(f"- Spread: about {m.spread / atr_med:.2f} ATR per round trip (paid on every entry).")
    if acct.commission_side:
        lines.append(f"- Commission: ${acct.commission_side:.2f} per lot per side.")
    if acct.rollover is not None and m.hour is not None:
        if acct.swap_points:
            sw = f"long {acct.swap_points.get('long', 0)} / short {acct.swap_points.get('short', 0)} points per lot per night"
        else:
            sw = f"long {acct.swap_pct.get('long', 0):+.1f}% / short {acct.swap_pct.get('short', 0):+.1f}% per year of position value"
        tri = {0: "Mondays", 1: "Tuesdays", 2: "Wednesdays", 3: "Thursdays", 4: "Fridays"}.get(acct.triple)
        lines.append(f"- Overnight swap ({sw}; negative = you pay), charged when holding through "
                     f"{acct.rollover:02d}:00 UTC{f', 3x on {tri}' if tri else ''}.")
    if acct.stop_out:
        lines.append(f"- Margin: stop-out closes your position if equity falls to {acct.stop_out:g}% of used margin. "
                     f"Position size is cut if margin is short. Minimum size {acct.lot_min:g} lot.")
    return "\n".join(lines)


def trader_system(g: Genome, cfg: dict, m: Market, acct=None) -> str:
    lessons = "\n".join(f"- {s}" for s in g.lessons) or "- (none yet)"
    if acct is None:
        from .sim import Account
        acct = Account(cfg, m)
    costs = costs_block(cfg, m, acct)
    return f"""You are "{g.name}", an autonomous trading agent in an evolutionary trading lab.
You trade one anonymized market. Prices are rebased so each season starts near 100, and the symbol and dates are hidden on purpose. Don't try to guess them; judge only what you see.

WHO YOU ARE (your personality and instincts, inherited from your ancestors; not a rulebook. Think freely, act on anything you notice, and use your own judgment every bar):
{g.playbook}

LESSONS FROM YOUR ANCESTORS AND YOUR OWN PAST:
{lessons}

THE ONLY FIXED RULES (the market's, enforced by the system):
- Size a trade either with a stop (risk_pct up to {g.params['max_risk_pct']}% of equity) or without a stop (size_pct = position value as % of equity). Your broker's margin limits and stop-out always apply.
- One position at a time. Stops and targets are executed automatically between your decisions.
- You are consulted every {g.params['decide_every']} bar(s).

REAL TRADING COSTS (simulated like a real broker account):
{costs}

HOW YOU ARE JUDGED: fitness = return% - {cfg['drawdown_penalty']} x max drawdown% - {cfg.get('metabolism_per_100_decisions', 0)} per 100 decisions (thinking costs energy), and fewer than {cfg['min_trades']} trades in a season is penalized. The fittest agents survive and reproduce; the rest die.

The "Precomputed" numbers in each message are exact: use them instead of estimating from the bar table.
Traders who never trade die: a season with zero trades scores {cfg.get('zero_trade_fitness', -20)}.

Always answer by calling the `decide` tool."""


def _fmt(x: float) -> str:
    return f"{x:.3f}"


FEATURE_LIST = ("N-bar change in ATR (1, 3, 5, 8, 12, 20 bars), up/down close streak, prior N-bar high/low "
                "excluding the current bar (5, 10, 20, 50) and the distance to them in ATR, window high/low and "
                "position in it, last-bar candle (range in ATR, body %, close position %, wicks %, bull/bear, inside "
                "bar), EMA20/EMA50 gap and EMA20 slope in ATR, distance from EMA20 in ATR, RSI14, 20-bar regression "
                "slope in ATR per bar and its R2")


def features_block(m: Market, i: int, factor: float, lookback: int) -> str:
    """Exact numbers the playbooks ask for, so the agent never has to do arithmetic on the price table."""
    c, h, l, o, atr = m.c, m.h, m.l, m.o, m.atr[i]
    if not np.isfinite(atr) or atr <= 0:
        return "Precomputed: not available for this bar."
    a = lambda x: f"{x / atr:+.2f}"
    chg = " | ".join(f"{n}b {a(c[i] - c[max(0, i - n)])}" for n in (1, 3, 5, 8, 12, 20))
    up = dn = 0
    k = i
    while k > 0 and c[k] > c[k - 1]:
        up += 1
        k -= 1
    k = i
    while k > 0 and c[k] < c[k - 1]:
        dn += 1
        k -= 1
    prior = []
    for n in (5, 10, 20, 50):
        s0 = max(0, i - n)
        hi, lo = float(np.max(h[s0:i])) if i > s0 else h[i], float(np.min(l[s0:i])) if i > s0 else l[i]
        prior.append(f"{n}b high {_fmt(hi * factor)} ({a(c[i] - hi)} ATR from close), low {_fmt(lo * factor)} ({a(c[i] - lo)})")
    w0 = max(0, i - lookback + 1)
    wh, wl = float(np.max(h[w0:i + 1])), float(np.min(l[w0:i + 1]))
    wpos = (c[i] - wl) / (wh - wl) * 100 if wh > wl else 50
    rng = h[i] - l[i]
    if rng > 0:
        body = abs(c[i] - o[i]) / rng * 100
        cpos = (c[i] - l[i]) / rng * 100
        uw = (h[i] - max(c[i], o[i])) / rng * 100
        lw = (min(c[i], o[i]) - l[i]) / rng * 100
    else:
        body = cpos = uw = lw = 0.0
    inside = i > 0 and h[i] < h[i - 1] and l[i] > l[i - 1]
    prev_rng = (h[i - 1] - l[i - 1]) / atr if i > 0 else 0
    y = c[max(0, i - 19): i + 1]
    if len(y) >= 5:
        xs = np.arange(len(y))
        slope, icpt = np.polyfit(xs, y, 1)
        fit = slope * xs + icpt
        ss = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - float(np.sum((y - fit) ** 2)) / ss if ss > 0 else 0.0
        reg = f"slope {slope / atr:+.3f} ATR/bar, R2 {r2:.2f}, close {a(c[i] - fit[-1])} ATR from the line"
    else:
        reg = "n/a"
    ema_slope = m.ema20[i] - m.ema20[max(0, i - 5)]
    return (f"Precomputed (exact; use these numbers for your rules, do not estimate from the table):\n"
            f"- Change in ATR: {chg}\n"
            f"- Streak: {up} up closes, {dn} down closes in a row\n"
            f"- Prior highs/lows (excluding this bar): " + "; ".join(prior) + "\n"
            f"- Window ({i - w0 + 1} bars incl. this one): high {_fmt(wh * factor)}, low {_fmt(wl * factor)}, close at {wpos:.0f}% of it\n"
            f"- Last bar: {'bullish' if c[i] > o[i] else 'bearish' if c[i] < o[i] else 'doji'}, range {rng / atr:.2f} ATR "
            f"(previous bar {prev_rng:.2f} ATR), body {body:.0f}% of range, close at {cpos:.0f}% of range, upper wick "
            f"{uw:.0f}%, lower wick {lw:.0f}%{', INSIDE BAR' if inside else ''}\n"
            f"- Trend: EMA20-EMA50 gap {a(m.ema20[i] - m.ema50[i])} ATR, EMA20 5-bar slope {a(ema_slope)} ATR, "
            f"close {a(c[i] - m.ema20[i])} ATR from EMA20, RSI14 {m.rsi[i]:.1f}\n"
            f"- 20-bar regression: {reg}")


def trader_user(g: Genome, m: Market, i: int, start: int, end: int, factor: float,
                acct, note: str, cfg: dict) -> str:
    lb = g.params["lookback"]
    a = max(0, i - lb + 1)
    rows = [f"{_fmt(m.o[k]*factor)} {_fmt(m.h[k]*factor)} {_fmt(m.l[k]*factor)} {_fmt(m.c[k]*factor)}"
            for k in range(a, i + 1)]
    c = m.c[i]
    rng = m.hi50[i] - m.lo50[i]
    pos_in_range = (c - m.lo50[i]) / rng * 100 if rng > 0 else 50
    ch10 = (c / m.c[max(0, i - 10)] - 1) * 100
    ch50 = (c / m.c[max(0, i - 50)] - 1) * 100

    when = ""
    if cfg.get("show_session_time", True) and m.hour is not None:
        when = f" | {WEEKDAYS[m.weekday[i]]} {m.hour[i]:02d}:00"

    p = acct.pos
    if p:
        atr = m.atr[i]
        r_open = acct.unrealized(c) / p["risk"] if p["risk"] else 0
        tgt = f"{_fmt(p['target']*factor)} ({abs(p['target']-c)/atr:.1f} ATR away)" if p["target"] else "none"
        lvl = acct.margin_level(c)
        pos = (f"{p['side'].upper()} {p['lots']:g} lots for {i - p['bar']} bars | entry {_fmt(p['entry']*factor)} | "
               f"stop {_fmt(p['stop']*factor)} ({abs(c-p['stop'])/atr:.1f} ATR away) | target {tgt} | open P&L {r_open:+.2f}R"
               f" | swap so far ${p['swap']:+.2f}" + (f" | margin level {lvl:.0f}%" if lvl is not None else ""))
    else:
        pos = "FLAT"

    eq_pct = (acct.equity(c) / acct.start - 1) * 100
    wins = sum(1 for t in acct.trades if t["pnl"] > 0)
    last = ", ".join(f"{t['R']:+.1f}R ({t['exit']})" for t in acct.trades[-5:]) or "none"

    return f"""Bar {i - start + 1} of {end - start}{when}
Last {len(rows)} bars, oldest to newest (O H L C):
{chr(10).join(rows)}

Indicators now: EMA20 {_fmt(m.ema20[i]*factor)} | EMA50 {_fmt(m.ema50[i]*factor)} | RSI14 {m.rsi[i]:.0f} | ATR14 {_fmt(m.atr[i]*factor)} ({m.atr[i]/c*100:.3f}% of price)
50-bar range: high {_fmt(m.hi50[i]*factor)}, low {_fmt(m.lo50[i]*factor)}, price at {pos_in_range:.0f}% of range | change: 10 bars {ch10:+.2f}%, 50 bars {ch50:+.2f}%
Position: {pos}
Account: equity {eq_pct:+.2f}% vs start | max drawdown {acct.drawdown_pct():.2f}% | trades {len(acct.trades)} ({wins} wins) | last: {last}
{features_block(m, i, factor, lb)}
Your note from last time: {note or '(none)'}"""


# ---------------------------------------------------------------- reflection
def reflect_system(g: Genome) -> str:
    return (f'You are "{g.name}", a trading agent reviewing the season you just finished. '
            f"Your playbook was:\n{g.playbook}\n\nAnswer only by calling `record_lessons`.")


def reflect_user(g: Genome, result: dict, survived: bool) -> str:
    mt = result["metrics"]
    log = "\n".join(
        f"- {t['side']} {t.get('lots', 0):g} lots, {t['bars']} bars, {t['R']:+.2f}R (swap ${t.get('swap', 0):+.2f}), exit {t['exit']} | entry reason: {t['reason']}"
        for t in result["trades"][-15:]
    ) or "- no trades"
    fate = ("You SURVIVED and will live another season. What should you keep doing or change?"
            if survived else
            "You DID NOT SURVIVE. What mistake should your descendants and other agents never repeat?")
    costs = (f"Costs: spread ${mt.get('spread_cost', 0):,.2f}, commission ${mt.get('commission', 0):,.2f}, "
             f"swap ${mt.get('swap', 0):+,.2f}; margin stop-outs {mt.get('stopouts', 0)}"
             f"{'; ACCOUNT WIPED OUT' if mt.get('busted') else ''}.")
    return (f"Season result: return {mt['return_pct']:+.2f}%, max drawdown {mt['max_dd_pct']:.2f}%, "
            f"{mt['trades']} trades, win rate {mt['win_rate']:.0%}, avg {mt['avg_R']:+.2f}R, fitness {result['fitness']:+.2f}.\n"
            f"{costs}\n"
            f"Trades:\n{log}\n\n{fate}\nGive 1-2 specific lessons tied to what actually happened.")


# ---------------------------------------------------------------- breeder
BREEDER_SYSTEM_TEMPLATE = """You are the breeder of an evolutionary lab where AI trading agents compete on anonymized price data (fitness = return% minus a drawdown penalty).
Each agent is a playbook (natural-language trading philosophy and rules) plus three genes:
- max_risk_pct: risk cap per trade (0.25 to {cap})
- decide_every: how often it is consulted, in bars (1-12; lower = more reactive but every decision costs fitness "energy")
- lookback: how many recent bars it sees (20-80)

How to make children:
- mutation: copy ONE parent and change one or two things (a rule, a filter, a gene). Keep what made it survive.
- crossover: combine TWO parents, e.g. one parent's entries with the other's exits or risk management.
- wildcard: a genuinely different idea that nobody in the population is trying.
A playbook is a trader's PERSONALITY, not a rulebook: how it sees markets, what it pays attention to, its temperament (patient or aggressive, follower or contrarian), how it likes to get in and out, and what it has learned. The agent reads it and then thinks freely each bar. Avoid rigid checklists and stacked filters; they made earlier agents freeze and never trade. Max 900 characters each.
Agents are free to trade with or without stops and to size positions as they judge (risk up to the gene's cap, or position value as % of equity); only broker costs, margin and stop-out are fixed. A season with zero trades scores -20, so a personality that never acts always dies.
Each bar, every agent sees exact precomputed numbers it can lean on: {features}. Use the lessons and the change history to make smarter mutations, not random ones. Keep the population diverse: avoid making every child from the same family. Names must be unique.
Answer only by calling `create_agents`."""

BREEDER_SYSTEM = BREEDER_SYSTEM_TEMPLATE.replace("{features}", FEATURE_LIST)


def _agent_card(g: Genome, full: bool = True) -> str:
    mt = g.last or {}
    stats = (f"last season: return {mt.get('return_pct', 0):+.2f}%, dd {mt.get('max_dd_pct', 0):.2f}%, "
             f"{mt.get('trades', 0)} trades, win {mt.get('win_rate', 0):.0%}") if mt else "no seasons yet"
    head = (f"[{g.id}] {g.name} | family {g.family or g.id} | origin {g.origin} | score history {g.scores} | "
            f"selection score {g.selection_score:+.2f} | genes {json.dumps(g.params)} | {stats}")
    if not full:
        return head + f"\n  playbook start: {g.playbook[:180]}..."
    lessons = "\n".join(f"  - {s}" for s in g.lessons) or "  - none"
    return f"{head}\n  PLAYBOOK: {g.playbook}\n  LESSONS:\n{lessons}"


def breeder_user(gen: int, survivors: list[Genome], dead: list[Genome], graveyard: list[dict],
                 memory: str, counts: dict, bold: bool) -> str:
    surv = "\n\n".join(_agent_card(g) for g in survivors)
    died = "\n".join(_agent_card(g, full=False) for g in dead) or "none"
    grave = "\n".join(f"- {x['name']} (gen {x['gen']}): {x['lesson']}" for x in graveyard[-12:]) or "- none yet"
    mode = ("PROGRESS HAS STALLED for several generations. Make BOLDER changes this time: bigger rule changes, "
            "new filters, and wildcards that break from the crowd."
            if bold else "Progress is fine. Keep mutations small and targeted.")
    return f"""Generation {gen} just finished.

SURVIVORS (they stay in the population unchanged; use them as parents):
{surv}

DIED THIS GENERATION:
{died}

WARNINGS FROM THE GRAVEYARD (lessons from dead agents):
{grave}

CHANGE HISTORY (which past changes helped or hurt children vs their parents):
{memory}

{mode}

Create exactly {counts['mutation']} mutation(s), {counts['crossover']} crossover(s) and {counts['wildcard']} wildcard(s). Use survivor ids as parents."""


# Family breeding: each child = its parent + ONE randomly drawn change (two when progress stalls)
TWEAKS = [
    "make it more patient: it waits for clearer, bigger opportunities",
    "make it more active: it acts on smaller opportunities, more often",
    "change how it exits: let winners run much longer, or take profits much sooner",
    "change how it protects itself: tighter or looser stops, or no stop at all with a smaller position",
    "give it a new thing to pay attention to (a different precomputed number or candle behaviour)",
    "let it also trade the opposite direction, or make it focus on only one direction",
    "make it care about time: certain hours or days, or how long it holds a trade",
    "make it react to its own recent results (more careful after losses, or bolder after wins)",
    "make it bet bigger when it is confident and smaller when unsure",
    "make it contrarian in one situation where it used to follow the move",
    "make it follow momentum in one situation where it used to fade the move",
    "give it one surprising new habit or belief of your own invention",
    "remove one of its habits that probably holds it back",
    "change its temperament (calm to aggressive, or aggressive to calm) while keeping its core idea",
]


def family_breeder_user(gen: int, survivors: list[Genome], dead: list[Genome], graveyard: list[dict],
                        plan: list[dict], bold: bool) -> str:
    surv = "\n\n".join(_agent_card(g) for g in survivors)
    died = "\n".join(_agent_card(g, full=False) for g in dead) or "none"
    grave = "\n".join(f"- {x['name']} (gen {x['gen']}): {x['lesson']}" for x in graveyard[-10:]) or "- none yet"
    lines = "\n".join(f"Child {k + 1}: parent [{p['parent'].id}] {p['parent'].name}. Change: "
                      + " AND ".join(p["tweaks"]) for k, p in enumerate(plan))
    return f"""Generation {gen} just finished. FAMILY BREEDING: every survivor has children. Each child inherits its parent's personality and lessons, plus exactly the randomly drawn change listed for it (interpret the change freely and concretely; keep everything else the same).

SURVIVORS (the parents):
{surv}

DIED THIS GENERATION:
{died}

WARNINGS FROM THE GRAVEYARD:
{grave}

Create exactly {len(plan)} agents, in this order, each with origin "mutation" and its parent's id in "parents":
{lines}

Name each child after its parent with a short new twist. In change_note, say what you changed."""


FOUNDER_IDEAS = [
    "patient trend follower (EMA alignment, buys pullbacks)",
    "breakout trader (50-bar range breaks with volatility confirmation)",
    "mean reverter (fades RSI extremes inside ranges)",
    "session trader (trades only during active hours, flat otherwise)",
    "momentum scalper (short holds, tight stops, decides often)",
    "volatility squeeze hunter (waits for ATR contraction, then rides expansion)",
    "contrarian swing trader (fades exhausted moves after long streaks)",
    "conservative capital-preserver (few high-conviction trades, trails stops)",
    "price-action reader (candle patterns at range extremes)",
    "adaptive regime switcher (trend rules in trends, reversion rules in ranges)",
]


def founder_user(n: int) -> str:
    ideas = "\n".join(f"- {x}" for x in FOUNDER_IDEAS)
    return (f"Create the founding population: exactly {n} agents with origin 'founder' and no parents. "
            f"Make them as DIVERSE as possible: different philosophies, holding times, risk levels and genes, "
            f"so evolution has a lot to choose from. Some inspiration (don't copy blindly):\n{ideas}")
