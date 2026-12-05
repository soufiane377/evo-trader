"""Claude as the brain (via the API), a free mock brain for testing, and the budget guard."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random

from .prompts import BREED_TOOL, DECIDE_TOOL, FOUNDER_IDEAS, LESSONS_TOOL


class BudgetExhausted(Exception):
    pass


class FatalAPIError(Exception):
    pass


class Budget:
    """Tracks spend. Every call reserves its worst-case cost first, so parallel calls can't push past the cap."""

    def __init__(self, cap: float, prices: dict, spent: float = 0.0, calls: int = 0, by_model: dict | None = None):
        self.cap = float(cap)
        self.prices = prices
        self.spent = float(spent)
        self.reserved = 0.0
        self.calls = calls
        self.by_model = by_model or {}

    def _p(self, model: str) -> list[float]:
        if model not in self.prices:
            raise FatalAPIError(f"No price for model '{model}'. Add it under prices: in config.yaml.")
        return self.prices[model]

    def estimate(self, model: str, prompt_chars: int, max_tokens: int) -> float:
        p_in, p_out, p_cw, _ = self._p(model)
        in_tok = prompt_chars / 2.8 + 400  # conservative; tool definitions add a few hundred tokens
        return (in_tok * max(p_in, p_cw) + max_tokens * p_out) / 1e6

    def actual(self, model: str, usage) -> float:
        p_in, p_out, p_cw, p_cr = self._p(model)
        g = lambda k: (getattr(usage, k, 0) or 0) if not isinstance(usage, dict) else (usage.get(k) or 0)
        return (g("input_tokens") * p_in + g("output_tokens") * p_out
                + g("cache_creation_input_tokens") * p_cw + g("cache_read_input_tokens") * p_cr) / 1e6

    @property
    def remaining(self) -> float:
        return self.cap - self.spent - self.reserved

    def reserve(self, est: float) -> None:
        if self.spent + self.reserved + est > self.cap:
            raise BudgetExhausted(f"Budget cap ${self.cap:.2f} reached (spent ${self.spent:.4f}).")
        self.reserved += est

    def settle(self, est: float, cost: float, model: str) -> None:
        self.reserved = max(0.0, self.reserved - est)
        self.spent += cost
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0.0) + cost

    def release(self, est: float) -> None:
        self.reserved = max(0.0, self.reserved - est)

    def to_dict(self) -> dict:
        return {"spent": self.spent, "calls": self.calls, "by_model": self.by_model}


# =====================================================================================
class ClaudeBrain:
    def __init__(self, cfg: dict, budget: Budget):
        try:
            from anthropic import AsyncAnthropic
        except ImportError as e:
            raise FatalAPIError("The anthropic package is missing. Run: pip install -r requirements.txt") from e
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise FatalAPIError("No API key found. Copy .env.example to .env and paste your key there (see README.md). "
                                "Or run with --mock to test for free.")
        self.client = AsyncAnthropic(max_retries=6, timeout=120)
        self.cfg = cfg
        self.budget = budget
        self.sem = asyncio.Semaphore(int(cfg["max_parallel_calls"]))
        self.errors_in_a_row = 0
        self.noted: set[str] = set()
        self.auto_tool_models: set[str] = set()

    def _note(self, key: str, msg: str) -> None:
        """Print each distinct API problem once, so it shows in the service logs."""
        if key not in self.noted:
            self.noted.add(key)
            print(f"! Claude API note ({key}): {msg[:400]}", flush=True)

    async def _call(self, model: str, system: str, user: str, tool: dict, max_tokens: int) -> dict:
        import anthropic
        est = self.budget.estimate(model, len(system) + len(user) + len(json.dumps(tool)), max_tokens)
        self.budget.reserve(est)
        forced = model not in self.auto_tool_models
        try:
            async with self.sem:
                kwargs = dict(
                    model=model,
                    max_tokens=max_tokens,
                    system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                    messages=[{"role": "user", "content": user}],
                    tools=[tool],
                )
                if forced:
                    kwargs["tool_choice"] = {"type": "tool", "name": tool["name"]}
                else:  # some models refuse a forced tool (e.g. when they think first): ask instead
                    kwargs["system"] = [{"type": "text", "text": system + f"\n\nYou MUST answer by calling the `{tool['name']}` tool.",
                                         "cache_control": {"type": "ephemeral"}}]
                try:
                    resp = await self.client.messages.create(**kwargs)
                except anthropic.BadRequestError as e:
                    text = str(e).lower()
                    if forced and ("tool_choice" in text or "thinking" in text or "tool use" in text):
                        self._note(f"{model} forced tool", f"{e} -> retrying without forcing the tool")
                        self.auto_tool_models.add(model)
                        kwargs.pop("tool_choice", None)
                        kwargs["system"] = [{"type": "text", "text": system + f"\n\nYou MUST answer by calling the `{tool['name']}` tool.",
                                             "cache_control": {"type": "ephemeral"}}]
                        resp = await self.client.messages.create(**kwargs)
                    else:
                        raise
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError, anthropic.NotFoundError) as e:
            self.budget.release(est)
            raise FatalAPIError(f"API refused the request ({type(e).__name__}): {e}") from e
        except anthropic.BadRequestError as e:
            self.budget.release(est)
            if "credit" in str(e).lower() or "billing" in str(e).lower():
                raise FatalAPIError(f"API billing problem: {e}") from e
            self._note(f"{model} bad request", str(e))
            raise
        except BaseException:
            self.budget.release(est)
            raise
        self.budget.settle(est, self.budget.actual(model, resp.usage), model)
        for block in resp.content:
            if block.type == "tool_use":
                return dict(block.input)
        for block in resp.content:  # answered in text instead: try to read JSON out of it
            if block.type == "text" and "{" in block.text:
                try:
                    return json.loads(block.text[block.text.index("{"): block.text.rindex("}") + 1])
                except ValueError:
                    pass
        self._note(f"{model} no tool answer", f"stop_reason={getattr(resp, 'stop_reason', '?')}")
        return {}

    async def _safe(self, *args, default):
        try:
            out = await self._call(*args)
            self.errors_in_a_row = 0
            return out
        except (BudgetExhausted, FatalAPIError, asyncio.CancelledError):
            raise
        except Exception as e:  # network trouble that survived the SDK's retries
            self._note(f"{args[0]} {type(e).__name__}", str(e))
            self.errors_in_a_row += 1
            if self.errors_in_a_row >= 25:
                raise FatalAPIError(f"25 API errors in a row, stopping. Last error: {e}") from e
            return default

    async def decide(self, system: str, user: str, ctx: dict) -> dict:
        return await self._safe(self.cfg["trader_model"], system, user, DECIDE_TOOL, 350,
                                default={"action": "hold", "reason": "API error"})

    async def reflect(self, system: str, user: str, ctx: dict) -> list[str]:
        out = await self._safe(self.cfg["trader_model"], system, user, LESSONS_TOOL, 300, default={})
        return [str(x) for x in out.get("lessons", [])][:2]

    async def breed(self, system: str, user: str, ctx: dict) -> dict:
        n = ctx["n"]
        out = await self._safe(self.cfg["breeder_model"], system, user, BREED_TOOL,
                               min(16000, 1200 + 650 * n), default={})
        return out


# =====================================================================================
class MockBrain:
    """No API, no cost. Simple rule-based stand-in so you can test the whole pipeline for free.
    It charges a pretend cost to the budget (based on prompt size) so the budget cap logic is exercised."""

    RULES = [
        "Skip trades when ATR is below its recent average.",
        "Only trade in the direction of EMA50.",
        "Move stop to breakeven after +1R.",
        "Avoid entries when RSI is between 45 and 55.",
        "Take profit at 2 ATR instead of 3.",
        "Wait for a close beyond the 50-bar range before entering.",
        "Stay flat during the quietest hours.",
        "Halve risk after two losses in a row.",
    ]

    def __init__(self, cfg: dict, budget: Budget, seed: int = 0):
        self.cfg = cfg
        self.budget = budget
        self.rng = random.Random(seed)

    def _charge(self, model: str, chars: int, out_tokens: int) -> None:
        usage = {"input_tokens": int(chars / 3.5) + 350, "output_tokens": out_tokens}
        cost = self.budget.actual(model, usage)
        self.budget.reserve(cost)
        self.budget.settle(cost, cost, model)

    async def decide(self, system: str, user: str, ctx: dict) -> dict:
        self._charge(self.cfg["trader_model"], len(system) + len(user), 90)
        await asyncio.sleep(0)
        pb = ctx["playbook"].lower()
        m, i, pos = ctx["m"], ctx["i"], ctx["pos"]
        h = int(hashlib.md5(ctx["id"].encode()).hexdigest()[:6], 16)
        style = "trend" if any(w in pb for w in ("trend", "momentum", "breakout", "expansion")) else \
                "revert" if any(w in pb for w in ("revert", "fade", "range", "contrarian")) else \
                ("trend" if h % 2 else "revert")
        up = m.ema20[i] > m.ema50[i] and m.c[i] > m.ema20[i]
        dn = m.ema20[i] < m.ema50[i] and m.c[i] < m.ema20[i]
        if style == "trend":
            sig = "buy" if up else "sell" if dn else None
        else:
            sig = "buy" if m.rsi[i] < 30 else "sell" if m.rsi[i] > 70 else None
        risk = ctx["max_risk"] * (0.5 + (h % 50) / 100)
        stop = 1.0 + (h % 30) / 10
        tgt = stop * (1.2 + (h % 20) / 10)
        if pos is None and sig and self.rng.random() < 0.8:
            return {"action": sig, "risk_pct": risk, "stop_atr": stop, "target_atr": tgt,
                    "reason": f"mock {style} signal", "note_to_self": f"in {sig}"}
        if pos is not None and sig and ((pos == "long" and sig == "sell") or (pos == "short" and sig == "buy")):
            return {"action": "close", "reason": "mock signal flipped"}
        return {"action": "hold", "reason": "mock: nothing to do"}

    async def reflect(self, system: str, user: str, ctx: dict) -> list[str]:
        self._charge(self.cfg["trader_model"], len(system) + len(user), 60)
        mt = ctx["metrics"]
        return [f"Season with {mt['trades']} trades, win rate {mt['win_rate']:.0%}, avg {mt['avg_R']:+.2f}R: "
                + self.rng.choice(self.RULES)]

    async def breed(self, system: str, user: str, ctx: dict) -> dict:
        self._charge(self.cfg["breeder_model"], len(system) + len(user), 400 * ctx["n"])
        r = self.rng
        agents = []
        if ctx.get("founders"):
            for k in range(ctx["n"]):
                idea = FOUNDER_IDEAS[k % len(FOUNDER_IDEAS)]
                agents.append({"name": f"Founder {k+1} ({idea.split(' (')[0]})", "origin": "founder", "parents": [],
                               "playbook": f"I am a {idea}. " + r.choice(self.RULES),
                               "max_risk_pct": r.uniform(0.5, 2), "decide_every": r.randint(1, 8),
                               "lookback": r.randint(20, 80), "change_note": "founder"})
            return {"breeder_notes": "Mock founders.", "agents": agents}
        if ctx.get("plan"):
            return {"breeder_notes": "Mock family breeding.", "agents": [
                {"name": f"{p['parent'].name.split(' v')[0]} v{ctx['gen'] + 1}.{k + 1}", "origin": "mutation",
                 "parents": [p["parent"].id], "playbook": (p["parent"].playbook + " " + r.choice(self.RULES))[-900:],
                 "change_note": "; ".join(p["tweaks"])} for k, p in enumerate(ctx["plan"])]}
        surv = ctx["survivors"]
        k = 0
        for kind in ("mutation", "crossover", "wildcard"):
            for _ in range(ctx["counts"][kind]):
                k += 1
                if kind == "mutation":
                    p = r.choice(surv)
                    rule = r.choice(self.RULES)
                    agents.append({"name": f"{p.name.split(' v')[0]} v{ctx['gen']+1}.{k}", "origin": kind, "parents": [p.id],
                                   "playbook": (p.playbook + " " + rule)[-900:],
                                   "max_risk_pct": p.params["max_risk_pct"] * r.uniform(0.8, 1.2),
                                   "decide_every": p.params["decide_every"] + r.choice([-1, 0, 1]),
                                   "lookback": p.params["lookback"] + r.choice([-10, 0, 10]),
                                   "change_note": f"added: {rule}"})
                elif kind == "crossover" and len(surv) >= 2:
                    a, b = r.sample(surv, 2)
                    agents.append({"name": f"Cross {ctx['gen']+1}.{k}", "origin": kind, "parents": [a.id, b.id],
                                   "playbook": (a.playbook[: len(a.playbook) // 2] + " " + b.playbook[len(b.playbook) // 2:])[:900],
                                   "max_risk_pct": a.params["max_risk_pct"], "decide_every": b.params["decide_every"],
                                   "lookback": a.params["lookback"], "change_note": f"entries of {a.name} + exits of {b.name}"})
                else:
                    idea = r.choice(FOUNDER_IDEAS)
                    agents.append({"name": f"Wild {ctx['gen']+1}.{k}", "origin": "wildcard", "parents": [],
                                   "playbook": f"I am a {idea}. " + r.choice(self.RULES),
                                   "max_risk_pct": r.uniform(0.5, 2), "decide_every": r.randint(1, 8),
                                   "lookback": r.randint(20, 80), "change_note": "new idea"})
        return {"breeder_notes": "Mock breeding: random small mutations.", "agents": agents}
