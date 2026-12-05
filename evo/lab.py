"""The evolution engine: run seasons in parallel, score, reflect, select, breed, validate, save."""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path

import numpy as np

from . import benchmarks as B
from . import prompts as P
from .brain import Budget, BudgetExhausted
from .data import Market, sample_window, segment
from .genome import Genome, clamp_params
from .sim import Account, fitness, metrics


async def gather_or_cancel(coros):
    """Run coroutines in parallel; if one fails (e.g. budget hit), cancel the rest and re-raise."""
    tasks = [asyncio.create_task(c) for c in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


# ------------------------------------------------------------------ one agent, one season
async def run_season(g: Genome, m: Market, start: int, end: int, cfg: dict, brain) -> dict:
    acct = Account(cfg, m)
    factor = 100.0 / m.c[start]
    system = P.trader_system(g, cfg, m, acct)
    note = ""
    every = g.params["decide_every"]
    decisions = 0
    for i in range(start, end):
        if i > start:
            acct.charge_swap(i, m)
        acct.check_exits(i, m)
        acct.mark(m.c[i])
        if acct.busted:  # account wiped out: the season is over for this agent
            acct.curve += [acct.cash] * (end - 1 - i)
            break
        if (i - start) % every or i == end - 1:
            continue
        user = P.trader_user(g, m, i, start, end, factor, acct, note, cfg)
        ctx = {"id": g.id, "playbook": g.playbook, "m": m, "i": i, "max_risk": g.params["max_risk_pct"],
               "pos": acct.pos["side"] if acct.pos else None}
        d = await brain.decide(system, user, ctx)
        decisions += 1
        note = str(d.get("note_to_self", note or ""))[:200]
        act = str(d.get("action", "hold")).lower()
        reason = str(d.get("reason", ""))[:200]
        want = {"buy": "long", "sell": "short"}.get(act)

        def num(key, lo, hi, default):
            try:
                return min(max(float(d.get(key, default)), lo), hi)
            except (TypeError, ValueError):
                return default

        if act == "close" and acct.pos:
            acct.close(i, m.c[i], "agent closed")
        elif want:
            if acct.pos and acct.pos["side"] != want:
                acct.close(i, m.c[i], "agent reversed")
            if not acct.pos:
                stop = num("stop_atr", 0, 10, 0) if d.get("stop_atr") not in (None, "") else 0.0
                acct.open(want, i, m,
                          risk_pct=num("risk_pct", 0.05, g.params["max_risk_pct"], g.params["max_risk_pct"] / 2),
                          stop_atr=stop if stop >= 0.3 else 0.0,
                          target_atr=num("target_atr", 0, 20, 0),
                          reason=reason,
                          size_pct=num("size_pct", 1, 100000, 100))
        elif acct.pos and d.get("new_stop_atr"):
            acct.tighten_stop(i, m, num("new_stop_atr", 0.3, 10, 0))
    if acct.pos:
        acct.close(end - 1, m.c[end - 1], "season end")
        acct.curve[-1] = max(acct.cash, 0.0)
    mt = metrics(acct)
    mt["decisions"] = decisions
    return {"id": g.id, "metrics": mt, "fitness": fitness(mt, cfg, decisions), "trades": acct.trades,
            "decisions": decisions}


# ------------------------------------------------------------------ the lab
class Lab:
    def __init__(self, cfg: dict, run_dir: Path, markets: list[Market], brain, budget: Budget, log=print):
        self.cfg, self.dir, self.brain, self.budget, self.log = cfg, run_dir, brain, budget, log
        self.markets = markets if isinstance(markets, list) else [markets]
        self.gen = 0
        self.population: list[Genome] = []
        self.history: list[dict] = []
        self.hall: list[dict] = []
        self.graveyard: list[dict] = []
        self.lineage: list[dict] = []
        self.validated: dict[str, dict] = {}
        self.breeder_notes: list[dict] = []
        self.rng = np.random.default_rng(cfg.get("seed", 42))
        self.next_id = 1
        self.market_bag: list[int] = []  # each block of generations visits every market once
        self.bench_cache: dict[str, dict] = {}
        self.phase = "idle"              # live status for the dashboard
        self.progress = {"done": 0, "total": 0, "market": ""}

    # ---------------- persistence
    def save(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        state = {
            "gen": self.gen, "next_id": self.next_id,
            "population": [g.to_dict() for g in self.population],
            "history": self.history, "hall": self.hall, "graveyard": self.graveyard[-60:],
            "lineage": self.lineage[-500:], "validated": self.validated,
            "breeder_notes": self.breeder_notes[-50:], "budget": self.budget.to_dict(),
            "rng": self.rng.bit_generator.state, "market_bag": self.market_bag,
        }
        tmp = self.dir / "state.json.tmp"
        tmp.write_text(json.dumps(state, indent=1, default=float), encoding="utf-8")
        tmp.replace(self.dir / "state.json")
        if self.hall:
            self._write_champion()

    def load(self) -> bool:
        f = self.dir / "state.json"
        if not f.exists():
            return False
        s = json.loads(f.read_text(encoding="utf-8"))
        self.gen, self.next_id = s["gen"], s["next_id"]
        self.population = [Genome.from_dict(d) for d in s["population"]]
        self.history, self.hall, self.graveyard = s["history"], s["hall"], s["graveyard"]
        self.lineage, self.validated = s["lineage"], s["validated"]
        self.breeder_notes = s.get("breeder_notes", [])
        b = s["budget"]
        self.budget.spent, self.budget.calls, self.budget.by_model = b["spent"], b["calls"], b["by_model"]
        self.rng.bit_generator.state = s["rng"]
        self.market_bag = s.get("market_bag", [])
        return True

    def _write_champion(self) -> None:
        h = self.hall[0]
        g = h["genome"]
        vm = h["val_metrics"]
        lessons = "\n".join(f"- {s}" for s in g["lessons"]) or "- none"
        txt = (f"# Champion: {g['name']} ({g['id']})\n\n"
               f"Validation (unseen data): return {vm['return_pct']:+.2f}%, max drawdown {vm['max_dd_pct']:.2f}%, "
               f"{vm['trades']} trades, win rate {vm['win_rate']:.0%}, fitness {h['val_fitness']:+.2f} (average over markets)\n\n"
               + "".join(f"- {k}: fitness {v['fitness']:+.2f}, return {v['return_pct']:+.2f}%, dd {v['max_dd_pct']:.2f}%, "
                         f"{v['trades']} trades\n" for k, v in h.get("per_market", {}).items())
               + (f"\nVersus benchmarks: {'BEATS all of them' if h['verdict']['beats_all'] else 'does NOT beat them'} "
                  f"(best: {h['verdict']['best_benchmark']} {h['verdict']['best_benchmark_fitness']:+.2f})\n" if h.get("verdict") else "")
               + f"\nGenes: {json.dumps(g['params'])}\n\n## Playbook\n\n{g['playbook']}\n\n## Lessons\n\n{lessons}\n")
        (self.dir / "champion.md").write_text(txt, encoding="utf-8")

    # ---------------- helpers
    def _new_id(self) -> str:
        i = self.next_id
        self.next_id += 1
        return f"A{i:04d}"

    def estimate_gen_cost(self) -> float:
        recent = [h["cost"] for h in self.history[-3:]]
        if recent:
            return max(recent) * 1.15
        calls = sum(self.cfg["window_bars"] / g.params["decide_every"] for g in self.population) or 1000
        return calls * self.budget.estimate(self.cfg["trader_model"], 3500, 350) * 0.6

    def _counts(self, n_children: int, bold: bool) -> dict:
        mix = dict(self.cfg["mix"])
        if bold:
            mix["wildcard"] = max(mix["wildcard"], 0.30)
        wild = max(1, round(n_children * mix["wildcard"])) if n_children >= 3 else 0
        cross = round(n_children * mix["crossover"])
        mut = max(0, n_children - wild - cross)
        return {"mutation": mut, "crossover": cross, "wildcard": wild}

    def _select(self, ranked: list[Genome], n: int) -> list[Genome]:
        """Best first, but at most N survivors per family, so one bloodline can't take over (diversity)."""
        cap = int(self.cfg.get("max_survivors_per_family", 0) or 0)
        if cap <= 0:
            return ranked[:n]
        out, per = [], {}
        for g in ranked:
            fam = g.family or g.id
            if per.get(fam, 0) < cap:
                out.append(g)
                per[fam] = per.get(fam, 0) + 1
            if len(out) == n:
                return out
        out += [g for g in ranked if g not in out][: n - len(out)]
        return out

    def _is_stalled(self) -> bool:
        k = self.cfg["stagnation_gens"]
        best = [h["best_selection"] for h in self.history]
        if len(best) <= k:
            return False
        return max(best[-k:]) <= max(best[:-k]) + 0.25

    def _change_memory(self) -> str:
        done = [x for x in self.lineage if x.get("delta") is not None][-60:]
        if not done:
            return "- no history yet"
        lines = []
        for kind in ("mutation", "crossover", "wildcard"):
            ds = [x["delta"] for x in done if x["origin"] == kind]
            if ds:
                lines.append(f"- {kind}: {len(ds)} children, average change vs parents {statistics.mean(ds):+.2f}")
        ranked = sorted([x for x in done if x["origin"] != "wildcard"], key=lambda x: x["delta"])
        for x in ranked[::-1][:4]:
            lines.append(f"- HELPED {x['delta']:+.2f}: {x['note']}")
        for x in ranked[:4]:
            if x["delta"] < 0:
                lines.append(f"- HURT {x['delta']:+.2f}: {x['note']}")
        return "\n".join(lines)

    def _make_children(self, out: dict, counts_total: int, origin_default: str) -> list[Genome]:
        kids = []
        names = {g.name for g in self.population}
        by_id = {g.id: g for g in self.population}
        for a in (out.get("agents") or [])[:counts_total]:
            parents = [p for p in (a.get("parents") or []) if p in by_id]
            origin = a.get("origin") or origin_default
            name = str(a.get("name") or "Agent").strip()[:60]
            while name in names:
                name += "'"
            names.add(name)
            base = by_id[parents[0]].params if parents else None
            g = Genome(id=self._new_id(), born=self.gen + 1, name=name,
                       playbook=str(a.get("playbook", ""))[:1200] or "Trade carefully with the trend.",
                       params=clamp_params(a, self.cfg, base), origin=origin, parents=parents,
                       change_note=str(a.get("change_note", ""))[:200])
            g.family = by_id[parents[0]].family if parents else g.id
            if parents:
                ps = [by_id[p] for p in parents]
                g.parent_score = statistics.mean(p.selection_score for p in ps)
                for p in ps:
                    g.add_lessons(p.lessons)
            kids.append(g)
        return kids

    def _family_plan(self, survivors: list[Genome], n_children: int, bold: bool) -> list[dict]:
        """Every survivor gets an equal share of children (the best get any extra); each child gets
        one random change (two when stalled) and a small random nudge to its genes."""
        per = [n_children // len(survivors)] * len(survivors)
        for k in range(n_children % len(survivors)):
            per[k] += 1
        plan = []
        for g, n in zip(survivors, per):
            for _ in range(n):
                tweaks = [str(t) for t in self.rng.choice(P.TWEAKS, size=2 if bold else 1, replace=False)]
                params = clamp_params({
                    "max_risk_pct": g.params["max_risk_pct"] * float(self.rng.uniform(0.8, 1.25)),
                    "decide_every": g.params["decide_every"] + int(self.rng.choice([-1, 0, 0, 1])),
                    "lookback": g.params["lookback"] + int(self.rng.choice([-10, 0, 0, 10])),
                }, self.cfg, g.params)
                plan.append({"parent": g, "tweaks": tweaks, "params": params})
        return plan

    def _make_family_children(self, out: dict, plan: list[dict]) -> list[Genome]:
        agents = out.get("agents") or []
        names = {g.name for g in self.population}
        kids, fallback = [], 0
        for k, p in enumerate(plan):
            parent, a = p["parent"], (agents[k] if k < len(agents) else None)
            if a and str(a.get("playbook", "")).strip():
                playbook = str(a["playbook"])[:1200]
                name = str(a.get("name") or f"{parent.name} {k + 1}").strip()[:60]
                note = str(a.get("change_note", ""))[:160]
            else:  # breeder failed: keep the parent's personality and state the change plainly
                fallback += 1
                playbook = (parent.playbook + " New trait: " + "; ".join(p["tweaks"]) + ".")[:1200]
                name = f"{parent.name.split(' v')[0]} v{self.gen + 1}.{k + 1}"
                note = "simple fallback"
            while name in names:
                name += "'"
            names.add(name)
            g = Genome(id=self._new_id(), born=self.gen + 1, name=name, playbook=playbook, params=p["params"],
                       origin="mutation", parents=[parent.id], family=parent.family or parent.id,
                       change_note=f"[random: {'; '.join(p['tweaks'])}] {note}"[:220],
                       parent_score=parent.selection_score)
            g.add_lessons(parent.lessons)
            kids.append(g)
        if fallback:
            self.log(f"  ! the breeder did not answer for {fallback} of {len(plan)} children; they got the change as a plain note")
        return kids

    # ---------------- founding
    async def found(self) -> None:
        n = self.cfg["population"]
        self.log(f"Creating {n} founding agents...")
        system = P.BREEDER_SYSTEM.format(cap=self.cfg["max_risk_pct_cap"])
        out = await self.brain.breed(system, P.founder_user(n), {"n": n, "founders": True})
        kids = self._make_children(out, n, "founder")
        if len(kids) < n:
            self.log(f"  ! the breeder returned {len(kids)} of {n} founders; the rest are simple built-in ones")
        if len(kids) < n:  # top up if Claude returned fewer
            from .brain import MockBrain
            extra = await MockBrain(self.cfg, Budget(1e9, self.budget.prices)).breed(
                "", "", {"n": n - len(kids), "founders": True})
            kids += self._make_children(extra, n - len(kids), "founder")
        for g in kids:
            g.born = 1
        self.population = kids
        self.breeder_notes.append({"gen": 0, "notes": out.get("breeder_notes", "")})
        self.save()

    # ---------------- one generation
    async def step(self) -> None:
        t0 = time.time()
        spent0 = self.budget.spent
        self.gen += 1
        if not self.market_bag:
            self.market_bag = [int(x) for x in self.rng.permutation(len(self.markets))]
        mk = self.markets[self.market_bag.pop() % len(self.markets)]
        start, end = sample_window(mk, self.rng, self.cfg["window_bars"])
        self.log(f"\n=== Generation {self.gen} | {len(self.population)} agents | season: {mk.name} bars {start}-{end} "
                 f"(agents don't know which market) ===")

        self.phase = "trading"
        self.progress = {"done": 0, "total": len(self.population), "market": mk.name}

        async def run_and_report(g):
            r = await run_season(g, mk, start, end, self.cfg, self.brain)
            self.progress["done"] += 1
            mt = r["metrics"]
            self.log(f"  done  {g.name[:34]:34s} return {mt['return_pct']:+6.2f}%  dd {mt['max_dd_pct']:5.2f}%  "
                     f"trades {mt['trades']:3d}  fitness {r['fitness']:+6.2f}")
            return r

        try:
            results = await gather_or_cancel([run_and_report(g) for g in self.population])
        except BaseException:
            self.gen -= 1  # this generation didn't finish; it will be re-run on resume
            self.phase = "idle"
            raise
        res = {r["id"]: r for r in results}
        for g in self.population:
            g.add_score(res[g.id]["fitness"])
            g.last = res[g.id]["metrics"]
        kids_now = [g for g in self.population if g.born == self.gen and g.parents and g.parents[0] in res]
        if kids_now:
            deltas = sorted(((res[g.id]["fitness"] - res[g.parents[0]]["fitness"], g) for g in kids_now),
                            key=lambda t: t[0], reverse=True)
            best_d, best_g = deltas[0]
            parent_name = next((p.name for p in self.population if p.id == best_g.parents[0]), best_g.parents[0])
            self.log(f"  kids vs their parent (same slice): {sum(1 for dlt, _ in deltas if dlt > 0)} of {len(deltas)} "
                     f"did better; best: {best_g.name} {best_d:+.2f} over {parent_name}")
        for x in self.lineage:  # how did newborns do vs their parents?
            if x.get("delta") is None and x["id"] in res and x["parent_score"] is not None:
                x["delta"] = round(res[x["id"]]["fitness"] - x["parent_score"], 3)

        ranked = sorted(self.population, key=lambda g: g.selection_score, reverse=True)
        n_surv = max(2, round(len(ranked) * self.cfg["survival_rate"]))
        survivors = self._select(ranked, n_surv)
        dead = [g for g in ranked if g not in survivors]

        # reflection: survivors learn, the dead leave warnings in the graveyard
        self.phase = "reflecting"

        async def reflect(g, survived):
            ctx = {"metrics": res[g.id]["metrics"]}
            ls = await self.brain.reflect(P.reflect_system(g), P.reflect_user(g, res[g.id], survived), ctx)
            if survived:
                g.add_lessons(ls)
            else:
                self.graveyard += [{"name": g.name, "gen": self.gen, "lesson": s[:220]} for s in ls]

        try:
            await gather_or_cancel([reflect(g, True) for g in survivors] + [reflect(g, False) for g in dead])
        except BudgetExhausted:
            pass  # lessons are a bonus; keep the scores

        bench = B.run_all(mk, start, end, self.cfg)  # free yardsticks on the same slice
        bench_fit = {k: round(v["fitness"], 2) for k, v in bench.items()}
        self.log("  benchmarks: " + ", ".join(f"{B.BENCHMARKS[k]} {v:+.2f}" for k, v in bench_fit.items()))
        fits = [res[g.id]["fitness"] for g in self.population]
        top = max(self.population, key=lambda g: res[g.id]["fitness"])
        bold = self._is_stalled()
        entry = {
            "gen": self.gen, "market": mk.name, "window": [start, end], "best_fitness": max(fits), "median_fitness": statistics.median(fits),
            "best_name": top.name, "best_selection": survivors[0].selection_score, "leader": survivors[0].name,
            "leader_id": survivors[0].id, "cost": 0.0, "spent": 0.0, "bold": bold, "seconds": 0.0,
            "bench": bench_fit, "best_bench": max(bench_fit.values()),
            "agents": [{"id": g.id, "name": g.name, "origin": g.origin, "fitness": res[g.id]["fitness"],
                        "selection": g.selection_score, **res[g.id]["metrics"], "survived": g in survivors}
                       for g in ranked],
        }
        self.history.append(entry)

        if self.cfg["validate_every"] and self.gen % self.cfg["validate_every"] == 0:
            self.phase = "validating"
            try:
                await self.validate(survivors[:2])
            except BudgetExhausted:
                self.log("  (budget reached during validation, skipped)")

        # next generation: survivors stay, children replace the dead
        self.phase = "breeding"
        n_children = self.cfg["population"] - len(survivors)
        self.log(f"  survivors: {', '.join(g.name for g in survivors)}")
        self.population = survivors
        system = P.BREEDER_SYSTEM.format(cap=self.cfg["max_risk_pct_cap"])
        family = self.cfg.get("breeding", "family") == "family"
        if family:
            plan = self._family_plan(survivors, n_children, bold)
            per = {}
            for p in plan:
                per[p["parent"].name] = per.get(p["parent"].name, 0) + 1
            self.log(f"  family breeding: " + ", ".join(f"{k} has {v}" for k, v in per.items())
                     + f" child(ren), each with {'2 random changes [BOLD: progress stalled]' if bold else '1 random change'}")
            user = P.family_breeder_user(self.gen, survivors, dead, self.graveyard, plan, bold)
            ctx = {"n": n_children, "survivors": survivors, "plan": plan, "gen": self.gen}
        else:
            counts = self._counts(n_children, bold)
            self.log(f"  breeding {counts['mutation']} mutations, {counts['crossover']} crossovers, "
                     f"{counts['wildcard']} wildcards{'  [BOLD mode: progress stalled]' if bold else ''}")
            user = P.breeder_user(self.gen, survivors, dead, self.graveyard, self._change_memory(), counts, bold)
            ctx = {"n": n_children, "survivors": survivors, "counts": counts, "gen": self.gen}
        try:
            out = await self.brain.breed(system, user, ctx)
        except BudgetExhausted:
            out = {}
        kids = self._make_family_children(out, plan) if family else self._make_children(out, n_children, "mutation")
        if not family and len(kids) < n_children:
            self.log(f"  ! the breeder returned {len(kids)} of {n_children} children; "
                     f"the rest are simple random mutations")
            from .brain import MockBrain  # fallback: simple random mutations, no cost
            fb = await MockBrain(self.cfg, Budget(1e9, self.budget.prices), seed=self.gen).breed(
                "", "", {"n": n_children - len(kids), "survivors": survivors, "gen": self.gen,
                         "counts": self._counts(n_children - len(kids), bold)})
            kids += self._make_children(fb, n_children - len(kids), "mutation")
        for g in kids:
            self.lineage.append({"id": g.id, "gen": self.gen + 1, "origin": g.origin, "parents": g.parents,
                                 "note": f"{g.name}: {g.change_note}", "parent_score": g.parent_score, "delta": None})
        self.population = survivors + kids
        self.breeder_notes.append({"gen": self.gen, "notes": out.get("breeder_notes", "(fallback mutations)")})

        entry["cost"] = self.budget.spent - spent0
        entry["spent"] = self.budget.spent
        entry["seconds"] = time.time() - t0
        self.phase = "idle"
        self.log(f"  gen cost ${entry['cost']:.3f} | total ${self.budget.spent:.2f} of ${self.budget.cap:.2f} | "
                 f"leader: {survivors[0].name} (score {survivors[0].selection_score:+.2f})")

    # ---------------- validation on unseen data
    async def _exam(self, g: Genome, which: str) -> dict:
        """Run one agent on the val/test part of EVERY market (in parallel) and average the results."""
        per = min(int(self.cfg.get("val_max_bars", 1000)),
                  max(300, int(self.cfg.get("val_total_bars", 4000)) // max(1, len(self.markets))))
        segs = [(mk, *segment(mk, which, per)) for mk in self.markets]
        rs = await gather_or_cancel([run_season(g, mk, s, e, self.cfg, self.brain) for mk, s, e in segs])
        per_mk = {mk.name: {"fitness": r["fitness"], **r["metrics"]} for (mk, _, _), r in zip(segs, rs)}
        mean = lambda k: float(np.mean([r["metrics"][k] for r in rs]))
        agg = {"return_pct": mean("return_pct"), "max_dd_pct": mean("max_dd_pct"), "win_rate": mean("win_rate"),
               "avg_R": mean("avg_R"), "trades": int(sum(r["metrics"]["trades"] for r in rs)),
               "profit_factor": mean("profit_factor")}
        fit = float(np.mean([r["fitness"] for r in rs]))
        key = f"{which}:{per}"
        if key not in self.bench_cache:  # same slices every time, so compute the benchmarks once
            self.bench_cache[key] = B.exam([mk for mk, _, _ in segs], [(s, e) for _, s, e in segs], self.cfg)
        bench = self.bench_cache[key]
        return {"fitness": fit, "metrics": agg, "per_market": per_mk,
                "bars": sum(e - s for _, s, e in segs), "trades": [t for r in rs for t in r["trades"]],
                "bench": bench, "verdict": B.verdict(fit, bench)}

    async def validate(self, agents: list[Genome]) -> None:
        todo = [g for g in agents if self._vkey(g) not in self.validated]
        if not todo:
            return
        self.log(f"  validating {', '.join(g.name for g in todo)} on unseen data from {len(self.markets)} market(s)...")
        results = await gather_or_cancel([self._exam(g, "val") for g in todo])
        for g, r in zip(todo, results):
            self.validated[self._vkey(g)] = {"fitness": r["fitness"], "gen": self.gen}
            self.hall.append({"genome": g.to_dict(), "val_fitness": r["fitness"], "val_metrics": r["metrics"],
                              "per_market": r["per_market"], "gen": self.gen, "bench": r["bench"], "verdict": r["verdict"]})
            pm = ", ".join(f"{k} {v['fitness']:+.1f}" for k, v in r["per_market"].items())
            v = r["verdict"]
            self.log(f"    {g.name}: validation fitness {r['fitness']:+.2f} (avg return {r['metrics']['return_pct']:+.2f}%) | {pm}")
            self.log(f"      vs best benchmark ({v['best_benchmark']} {v['best_benchmark_fitness']:+.2f}): "
                     f"{'BEATS all benchmarks' if v['beats_all'] else 'does NOT beat the benchmarks'} ({v['margin']:+.2f})")
        self.hall.sort(key=lambda h: h["val_fitness"], reverse=True)
        self.hall = self.hall[:10]

    @staticmethod
    def _vkey(g: Genome) -> str:
        return f"{g.id}:{len(g.lessons)}"

    # ---------------- final exam on the locked test set
    async def final_exam(self) -> dict:
        if not self.hall:
            raise RuntimeError("No validated champion yet. Run more generations first.")
        g = Genome.from_dict(self.hall[0]["genome"])
        self.log(f"Final exam for {g.name} on the locked test data of {len(self.markets)} market(s)...")
        r = await self._exam(g, "test")
        return {"champion": g.name, "id": g.id, "metrics": r["metrics"], "fitness": r["fitness"],
                "per_market": r["per_market"], "trades": r["trades"],
                "validation_fitness": self.hall[0]["val_fitness"], "bench": r["bench"], "verdict": r["verdict"]}
