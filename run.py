"""Evo Trader: Claude-powered trading agents that evolve, generation after generation, until the budget cap.

  python run.py                 start, or resume the run named in config.yaml
  python run.py --mock          free test run (fake brain, no API)
  python run.py --final-exam    test the champion ONCE on the locked test data
  python run.py --report        just rebuild report.html
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import yaml

from evo.brain import Budget, BudgetExhausted, ClaudeBrain, FatalAPIError, MockBrain
from evo.data import load_markets
from evo.lab import Lab
from evo.report import write_report

ROOT = Path(__file__).resolve().parent


def load_dotenv(path: Path) -> None:
    """Read KEY=value lines from .env (if present) without overriding variables already set."""
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_cfg(path: Path, args) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if args.mock:
        cfg["mock"] = True
    if args.run:
        cfg["run_name"] = args.run
    if args.budget is not None:
        cfg["budget_usd"] = args.budget
    if args.max_generations is not None:
        cfg["max_generations"] = args.max_generations
    mix = cfg["mix"]
    total = sum(mix.values())
    cfg["mix"] = {k: v / total for k, v in mix.items()}
    return cfg


async def main(args) -> int:
    load_dotenv(ROOT / ".env")
    cfg = load_cfg(Path(args.config), args)
    run_dir = ROOT / "runs" / cfg["run_name"]
    markets = load_markets(cfg, ROOT)

    budget = Budget(cfg["budget_usd"], cfg["prices"])
    brain = MockBrain(cfg, budget, cfg.get("seed", 0)) if cfg.get("mock") else ClaudeBrain(cfg, budget)
    lab = Lab(cfg, run_dir, markets, brain, budget)
    resumed = lab.load()
    budget.cap = float(cfg["budget_usd"])  # a raised cap in config.yaml applies on resume

    if args.report:
        write_report(lab, cfg, "Report rebuilt.")
        print(f"Report: {run_dir / 'report.html'}")
        return 0

    if args.final_exam:
        out_file = run_dir / "final_exam.json"
        if out_file.exists() and not args.force:
            print("The final exam was already taken. The test data is no longer 'unseen'.\n"
                  "Re-run with --force only if you understand that.")
            return 1
        res = await lab.final_exam()
        lab.save()
        out_file.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
        mt = res["metrics"]
        print(f"\n{res['champion']} on locked test data: return {mt['return_pct']:+.2f}%, max drawdown "
              f"{mt['max_dd_pct']:.2f}%, {mt['trades']} trades, win rate {mt['win_rate']:.0%}, "
              f"fitness {res['fitness']:+.2f} (validation was {res['validation_fitness']:+.2f})")
        for k, v in res["per_market"].items():
            print(f"  {k:7s} fitness {v['fitness']:+.2f}, return {v['return_pct']:+.2f}%, dd {v['max_dd_pct']:.2f}%, {v['trades']} trades")
        vd = res["verdict"]
        print(f"VERDICT: {'BEATS all benchmarks' if vd['beats_all'] else 'does NOT beat the benchmarks'} "
              f"(best benchmark {vd['best_benchmark']} {vd['best_benchmark_fitness']:+.2f}, margin {vd['margin']:+.2f})")
        return 0

    for mk in markets:
        print(f"Data {mk.name:7s}: {len(mk):,} bars | train {mk.train[1]-mk.train[0]:,} | validation "
              f"{mk.val[1]-mk.val[0]:,} | test {mk.test[1]-mk.test[0]:,} (locked) | spread {mk.spread:g}")
    print(f"Broker: {cfg.get('account_type', 'standard')} account, leverage 1:{cfg.get('leverage')}, "
          f"start ${cfg['start_equity']:,}")
    print(f"Mode: {'MOCK (free, fake brain)' if cfg.get('mock') else 'LIVE Claude API'} | "
          f"budget ${budget.cap:.2f} | already spent ${budget.spent:.2f}")
    if resumed:
        print(f"Resuming '{cfg['run_name']}' after generation {lab.gen}.")

    stop_reason = "max generations reached"
    try:
        if not lab.population:
            await lab.found()
        while True:
            if cfg["max_generations"] and lab.gen >= cfg["max_generations"]:
                break
            need = lab.estimate_gen_cost()
            if budget.remaining < need:
                stop_reason = (f"budget: ${budget.remaining:.2f} left, next generation needs about ${need:.2f}. "
                               f"Raise budget_usd in config.yaml and run again to continue.")
                break
            await lab.step()
            lab.save()
            write_report(lab, cfg, f"Running: generation {lab.gen} finished.")
    except BudgetExhausted:
        stop_reason = "budget cap reached mid-generation (that generation will re-run on resume)."
    except KeyboardInterrupt:
        stop_reason = "stopped by you (Ctrl+C). Run again to resume."
    except FatalAPIError as e:
        stop_reason = f"API problem: {e}"
    finally:
        lab.save()  # always save, so spend is never forgotten
        write_report(lab, cfg, f"Stopped after generation {lab.gen}: {stop_reason}")

    print(f"\nStopped: {stop_reason}")
    print(f"Generations: {lab.gen} | spent ${budget.spent:.2f} of ${budget.cap:.2f} | Claude calls: {budget.calls:,}")
    print(f"Report:   {run_dir / 'report.html'}")
    if lab.hall:
        print(f"Champion: {run_dir / 'champion.md'}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description="Evolve Claude-powered trading agents.")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--mock", action="store_true", help="free test mode: fake brain, no API calls")
    ap.add_argument("--run", help="run name (overrides config)")
    ap.add_argument("--budget", type=float, help="budget in USD (overrides config)")
    ap.add_argument("--max-generations", type=int, help="stop after this many generations")
    ap.add_argument("--final-exam", action="store_true", help="test the champion once on the locked test data")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true", help="only rebuild report.html")
    try:
        sys.exit(asyncio.run(main(ap.parse_args())))
    except KeyboardInterrupt:
        print("\nStopped. Progress up to the last finished generation is saved.")
    except BudgetExhausted as e:
        print(f"\n{e} Raise budget_usd in config.yaml (or use --budget) and run again.")
        sys.exit(1)
    except (FileNotFoundError, ValueError, RuntimeError, FatalAPIError) as e:
        print(f"\nError: {e}")
        sys.exit(1)
