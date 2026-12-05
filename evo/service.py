"""Evo Trader as a long-running service: the engine runs in the background and is controlled from the web dashboard.

Everything that must survive a restart or redeploy lives in DATA_DIR:
  DATA_DIR/settings.json        which run is current, and whether it should be running
  DATA_DIR/data/                market data refreshed from the dashboard (used by NEW runs)
  DATA_DIR/runs/<name>/         one folder per run: its config, its own copy of the data, state, report
"""
from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import shutil
import signal
import time
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .brain import Budget, BudgetExhausted, ClaudeBrain, FatalAPIError, MockBrain
from .data import load_markets, load_markets_file
from .lab import Lab
from .report import write_report

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def normalize_cfg(cfg: dict) -> dict:
    total = sum(cfg["mix"].values())
    cfg["mix"] = {k: v / total for k, v in cfg["mix"].items()}
    return cfg


def _read_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _write_json(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)


class Controller:
    def __init__(self, app_root: Path, data_dir: Path):
        self.app = app_root
        self.data_dir = data_dir
        self.runs_dir = data_dir / "runs"
        self.fresh_data = data_dir / "data"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.logs: deque[str] = deque(maxlen=600)
        self.cmds: queue.Queue = queue.Queue()
        self.settings = _read_json(data_dir / "settings.json", {})
        self.persistent = os.path.ismount(data_dir) or os.environ.get("DATA_PERSISTENT") == "1"
        self.state = "idle"          # idle | running | pausing | stopped | finished | error | waiting_key
        self.message = "Starting up."
        self.lab: Lab | None = None
        self.cfg: dict | None = None
        self.run_name: str | None = None
        self.want_running = False
        self.task: asyncio.Task | None = None
        self.job: str | None = None  # background job label: refreshing data / final exam
        self.shutdown = False
        self.started = _now()
        self.refresh_hours = float(os.environ.get("DATA_REFRESH_HOURS", "24"))
        self.last_refresh = _read_json(data_dir / "data" / "refreshed.json", {}).get("at_epoch", 0)

    # ------------------------------------------------------------------ helpers
    def log(self, msg: str = "") -> None:
        for line in str(msg).splitlines() or [""]:
            stamped = f"{datetime.now(timezone.utc):%H:%M:%S} {line}"
            self.logs.append(stamped)
            print(stamped, flush=True)

    def _save_settings(self) -> None:
        self.settings["want_running"] = self.want_running
        self.settings["current_run"] = self.run_name
        _write_json(self.data_dir / "settings.json", self.settings)

    @staticmethod
    def key_present() -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    def controls_enabled(self) -> bool:
        return bool(os.environ.get("DASHBOARD_PASSWORD")) or os.environ.get("ALLOW_CONTROLS_WITHOUT_PASSWORD") == "1"

    @staticmethod
    def password_set() -> bool:
        return bool(os.environ.get("DASHBOARD_PASSWORD"))

    def _run_dir(self, name: str) -> Path:
        return self.runs_dir / name

    def list_runs(self) -> list[dict]:
        out = []
        for d in sorted(self.runs_dir.iterdir()) if self.runs_dir.exists() else []:
            meta = _read_json(d / "run.json", None)
            if meta:
                out.append(meta)
        return out

    # ------------------------------------------------------------------ open / create runs
    def _make_brain(self, cfg: dict, budget: Budget):
        if cfg.get("mock"):
            return MockBrain(cfg, budget, cfg.get("seed", 0))
        return ClaudeBrain(cfg, budget)  # raises FatalAPIError if the key is missing

    def open_run(self, name: str) -> None:
        d = self._run_dir(name)
        cfg = _read_json(d / "config.json", None)
        if cfg is None:
            raise ValueError(f"Run '{name}' not found.")
        cfg = normalize_cfg(cfg)
        markets = load_markets(cfg, d)
        budget = Budget(cfg["budget_usd"], cfg["prices"])
        try:
            brain = self._make_brain(cfg, budget)
        except FatalAPIError:
            brain = None  # no key yet: the run can still be viewed
        lab = Lab(cfg, d, markets, brain, budget, log=self.log)
        lab.load()
        budget.cap = float(cfg["budget_usd"])
        self.lab, self.cfg, self.run_name = lab, cfg, name
        self.state, self.message = "idle", f"Run '{name}' loaded at generation {lab.gen}."
        self._save_settings()
        self.log(f"Opened run '{name}' ({'mock' if cfg.get('mock') else 'live Claude'}): generation {lab.gen}, "
                 f"spent ${budget.spent:.2f} of ${budget.cap:.2f}.")

    def data_file(self, name: str) -> Path:
        """Newest copy of a market's bars: refreshed data in DATA_DIR, else the data bundled with the app."""
        f = self.fresh_data / f"{name}_H1.csv"
        return f if f.exists() else self.app / "data" / f"{name}_H1.csv"

    def markets_catalog(self) -> dict:
        return load_markets_file(self.app, {"markets_file": "markets.yaml"})

    def create_run(self, name: str, budget_usd: float, mock: bool, population: int | None = None,
                   markets: list[str] | None = None, account_type: str | None = None,
                   leverage: float | None = None, start_equity: float | None = None) -> None:
        if not NAME_RE.match(name):
            raise ValueError("Run name: lowercase letters, digits, - or _ (max 40).")
        d = self._run_dir(name)
        if d.exists():
            raise ValueError(f"A run named '{name}' already exists.")
        cfg = yaml.safe_load((self.app / "config.yaml").read_text(encoding="utf-8"))
        catalog = self.markets_catalog()
        markets = [m for m in (markets or cfg["train_markets"]) if m in catalog["markets"]]
        if not markets:
            raise ValueError("Pick at least one market to train on.")
        missing = [m for m in markets if not self.data_file(m).exists()]
        if missing:
            raise ValueError(f"No chart data for {', '.join(missing)}. Press 'Refresh chart data' first.")
        cfg.update({"run_name": name, "budget_usd": float(budget_usd), "mock": bool(mock), "train_markets": markets,
                    "markets_file": "markets.yaml"})
        if population:
            cfg["population"] = int(max(4, min(40, population)))
        if account_type in catalog["broker"]["account_types"]:
            cfg["account_type"] = account_type
        if leverage:
            cfg["leverage"] = float(max(1, min(3000, leverage)))
        if start_equity:
            cfg["start_equity"] = float(max(100, min(10_000_000, start_equity)))
        # snapshot data + broker conditions into the run, so later refreshes never change this run's test set
        (d / "data").mkdir(parents=True)
        shutil.copy2(self.app / "markets.yaml", d / "markets.yaml")
        for spec_src in (self.fresh_data / "broker_specs.json", self.app / "data" / "broker_specs.json"):
            if spec_src.exists():
                shutil.copy2(spec_src, d / "data" / "broker_specs.json")
                break
        for m in markets:
            shutil.copy2(self.data_file(m), d / "data" / f"{m}_H1.csv")
        _write_json(d / "config.json", cfg)
        _write_json(d / "run.json", {"name": name, "created": _now(), "mode": "mock" if mock else "live",
                                     "budget_usd": float(budget_usd), "gen": 0, "spent": 0.0, "markets": markets,
                                     "account_type": cfg.get("account_type"), "leverage": cfg.get("leverage"),
                                     "start_equity": cfg.get("start_equity")})
        self.log(f"Created run '{name}': budget ${float(budget_usd):.2f}, {'mock' if mock else 'live Claude'}, "
                 f"population {cfg['population']}, {catalog['broker']['name']} {cfg.get('account_type')} account, "
                 f"1:{cfg.get('leverage'):g}, ${cfg['start_equity']:,.0f}, markets: {', '.join(markets)}.")
        self.open_run(name)

    def _update_run_meta(self) -> None:
        if not self.lab:
            return
        p = self._run_dir(self.run_name) / "run.json"
        meta = _read_json(p, {})
        meta.update({"gen": self.lab.gen, "spent": round(self.lab.budget.spent, 4),
                     "budget_usd": self.lab.budget.cap, "updated": _now()})
        _write_json(p, meta)

    # ------------------------------------------------------------------ commands (called from the web thread)
    def submit(self, action: str, params: dict) -> str:
        allowed = {"start", "pause", "stop_now", "new_run", "set_budget", "switch_run", "refresh_data", "final_exam",
                   "restore"}
        if action not in allowed:
            raise ValueError(f"Unknown action '{action}'.")
        self.cmds.put((action, params or {}))
        return {"start": "Starting...", "pause": "Will pause after the current generation.",
                "stop_now": "Stopping now...", "new_run": "Creating the run...", "set_budget": "Budget updated.",
                "switch_run": "Switching run...", "refresh_data": "Downloading the latest chart data...",
                "final_exam": "Running the final exam...", "restore": "Restoring the backup..."}[action]

    async def _handle(self, action: str, p: dict) -> None:
        busy = self.task is not None and not self.task.done()
        try:
            if action == "start":
                if not self.lab:
                    raise ValueError("Create a run first.")
                if busy:
                    self.want_running = True
                    return
                self.want_running = True
                self._save_settings()
            elif action == "pause":
                self.want_running = False
                self._save_settings()
                if busy:
                    self.state, self.message = "pausing", "Pausing after the current generation finishes."
            elif action == "stop_now":
                self.want_running = False
                self._save_settings()
                if busy:
                    self.task.cancel()
            elif action == "new_run":
                if busy:
                    raise ValueError("Pause the current run first.")
                self.want_running = False
                self.create_run(str(p.get("name", "")).strip().lower(), float(p.get("budget", 3)),
                                str(p.get("mode", "mock")) == "mock",
                                int(p["population"]) if p.get("population") else None,
                                [str(x) for x in p.get("markets") or []] or None,
                                p.get("account_type"), float(p["leverage"]) if p.get("leverage") else None,
                                float(p["start_equity"]) if p.get("start_equity") else None)
            elif action == "switch_run":
                if busy:
                    raise ValueError("Pause the current run first.")
                self.want_running = False
                self.open_run(str(p.get("name", "")))
            elif action == "set_budget":
                if not self.lab:
                    raise ValueError("No run is open.")
                v = float(p.get("budget"))
                if v < 0 or v > 10000:
                    raise ValueError("Budget must be between 0 and 10,000 USD.")
                d = self._run_dir(self.run_name)
                cfg = _read_json(d / "config.json", {})
                cfg["budget_usd"] = v
                _write_json(d / "config.json", cfg)
                self.lab.budget.cap = v
                self.cfg["budget_usd"] = v
                self._update_run_meta()
                self.log(f"Budget for '{self.run_name}' set to ${v:.2f} (spent so far ${self.lab.budget.spent:.2f}).")
                if self.state == "finished":
                    self.state, self.message = "idle", "Budget raised. Press Start to continue."
            elif action == "refresh_data":
                if self.job:
                    raise ValueError(f"Busy: {self.job}.")
                self.task_refresh = asyncio.create_task(self._refresh_data())
            elif action == "final_exam":
                if busy or self.job:
                    raise ValueError("Pause the run first.")
                self.task = asyncio.create_task(self._final_exam(bool(p.get("force"))))
            elif action == "restore":
                if busy or self.job:
                    raise ValueError("Pause the run before restoring a backup.")
                self.restore_backup(Path(p["path"]))
        except (ValueError, KeyError, TypeError) as e:
            self.log(f"! {e}")
            self.message = str(e)

    # ------------------------------------------------------------------ backup / restore (for hosts without persistent storage)
    def make_backup(self) -> Path:
        import tempfile
        import zipfile
        fd, tmp = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            if (self.data_dir / "settings.json").exists():
                z.write(self.data_dir / "settings.json", "settings.json")
            for f in sorted(self.runs_dir.rglob("*")):
                if f.is_file() and not f.name.endswith(".tmp"):
                    z.write(f, "runs/" + f.relative_to(self.runs_dir).as_posix())
        return Path(tmp)

    def restore_backup(self, zpath: Path) -> None:
        import zipfile
        try:
            with zipfile.ZipFile(zpath) as z:
                names = z.namelist()
                if not any(n.startswith("runs/") for n in names):
                    raise ValueError("That file isn't an Evo Trader backup (no runs inside).")
                for n in names:
                    pth = Path(n)
                    if pth.is_absolute() or ".." in pth.parts or not (n == "settings.json" or n.startswith("runs/")):
                        raise ValueError(f"Unsafe path in backup: {n}")
                for n in names:
                    if n.endswith("/"):
                        continue
                    dest = self.data_dir / n
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(n) as src, open(dest, "wb") as out:
                        shutil.copyfileobj(src, out)
        except zipfile.BadZipFile as e:
            raise ValueError("That file isn't a valid zip.") from e
        finally:
            zpath.unlink(missing_ok=True)
        self.settings = _read_json(self.data_dir / "settings.json", {})
        runs = [r["name"] for r in self.list_runs()]
        name = self.settings.get("current_run") if self.settings.get("current_run") in runs else (runs[0] if runs else None)
        self.want_running = False
        self.log(f"Backup restored: {len(runs)} run(s).")
        if name:
            self.open_run(name)
        self.message = "Backup restored. Press Start to continue the run."

    # ------------------------------------------------------------------ background jobs
    async def _refresh_data(self) -> None:
        self.job = "refreshing chart data"
        self.log("Downloading the latest hourly chart data from Yahoo Finance...")
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("fetch_data", self.app / "fetch_data.py")
            fd = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(fd)
            names = list(fd.MARKETS)
            written = await asyncio.get_running_loop().run_in_executor(None, fd.from_yahoo, names, self.fresh_data)
            for w in written:
                self.log(f"  saved {w.name}")
            self.last_refresh = time.time()
            _write_json(self.fresh_data / "refreshed.json", {"at": _now(), "at_epoch": self.last_refresh,
                                                             "markets": len(written)})
            self.log(f"Data refreshed ({len(written)} markets). New runs will use it; existing runs keep their own copy.")
        except Exception as e:
            self.log(f"! Data refresh failed: {e}")
        finally:
            self.job = None

    async def _final_exam(self, force: bool) -> None:
        lab = self.lab
        out = self._run_dir(self.run_name) / "final_exam.json"
        self.job = "final exam"
        try:
            if out.exists() and not force:
                raise ValueError("The final exam was already taken for this run (the test data is no longer unseen).")
            if lab.brain is None:
                lab.brain = self._make_brain(self.cfg, lab.budget)
            res = await lab.final_exam()
            _write_json(out, res)
            mt = res["metrics"]
            self.log(f"FINAL EXAM {res['champion']}: return {mt['return_pct']:+.2f}%, max dd {mt['max_dd_pct']:.2f}%, "
                     f"{mt['trades']} trades, fitness {res['fitness']:+.2f} (validation {res['validation_fitness']:+.2f})")
            v = res["verdict"]
            self.log(f"  VERDICT: {'the champion BEATS all benchmarks' if v['beats_all'] else 'the champion does NOT beat the benchmarks'} "
                     f"on unseen test data (best benchmark: {v['best_benchmark']} {v['best_benchmark_fitness']:+.2f}, margin {v['margin']:+.2f})")
            for k, v in res["per_market"].items():
                self.log(f"  {k}: fitness {v['fitness']:+.2f}, return {v['return_pct']:+.2f}%")
        except (ValueError, RuntimeError, FatalAPIError, BudgetExhausted) as e:
            self.log(f"! Final exam: {e}")
            self.message = str(e)
        finally:
            lab.save()
            self._update_run_meta()
            self.job = None

    async def _run_generations(self) -> None:
        lab, cfg = self.lab, self.cfg
        try:
            if lab.brain is None:
                try:
                    lab.brain = self._make_brain(cfg, lab.budget)
                except FatalAPIError:
                    self.state = "waiting_key"
                    self.message = ("No ANTHROPIC_API_KEY is set for this service. Add it as a secret in the hub's "
                                    "service settings and redeploy. Free test runs work without it.")
                    self.want_running = False
                    self._save_settings()
                    self.log(f"! {self.message}")
                    return
            self.state, self.message = "running", f"Running '{self.run_name}'."
            if not lab.population:
                await lab.found()
            while self.want_running and not self.shutdown:
                if cfg.get("max_generations") and lab.gen >= cfg["max_generations"]:
                    self.state, self.message = "finished", "Reached max_generations."
                    break
                need = lab.estimate_gen_cost()
                if lab.budget.remaining < need:
                    self.state = "finished"
                    self.message = (f"Budget reached: ${lab.budget.remaining:.2f} left, the next generation needs about "
                                    f"${need:.2f}. Raise the budget to continue.")
                    self.log(self.message)
                    break
                await lab.step()
                lab.save()
                self._update_run_meta()
                write_report(lab, cfg, f"Running: generation {lab.gen} finished.")
            else:
                self.state = "stopped"
                self.message = "Paused. Press Start to continue."
        except BudgetExhausted:
            self.state, self.message = "finished", "Budget cap reached mid-generation; that generation re-runs on resume."
            self.log(self.message)
        except asyncio.CancelledError:
            if self.shutdown:
                self.state, self.message = "stopped", "Service restarting. The run resumes automatically when it's back."
            else:
                self.state, self.message = "stopped", "Stopped mid-generation. It re-runs from the start when you resume."
            self.log(self.message)
        except FatalAPIError as e:
            self.state, self.message = "error", f"API problem: {e}"
            self.log(f"! {self.message}")
        except Exception as e:  # keep the service alive and show the problem
            self.state, self.message = "error", f"{type(e).__name__}: {e}"
            self.log("! " + traceback.format_exc())
        finally:
            if not self.shutdown and self.state != "running":
                self.want_running = False  # finished, paused, stopped or failed: wait for the user
            self._save_settings()  # on shutdown want_running stays as it was, so a restart resumes
            lab.phase = "idle"
            lab.save()
            self._update_run_meta()
            write_report(lab, cfg, f"{self.state}: {self.message}")

    # ------------------------------------------------------------------ main loop
    def request_shutdown(self) -> None:
        self.log("Shutdown requested: saving and stopping.")
        self.shutdown = True
        if self.task and not self.task.done():
            self.task.cancel()

    async def run_forever(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, self.request_shutdown)
            except (NotImplementedError, RuntimeError):
                pass
        self.log(f"Evo Trader service up. Data folder: {self.data_dir} "
                 f"({'persistent' if self.persistent else 'NOT persistent: a redeploy will wipe runs'}).")
        self.log(f"API key: {'found' if self.key_present() else 'missing (free test runs only)'} | dashboard controls: "
                 f"{'on, password' if self.password_set() else 'on, protected by the host login' if self.controls_enabled() else 'off (no DASHBOARD_PASSWORD)'}")
        try:
            if self.settings.get("current_run") and self._run_dir(self.settings["current_run"]).exists():
                resume = bool(self.settings.get("want_running"))  # read before open_run rewrites settings
                self.open_run(self.settings["current_run"])
                self.want_running = resume
                self._save_settings()
                if self.want_running:
                    self.log("It was running before the restart: resuming.")
            elif os.environ.get("AUTOSTART_RUN"):
                # first boot without dashboard controls: AUTOSTART_RUN=name, AUTOSTART_BUDGET=usd, AUTOSTART_MODE=live|mock
                self.create_run(os.environ["AUTOSTART_RUN"], float(os.environ.get("AUTOSTART_BUDGET", "3")),
                                os.environ.get("AUTOSTART_MODE", "mock") != "live")
                self.want_running = True
            else:
                self.message = "No run yet. Create one from the dashboard."
        except Exception as e:
            self.state, self.message = "error", f"{type(e).__name__}: {e}"
            self.log("! " + traceback.format_exc())

        while not self.shutdown:
            while not self.cmds.empty():
                await self._handle(*self.cmds.get_nowait())
            if self.want_running and self.lab and (self.task is None or self.task.done()) and not self.job:
                self.task = asyncio.create_task(self._run_generations())
            if (self.refresh_hours > 0 and not self.job and time.time() - self.last_refresh > self.refresh_hours * 3600):
                self.last_refresh = time.time()  # also blocks retries if Yahoo fails; next try in refresh_hours
                self.task_refresh = asyncio.create_task(self._refresh_data())
            await asyncio.sleep(0.5)
        if self.task and not self.task.done():
            try:
                await asyncio.wait_for(self.task, timeout=8)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                pass
        self.log("Saved. Bye.")

    # ------------------------------------------------------------------ status for the dashboard
    def status(self) -> dict:
        lab = self.lab
        st = {
            "state": self.state, "message": self.message, "job": self.job, "started": self.started,
            "key_present": self.key_present(), "controls": self.controls_enabled(), "persistent": self.persistent,
            "password": self.password_set(),
            "data_dir": str(self.data_dir), "runs": self.list_runs(), "logs": list(self.logs)[-120:],
            "want_running": self.want_running, "run": None,
        }
        if lab:
            b = lab.budget
            hist = list(lab.history)
            last = hist[-1] if hist else None
            hall = list(lab.hall)
            st["run"] = {
                "name": self.run_name, "mode": "mock" if self.cfg.get("mock") else "live", "gen": lab.gen,
                "spent": round(b.spent, 4), "cap": b.cap, "calls": b.calls, "phase": lab.phase,
                "progress": dict(lab.progress), "population": len(lab.population),
                "leader": last["leader"] if last else None,
                "leader_score": round(last["best_selection"], 2) if last else None,
                "last_market": last.get("market") if last else None,
                "next_gen_cost": round(lab.estimate_gen_cost(), 3) if lab.population else None,
                "champion": hall[0]["genome"]["name"] if hall else None,
                "champion_fitness": round(hall[0]["val_fitness"], 2) if hall else None,
                "champion_verdict": hall[0].get("verdict") if hall else None,
                "markets": [{"name": m.name, "bars": len(m)} for m in lab.markets],
                "account_type": self.cfg.get("account_type"), "leverage": self.cfg.get("leverage"),
                "start_equity": self.cfg.get("start_equity"),
                "series": [{"gen": h["gen"], "best": round(h["best_fitness"], 2), "median": round(h["median_fitness"], 2),
                            "leader": round(h["best_selection"], 2), "market": h.get("market", ""),
                            "bench": h.get("best_bench")} for h in hist[-200:]],
                "final_exam": (self._run_dir(self.run_name) / "final_exam.json").exists(),
            }
        return st
