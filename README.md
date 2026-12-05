# Evo Trader

A population of trading agents powered by Claude. They trade in parallel, the fittest survive, and Claude breeds the next generation from them. It runs generation after generation, nonstop, until your budget cap is reached.

- **Every decision is Claude thinking.** At each decision point, an agent sees recent candles, indicators, its open position, its account and its own notes, then decides to buy, sell, close or hold. It also sets its own stop, target and risk, and can trail its stop.
- **Every agent has DNA:** a written playbook (its trading philosophy), three genes (risk cap, how often it thinks, how far back it looks), and lessons inherited from its ancestors.
- **Evolution:** the top 25% survive unchanged. Claude (Sonnet) breeds children from them: about 60% small mutations, 25% crossovers of two parents and 15% wildcards. If progress stalls, mutations get bolder.
- **Learning:** after each season, survivors write lessons into their DNA. Agents that die leave warnings in a graveyard, which the breeder reads.
- **Diversity:** at most 2 survivors per bloodline, so one family can't take over.
- **Thinking costs energy:** every decision costs a little fitness. Agents that think less often (and cost you less) have an edge, unless the extra thinking pays off.
- **Realistic broker costs (modelled on XM):** lots and lot steps, spread per account type (Standard, Ultra Low, Zero), commission, leverage and margin, a 20% stop-out, overnight swaps (3x on Wednesdays or Fridays) and negative balance protection. Agents see these costs and learn to trade around them.
- **20 markets:** forex majors and crosses, gold, silver, copper, WTI and Brent oil, natural gas, the S&P 500, Nasdaq 100, Dow and Bitcoin. You choose which ones the agents train on.
- **Web dashboard:** `server.py` runs everything as a web service with charts for every market, live progress and Start/Pause buttons. It's made for your hub's Linux services (see **HUB_SETUP.md**).
- **Honest testing:** seasons run on anonymized history (no dates, no symbol, prices rebased) so Claude can't "remember" what happened. Champions are checked on unseen validation data. A locked test set is kept for one final exam.

## Quick start (Windows)

1. Install Python 3.10 or newer from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"**.
2. **Free test first:** open this folder, click the address bar, type `cmd`, press Enter, then run `start.bat --mock`. This uses a fake brain and pretend costs. Open `runs\run1\report.html` in your browser afterwards.
3. **Your API key:** get one at https://platform.claude.com. API usage is billed separately from a Claude subscription. **Set a monthly spend limit there too**, as a backstop. Copy `.env.example` to a new file named `.env` and paste your key after `ANTHROPIC_API_KEY=`.
4. **Real run:** in `config.yaml`, set `budget_usd` to what you're willing to spend and give it a fresh `run_name` (e.g. `live1`). Then double-click `start.bat`.

It runs generation after generation until the budget is used up. `report.html` updates after every generation.

- **Stop:** Ctrl+C, or close the window. Progress up to the last finished generation is saved.
- **Continue:** run `start.bat` again with the same `run_name`. To keep going past the cap, raise `budget_usd`. Spend is counted across restarts, so the cap always means total spend for that run.

On Mac/Linux: `pip install -r requirements.txt`, then `python run.py --mock` or `python run.py`.

## Run it on your hub instead (web dashboard)

See **HUB_SETUP.md**: create the service, add your API key and a dashboard password as secrets, mount storage at `/data`, then deploy. To try the dashboard on your own PC first: `python server.py`, then open http://localhost:8000.

## The chart data

`data/` already holds about 2 years of hourly bars (to Dec 2026, UTC) for 20 markets, collected from Yahoo Finance. Metals, energy and indices use front-month futures, which track the CFD prices closely (expect a small jump on contract roll days).

- Each generation trades a random 400-bar slice of one training market (`train_markets` in `config.yaml`). The agents aren't told which market, which pushes them toward rules that work across markets instead of memorizing one.
- The oldest 70% of every market is for training. The next 15% is validation (checked every 5 generations). The newest 15% is locked for the final exam.
- **Refresh to the latest bars:** `python fetch_data.py`
- **Longer history plus your broker's exact costs:** with MetaTrader 5 open and logged in (e.g. to XM), run `pip install MetaTrader5`, then `python fetch_data.py --mt5`. It pulls years of H1 bars and saves `data/broker_specs.json` with your account's real contract sizes, swaps, spreads and leverage, which override the estimates. If your broker names a symbol differently, change its `mt5:` name in `markets.yaml`.
- **Add markets or change costs:** edit `markets.yaml`. Values marked "est", and all swap rates, are estimates.

## Broker costs

`config.yaml` sets the account: `account_type` (standard / ultra_low / zero), `leverage` and `start_equity`. Every trade pays the spread for that account type, plus the commission on Zero. Positions held through 22:00 UTC pay or earn swap, 3x on Wednesdays (forex and metals) or Fridays (energy and indices). Size is rounded to 0.01 lots and cut if margin is short. If equity falls to 20% of used margin, the position is stopped out. An agent that wipes out its account takes a heavy fitness penalty.

## Cost and speed (rough estimates)

Prices from the Claude pricing page (Dec 2026): Haiku 5.5 is $0.10 per million input tokens and $0.50 per million output tokens; Sonnet 5.5 is $2 / $10.

| | Approx. |
|---|---|
| One trading decision (Haiku) | ~$0.0002 |
| One generation: 12 agents x 400 bars, deciding every 4 bars (~1,200 decisions + reflections + breeding) | ~$0.25 to $0.40 |
| Validation (every 5th generation: top 2 agents on all training markets, 4,000 bars in total) | adds ~$0.30 to $0.50 |
| $10 budget | roughly 25 to 40 generations |
| Time per generation | a few minutes |

Agents that decide every bar cost about 4 times more. The thinking-energy penalty pushes evolution away from that unless it pays off. The budget guard reserves the worst-case cost of every call before making it, so parallel calls can't push spend past your cap. It also stops before starting a generation it can't afford.

## Files it writes (`runs/<run_name>/`)

- `report.html`: progress chart, current population with playbooks, hall of fame, the champion's family tree, graveyard warnings and the breeder's notes
- `champion.md`: the best agent on unseen data (its playbook, genes and lessons). This is what you'd take to a demo account.
- `state.json`: everything needed to resume
- `final_exam.json`: created by `python run.py --final-exam`

## The final exam

When you're happy with a champion, run:

```
python run.py --final-exam
```

This tests the champion ONCE on the locked test data it has never seen. Expect it to do worse than in validation, and treat a big drop as a sign of overfitting. Run it only once: if you keep tuning after looking at the test result, the test data stops being unseen.

## Knobs worth knowing (`config.yaml`)

| Setting | What it does |
|---|---|
| `population` | agents per generation (more = more diversity, more cost) |
| `window_bars` | length of each season |
| `survival_rate`, `mix` | how many survive, and how children are made |
| `train_markets` | which markets the agents train on |
| `account_type`, `leverage`, `start_equity` | the simulated XM account |
| `max_risk_pct_cap` | max risk per trade, a hard limit Claude can't override |
| `drawdown_penalty`, `metabolism_per_100_decisions`, `min_trades` | what "fit" means |
| `trader_model`, `breeder_model` | e.g. use `claude-sonnet-5-5` as trader for smarter but ~20x pricier decisions |
| `max_parallel_calls` | lower it if you see rate-limit errors |

The prompts are all in `evo/prompts.py` if you want to change how agents think.

## Troubleshooting

- **"No API key found"**: create `.env` from `.env.example` with your key (Quick start, step 3).
- **Rate-limit errors or slow runs**: lower `max_parallel_calls`. The SDK retries automatically.
- **"Not enough training data"**: use a longer file (try `fetch_data.py --mt5`), or lower `window_bars`.
- **Yahoo returns no data**: it rate-limits sometimes. Wait a minute and run `fetch_data.py` again.
- **"No price for model"**: add that model under `prices:` in `config.yaml`.

## Important

Results on historical data, even unseen validation data, often fall apart in live markets. Paper trade any champion on a demo account for weeks before risking real money. This is a research tool, not financial advice.
