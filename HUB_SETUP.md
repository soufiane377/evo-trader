# Running Evo Trader on your hub (Linux service)

The service is one container: a web dashboard plus the evolution engine. It runs nonstop on your server,
pauses and resumes from the dashboard, and picks a running run back up by itself after a restart or redeploy.

## 1. Create the service (in the hub, Services page)

| Field | Value |
|---|---|
| Name | `evo-trader` |
| Type | Docker (a `Dockerfile` is at the top of the project). If the hub asks for a Python app instead: start command `python server.py`, requirements in `requirements.txt` |
| Code | this project folder: the GitHub repo or the uploaded zip, whichever your hub's form offers |
| Port | `8000`. If the hub assigns a different port, set the `PORT` variable to it |
| Health check path | `/health` |
| Resources | 1 CPU and 1 GB RAM are plenty (most of the time is spent waiting for Claude) |

## 2. Secrets and settings (environment variables in the service settings)

| Variable | Secret? | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | yes | Your Claude API key. Without it, only free test runs work. |
| `DASHBOARD_PASSWORD` | yes | Password for the dashboard. Without it, the dashboard is read-only (no buttons). |
| `ALLOW_CONTROLS_WITHOUT_PASSWORD` | no | `1` turns the buttons on without a password, relying on the hub's own login ("Only me"). |
| `DATA_REFRESH_HOURS` | no | How often to download fresh chart data (default `24`, `0` = never). |
| `PORT` | no | Only if the hub needs a port other than 8000. |

Never put the key or the password in a file. Set them only here. You can also skip both: with
`ALLOW_CONTROLS_WITHOUT_PASSWORD=1` and no key, the service runs free test runs only and can't spend anything.

## 3. Persistent storage

Mount a persistent volume at **`/data`**. Runs, the hall of fame and the **spend counter** are kept there.
Without it, every redeploy starts from zero, and the budget cap can't remember earlier spending.
The dashboard shows a red warning if `/data` isn't persistent storage.

Whatever happens, also set a **monthly spend limit** on your account at https://platform.claude.com as a backstop.

## 4. Deploy

Tell Claude in chat that the service exists. Claude starts the deploy, the hub asks you to approve it with a
confirmation code, and Claude then follows the logs until the dashboard is up.

## 5. Use it

1. Open the service's address and sign in with your `DASHBOARD_PASSWORD`.
2. **New run** with Brain = *Free test* first, to check everything on the server without spending.
3. Then a **New run** with Brain = *Claude*: choose the budget, XM account type, leverage, start balance and the
   markets to train on, then press **Start**.
4. Watch it in **Fitness per generation**, the live log and **Full report**. **Pause** stops after the current
   generation, **Stop now** stops at once (that generation re-runs on resume), and **Set budget** raises or lowers
   the cap at any time.
5. When a champion has been validated, **Final exam (once)** tests it on the locked test data.

## Updating

A redeploy keeps everything in `/data`. A run that was going continues automatically after the restart.
The chart data in the Markets section refreshes every `DATA_REFRESH_HOURS`. Existing runs keep their own copy of the
data, so their test set never changes.

## Exact XM conditions (optional)

The broker costs in `markets.yaml` are XM-like estimates. For your account's exact values, run
`python fetch_data.py --mt5` on your Windows PC with MT5 open and logged in to XM. It writes
`data/broker_specs.json` with real contract sizes, swaps, spreads and leverage. Include that file in the project
before deploying, and new runs will use it.
