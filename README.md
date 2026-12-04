# Risk-Managed Momentum: interactive app

Companion app to our 2270 Financial Modeling group assignment. It runs the same backtest as our
notebook (`CU_Groupwork_FM.ipynb`): a long-short momentum strategy on 100 US large caps, scaled to a
constant volatility target (Barroso & Santa-Clara, 2015), compared with SPY and SPMO.

- **Live app:** https://risk-managed-momentum.streamlit.app
- **Source code:** https://github.com/abecasistomas/Tom-s-Abecasis

## What you can do in the app

Every assumption of the notebook's *Variables & assumptions* block can be changed from the sidebar, and every
table and chart recalculates:

| Control | Notebook value |
|---|---|
| Momentum lookback / skip | 12 / 1 months |
| Threshold for winners and losers (or a fixed number of stocks per leg) | 10% |
| Target volatility | 12% |
| Volatility window | 126 trading days |
| Leverage cap | 2.0× |
| Transaction cost | 5 bps per unit traded |
| Download window | Jan 2016 to Nov 2026 |
| Benchmark for beta, alpha and IR | SPY |
| Universe (sectors, single stocks) | all 100 stocks |

Tabs: Overview (growth of $1, executive summary), Strategy (the rule step by step, universe), Data
(sources and checks, DHR fix, T-bill), Signal & holdings (momentum ranking for any month, positions
over time, sector exposure, current portfolio), Volatility scaling, Performance (all measures,
drawdowns, monthly returns, beta), Costs & sensitivity (cost and threshold sensitivity from the
notebook, plus a one- and two-parameter sensitivity explorer) and Team. Each tab has a
"How we did it" pop-up with the explanation from the notebook.

## Consistency with the notebook

`fm/engine.py` is the notebook's code (Returns, Signal, Weights, Unscaled WML, Volatility scaling,
Transaction costs, Risk-free and Performance blocks) wrapped in one function whose arguments are the
assumptions. The data are downloaded with the same `yf.download(...)` calls and the same FRED URL,
and the same DHR adjustment is applied.

`tests/test_engine_vs_notebook.py` runs the notebook's code cells verbatim (`tests/notebook_code.py`)
and the app engine on the same data (with the APIs mocked by a synthetic market) and checks that every
output matches to 1e-12: momentum, weights, scaling factor, turnover, returns, cumulative values,
drawdowns, all performance measures, cost and threshold sensitivity, current portfolio and sector
exposures, for the notebook settings and two other parameter sets.

```bash
pip install -r requirements-dev.txt
python tests/test_engine_vs_notebook.py
```

## Run locally

On a Mac, double-click `Open app (Mac).command`: the first run installs Python 3.12 and the packages
into a `.venv` folder (no password needed), then opens the app in the browser.

Or, with Python 3.10 or later:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first load downloads about 2,700 days × 100 stocks from Yahoo Finance and takes about a minute;
after that the data are cached.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, choose **Create app**,
   pick the repository, branch `main` and main file `app.py`. Under *Advanced settings* choose Python 3.12.
3. Deploy, then copy the app URL into `fm/team.py` (`STREAMLIT_URL`, `GITHUB_URL`), this README, the
   notebook and the prospectus.

Optional: if Yahoo Finance rate-limits the server on the day, the app can fall back to a saved copy of
the data. Create it with `python scripts/make_snapshot.py` and commit the `data_snapshot/` folder. The
app shows a banner whenever it uses the snapshot.

## Project structure

```
app.py                  Streamlit interface
fm/config.py            universe, sample dates, notebook defaults
fm/data.py              API downloads, DHR fix, data checks
fm/engine.py            the notebook's calculations as a function
fm/charts.py            Plotly figures
fm/content.py           explanations, copied from the notebook's markdown
fm/team.py              team names, student numbers, photos, links
assets/team/            team photos
tests/                  notebook-vs-app equivalence test
```

## Data

Yahoo Finance via `yfinance` (prices adjusted for splits and dividends, `auto_adjust=True`) and FRED
(`DGS3MO`, 3-month T-bill). No API keys are needed.
