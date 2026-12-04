"""Risk-Managed Momentum: interactive companion app to the group's notebook.

Run locally:  streamlit run app.py
All numbers come from fm/engine.py, which is the notebook's code wrapped in a function.
"""
from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from fm import charts, config, content, engine, team
from fm import data as fmdata
from fm.engine import BacktestError

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='Risk-Managed Momentum', page_icon=':material/trending_up:', layout='wide')

# ============================================================================ styling
st.markdown("""
<style>
:root { --ink:#151936; --ink2:#5A6080; --cobalt:#2747C9; --line:#D9DEEC; --paper:#F4F6FB; }
.block-container { padding-top: 2.2rem; max-width: 1380px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
[data-testid="stTabs"] [data-baseweb="tab"] { padding: 10px 14px; border-radius: 8px 8px 0 0; }
[data-testid="stTabs"] [data-baseweb="tab"] p { font-size: 15px; font-weight: 600; }
[data-testid="stTabs"] [aria-selected="true"] { background: #fff; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #fff; }
[data-testid="stSidebar"] [data-testid="stExpander"] details { border-color: #2E3462; }

.hero { padding: 6px 0 18px 0; }
.hero .course { color: var(--ink2); font-size: 15px; margin: 0 0 6px 0; }
.hero h1 { font-family: 'Bricolage Grotesque', sans-serif; font-size: 46px; line-height: 1.02; margin: 0 0 14px 0;
           color: var(--ink); font-weight: 800; padding: 0; }
.rule { font-family: 'Bricolage Grotesque', sans-serif; font-size: 23px; line-height: 1.55; color: var(--ink);
        max-width: 1080px; margin: 0; font-weight: 500; }
.chip { display: inline-block; padding: 0 9px; margin: 0 1px; border-radius: 7px; background: #E3E9FF;
        color: var(--cobalt); font-weight: 700; white-space: nowrap; }
.chip.changed { background: #FFE7D8; color: #A8430F; }
.status { display:inline-flex; align-items:center; gap:8px; margin-top: 14px; font-size: 14px; color: var(--ink2); }
.status .dot { width: 9px; height: 9px; border-radius: 50%; background: #0aac23; display:inline-block; }
.status.custom .dot { background: #f47230; }

.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 6px 0 8px 0; }
.kpi { background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px 12px 16px; }
.kpi .label { color: var(--ink2); font-size: 13.5px; margin-bottom: 4px; }
.kpi .value { font-family: 'Bricolage Grotesque', sans-serif; font-size: 28px; font-weight: 700; color: var(--ink); white-space: nowrap;
              line-height: 1.1; font-variant-numeric: tabular-nums; }
.kpi .cmp { color: var(--ink2); font-size: 13px; margin-top: 6px; font-variant-numeric: tabular-nums; }
.kpi .sw { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; }
@media (max-width: 640px) { .hero h1 { font-size: 34px; }
                            .rule { font-size: 18px; } }

.summary { width: 100%; border-collapse: separate; border-spacing: 0; background:#fff; border:1px solid var(--line);
           border-radius: 12px; overflow: hidden; font-variant-numeric: tabular-nums; font-size: 14.5px; }
.summary th, .summary td { padding: 9px 14px; text-align: right; border-bottom: 1px solid #EEF1F7; }
.summary th:first-child, .summary td:first-child { text-align: left; color: var(--ink); }
.summary thead th { background: #F7F8FC; color: var(--ink); font-weight: 700; }
.summary tbody tr:last-child td { border-bottom: none; }
.summary td.hl { background: #F2F6FF; font-weight: 700; color: var(--ink); }
.summary .sw { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }

.step { background:#fff; border:1px solid var(--line); border-radius: 12px; padding: 14px 16px; min-height: 236px; }
.step .n { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 26px; color: var(--cobalt); line-height: 1; }
.step .t { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 18px; color: var(--ink); margin: 8px 0 4px 0; }
.step .d { color: var(--ink2); font-size: 14px; line-height: 1.45; }
.step .v { margin-top: 8px; font-size: 14px; color: var(--ink); }

.member { background:#fff; border:1px solid var(--line); border-radius: 16px; padding: 22px 18px; text-align:center; }
.member img, .member .ini { width: 132px; height: 132px; border-radius: 50%; object-fit: cover; margin: 0 auto 14px auto; display:block; }
.member .ini { background: #E3E9FF; color: var(--cobalt); font-family:'Bricolage Grotesque',sans-serif; font-weight:800;
               font-size: 44px; line-height: 132px; }
.member .nm { font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size: 20px; color: var(--ink); }
.member .no { color: var(--ink2); font-size: 14px; margin-top: 2px; }
.member .rl { color: var(--ink); font-size: 14px; margin-top: 8px; }
.note { color: var(--ink2); font-size: 14px; }
</style>
""", unsafe_allow_html=True)


# ============================================================================ helpers
def pct(x, d=2):
    return 'n/a' if x is None or pd.isna(x) else f'{round(float(x), d + 2) + 0.0:.{d}%}'


def num(x, d=2):
    return 'n/a' if x is None or pd.isna(x) else f'{round(float(x), d) + 0.0:.{d}f}'


def explain(label, *texts):
    with st.popover(label, icon=':material/menu_book:'):
        st.caption('From our notebook (base case)')
        for t in texts:
            st.markdown(t)


def plot(fig, key=None):
    st.plotly_chart(fig, config=charts.PLOT_CONFIG, key=key)


# ============================================================================ data
@st.cache_resource(show_spinner=False)
def load_market_data():
    try:
        return fmdata.download_all()
    except Exception as e:  # API down or rate-limited: fall back to a snapshot if the repo has one
        snap = fmdata.load_snapshot()
        if snap is None:
            raise RuntimeError(f'Download from Yahoo Finance / FRED failed: {e}') from e
        snap.warnings.append(f'Live download failed ({e}); using the saved data snapshot.')
        return snap


with st.spinner('Downloading 100 stocks, 2 benchmarks and the T-bill rate from Yahoo Finance and FRED. '
                'The first load takes about a minute.'):
    try:
        MD = load_market_data()
    except RuntimeError as e:
        st.error(f'{e}. Reload the page to try again.')
        if st.button('Try again'):
            st.cache_resource.clear()
            st.rerun()
        st.stop()

DATA_KEY = f'{MD.source}|{MD.downloaded_at}'
MONTHS = list(MD.df_prices.index)


@st.cache_resource(show_spinner=False, max_entries=300)
def run_cached(data_key: str, pkey: tuple):
    p = dict(pkey)
    md = fmdata.slice_window(load_market_data(), p['start_date'], p['end_date'], p['tickers'])
    return engine.run_backtest(md, **p)


def key_of(p: dict) -> tuple:
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in p.items()))


# ============================================================================ sidebar: assumptions
STATE_DEFAULTS = {
    'lookback': 12, 'skip': 1, 'leg_mode': '% of stocks', 'threshold_pct': 10, 'n_per_leg': 10,
    'cost_bps': 5.0, 'target_vol_pct': 12, 'vol_window': 126, 'max_leverage': 2.0, 'trading_days': 252,
    'benchmark': 'SPY', 'window': (0, len(MONTHS) - 1), 'sectors': list(config.UNIVERSE),
    'excluded': [],
}
for k, v in STATE_DEFAULTS.items():
    st.session_state.setdefault(k, v)


def reset_defaults():
    for k, v in STATE_DEFAULTS.items():
        st.session_state[k] = v


with st.sidebar:
    st.markdown('## Assumptions')
    st.caption('Every chart and number in the app recalculates when you move a control.')
    st.button('Reset to notebook settings', on_click=reset_defaults, icon=':material/restart_alt:',
              width='stretch')

    with st.expander('Signal: momentum and legs', expanded=True, icon=':material/stacked_line_chart:'):
        st.slider('Lookback (months)', 1, 36, key='lookback', help=content.HELP['lookback'])
        st.slider('Skip (months)', 0, 6, key='skip', help=content.HELP['skip'])
        st.segmented_control('Leg size set by', ['% of stocks', 'Number of stocks'], key='leg_mode',
                             required=True)
        if st.session_state.leg_mode == '% of stocks':
            st.slider('Threshold: winners and losers', 1, 50, key='threshold_pct', format='%d%%',
                      help=content.HELP['threshold'])
        else:
            st.slider('Stocks per leg', 1, 50, key='n_per_leg', help=content.HELP['n_per_leg'])

    with st.expander('Risk scaling', expanded=True, icon=':material/speed:'):
        st.slider('Target volatility', 2, 40, key='target_vol_pct', format='%d%%',
                  help=content.HELP['target_vol'])
        st.slider('Volatility window (trading days)', 21, 252, key='vol_window',
                  help=content.HELP['vol_window'])
        st.slider('Leverage cap', 0.5, 5.0, step=0.1, key='max_leverage', format='%.1f×',
                  help=content.HELP['max_leverage'])

    with st.expander('Costs', expanded=True, icon=':material/payments:'):
        st.slider('Transaction cost (bps per unit traded)', 0.0, 100.0, step=0.5, key='cost_bps',
                  format='%.1f', help=content.HELP['transaction_cost'])

    with st.expander('Sample and benchmark', icon=':material/date_range:'):
        st.select_slider('Download window (months)', options=list(range(len(MONTHS))), key='window',
                         format_func=lambda i: MONTHS[i].strftime('%b %Y'),
                         help='Same as changing start_date and end_date in the notebook.')
        st.segmented_control('Benchmark for beta, alpha and IR', config.BENCHMARKS, key='benchmark',
                             required=True, help=content.HELP['benchmark'])

    with st.expander('Universe', icon=':material/grid_view:'):
        st.multiselect('Sectors included', list(config.UNIVERSE), key='sectors')
        pool = [t for s in st.session_state.sectors for t in config.UNIVERSE[s]]
        st.session_state.excluded = [t for t in st.session_state.excluded if t in pool]
        st.multiselect('Exclude individual stocks', pool, key='excluded')

    with st.expander('Advanced', icon=':material/tune:'):
        st.selectbox('Trading days per year', [252, 250, 260], key='trading_days',
                     help=content.HELP['trading_days'])

    if team.STREAMLIT_URL or team.GITHUB_URL:
        st.divider()
        if team.GITHUB_URL:
            st.link_button('Source code on GitHub', team.GITHUB_URL, icon=':material/code:', width='stretch')
    st.divider()
    st.caption(f"Data: {'Yahoo Finance and FRED APIs' if MD.source == 'API' else 'saved snapshot'}, "
               f"loaded {MD.downloaded_at}.")

ss = st.session_state
tickers = tuple(t for s in config.UNIVERSE if s in ss.sectors for t in config.UNIVERSE[s]
                if t not in ss.excluded)
win = ss.window if isinstance(ss.window, (tuple, list)) and len(ss.window) == 2 else STATE_DEFAULTS['window']
w0, w1 = MONTHS[min(win)], MONTHS[max(win)]
PARAMS = {
    'lookback': int(ss.lookback), 'skip': int(ss.skip),
    'threshold': ss.threshold_pct / 100, 'n_per_leg': None if ss.leg_mode == '% of stocks' else int(ss.n_per_leg),
    'transaction_cost': ss.cost_bps / 10000, 'target_vol': ss.target_vol_pct / 100,
    'vol_window': int(ss.vol_window), 'max_leverage': float(ss.max_leverage),
    'trading_days': int(ss.trading_days), 'benchmark': ss.benchmark,
    'start_date': w0.strftime('%Y-%m-%d'), 'end_date': (w1 + pd.offsets.MonthBegin(1)).strftime('%Y-%m-%d'),
    'tickers': tickers,
}
CHANGED = {k for k in PARAMS if PARAMS[k] != config.DEFAULTS[k] and not (k == 'threshold' and PARAMS['n_per_leg'])}
if PARAMS['n_per_leg'] is not None:
    CHANGED.add('n_per_leg')

if len(tickers) < 2:
    st.error('Select at least two stocks in the Universe settings.')
    st.stop()

try:
    R = run_cached(DATA_KEY, key_of(PARAMS))
except BacktestError as e:
    st.error(f'{e} Change the settings in the sidebar.')
    st.stop()

M = R.metrics
BENCH = PARAMS['benchmark']
RM, UN = 'Risk-managed WML', 'Unscaled WML'
leg_min, leg_max = int(R.n_leg[R.weights.abs().sum(axis=1) > 0].min()), int(R.n_leg[R.weights.abs().sum(axis=1) > 0].max())
for w in MD.warnings:
    st.warning(w)


# ============================================================================ hero
def chip(text, *keys):
    cls = 'chip changed' if any(k in CHANGED for k in keys) else 'chip'
    return f'<span class="{cls}">{text}</span>'


legs_txt = (f'top {chip(pct(PARAMS["threshold"], 0), "threshold")}' if PARAMS['n_per_leg'] is None
            else f'top {chip(str(PARAMS["n_per_leg"]) + " stocks", "n_per_leg")}')
short_txt = (f'bottom {chip(pct(PARAMS["threshold"], 0), "threshold")}' if PARAMS['n_per_leg'] is None
             else f'bottom {chip(str(PARAMS["n_per_leg"]) + " stocks", "n_per_leg")}')
legs_n = f'{leg_min}' if leg_min == leg_max else f'{leg_min} to {leg_max}'
status = ('<div class="status"><span class="dot"></span>Notebook settings: same assumptions and calculations '
          'as our notebook.</div>') if not CHANGED else (
          f'<div class="status custom"><span class="dot"></span>Custom scenario. Highlighted values differ from '
          f'the notebook. Use "Reset to notebook settings" to return to the base case.</div>')
st.markdown(f"""
<div class="hero">
  <p class="course">{content.COURSE}</p>
  <h1>{content.TITLE}</h1>
  <p class="rule">Each month, go long the {legs_txt} and short the {short_txt} of
  {chip(str(len(tickers)) + ' stocks', 'tickers')} ranked on their
  {chip(f'{PARAMS["lookback"]}-month', 'lookback')} return skipping the last
  {chip(f'{PARAMS["skip"]} month' + ('s' if PARAMS['skip'] != 1 else ''), 'skip')}
  ({legs_n} stocks per leg). Scale the bets to a {chip(pct(PARAMS['target_vol'], 0) + ' volatility target', 'target_vol')}
  forecast over {chip(f'{PARAMS["vol_window"]} days', 'vol_window')}, capped at
  {chip(f'{PARAMS["max_leverage"]:.1f}×', 'max_leverage')}, paying
  {chip(f'{PARAMS["transaction_cost"] * 10000:g} bps', 'transaction_cost')} per unit traded.</p>
  {status}
</div>
""", unsafe_allow_html=True)

tabs = st.tabs([':material/dashboard: Overview', ':material/route: Strategy', ':material/database: Data',
                ':material/leaderboard: Signal & holdings', ':material/speed: Volatility scaling',
                ':material/monitoring: Performance', ':material/tune: Costs & sensitivity',
                ':material/groups: Team'])


# ============================================================================ 1. Overview
def tiles(items):
    html = ''.join(f'<div class="kpi"><div class="label">{lab}</div><div class="value">{val}</div>'
                   + (f'<div class="cmp">{note}</div>' if note else '') + '</div>' for lab, val, note in items)
    st.markdown(f'<div class="kpis">{html}</div>',
                unsafe_allow_html=True)


def summary_table(rows):
    head = ''.join(f'<th><span class="sw" style="background:{charts.COLORS[s]}"></span>{s}</th>'
                   for s in config.SERIES_ORDER)
    body = ''.join('<tr><td>' + name + '</td>' + ''.join(
        f'<td class="{"hl" if s == RM else ""}">{f(vals[s])}</td>' for s in config.SERIES_ORDER) + '</tr>'
        for name, vals, f in rows)
    st.markdown(f'<table class="summary"><thead><tr><th>Measure</th>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)


def kpi(label, value, cmp_name=None, cmp_value=None):
    cmp = ''
    if cmp_name:
        cmp = (f'<div class="cmp"><span class="sw" style="background:{charts.COLORS[cmp_name]}"></span>'
               f'{cmp_name} {cmp_value}</div>')
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div>{cmp}</div>'


with tabs[0]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown(f'### Risk-managed WML, {R.sample[0]:%B %Y} to {R.sample[-1]:%B %Y} ({len(R.sample)} months)')
    with c2:
        explain('How we did it', content.STRATEGY_WHAT, content.STRATEGY_INVESTOR, content.ASSUMPTIONS)

    st.markdown('<div class="kpis">' + ''.join([
        kpi('Annualised average return', pct(M.loc['Ann. average return', RM]), BENCH, pct(M.loc['Ann. average return', BENCH])),
        kpi('Annualised volatility', pct(M.loc['Ann. volatility', RM]), BENCH, pct(M.loc['Ann. volatility', BENCH])),
        kpi('Sharpe ratio', num(M.loc['Sharpe ratio', RM]), BENCH, num(M.loc['Sharpe ratio', BENCH])),
        kpi(f'Alpha vs {BENCH} (annualised)', pct(M.loc['Alpha (ann.)', RM]), UN, pct(M.loc['Alpha (ann.)', UN])),
        kpi(f'Beta vs {BENCH}', num(M.loc['Beta', RM]), UN, num(M.loc['Beta', UN])),
        kpi('Max drawdown', pct(M.loc['Max drawdown', RM]), BENCH, pct(M.loc['Max drawdown', BENCH])),
    ]) + '</div>', unsafe_allow_html=True)

    cc1, cc2, cc3 = st.columns([3, 1, 1], vertical_alignment='center')
    shown = cc1.pills('Series', config.SERIES_ORDER, selection_mode='multi', default=config.SERIES_ORDER,
                      key='ov_series', label_visibility='collapsed')
    log = cc2.toggle('Log scale', key='ov_log')
    show_rf = cc3.toggle('Show T-bill', key='ov_rf')
    if shown:
        plot(charts.cumulative(R.cum_plot, [s for s in config.SERIES_ORDER if s in shown], log=log,
                               cum_rf=R.cum_rf if show_rf else None, first_trade=R.first_trade))
    st.caption(f'All lines start at 1 at the end of {R.first_trade:%B %Y}. Strategies are net of '
               f'{PARAMS["transaction_cost"] * 10000:g} bps costs; benchmarks have no costs. '
               'The strategies earn the T-bill rate on the capital plus the WML return.')

    st.markdown('### Executive summary')
    rows = [
        ('Annualised average return', M.loc['Ann. average return'], pct),
        ('Annualised volatility', M.loc['Ann. volatility'], pct),
        ('Sharpe ratio', M.loc['Sharpe ratio'], num),
        (f'Alpha (annualised, vs {BENCH})', M.loc['Alpha (ann.)'], pct),
        (f'Beta (vs {BENCH})', M.loc['Beta'], num),
        (f'Information ratio (vs {BENCH})', M.loc['Information ratio'], num),
        ('Max drawdown', M.loc['Max drawdown'], pct),
        ('Worst month', M.loc['Worst month'], pct),
        ('Skewness', M.loc['Skewness'], num),
        ('Final value of $1 invested', R.cum.iloc[-1], num),
        ('High water mark (highest value of $1)', R.hwm.iloc[-1], num),
        ('Current drawdown from the high water mark', R.drawdown.iloc[-1], pct),
    ]
    summary_table(rows)

    st.markdown('#### Implementation of the risk-managed strategy')
    tiles([('Average scaling factor', num(R.scaling_held.mean()), None),
           ('Months at the leverage cap', pct(R.share_capped, 0), None),
           ('Average monthly turnover', num(R.turnover_rm_paid.mean()), None),
           ('Breakeven transaction cost', pct(R.breakeven_rm), 'Cost at which the average excess return is zero'),
           ('Scaling factor for next month', num(R.leverage.iloc[-1]), None)])


# ============================================================================ 2. Strategy
with tabs[1]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown('### The allocation rule, step by step')
    with c2:
        explain('How we did it', content.STRATEGY_RULE, content.STRATEGY_WHY)
    st.markdown(content.STRATEGY_WHAT)

    steps = [
        ('Score', f'Return from the end of t−{PARAMS["lookback"] + PARAMS["skip"]} to the end of t−{PARAMS["skip"]}.',
         f'lookback = {PARAMS["lookback"]}, skip = {PARAMS["skip"]}',
         'Skipping the last month avoids the short-term reversal effect (Jegadeesh & Titman, 1993).'),
        ('Rank', 'All eligible stocks from best to worst.', f'{len(tickers)} stocks in the universe',
         'A stock is eligible if it has a momentum score and a price on the ranking date.'),
        ('Select', 'Winners go long, losers go short.',
         (f'threshold = {PARAMS["threshold"]:g}' if PARAMS['n_per_leg'] is None else f'{PARAMS["n_per_leg"]} per leg')
         + f' ({legs_n} stocks per leg)', 'Mirrors the decile portfolios in the paper.'),
        ('Weight', 'Proportional to the distance of each stock\'s momentum from the median of that month: '
         'long leg +1, short leg −1.', 'Net exposure 0, gross exposure 2',
         'The strongest winners and the weakest losers get the largest positions. Self-financing: this is the '
         'winners-minus-losers (WML) portfolio.'),
        ('Forecast risk', f'Realised volatility of daily WML returns over the last {PARAMS["vol_window"]} days.',
         f'Annualised with {PARAMS["trading_days"]} days', 'Average of squared returns, as in the paper.'),
        ('Scale', f'Multiply all positions by min({pct(PARAMS["target_vol"], 0)} / forecast, {PARAMS["max_leverage"]:.1f}).',
         f'Average factor {num(R.scaling_held.mean())}', 'Scale down when momentum is turbulent, up when it is calm.'),
        ('Hold', 'Positions decided at the end of month t are held during month t+1.',
         f'{PARAMS["transaction_cost"] * 10000:g} bps on turnover', 'Only information available at the end of t is used.'),
    ]
    for row, first in ((steps[:4], 1), (steps[4:], 5)):
        cols = st.columns(4)
        for (i, (t, d, v, note)), col in zip(enumerate(row, start=first), cols):
            col.markdown(f'<div class="step"><div class="n">{i}</div><div class="t">{t}</div>'
                         f'<div class="d">{d}</div><div class="v"><b>{v}</b></div>'
                         f'<div class="d" style="margin-top:6px">{note}</div></div>', unsafe_allow_html=True)
        st.write('')

    a, b = st.columns([1.15, 1])
    with a:
        st.markdown('#### Why this rule')
        st.markdown(content.STRATEGY_WHY.replace('**Why this rule.** ', ''))
        st.markdown(content.STRATEGY_INVESTOR)
    with b:
        st.markdown('#### Investment universe')
        plot(charts.sector_counts(list(tickers)))
    st.markdown(content.UNIVERSE)
    with st.expander('All stocks by sector', icon=':material/list:'):
        uni = pd.DataFrame([(s, t, 'Yes' if t in tickers else 'Excluded in sidebar')
                            for s in config.UNIVERSE for t in config.UNIVERSE[s]],
                           columns=['Sector', 'Ticker', 'In the backtest'])
        st.dataframe(uni, hide_index=True, height=420)
    with st.expander('References', icon=':material/library_books:'):
        st.markdown(content.REFERENCES)


# ============================================================================ 3. Data
with tabs[2]:
    chk = fmdata.data_checks(MD)
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown('### Data sources and checks')
    with c2:
        explain('How we did it', content.DATA, content.DATA_CHECKS)
    st.markdown(content.DATA)

    tiles([('Monthly prices', f'{chk["shape_monthly"][0]} × {chk["shape_monthly"][1]}',
            f'{chk["monthly_range"][0]:%b %d, %Y} to {chk["monthly_range"][1]:%b %d, %Y}'),
           ('Daily prices', f'{chk["shape_daily"][0]:,} × {chk["shape_daily"][1]}',
            f'{chk["daily_range"][0]:%b %d, %Y} to {chk["daily_range"][1]:%b %d, %Y}'),
           ('Missing daily values', f'{int(chk["missing_daily"].sum())}', 'Missing prices are never filled'),
           ('T-bill observations', f'{chk["rf_shape"][0]:,}',
            f'{chk["rf_range"][0]:%b %d, %Y} to {chk["rf_range"][1]:%b %d, %Y}; missing: {chk["rf_missing"]}')])
    st.caption(f'Tickers with no data at all: {", ".join(chk["no_data"]) or "none"}. '
               f'Tickers starting late: {", ".join(chk["late_start"].index) or "none"}.')

    st.markdown('#### Large one-day moves (above 25%)')
    st.markdown(content.LARGE_MOVES)
    m1, m2 = st.columns(2)
    fmt_moves = lambda df: df.assign(Move=df['Move'].map(lambda v: f'{v:+.1%}'))
    with m1:
        st.markdown('**Before the DHR fix**')
        st.dataframe(fmt_moves(chk['big_moves_before']), hide_index=True)
    with m2:
        st.markdown('**After the DHR fix**')
        st.dataframe(fmt_moves(chk['big_moves_after']), hide_index=True)
    if 'DHR' in MD.raw_prices_daily.columns and MD.dhr_jump:
        plot(charts.dhr_chart(MD.raw_prices_daily['DHR'], MD.df_prices_daily['DHR']))
        st.caption(f'{content.DHR} DHR prices before 5 July 2016 multiplied by {MD.dhr_jump:.3f}.')

    st.markdown('#### Prices')
    hl = st.multiselect('Highlight up to 4 stocks', list(MD.df_prices.columns), default=['AAPL', 'XOM'],
                        max_selections=4, key='data_hl')
    plot(charts.normalized_prices(MD.df_prices, hl))
    st.caption('Monthly adjusted prices divided by their first value, on a log scale. Grey lines are the other stocks.')

    st.markdown('#### Risk-free rate')
    st.markdown(content.RF)
    r1, r2 = st.columns(2)
    with r1:
        plot(charts.rf_chart(MD.df_rf))
    with r2:
        plot(charts.rf_growth(R.cum_rf, R.first_trade))
    st.caption(f'Final cumulative risk-free value: ${R.cum_rf.iloc[-1]:.4f}. The yield is divided by 100 and 12, '
               'and lagged one month (the rate known at the start of each month).')


# ============================================================================ 4. Signal & holdings
with tabs[3]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown('### Who the strategy buys and sells')
    with c2:
        explain('How we did it', content.SIGNAL, content.WEIGHTS, content.RETURNS, content.UNSCALED)

    signal_months = list(R.weights.index[R.weights.abs().sum(axis=1) > 0])
    mi = st.select_slider('Ranking date (end of month)', options=list(range(len(signal_months))),
                          value=len(signal_months) - 1, format_func=lambda i: signal_months[i].strftime('%b %Y'),
                          key=f'sig_month_{len(signal_months)}')
    month = signal_months[min(mi, len(signal_months) - 1)]
    plot(charts.momentum_bars(R.momentum.loc[month], R.winners.loc[month], R.losers.loc[month], month))

    nxt = month + pd.offsets.MonthBegin(1)
    lev = R.leverage.loc[month]
    w1c, w2c = st.columns(2)
    for col, mask, name in [(w1c, R.winners.loc[month], 'Winners (long)'), (w2c, R.losers.loc[month], 'Losers (short)')]:
        names = mask[mask].index
        df = pd.DataFrame({'Ticker': names, 'Sector': [config.TICKER_TO_SECTOR[t] for t in names],
                           'Momentum': R.momentum.loc[month, names].values * 100,
                           'WML weight': R.weights.loc[month, names].values,
                           'Scaled weight': R.weights_rm.loc[month, names].values})
        df = df.sort_values('Momentum', ascending=name.startswith('Losers'))
        col.markdown(f'**{name}**, held during {nxt:%B %Y}')
        col.dataframe(df, hide_index=True, column_config={
            'Ticker': st.column_config.TextColumn(width='small'),
            'Momentum': st.column_config.NumberColumn(format='%.1f%%', width='small'),
            'WML weight': st.column_config.NumberColumn(format='%.3f', width='small'),
            'Scaled weight': st.column_config.NumberColumn(format='%.3f', width='small',
                                                           help='WML weight × scaling factor')})
    st.caption(f'Scaling factor decided at the end of {month:%B %Y}: '
               f'{"no forecast yet (no position in the risk-managed strategy)" if pd.isna(lev) else num(lev)}.')

    tiles([('Net exposure (min, max)', f'{num(R.net_exp.min(), 0)}, {num(R.net_exp.max(), 0)}', 'Unscaled WML'),
           ('Gross exposure (min, max)', f'{num(R.gross_exp.min(), 0)}, {num(R.gross_exp.max(), 0)}', 'Unscaled WML'),
           ('Stocks per leg (min, max)', f'{leg_min}, {leg_max}', None),
           ('Largest long weight (average, max)', f'{num(R.max_long.mean(), 3)}, {num(R.max_long.max(), 3)}',
            'Equal weights would be 1 / stocks per leg'),
           ('Largest short weight (average, max)', f'{num(R.max_short.mean(), 3)}, {num(R.max_short.max(), 3)}',
            'Equal weights would be 1 / stocks per leg'),
           ('Held stock-months with missing return', f'{R.n_missing}', 'Would count as a 0% return')])

    st.markdown('#### Positions over time')
    plot(charts.holdings_timeline(R.weights_held, R.sample))
    st.caption('Each cell is the position held during that month (decided at the end of the previous month). '
               'Blue is long, red is short, grouped by sector.')

    st.markdown('#### Sector exposure')
    st.markdown(content.SECTORS)
    ly, sy = engine.sector_exposure(R)
    plot(charts.sector_heatmap(ly, 'Long leg (winners): average sector weight per year', charts.SEQ_BLUE))
    plot(charts.sector_heatmap(sy, 'Short leg (losers): average sector weight per year', charts.SEQ_ORANGE))
    st.caption('Average over the months of each year of the leg weights (each leg sums to 100%).')

    st.markdown(f'#### Current portfolio: positions for {R.weights_rm.index[-1] + pd.offsets.MonthBegin(1):%B %Y}')
    cp = R.current_portfolio()
    st.caption(f'{content.CURRENT} Signal date: end of {cp["signal_date"]:%B %Y}; scaling factor {num(cp["scaling"])}.')
    if len(cp['long']) or len(cp['short']):
        plot(charts.position_bars(cp['long'], cp['short']))
    else:
        st.info('No risk-managed position for the next month with these settings.')


# ============================================================================ 5. Volatility scaling
with tabs[4]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown('### Volatility scaling (Barroso & Santa-Clara, 2015)')
    with c2:
        explain('How we did it', content.VOL_SCALING, content.FORECAST_AND_SCALE)

    realised = R.excess[RM].std() * np.sqrt(12)
    tiles([('Target volatility', pct(PARAMS['target_vol'], 0), None),
           ('Realised volatility, risk-managed', pct(realised),
            f'{(realised - PARAMS["target_vol"]) * 100:+.2f} pp vs target'),
           ('Realised volatility, unscaled', pct(R.excess[UN].std() * np.sqrt(12)), None),
           ('Months at the leverage cap', pct(R.share_capped, 0), None)])

    a, b = st.columns(2)
    with a:
        plot(charts.vol_forecast_chart(R.vol_daily, R.sample, PARAMS['target_vol']))
    with b:
        plot(charts.scaling_factor(R.scaling_held, PARAMS['max_leverage']))
    st.caption('The scaling factor is the target divided by the forecast, capped. When forecast volatility is '
               'above the target the factor is below 1 and the strategy holds less than the unscaled WML.')
    plot(charts.rolling_vol_chart(R.rolling_vol, PARAMS['target_vol']))
    st.caption('Does the scaling work? Realised 12-month volatility of monthly excess returns, annualised.')


# ============================================================================ 6. Performance
with tabs[5]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown(f'### Performance measures, benchmark = {BENCH}')
    with c2:
        explain('How we did it', content.ASSUMPTIONS, content.FIGURES)

    pct_rows = ['Ann. average return', 'Ann. volatility', 'Alpha (ann.)', 'Max drawdown', 'Worst month']
    summary_table([(r, M.loc[r], pct if r in pct_rows else (lambda v: num(v, 3))) for r in M.index])
    st.caption(f'Monthly simple returns, {R.sample[0]:%B %Y} to {R.sample[-1]:%B %Y}. Strategies net of costs, '
               f'benchmarks without costs. Beta is not annualised. Information ratio of {BENCH} vs itself is n/a.')

    metric_fmt = {'Ann. average return': '.2%', 'Ann. volatility': '.2%', 'Sharpe ratio': '.2f',
                  'Alpha (ann.)': '.2%', 'Beta': '.2f', 'Information ratio': '.2f', 'Max drawdown': '.2%',
                  'Worst month': '.2%', 'Skewness': '.2f'}
    pick = st.segmented_control('Compare a measure', list(metric_fmt), default='Sharpe ratio', key='perf_metric',
                                required=True)
    plot(charts.metric_bars(M, pick, metric_fmt[pick]))

    st.markdown('#### Drawdowns')
    dd_s = st.segmented_control('Strategy', config.STRATEGIES, default=RM, key='dd_strategy', required=True)
    plot(charts.drawdown_panel(R.cum_plot, R.drawdown, R.first_trade, dd_s, config.STRATEGIES))

    st.markdown('#### Monthly returns')
    cal_s = st.segmented_control('Series', config.SERIES_ORDER, default=RM, key='cal_series', required=True)
    plot(charts.calendar_heatmap(R.total[cal_s], f'{cal_s}: monthly total returns'))

    a, b = st.columns(2)
    with a:
        st.markdown('#### Beta')
        sc_s = st.segmented_control('Scatter', [s for s in config.SERIES_ORDER if s != BENCH], default=RM,
                                    key='sc_series', required=True, label_visibility='collapsed')
        plot(charts.beta_scatter(R.excess, sc_s, BENCH, R.beta[sc_s]))
    with b:
        st.markdown('#### Distribution')
        hs = st.pills('Histogram', config.SERIES_ORDER, selection_mode='multi', default=[RM, BENCH],
                      key='hist_series', label_visibility='collapsed')
        if hs:
            plot(charts.return_histogram(R.total, [s for s in config.SERIES_ORDER if s in hs]))


# ============================================================================ 7. Costs & sensitivity
SWEEPS = {
    'lookback': ('Lookback (months)', [1, 3, 6, 9, 12, 15, 18, 24, 36], [3, 6, 9, 12, 18, 24], None, lambda v: int(v)),
    'skip': ('Skip (months)', [0, 1, 2, 3, 4, 6], [0, 1, 2, 3], None, lambda v: int(v)),
    'threshold': ('Threshold', [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], [0.05, 0.1, 0.15, 0.2, 0.3, 0.5], '.0%', float),
    'n_per_leg': ('Stocks per leg', [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 50], [3, 5, 10, 15, 20, 30], None, lambda v: int(v)),
    'target_vol': ('Target volatility', [0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3], [0.06, 0.08, 0.1, 0.12, 0.15, 0.2], '.0%', float),
    'vol_window': ('Volatility window (days)', [21, 42, 63, 126, 189, 252], [21, 63, 126, 189, 252], None, lambda v: int(v)),
    'max_leverage': ('Leverage cap', [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0], [0.5, 1.0, 1.5, 2.0, 3.0], None, float),
    'transaction_cost': ('Transaction cost', [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01], [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01], '.2%', float),
}
SWEEP_FMT = {'Ann. average return': '.2%', 'Ann. volatility': '.2%', 'Sharpe ratio': '.2f', 'Alpha (ann.)': '.2%',
             'Beta': '.2f', 'Information ratio': '.2f', 'Max drawdown': '.2%', 'Final value': '.2f'}


def with_param(p, name, value):
    q = dict(p)
    q[name] = SWEEPS[name][4](value)
    if name == 'threshold':
        q['n_per_leg'] = None
    return q


@st.cache_data(show_spinner=False, max_entries=60)
def sweep_1d(data_key, base_key, name, values):
    rows = []
    for v in values:
        try:
            r = run_cached(data_key, key_of(with_param(dict(base_key), name, v)))
        except BacktestError:
            continue
        for s in config.STRATEGIES:
            rows.append({'value': v, 'Strategy': s, **engine.summary_row(r, s)})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False, max_entries=30)
def sweep_2d(data_key, base_key, xname, xvals, yname, yvals, metric):
    z = pd.DataFrame(index=list(yvals), columns=list(xvals), dtype=float)
    for y in yvals:
        for x in xvals:
            try:
                r = run_cached(data_key, key_of(with_param(with_param(dict(base_key), xname, x), yname, y)))
                z.loc[y, x] = engine.summary_row(r, RM)[metric]
            except BacktestError:
                pass
    return z


with tabs[6]:
    c1, c2 = st.columns([5, 1.3], vertical_alignment='bottom')
    c1.markdown('### Transaction costs')
    with c2:
        explain('How we did it', content.COSTS, content.COST_SENS, content.THRESHOLD_SENS)

    tiles([('Breakeven cost, risk-managed', pct(R.breakeven_rm), None),
           ('Breakeven cost, unscaled', pct(R.breakeven_unscaled), None),
           ('Average monthly turnover, risk-managed', num(R.turnover_rm_paid.mean()), None),
           ('Average monthly turnover, unscaled', num(R.turnover_paid.mean()), None)])
    st.caption('Breakeven: the cost at which the average excess return of the strategy is zero '
               '(a negative value means the strategy loses money even before costs).')

    cost_opts = [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200]
    cost_sel = st.multiselect('Cost levels to compare (bps per unit traded)', cost_opts,
                              default=[0, 10, 25, 50, 75, 100], key='cost_levels')
    if cost_sel:
        sens = engine.cost_sensitivity(R, [c / 10000 for c in sorted(cost_sel)])
        a, b = st.columns(2)
        with a:
            plot(charts.cost_lines(sens, 'ann. return', 'Annualised return vs transaction cost', '.1%',
                                   PARAMS['transaction_cost']))
        with b:
            plot(charts.cost_lines(sens, 'Sharpe', 'Sharpe ratio vs transaction cost', '.2f',
                                   PARAMS['transaction_cost']))
        st.dataframe(sens.rename(index=lambda c: f'{c * 10000:g} bps').style.format(
            {c: ('{:.2%}' if 'return' in c else '{:.3f}') for c in sens.columns}), width='stretch')
    plot(charts.turnover_chart(R.turnover_rm_paid, R.turnover_paid))

    st.divider()
    st.markdown('### Threshold sensitivity')
    th_sel = st.multiselect('Thresholds', [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
                            default=config.THRESHOLD_GRID, format_func=lambda v: f'{v:.0%}', key='th_levels')
    if th_sel:
        try:
            th_df, cum_rm, cum_un = engine.threshold_sensitivity(
                fmdata.slice_window(MD, PARAMS['start_date'], PARAMS['end_date'], tickers), PARAMS, sorted(th_sel))
            a, b = st.columns(2)
            with a:
                plot(charts.threshold_cum(cum_rm, RM))
            with b:
                plot(charts.threshold_cum(cum_un, UN))
            st.dataframe(th_df.rename(index=lambda v: f'{v:.0%}').style.format(
                {c: ('{:.2%}' if ('Return' in c or 'Vol' in c or 'Max DD' in c) else '{:.3f}') for c in th_df.columns}),
                width='stretch')
            st.caption('All other settings as in the sidebar. With 100 stocks a threshold of 10% means 10 stocks per leg.')
        except BacktestError as e:
            st.warning(str(e))

    st.divider()
    st.markdown('### Sensitivity explorer')
    st.markdown('<p class="note">Pick any assumption and a set of values. Each value reruns the full backtest '
                'with every other setting as in the sidebar.</p>', unsafe_allow_html=True)
    e1, e2 = st.columns([1, 2])
    pname = e1.selectbox('Assumption to vary', list(SWEEPS), format_func=lambda k: SWEEPS[k][0], key='sw_param')
    label, opts, dflt, xfmt, _ = SWEEPS[pname]
    vals = e2.multiselect('Values', opts, default=dflt, key=f'sw_vals_{pname}',
                          format_func=lambda v: format(v, xfmt) if xfmt else str(v))
    met = st.segmented_control('Measure', list(SWEEP_FMT), default='Sharpe ratio', key='sw_metric', required=True)
    if vals:
        with st.spinner('Running backtests'):
            sw = sweep_1d(DATA_KEY, key_of(PARAMS), pname, tuple(sorted(vals)))
        if len(sw):
            cur = PARAMS.get(pname) if not (pname == 'threshold' and PARAMS['n_per_leg']) else None
            plot(charts.sweep_lines(sw, label, met, SWEEP_FMT[met], current=cur, xfmt=xfmt))
            tbl = sw.pivot(index='value', columns='Strategy', values=met)
            tbl['Sample'] = sw.groupby('value')['Sample'].first()
            tbl.index = [format(v, xfmt) if xfmt else str(v) for v in tbl.index]
            tbl.index.name = label
            st.dataframe(tbl.style.format({s: '{:' + SWEEP_FMT[met] + '}' for s in config.STRATEGIES}), width='stretch')
            if sw['Sample'].nunique() > 1:
                st.caption('The sample start changes with the lookback, skip and volatility window, because the '
                           'signal and the forecast need that much history first.')

    st.markdown('#### Two assumptions at once')
    g1, g2, g3 = st.columns(3)
    xname = g1.selectbox('Columns', list(SWEEPS), index=list(SWEEPS).index('target_vol'),
                         format_func=lambda k: SWEEPS[k][0], key='hm_x')
    yname = g2.selectbox('Rows', [k for k in SWEEPS if k != xname], index=0,
                         format_func=lambda k: SWEEPS[k][0], key='hm_y')
    hm_met = g3.selectbox('Measure', list(SWEEP_FMT), index=2, key='hm_metric')
    if xname in ('threshold', 'n_per_leg') and yname in ('threshold', 'n_per_leg'):
        st.info('Threshold and stocks per leg set the same thing; pick another pair.')
    else:
        n_runs = len(SWEEPS[xname][2]) * len(SWEEPS[yname][2])
        if st.button(f'Run {n_runs} backtests', icon=':material/play_arrow:', key='hm_run') or \
                st.session_state.get('hm_done') == (xname, yname, hm_met, key_of(PARAMS)):
            with st.spinner('Running backtests'):
                z = sweep_2d(DATA_KEY, key_of(PARAMS), xname, tuple(SWEEPS[xname][2]), yname,
                             tuple(SWEEPS[yname][2]), hm_met)
            st.session_state['hm_done'] = (xname, yname, hm_met, key_of(PARAMS))
            plot(charts.sweep_heatmap(z, SWEEPS[xname][0], SWEEPS[yname][0], hm_met, SWEEP_FMT[hm_met],
                                      SWEEPS[xname][3], SWEEPS[yname][3]))


# ============================================================================ 8. Team
def photo_html(m):
    path = ROOT / 'assets' / 'team' / m['photo'] if m.get('photo') else None
    if path and path.exists():
        mime = 'image/png' if path.suffix.lower() == '.png' else 'image/jpeg'
        return f'<img src="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}" alt="{m["name"]}">'
    initials = ''.join(p[0] for p in m['name'].split()[:2]).upper() if m['name'] != 'Name to add' else '?'
    return f'<div class="ini">{initials}</div>'


with tabs[7]:
    st.markdown('### The team')
    st.markdown(f'<p class="note">Moodle group: {team.MOODLE_GROUP}</p>', unsafe_allow_html=True)
    cols = st.columns(3)
    for i, m in enumerate(team.TEAM):
        with cols[i % 3]:
            st.markdown(f'<div class="member">{photo_html(m)}<div class="nm">{m["name"]}</div>'
                        f'<div class="no">{("Student no. " + m["student_no"]) if m["student_no"] else "&nbsp;"}</div>'
                        f'<div class="rl">{m.get("role") or "&nbsp;"}</div></div>', unsafe_allow_html=True)
            st.write('')
    st.caption(content.COURSE)
