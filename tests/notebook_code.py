# Code cells of CU_Groupwork_FM.ipynb (revised: momentum-strength weights), copied verbatim (computation lines of plot cells kept;
# only `!pip install quantstats` / `import quantstats` removed since they are unused).
# Executed by test_engine_vs_notebook.py with yf.download and the FRED csv mocked.

''' ---------------------------------------------------------------------
 Libraries block
 --------------------------------------------------------------------- '''

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
import seaborn as sns

np.random.seed(1000)

''' ---------------------------------------------------------------------
 Universe & sample block
 --------------------------------------------------------------------- '''

universe = {
    'Information Technology': ['AAPL', 'ACN', 'CSCO', 'IBM', 'INTC', 'MSFT', 'ORCL', 'QCOM', 'TXN'],
    'Health Care':            ['ABBV', 'ABT', 'AMGN', 'BIIB', 'BMY', 'CVS', 'DHR', 'GILD', 'JNJ',
                               'LLY', 'MDT', 'MRK', 'PFE', 'UNH'],
    'Financials':             ['AIG', 'ALL', 'AXP', 'BAC', 'BNY', 'BLK', 'BRK-B', 'C', 'COF', 'GS',
                               'JPM', 'MA', 'MET', 'MS', 'PYPL', 'USB', 'V', 'WFC'],
    'Consumer Discretionary': ['AMZN', 'BKNG', 'F', 'GM', 'HD', 'LOW', 'MCD', 'NKE', 'SBUX'],
    'Consumer Staples':       ['CL', 'COST', 'KO', 'MDLZ', 'MO', 'PEP', 'PG', 'PM', 'TGT', 'WMT'],
    'Communication Services': ['CMCSA', 'DIS', 'GOOGL', 'META', 'T', 'VZ'],
    'Industrials':            ['BA', 'CAT', 'EMR', 'FDX', 'GD', 'GE', 'HON', 'LMT', 'MMM', 'RTX',
                               'UNP', 'UPS'],
    'Energy':                 ['COP', 'CVX', 'HAL', 'KMI', 'OXY', 'SLB', 'XOM'],
    'Utilities':              ['D', 'DUK', 'EXC', 'NEE', 'SO'],
    'Real Estate':            ['AMT', 'CCI', 'VMRK', 'PSA', 'SPG'],
    'Materials':              ['APD', 'ECL', 'LYB', 'PPG', 'SHW'],
}

tickers = []
for sector in universe:
    tickers = tickers + universe[sector]

benchmarks = ['SPY', 'SPMO']

start_date = '2016-01-01'
end_date = '2026-12-01'

''' ---------------------------------------------------------------------
 Data block: prices from Yahoo Finance (yfinance API)
 --------------------------------------------------------------------- '''

df_prices = yf.download(tickers,
                        start=start_date,
                        end=end_date,
                        interval='1mo',
                        auto_adjust=True,
                        progress=False)['Close']

df_prices_daily = yf.download(tickers,
                              start=start_date,
                              end=end_date,
                              interval='1d',
                              auto_adjust=True,
                              progress=False)['Close']

df_bench = yf.download(benchmarks,
                       start=start_date,
                       end=end_date,
                       interval='1mo',
                       auto_adjust=True,
                       progress=False)['Close']

# checks
missing = df_prices_daily.isna().sum()
all_missing = df_prices_daily.isna().all()
first_date = df_prices_daily.loc[:, ~all_missing].apply(pd.Series.first_valid_index)
daily_check = df_prices_daily.pct_change(fill_method=None)
max_move = daily_check.abs().max()
big_moves_before = {}
for t in max_move[max_move > 0.25].index:
    day = daily_check[t].abs().idxmax()
    big_moves_before[t] = (day.date(), daily_check.loc[day, t])

# DHR fix
dhr_jump = df_prices_daily.loc['2016-07-05', 'DHR'] / df_prices_daily.loc['2016-07-01', 'DHR']
df_prices_daily.loc[:'2016-07-01', 'DHR'] = df_prices_daily.loc[:'2016-07-01', 'DHR'] * dhr_jump
df_prices.loc[:'2016-06-01', 'DHR'] = df_prices.loc[:'2016-06-01', 'DHR'] * dhr_jump

daily_check = df_prices_daily.pct_change(fill_method=None)
max_move = daily_check.abs().max()
big_moves_after = {}
for t in max_move[max_move > 0.25].index:
    day = daily_check[t].abs().idxmax()
    big_moves_after[t] = (day.date(), daily_check.loc[day, t])

''' ---------------------------------------------------------------------
 Variables & assumptions block
 --------------------------------------------------------------------- '''

lookback = LOOKBACK
threshold = THRESHOLD
transaction_cost = TRANSACTION_COST
target_vol = TARGET_VOL
vol_window = VOL_WINDOW
max_leverage = MAX_LEVERAGE
trading_days = 252
skip = SKIP

assert 0 < threshold <= 0.5, 'threshold must be in (0, 0.5], otherwise winners and losers overlap'

''' ---------------------------------------------------------------------
 Returns block: monthly and daily returns
 --------------------------------------------------------------------- '''

returns = df_prices.pct_change(fill_method=None).tz_localize(None)
returns_daily = df_prices_daily.pct_change(fill_method=None).tz_localize(None)
returns_bench = df_bench.pct_change(fill_method=None).tz_localize(None)

''' ---------------------------------------------------------------------
 Signal block: momentum, winners and losers
 --------------------------------------------------------------------- '''

prices = df_prices.tz_localize(None)

momentum = prices.shift(skip) / prices.shift(skip + lookback) - 1

momentum = momentum.where(prices.notna())

n_eligible = momentum.notna().sum(axis=1)
n_leg = np.floor(n_eligible * threshold)

ranks = momentum.rank(axis=1, method='first')

losers = ranks.le(n_leg, axis=0)
winners = ranks.gt(n_eligible - n_leg, axis=0)

''' ---------------------------------------------------------------------
 Weights block: self-financing winners-minus-losers (WML) portfolio
 --------------------------------------------------------------------- '''

# signal strength: distance between each stock's momentum and the median of that month
# (positive for winners, negative for losers, even if all stocks went up or all went down)
strength = momentum.sub(momentum.median(axis=1), axis=0).abs()

# keep only the selected stocks in each leg
long_strength = strength.where(winners, 0)
short_strength = strength.where(losers, 0)

# weight = own strength / total strength of the leg: long leg sums to +1, short leg to -1
long_weights = long_strength.div(long_strength.sum(axis=1), axis=0)
short_weights = short_strength.div(short_strength.sum(axis=1), axis=0)

# months without a signal give 0/0 = NaN -> no position
weights = long_weights.fillna(0) - short_weights.fillna(0)

weights_held = weights.shift(1).fillna(0)

invested = weights.abs().sum(axis=1) > 0
net_exp = weights[invested].sum(axis=1)
gross_exp = weights[invested].abs().sum(axis=1)
max_long = long_weights[invested].max(axis=1)
max_short = short_weights[invested].max(axis=1)

''' ---------------------------------------------------------------------
 Unscaled WML block: monthly and daily strategy returns
 --------------------------------------------------------------------- '''

wml = (weights_held * returns).sum(axis=1)
wml = wml[weights_held.abs().sum(axis=1) > 0]

n_missing = ((weights_held != 0) & returns.isna()).sum().sum()

weights_by_month = weights_held.copy()
weights_by_month.index = weights_by_month.index.to_period('M')
weights_daily = weights_by_month.reindex(returns_daily.index.to_period('M'))
weights_daily.index = returns_daily.index
weights_daily = weights_daily[returns_daily.columns]   # same column order

wml_daily = (weights_daily * returns_daily).sum(axis=1)
wml_daily = wml_daily[weights_daily.abs().sum(axis=1) > 0]

''' ---------------------------------------------------------------------
 Volatility scaling block (Barroso & Santa-Clara, 2015)
 --------------------------------------------------------------------- '''

vol_daily = np.sqrt(trading_days * (wml_daily**2).rolling(window=vol_window).mean())

vol_forecast = vol_daily.resample('MS').last().reindex(weights.index)

leverage = (target_vol / vol_forecast).clip(upper=max_leverage)

weights_rm = weights.mul(leverage, axis=0).fillna(0)
weights_rm_held = weights_rm.shift(1).fillna(0)

''' ---------------------------------------------------------------------
 Transaction costs block
 --------------------------------------------------------------------- '''

turnover = weights.diff().abs().sum(axis=1)
turnover_rm = weights_rm.diff().abs().sum(axis=1)

in_sample = weights_rm_held.abs().sum(axis=1) > 0
sample = weights_rm_held.index[in_sample]

first_trade = weights.index[weights.index.get_loc(sample[0]) - 1]
turnover.loc[first_trade] = weights.loc[first_trade].abs().sum()

turnover_paid = turnover.shift(1).loc[sample]
turnover_rm_paid = turnover_rm.shift(1).loc[sample]

wml_gross = wml.loc[sample]
rm_gross = (weights_rm_held * returns).sum(axis=1).loc[sample]

wml_net = wml_gross - turnover_paid * transaction_cost
rm_net = rm_gross - turnover_rm_paid * transaction_cost

''' ---------------------------------------------------------------------
 Risk-free block: 3-month US T-bill from FRED (DGS3MO)
 --------------------------------------------------------------------- '''

url_rf = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO'
df_rf = pd.read_csv(url_rf, index_col=0, parse_dates=True, na_values='.')
df_rf = df_rf.iloc[:, 0].dropna()

df_rf = df_rf[(df_rf.index >= start_date) & (df_rf.index < end_date)]

rf = (df_rf.resample('MS').last().ffill() / 100 / 12).shift(1).reindex(sample)

total = pd.DataFrame({'Risk-managed WML': rm_net + rf,
                      'Unscaled WML': wml_net + rf,
                      'SPY': returns_bench.loc[sample, 'SPY'],
                      'SPMO': returns_bench.loc[sample, 'SPMO']})

excess = total.sub(rf, axis=0)

cum_rf = (1 + rf).cumprod()
cum_rf_plot = pd.concat([pd.Series(1.0, index=[first_trade]), cum_rf])

''' ---------------------------------------------------------------------
 Performance block, benchmark = SPY
 --------------------------------------------------------------------- '''

cum = (1 + total).cumprod()
hwm = cum.cummax().clip(lower=1)
drawdown = (hwm - cum) / hwm

market = excess['SPY']
beta = excess.apply(lambda x: x.cov(market) / market.var())
alpha = 12 * (excess.mean() - beta * market.mean())          # annualised

active = total.sub(total['SPY'], axis=0).drop(columns='SPY')
info_ratio = (12 * active.mean()) / (np.sqrt(12) * active.std())

metrics = pd.DataFrame({
    'Ann. average return': 12 * total.mean(),
    'Ann. volatility': np.sqrt(12) * total.std(),
    'Sharpe ratio': (12 * excess.mean()) / (np.sqrt(12) * excess.std()),
    'Alpha (ann.)': alpha,
    'Beta': beta,
    'Information ratio': info_ratio,            # SPY vs itself -> NaN
    'Max drawdown': drawdown.max(),
    'Worst month': total.min(),
    'Skewness': total.skew()
}).T

''' ---------------------------------------------------------------------
 Plots block (computations only)
 --------------------------------------------------------------------- '''

start_row = pd.DataFrame(1.0, index=[first_trade], columns=cum.columns)
cum_plot = pd.concat([start_row, cum])

rm_drawdown = -drawdown['Risk-managed WML']
rm_drawdown_plot = pd.Series(0.0, index=[first_trade])._append(rm_drawdown)

rolling_vol = excess[['Risk-managed WML', 'Unscaled WML']].rolling(12).std() * np.sqrt(12)
share_capped = (leverage.shift(1).loc[sample] >= max_leverage).mean()
avg_scaling = leverage.shift(1).loc[sample].mean()

''' ---------------------------------------------------------------------
 Sensitivity block: transaction costs
 --------------------------------------------------------------------- '''

results = []
for c in [0, 0.001, 0.0025, 0.005, 0.0075, 0.01]:
    row = {'cost': c}
    for name, gross, trades in [('Risk-managed', rm_gross, turnover_rm_paid),
                                ('Unscaled', wml_gross, turnover_paid)]:
        net = gross - trades * c          # excess return (self-financing)
        row[name + ' ann. return'] = 12 * (net + rf).mean()
        row[name + ' Sharpe'] = (12 * net.mean()) / (np.sqrt(12) * net.std())
    results.append(row)

sensitivity = pd.DataFrame(results).set_index('cost')
breakeven_rm = rm_gross.mean() / turnover_rm_paid.mean()
breakeven_un = wml_gross.mean() / turnover_paid.mean()

''' ---------------------------------------------------------------------
 Backtest function: same rule as above, used for the sensitivity tests
 --------------------------------------------------------------------- '''

def run_backtest(th=threshold, sk=skip, cost=transaction_cost):
    """Runs the full strategy for one threshold / skip.
    Returns monthly net total returns (risk-managed, unscaled) and the scaling factor held."""
    # signal: momentum, ranking, winners and losers
    mom = (prices.shift(sk) / prices.shift(sk + lookback) - 1).where(prices.notna())
    n_el = mom.notna().sum(axis=1)
    n_lg = np.floor(n_el * th)
    rk = mom.rank(axis=1, method='first')
    win, los = rk.gt(n_el - n_lg, axis=0), rk.le(n_lg, axis=0)

    # weights: distance from the median, long leg +1, short leg -1
    s = mom.sub(mom.median(axis=1), axis=0).abs()
    w = (s.where(win, 0).div(s.where(win, 0).sum(axis=1), axis=0).fillna(0)
         - s.where(los, 0).div(s.where(los, 0).sum(axis=1), axis=0).fillna(0))
    w_held = w.shift(1).fillna(0)

    # daily WML returns -> volatility forecast -> scaling factor
    wd = w_held.copy(); wd.index = wd.index.to_period('M')
    wd = wd.reindex(returns_daily.index.to_period('M')); wd.index = returns_daily.index
    wml_d = (wd[returns_daily.columns] * returns_daily).sum(axis=1)
    wml_d = wml_d[wd.abs().sum(axis=1) > 0]
    vol = np.sqrt(trading_days * (wml_d**2).rolling(vol_window).mean())
    lev = (target_vol / vol.resample('MS').last().reindex(w.index)).clip(upper=max_leverage)
    w_rm = w.mul(lev, axis=0).fillna(0)

    # transaction costs, paid the month after the trade
    to = w.diff().abs().sum(axis=1)
    to.loc[first_trade] = w.loc[first_trade].abs().sum()
    to_rm = w_rm.diff().abs().sum(axis=1)
    rm = (w_rm.shift(1).fillna(0) * returns).sum(axis=1).loc[sample] - to_rm.shift(1).loc[sample] * cost
    un = (w_held * returns).sum(axis=1).loc[sample] - to.shift(1).loc[sample] * cost
    return rm + rf, un + rf, lev.shift(1).loc[sample]


def summary(r, name):
    """Performance measures for one return series (same formulas as the Performance block)."""
    ex = r - rf
    cum = (1 + r).cumprod()
    hwm = cum.cummax().clip(lower=1)
    return {f'{name} Ann. Return': 12 * r.mean(),
            f'{name} Ann. Vol': np.sqrt(12) * r.std(),
            f'{name} Sharpe': 12 * ex.mean() / (np.sqrt(12) * ex.std()),
            f'{name} Max DD': ((hwm - cum) / hwm).max(),
            f'{name} Final Value': cum.iloc[-1]}


# check: must give exactly the same result as the main strategy
check_rm, _, _ = run_backtest()

''' ---------------------------------------------------------------------
 Plotting Cumulative Returns across Thresholds
 --------------------------------------------------------------------- '''

threshold_values = [0.05, 0.1, 0.15, 0.3]
cum_returns_rm, cum_returns_un, rows = {}, {}, []

for th in threshold_values:
    rm, un, _ = run_backtest(th=th)
    cum_returns_rm[th] = pd.concat([pd.Series(1.0, index=[first_trade]), (1 + rm).cumprod()])
    cum_returns_un[th] = pd.concat([pd.Series(1.0, index=[first_trade]), (1 + un).cumprod()])
    rows.append({'Threshold': th, **summary(rm, 'RM'), **summary(un, 'Unscaled')})

th_sensitivity_df = pd.DataFrame(rows).set_index('Threshold')

''' ---------------------------------------------------------------------
 Current portfolio block: positions for the month after the sample
 --------------------------------------------------------------------- '''

last_weights = weights_rm.iloc[-1]
current_long = last_weights[last_weights > 0]
current_short = last_weights[last_weights < 0]
current_scaling = leverage.iloc[-1]

''' Sector exposure heatmaps '''
ticker_to_sector = {}
for sector, tickers_list in universe.items():
    for t in tickers_list:
        ticker_to_sector[t] = sector

long_sector_exposure = long_weights.loc[sample].rename(columns=ticker_to_sector).groupby(level=0, axis=1).sum()
short_sector_exposure = short_weights.loc[sample].rename(columns=ticker_to_sector).groupby(level=0, axis=1).sum()

long_sector_exposure.index = pd.to_datetime(long_sector_exposure.index)
short_sector_exposure.index = pd.to_datetime(short_sector_exposure.index)

long_yearly_avg = long_sector_exposure.groupby(long_sector_exposure.index.year).mean().T
short_yearly_avg = short_sector_exposure.groupby(short_sector_exposure.index.year).mean().T
