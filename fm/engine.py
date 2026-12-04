"""Backtest engine: the notebook's calculations, wrapped in one function.

Each block below is the notebook block of the same name, line for line. The only
difference is that the assumptions are function arguments instead of global
variables, so the app can change them. With the default arguments (config.DEFAULTS)
the results are identical to the notebook (see tests/test_engine_vs_notebook.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config
from .data import MarketData


class BacktestError(ValueError):
    pass


@dataclass
class Result:
    params: dict
    # signal & weights
    momentum: pd.DataFrame
    n_eligible: pd.Series
    n_leg: pd.Series
    winners: pd.DataFrame
    losers: pd.DataFrame
    long_weights: pd.DataFrame
    short_weights: pd.DataFrame
    weights: pd.DataFrame
    weights_held: pd.DataFrame
    net_exp: pd.Series
    gross_exp: pd.Series
    max_long: pd.Series
    max_short: pd.Series
    # returns
    returns: pd.DataFrame
    returns_bench: pd.DataFrame
    wml: pd.Series
    wml_daily: pd.Series
    n_missing: int
    # volatility scaling
    vol_daily: pd.Series
    vol_forecast: pd.Series
    leverage: pd.Series
    weights_rm: pd.DataFrame
    weights_rm_held: pd.DataFrame
    # costs & sample
    turnover: pd.Series
    turnover_rm: pd.Series
    turnover_paid: pd.Series
    turnover_rm_paid: pd.Series
    sample: pd.DatetimeIndex
    first_trade: pd.Timestamp
    wml_gross: pd.Series
    rm_gross: pd.Series
    wml_net: pd.Series
    rm_net: pd.Series
    # risk-free & performance
    rf: pd.Series
    cum_rf: pd.Series
    total: pd.DataFrame
    excess: pd.DataFrame
    cum: pd.DataFrame
    cum_plot: pd.DataFrame
    hwm: pd.DataFrame
    drawdown: pd.DataFrame
    beta: pd.Series
    alpha: pd.Series
    info_ratio: pd.Series
    metrics: pd.DataFrame
    scaling_held: pd.Series
    rolling_vol: pd.DataFrame

    # convenience -----------------------------------------------------------
    @property
    def breakeven_rm(self):
        return self.rm_gross.mean() / self.turnover_rm_paid.mean()

    @property
    def breakeven_unscaled(self):
        return self.wml_gross.mean() / self.turnover_paid.mean()

    @property
    def share_capped(self):
        return (self.scaling_held >= self.params['max_leverage']).mean()

    def current_portfolio(self):
        last_weights = self.weights_rm.iloc[-1]
        return {
            'signal_date': self.weights_rm.index[-1],
            'scaling': self.leverage.iloc[-1],
            'long': last_weights[last_weights > 0].sort_values(ascending=False),
            'short': last_weights[last_weights < 0].sort_values(),
            'momentum': self.momentum.iloc[-1],
        }


def run_backtest(md: MarketData, **overrides) -> Result:
    p = {**config.DEFAULTS, **overrides}
    lookback = int(p['lookback'])
    skip = int(p['skip'])
    threshold = float(p['threshold'])
    n_per_leg = p.get('n_per_leg')
    transaction_cost = float(p['transaction_cost'])
    target_vol = float(p['target_vol'])
    vol_window = int(p['vol_window'])
    max_leverage = float(p['max_leverage'])
    trading_days = int(p['trading_days'])
    benchmark = p['benchmark']

    if not (0 < threshold <= 0.5):
        raise BacktestError('threshold must be in (0, 0.5], otherwise winners and losers overlap')

    tickers = [t for t in p['tickers'] if t in md.df_prices.columns]
    df_prices = md.df_prices[tickers]
    df_prices_daily = md.df_prices_daily[tickers]
    df_bench = md.df_bench
    df_rf = md.df_rf

    # ------------------------------------------------------------------ Returns block
    # simple returns; fill_method=None: a missing price stays missing
    returns = df_prices.pct_change(fill_method=None).tz_localize(None)
    returns_daily = df_prices_daily.pct_change(fill_method=None).tz_localize(None)
    returns_bench = df_bench.pct_change(fill_method=None).tz_localize(None)

    # ------------------------------------------------------------------ Signal block
    prices = df_prices.tz_localize(None)

    # momentum at month t: return from t-skip-lookback to t-skip (only past prices)
    momentum = prices.shift(skip) / prices.shift(skip + lookback) - 1

    # a stock is only eligible if it also has a price on the ranking date
    momentum = momentum.where(prices.notna())

    # number of eligible stocks each month -> number of stocks in each leg (rounded down)
    n_eligible = momentum.notna().sum(axis=1)
    if n_per_leg is None:
        n_leg = np.floor(n_eligible * threshold)
    else:
        # app option: fixed number of stocks per leg (at most half of the eligible stocks)
        n_leg = np.minimum(float(n_per_leg), np.floor(n_eligible / 2)).astype(float)

    # rank across stocks (axis=1): 1 = worst momentum, n_eligible = best momentum
    ranks = momentum.rank(axis=1, method='first')

    losers = ranks.le(n_leg, axis=0)
    winners = ranks.gt(n_eligible - n_leg, axis=0)

    # ------------------------------------------------------------------ Weights block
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

    # weights decided at the end of month t earn the return of month t+1
    weights_held = weights.shift(1).fillna(0)

    invested = weights.abs().sum(axis=1) > 0
    if not invested.any():
        raise BacktestError('No positions: with these settings each leg has 0 stocks.')
    net_exp = weights[invested].sum(axis=1)
    gross_exp = weights[invested].abs().sum(axis=1)
    # concentration: largest single position in each leg (equal weights would be 1 / n_leg)
    max_long = long_weights[invested].max(axis=1)
    max_short = short_weights[invested].max(axis=1)

    # ------------------------------------------------------------------ Unscaled WML block
    wml = (weights_held * returns).sum(axis=1)
    wml = wml[weights_held.abs().sum(axis=1) > 0]

    # check: held positions with a missing return (they would count as a 0% return)
    n_missing = int(((weights_held != 0) & returns.isna()).sum().sum())

    # daily: each day uses the weights of its own month (needed for the volatility forecast)
    weights_by_month = weights_held.copy()
    weights_by_month.index = weights_by_month.index.to_period('M')
    weights_daily = weights_by_month.reindex(returns_daily.index.to_period('M'))
    weights_daily.index = returns_daily.index
    weights_daily = weights_daily[returns_daily.columns]   # same column order

    wml_daily = (weights_daily * returns_daily).sum(axis=1)
    wml_daily = wml_daily[weights_daily.abs().sum(axis=1) > 0]

    # ------------------------------------------------------------------ Volatility scaling block
    # forecast: annualised realised volatility of the last vol_window DAILY WML returns
    # as in the paper, the mean is not subtracted (average of squared returns)
    vol_daily = np.sqrt(trading_days * (wml_daily**2).rolling(window=vol_window).mean())

    # value known on the last trading day of each month ('MS' = same dates as monthly data)
    vol_forecast = vol_daily.resample('MS').last().reindex(weights.index)

    # scaling factor: > 1 levers up in calm periods, < 1 scales down in turbulent periods
    leverage = (target_vol / vol_forecast).clip(upper=max_leverage)

    # scaled weights, decided at the end of month t (no forecast yet -> no position)
    weights_rm = weights.mul(leverage, axis=0).fillna(0)
    weights_rm_held = weights_rm.shift(1).fillna(0)

    # ------------------------------------------------------------------ Transaction costs block
    turnover = weights.diff().abs().sum(axis=1)
    turnover_rm = weights_rm.diff().abs().sum(axis=1)

    # same sample for both strategies: starts when the scaled strategy is first invested
    in_sample = weights_rm_held.abs().sum(axis=1) > 0
    sample = weights_rm_held.index[in_sample]
    if len(sample) < 3:
        raise BacktestError('The backtest sample is too short with these settings '
                            '(the signal and the volatility forecast need more history).')

    # before the sample both portfolios are in cash: charge the full initial purchase
    first_trade = weights.index[weights.index.get_loc(sample[0]) - 1]
    turnover.loc[first_trade] = weights.loc[first_trade].abs().sum()

    # a trade made at the end of month t is paid out of the return of month t+1
    turnover_paid = turnover.shift(1).loc[sample]
    turnover_rm_paid = turnover_rm.shift(1).loc[sample]

    wml_gross = wml.loc[sample]
    rm_gross = (weights_rm_held * returns).sum(axis=1).loc[sample]

    wml_net = wml_gross - turnover_paid * transaction_cost
    rm_net = rm_gross - turnover_rm_paid * transaction_cost

    # ------------------------------------------------------------------ Risk-free block
    # the yield is an annual rate in %; shift(1): the rate known at the START of each month
    rf = (df_rf.resample('MS').last().ffill() / 100 / 12).shift(1).reindex(sample)
    if rf.isna().any():
        raise BacktestError('Missing risk-free rate for some months of the sample.')

    # investor's total return = T-bill on the invested capital + WML return
    total = pd.DataFrame({'Risk-managed WML': rm_net + rf,
                          'Unscaled WML': wml_net + rf,
                          'SPY': returns_bench.loc[sample, 'SPY'],
                          'SPMO': returns_bench.loc[sample, 'SPMO']})
    excess = total.sub(rf, axis=0)
    cum_rf = (1 + rf).cumprod()

    # ------------------------------------------------------------------ Performance block
    # cumulative performance and drawdown: DD = (HWM - P) / HWM, with P starting at 1
    cum = (1 + total).cumprod()
    hwm = cum.cummax().clip(lower=1)
    drawdown = (hwm - cum) / hwm

    market = excess[benchmark]
    beta = excess.apply(lambda x: x.cov(market) / market.var())
    alpha = 12 * (excess.mean() - beta * market.mean())          # annualised

    # information ratio: mean(R - Rb) / std(R - Rb), annualised
    active = total.sub(total[benchmark], axis=0).drop(columns=benchmark)
    info_ratio = (12 * active.mean()) / (np.sqrt(12) * active.std())

    metrics = pd.DataFrame({
        'Ann. average return': 12 * total.mean(),
        'Ann. volatility': np.sqrt(12) * total.std(),
        'Sharpe ratio': (12 * excess.mean()) / (np.sqrt(12) * excess.std()),
        'Alpha (ann.)': alpha,
        'Beta': beta,
        'Information ratio': info_ratio,            # benchmark vs itself -> NaN
        'Max drawdown': drawdown.max(),
        'Worst month': total.min(),
        'Skewness': total.skew()
    }).T[config.SERIES_ORDER]

    # ------------------------------------------------------------------ Plots block (data only)
    start_row = pd.DataFrame(1.0, index=[first_trade], columns=cum.columns)
    cum_plot = pd.concat([start_row, cum])
    scaling_held = leverage.shift(1).loc[sample]
    rolling_vol = excess[['Risk-managed WML', 'Unscaled WML']].rolling(12).std() * np.sqrt(12)

    return Result(
        params=p, momentum=momentum, n_eligible=n_eligible, n_leg=n_leg, winners=winners,
        losers=losers, long_weights=long_weights, short_weights=short_weights, weights=weights,
        weights_held=weights_held, net_exp=net_exp, gross_exp=gross_exp, max_long=max_long,
        max_short=max_short, returns=returns,
        returns_bench=returns_bench, wml=wml, wml_daily=wml_daily, n_missing=n_missing,
        vol_daily=vol_daily, vol_forecast=vol_forecast, leverage=leverage, weights_rm=weights_rm,
        weights_rm_held=weights_rm_held, turnover=turnover, turnover_rm=turnover_rm,
        turnover_paid=turnover_paid, turnover_rm_paid=turnover_rm_paid, sample=sample,
        first_trade=first_trade, wml_gross=wml_gross, rm_gross=rm_gross, wml_net=wml_net,
        rm_net=rm_net, rf=rf, cum_rf=cum_rf, total=total, excess=excess, cum=cum,
        cum_plot=cum_plot, hwm=hwm, drawdown=drawdown, beta=beta, alpha=alpha,
        info_ratio=info_ratio, metrics=metrics, scaling_held=scaling_held, rolling_vol=rolling_vol,
    )


# ---------------------------------------------------------------------------
# Sensitivity block: transaction costs (notebook cell "Sensitivity block")
# ---------------------------------------------------------------------------
def cost_sensitivity(res: Result, costs=config.COST_GRID) -> pd.DataFrame:
    results = []
    for c in costs:
        row = {'cost': c}
        for name, gross, trades in [('Risk-managed', res.rm_gross, res.turnover_rm_paid),
                                    ('Unscaled', res.wml_gross, res.turnover_paid)]:
            net = gross - trades * c          # excess return (self-financing)
            row[name + ' ann. return'] = 12 * (net + res.rf).mean()
            row[name + ' Sharpe'] = (12 * net.mean()) / (np.sqrt(12) * net.std())
        results.append(row)
    return pd.DataFrame(results).set_index('cost')


# ---------------------------------------------------------------------------
# Threshold sensitivity (notebook cells "Backtest function" and
# "Cumulative Returns for Different Thresholds")
# ---------------------------------------------------------------------------
def summary(r: pd.Series, rf: pd.Series, name: str) -> dict:
    """Performance measures for one return series (same formulas as the Performance block)."""
    ex = r - rf
    cum = (1 + r).cumprod()
    hwm = cum.cummax().clip(lower=1)
    return {f'{name} Ann. Return': 12 * r.mean(),
            f'{name} Ann. Vol': np.sqrt(12) * r.std(),
            f'{name} Sharpe': 12 * ex.mean() / (np.sqrt(12) * ex.std()),
            f'{name} Max DD': ((hwm - cum) / hwm).max(),
            f'{name} Final Value': cum.iloc[-1]}


def threshold_sensitivity(md: MarketData, params: dict, thresholds=config.THRESHOLD_GRID):
    rows, cum_rm, cum_un = [], {}, {}
    for th in thresholds:
        r = run_backtest(md, **{**params, 'threshold': th, 'n_per_leg': None})
        rm, un = r.total['Risk-managed WML'], r.total['Unscaled WML']
        cum_rm[th] = r.cum_plot['Risk-managed WML']
        cum_un[th] = r.cum_plot['Unscaled WML']
        rows.append({'Threshold': th, **summary(rm, r.rf, 'RM'), **summary(un, r.rf, 'Unscaled')})
    return pd.DataFrame(rows).set_index('Threshold'), cum_rm, cum_un


# ---------------------------------------------------------------------------
# Sector exposure (notebook cell "Sector Exposure Heatmaps")
# ---------------------------------------------------------------------------
def sector_exposure(res: Result):
    def by_sector(w):
        w = w.loc[res.sample].rename(columns=config.TICKER_TO_SECTOR)
        w = w.T.groupby(level=0).sum().T          # same as groupby(level=0, axis=1).sum()
        w.index = pd.to_datetime(w.index)
        return w.groupby(w.index.year).mean().T

    return by_sector(res.long_weights), by_sector(res.short_weights)


# ---------------------------------------------------------------------------
# Generic one-parameter / two-parameter sweeps for the sensitivity explorer
# ---------------------------------------------------------------------------
SWEEP_METRICS = ['Ann. average return', 'Ann. volatility', 'Sharpe ratio', 'Alpha (ann.)',
                 'Beta', 'Information ratio', 'Max drawdown', 'Final value']


def summary_row(res: Result, strategy: str) -> dict:
    row = {m: res.metrics.loc[m, strategy] for m in SWEEP_METRICS if m in res.metrics.index}
    row['Final value'] = res.cum[strategy].iloc[-1]
    row['Sample'] = f"{res.sample[0]:%b %Y} – {res.sample[-1]:%b %Y}"
    row['Months'] = len(res.sample)
    return row
