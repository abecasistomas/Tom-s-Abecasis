"""Runs the notebook's code verbatim and the app engine on the same (synthetic) data,
with yf.download and the FRED csv mocked, and checks every output matches exactly."""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fm import config, data as fmdata, engine  # noqa: E402

# --------------------------------------------------------------------------- synthetic market
def make_market(seed=7):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range('2016-01-04', '2026-11-30')
    days = days[~((days.month == 7) & (days.day == 4))]           # US holiday
    names = config.TICKERS + config.BENCHMARKS
    n = len(names)
    # persistent drifts create momentum; regime with higher vol in 2020 and 2022
    drift = rng.normal(0.0003, 0.0006, n)
    vol = rng.uniform(0.012, 0.03, n)
    regime = np.where((days.year == 2020) & (days.month <= 5), 2.8, 1.0) * \
             np.where(days.year == 2022, 1.5, 1.0)
    shocks = rng.standard_normal((len(days), n)) * vol * regime[:, None]
    mkt = rng.standard_normal(len(days)) * 0.008 * regime
    rets = drift + shocks + mkt[:, None]
    prices = pd.DataFrame(50 * np.exp(np.cumsum(rets, axis=0)), index=days, columns=names)
    # DHR: Yahoo-style wrong spin-off adjustment (prices before 5 July 2016 too low)
    prices.loc[:'2016-07-01', 'DHR'] = prices.loc[:'2016-07-01', 'DHR'] / 1.612
    # a late starter and a few genuine big moves
    prices.loc[:'2016-11-30', 'PYPL'] = np.nan
    prices.loc['2020-03-09':, 'OXY'] *= 0.48
    prices.loc['2020-11-04':, 'BIIB'] *= 1.44
    rf = pd.Series(np.clip(1.5 + np.cumsum(rng.normal(0, 0.03, len(days))), 0.01, None),
                   index=days, name='DGS3MO')
    rf.iloc[::37] = np.nan                                           # FRED gaps ('.')
    return prices, rf


PRICES, RF = make_market()
DATE_NAME = 'Date'


def fake_download(tickers, start, end, interval, auto_adjust, progress):
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    px = PRICES[sorted(tickers)]
    px = px[(px.index >= start) & (px.index < end)]
    if interval == '1mo':
        px = px.resample('MS').last()
    px.index.name = DATE_NAME
    px.columns = pd.MultiIndex.from_product([['Close'], px.columns], names=['Price', 'Ticker'])
    return px


_real_read_csv = pd.read_csv


def fake_read_csv(url, *a, **k):
    if isinstance(url, str) and 'fred.stlouisfed.org' in url:
        df = RF.to_frame('DGS3MO')
        df.index.name = 'observation_date'
        return df
    return _real_read_csv(url, *a, **k)


import yfinance  # noqa: E402
yfinance.download = fake_download
pd.read_csv = fake_read_csv


def run_notebook(lookback, skip, threshold, cost, target_vol, vol_window, max_lev):
    code = (Path(__file__).parent / 'notebook_code.py').read_text()
    code = (code.replace('LOOKBACK', str(lookback)).replace('THRESHOLD', str(threshold))
                .replace('TRANSACTION_COST', str(cost)).replace('TARGET_VOL', str(target_vol))
                .replace('VOL_WINDOW', str(vol_window)).replace('MAX_LEVERAGE', str(max_lev))
                .replace('SKIP', str(skip)))
    ns = {'display': print}
    exec(compile(code, 'notebook_code.py', 'exec'), ns)
    return ns


def check(a, b, name):
    if isinstance(a, (pd.DataFrame, pd.Series)):
        if isinstance(a, pd.DataFrame):
            b = b[a.columns] if set(a.columns) == set(b.columns) else b
            b = b.loc[a.index] if set(a.index) == set(b.index) else b
        pd.testing.assert_index_equal(a.index, b.index, exact=False, obj=name)
        np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-12,
                                   equal_nan=True, err_msg=name)
    else:
        if isinstance(a, float) and np.isnan(a):
            assert np.isnan(b), name
        else:
            assert np.isclose(a, b, rtol=0, atol=1e-12), f'{name}: {a} vs {b}'


def compare(params):
    nb = run_notebook(**params)
    md = fmdata.download_all()
    res = engine.run_backtest(md, lookback=params['lookback'], skip=params['skip'],
                              threshold=params['threshold'], transaction_cost=params['cost'],
                              target_vol=params['target_vol'], vol_window=params['vol_window'],
                              max_leverage=params['max_lev'])
    check(nb['dhr_jump'], md.dhr_jump, 'dhr_jump')
    for k in ['momentum', 'n_eligible', 'n_leg', 'weights', 'weights_held', 'wml', 'wml_daily',
              'vol_daily', 'vol_forecast', 'leverage', 'weights_rm', 'weights_rm_held', 'turnover',
              'turnover_rm', 'turnover_paid', 'turnover_rm_paid', 'wml_gross', 'rm_gross',
              'wml_net', 'rm_net', 'rf', 'cum_rf', 'total', 'excess', 'cum', 'cum_plot', 'hwm',
              'drawdown', 'beta', 'alpha', 'info_ratio', 'rolling_vol', 'net_exp', 'gross_exp',
              'max_long', 'max_short']:
        check(getattr(res, k), nb[k], k)
    check(res.metrics, nb['metrics'], 'metrics')
    check(nb['check_rm'], res.total['Risk-managed WML'], 'notebook run_backtest == main strategy')
    assert list(res.sample) == list(nb['sample'])
    assert res.first_trade == nb['first_trade']
    assert res.n_missing == nb['n_missing']
    check(res.share_capped, nb['share_capped'], 'share_capped')
    check(res.scaling_held.mean(), nb['avg_scaling'], 'avg scaling')
    check(res.breakeven_rm, nb['breakeven_rm'], 'breakeven_rm')
    check(res.breakeven_unscaled, nb['breakeven_un'], 'breakeven_un')
    check(engine.cost_sensitivity(res), nb['sensitivity'], 'cost sensitivity')
    th_df, cum_rm, cum_un = engine.threshold_sensitivity(md, res.params)
    check(th_df, nb['th_sensitivity_df'], 'threshold sensitivity')
    for th in config.THRESHOLD_GRID:
        check(cum_rm[th], nb['cum_returns_rm'][th], f'cum rm {th}')
        check(cum_un[th], nb['cum_returns_un'][th], f'cum un {th}')
    cp = res.current_portfolio()
    check(cp['long'].sort_index(), nb['current_long'].sort_index(), 'current long')
    check(cp['short'].sort_index(), nb['current_short'].sort_index(), 'current short')
    check(cp['scaling'], nb['current_scaling'], 'current scaling')
    ly, sy = engine.sector_exposure(res)
    check(ly, nb['long_yearly_avg'], 'long sector')
    check(sy, nb['short_yearly_avg'], 'short sector')
    chk = fmdata.data_checks(md)
    assert set(chk['big_moves_before'].Ticker) == set(nb['big_moves_before'])
    assert set(chk['big_moves_after'].Ticker) == set(nb['big_moves_after'])
    m = res.metrics
    print(f"OK {params} | sample {res.sample[0]:%b %Y}-{res.sample[-1]:%b %Y} ({len(res.sample)}m) | "
          f"RM ret {m.loc['Ann. average return','Risk-managed WML']:.4f} "
          f"SR {m.loc['Sharpe ratio','Risk-managed WML']:.3f} lev {res.scaling_held.mean():.2f}")


if __name__ == '__main__':
    compare(dict(lookback=12, skip=1, threshold=0.1, cost=0.0005, target_vol=0.12, vol_window=126, max_lev=2.0))
    compare(dict(lookback=6, skip=0, threshold=0.2, cost=0.002, target_vol=0.20, vol_window=63, max_lev=1.5))
    compare(dict(lookback=9, skip=2, threshold=0.05, cost=0.0, target_vol=0.08, vol_window=200, max_lev=3.0))
    print('ALL CHECKS PASSED')
