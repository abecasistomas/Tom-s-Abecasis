"""Data block: downloads and checks, exactly as in the notebook.

- Prices: Yahoo Finance via yfinance, auto_adjust=True (splits and dividends).
  Monthly prices for the signal and returns, daily prices for the volatility forecast.
- Benchmarks: SPY and SPMO, monthly.
- Risk-free: FRED DGS3MO (3-month T-bill, % per year, daily).
- Only manual adjustment: DHR, where Yahoo gets the 2016 Fortive spin-off wrong.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Use certifi's certificates for HTTPS downloads when the local Python has none configured
# (e.g. a fresh python.org install on a Mac). Does not change any data.
try:
    import os
    import certifi
    os.environ.setdefault('SSL_CERT_FILE', certifi.where())
except ImportError:
    pass

SNAPSHOT_DIR = Path(__file__).resolve().parent.parent / 'data_snapshot'


@dataclass
class MarketData:
    df_prices: pd.DataFrame          # monthly adjusted close, 100 stocks
    df_prices_daily: pd.DataFrame    # daily adjusted close, 100 stocks
    df_bench: pd.DataFrame           # monthly adjusted close, SPY and SPMO
    df_rf: pd.Series                 # daily 3-month T-bill yield, % per year
    raw_prices_daily: pd.DataFrame   # daily prices BEFORE the DHR fix (for the checks tab)
    dhr_jump: float | None = None
    source: str = 'API'              # 'API' or 'snapshot'
    downloaded_at: str = ''
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Downloads (same calls and arguments as the notebook)
# ---------------------------------------------------------------------------
def _yf_close(tickers, start_date, end_date, interval):
    import yfinance as yf
    return yf.download(tickers,
                       start=start_date,
                       end=end_date,
                       interval=interval,
                       auto_adjust=True,
                       progress=False)['Close']


def _download_with_retry(tickers, start_date, end_date, interval, retries=2):
    """yf.download as in the notebook; tickers that come back empty are re-requested
    (Yahoo sometimes rate-limits shared servers). The data itself is not altered."""
    df = _yf_close(tickers, start_date, end_date, interval)
    for _ in range(retries):
        missing = [t for t in tickers if t not in df.columns or df[t].isna().all()]
        if not missing:
            break
        time.sleep(2)
        extra = _yf_close(missing, start_date, end_date, interval)
        if isinstance(extra, pd.Series):
            extra = extra.to_frame(missing[0])
        for t in missing:
            if t in extra.columns:
                df[t] = extra[t]
    return df[[t for t in tickers if t in df.columns]]


def download_rf(start_date=config.START_DATE, end_date=config.END_DATE) -> pd.Series:
    """Risk-free block: 3-month US T-bill from FRED (DGS3MO)."""
    df_rf = pd.read_csv(config.URL_RF, index_col=0, parse_dates=True, na_values='.')
    df_rf = df_rf.iloc[:, 0].dropna()
    # same sample window as the prices (end date exclusive, as in yfinance)
    df_rf = df_rf[(df_rf.index >= start_date) & (df_rf.index < end_date)]
    return df_rf


def dhr_fix(df_prices: pd.DataFrame, df_prices_daily: pd.DataFrame):
    """Data adjustment: Yahoo over-adjusts DHR for the Fortive spin-off (5 July 2016),
    creating a fake +61% jump. We rescale DHR's earlier prices so that day's return is zero."""
    df_prices = df_prices.copy()
    df_prices_daily = df_prices_daily.copy()
    try:
        dhr_jump = df_prices_daily.loc['2016-07-05', 'DHR'] / df_prices_daily.loc['2016-07-01', 'DHR']
    except KeyError:
        return df_prices, df_prices_daily, None      # DHR or those dates not in the data
    df_prices_daily.loc[:'2016-07-01', 'DHR'] = df_prices_daily.loc[:'2016-07-01', 'DHR'] * dhr_jump
    df_prices.loc[:'2016-06-01', 'DHR'] = df_prices.loc[:'2016-06-01', 'DHR'] * dhr_jump
    return df_prices, df_prices_daily, float(dhr_jump)


def download_all(start_date=config.START_DATE, end_date=config.END_DATE) -> MarketData:
    tickers = config.TICKERS
    # monthly prices of the 100 stocks -> used for ranking and weights
    df_prices = _download_with_retry(tickers, start_date, end_date, '1mo')
    # daily prices of the same stocks -> used for the volatility scaling
    df_prices_daily = _download_with_retry(tickers, start_date, end_date, '1d')
    # monthly prices of the benchmarks (SPY, SPMO)
    df_bench = _download_with_retry(config.BENCHMARKS, start_date, end_date, '1mo')
    df_rf = download_rf(start_date, end_date)

    raw_daily = df_prices_daily.copy()
    df_prices, df_prices_daily, dhr_jump = dhr_fix(df_prices, df_prices_daily)

    warnings = []
    missing = [t for t in tickers if t not in df_prices.columns or df_prices[t].isna().all()]
    if missing:
        warnings.append(f"No data returned for: {', '.join(missing)}")
    return MarketData(df_prices, df_prices_daily, df_bench, df_rf, raw_daily, dhr_jump,
                      source='API', downloaded_at=pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M UTC'),
                      warnings=warnings)


# ---------------------------------------------------------------------------
# Optional snapshot (only used if the live API download fails on the server)
# ---------------------------------------------------------------------------
def save_snapshot(md: MarketData, folder: Path = SNAPSHOT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    md.df_prices.to_parquet(folder / 'prices_monthly.parquet')          # after the DHR fix
    md.df_prices_daily.to_parquet(folder / 'prices_daily.parquet')      # after the DHR fix
    md.raw_prices_daily.to_parquet(folder / 'prices_daily_raw.parquet') # before the fix (checks tab)
    md.df_bench.to_parquet(folder / 'bench_monthly.parquet')
    md.df_rf.to_frame('DGS3MO').to_parquet(folder / 'rf_daily.parquet')
    (folder / 'meta.txt').write_text(f"{md.downloaded_at}\n{md.dhr_jump}")


def load_snapshot(folder: Path = SNAPSHOT_DIR) -> MarketData | None:
    if not (folder / 'prices_monthly.parquet').exists():
        return None
    meta = (folder / 'meta.txt').read_text().splitlines() if (folder / 'meta.txt').exists() else ['', 'None']
    dhr_jump = None if meta[1] == 'None' else float(meta[1])
    return MarketData(pd.read_parquet(folder / 'prices_monthly.parquet'),
                      pd.read_parquet(folder / 'prices_daily.parquet'),
                      pd.read_parquet(folder / 'bench_monthly.parquet'),
                      pd.read_parquet(folder / 'rf_daily.parquet').iloc[:, 0],
                      pd.read_parquet(folder / 'prices_daily_raw.parquet'),
                      dhr_jump, source='snapshot', downloaded_at=meta[0])


# ---------------------------------------------------------------------------
# Data checks (the 4 checks from Lecture 3 + late starters + big one-day moves)
# ---------------------------------------------------------------------------
def data_checks(md: MarketData) -> dict:
    out = {
        'shape_monthly': md.df_prices.shape,
        'shape_daily': md.df_prices_daily.shape,
        'shape_bench': md.df_bench.shape,
        'monthly_range': (md.df_prices.index[0], md.df_prices.index[-1]),
        'daily_range': (md.df_prices_daily.index[0], md.df_prices_daily.index[-1]),
        'rf_shape': md.df_rf.shape,
        'rf_range': (md.df_rf.index[0], md.df_rf.index[-1]),
        'rf_missing': int(md.df_rf.isna().sum()),
    }
    missing = md.df_prices_daily.isna().sum()
    out['missing_daily'] = missing[missing > 0]
    all_missing = md.df_prices_daily.isna().all()
    out['no_data'] = list(all_missing[all_missing].index)
    first_date = md.df_prices_daily.loc[:, ~all_missing].apply(pd.Series.first_valid_index)
    out['late_start'] = first_date[first_date > md.df_prices_daily.index[0]]

    def big_moves(prices):
        daily_check = prices.pct_change(fill_method=None)
        max_move = daily_check.abs().max()
        rows = []
        for t in max_move[max_move > 0.25].index:
            day = daily_check[t].abs().idxmax()
            rows.append({'Ticker': t, 'Date': day.date(), 'Move': daily_check.loc[day, t],
                         'Sector': config.TICKER_TO_SECTOR.get(t, '')})
        return pd.DataFrame(rows, columns=['Ticker', 'Date', 'Move', 'Sector'])

    out['big_moves_before'] = big_moves(md.raw_prices_daily)
    out['big_moves_after'] = big_moves(md.df_prices_daily)
    return out


def slice_window(md: MarketData, start_date: str, end_date: str, tickers) -> MarketData:
    """Restrict the downloaded data to a sub-window and a subset of the universe.
    Equivalent to running the notebook with these start/end dates and this ticker list."""
    tickers = [t for t in tickers if t in md.df_prices.columns]

    def cut(df):
        return df[(df.index >= start_date) & (df.index < end_date)]

    return MarketData(cut(md.df_prices)[tickers], cut(md.df_prices_daily)[tickers], cut(md.df_bench),
                      cut(md.df_rf), cut(md.raw_prices_daily)[tickers], md.dhr_jump,
                      md.source, md.downloaded_at, md.warnings)
