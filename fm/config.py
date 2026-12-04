"""Universe, sample and default assumptions.

Everything here is copied from the notebook's *Universe & sample* block
(cell "Universe & sample block") and *Variables & assumptions* block, so the
app starts from exactly the same inputs as the notebook.
"""

# Universe: S&P 100 members as of May 2016 that still trade today (Yahoo tickers),
# plus the largest 2016 names in Utilities, Real Estate and Materials (min. 5 per sector)
# Ticker changes since 2016: BK -> BNY (May 2026), EQR -> VMRK (merger with AvalonBay, Aug 2026)
UNIVERSE = {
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

# one list with all 100 tickers, in the same order as the notebook
TICKERS = [t for sector in UNIVERSE for t in UNIVERSE[sector]]

TICKER_TO_SECTOR = {t: sector for sector, lst in UNIVERSE.items() for t in lst}

# benchmarks: kept separate so they are never ranked as winners/losers
BENCHMARKS = ['SPY', 'SPMO']

# sample period (download window), set explicitly as in the notebook
START_DATE = '2016-01-01'
END_DATE = '2026-12-01'

# FRED: 3-Month Treasury yield, constant maturity (daily, % per year)
URL_RF = 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO'

# Variables & assumptions block (notebook defaults)
DEFAULTS = {
    'lookback': 12,               # months of momentum formation
    'skip': 1,                    # most recent months skipped before formation
    'threshold': 0.10,            # top/bottom share of eligible stocks (capped at 0.5)
    'n_per_leg': None,            # None -> use threshold (notebook rule)
    'transaction_cost': 0.0005,   # proportional cost per unit of turnover
    'target_vol': 0.12,           # Barroso & Santa-Clara (2015)
    'vol_window': 126,            # trading days used in the volatility forecast
    'max_leverage': 2.0,          # cap on the scaling factor
    'trading_days': 252,          # annualisation of the daily volatility forecast
    'benchmark': 'SPY',           # benchmark for beta, alpha and information ratio
    'start_date': START_DATE,
    'end_date': END_DATE,
    'tickers': tuple(TICKERS),
}

# grids used in the notebook's sensitivity cells
COST_GRID = [0, 0.001, 0.0025, 0.005, 0.0075, 0.01]
THRESHOLD_GRID = [0.05, 0.1, 0.15, 0.3]

STRATEGIES = ['Risk-managed WML', 'Unscaled WML']
SERIES_ORDER = ['Risk-managed WML', 'Unscaled WML', 'SPY', 'SPMO']
