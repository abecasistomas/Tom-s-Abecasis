"""Explanations shown in the app. Copied from the notebook's markdown cells
(CU_Groupwork_FM.ipynb), so the app explains each step in the group's own words.
Edit here if the notebook text changes."""

TITLE = 'Risk-Managed Momentum in US Large-Cap Stocks'
COURSE = '2270 Financial Modeling, Group Assignment'

STRATEGY_WHAT = (
    "We run a long-short momentum strategy on a fixed universe of 100 large US stocks, rebalanced "
    "monthly. The bet size is scaled so that the portfolio targets a constant volatility, following "
    "Barroso & Santa-Clara (2015)."
)

STRATEGY_RULE = r"""
**The rule, applied at the end of every month $t$:**
1. **Score.** Each stock's momentum is its return over the past 12 months, skipping the most recent month: from the end of $t-13$ to the end of $t-1$ (`lookback = 12`, `skip = 1`). Skipping the last month avoids the short-term reversal effect that is standard in the momentum literature (Jegadeesh & Titman, 1993).
2. **Rank** all eligible stocks from best to worst.
3. **Select.** The top 10% (winners) go long and the bottom 10% (losers) go short (`threshold = 0.1`). With 100 stocks, that is 10 stocks per leg, mirroring the decile portfolios in the paper.
4. **Weight.** Within each leg, each stock's weight is proportional to how far its momentum score is from the median score of all eligible stocks that month, so the strongest winners and the weakest losers get the largest positions. The long leg sums to +1 and the short leg to −1. The portfolio is self-financing, so this unscaled portfolio is the "winners minus losers" (WML) portfolio.
5. **Forecast risk.** Volatility is forecast as the realised volatility of the WML portfolio's daily returns over the last 126 trading days (about 6 months), annualised with 252 days, using the average of squared returns as in the paper.
6. **Scale.** All positions are multiplied by $\min(\sigma_{target}/\hat\sigma_t,\ 2)$, with a target volatility of 12% a year and a leverage cap of 2×. The portfolio scales down when momentum is turbulent and up when it is calm.
7. **Hold.** Positions decided at the end of month $t$ are held during month $t+1$. Only information available at the end of $t$ is used.
"""

STRATEGY_WHY = (
    "**Why this rule.** Momentum has historically earned a high premium but suffers rare, severe "
    "crashes, such as 2009. Barroso & Santa-Clara (2015) show that momentum's risk is highly "
    "predictable from its own recent volatility. Scaling exposure to a constant volatility target "
    "roughly doubled the Sharpe ratio in their sample and largely removed the crashes. The 12% target "
    "and the 126-day window are the paper's own choices. We set them in advance rather than tuning "
    "them on our data."
)

STRATEGY_INVESTOR = r"""
**Investor's return.** The investor's capital is held as collateral earning the 3-month T-bill rate, so each month:

$$R_{t+1} = r_{f,t+1} + \text{scaled WML return}_{t+1} - \text{transaction costs}_{t+1}$$
"""

FORECAST_AND_SCALE = r"""
- **Forecast risk.** Volatility is forecast as the realised volatility of the WML portfolio's daily returns over the last 126 trading days (about 6 months), annualised with 252 days, using the average of squared returns as in the paper.
- **Scale.** All positions are multiplied by $\min(\sigma_{target}/\hat\sigma_t,\ 2)$, with a target volatility of 12% a year and a leverage cap of 2×. The portfolio scales down when momentum is turbulent and up when it is calm.
"""

UNIVERSE = (
    "To build our 100-stock universe, we started from the S&P 100 as it stood in May 2016, the start of "
    "our sample, rather than today's index. The S&P 100 is a recognised universe for momentum strategies "
    "(Ammann, Moellenbeck & Schmid used it in \"Feasible Momentum Strategies in the US Stock Market\"). "
    "Using the 2016 membership means we choose stocks with only the information an investor had back "
    "then. This avoids hindsight bias, where we would hand-pick today's winners like NVIDIA or Tesla that "
    "weren't large yet in 2016, and it reduces survivorship bias. Some adjustments were needed.\n\n"
    "About a tenth of the 2016 members have since been acquired, merged or delisted (e.g. Allergan, "
    "Celgene, Monsanto, Time Warner, Walgreens), so they have no full price history on Yahoo Finance and "
    "had to be removed. We also dropped DuPont because of its unreliable merged history, kept only one "
    "Alphabet share class, used the new tickers for renamed companies (Facebook → META, Priceline → BKNG, "
    "United Technologies → RTX), and added BRK-B, XOM and WMT, which the 2016 list we found had left out. "
    "Because the S&P 100 barely covers Utilities, Real Estate and Materials, we topped those sectors up "
    "with their largest companies at the start of 2016, following the same rule. The final list has 100 "
    "stocks covering all 11 sectors, with at least 5 per sector. It mixes companies that did very well "
    "since 2016 with ones that struggled. The removed stocks mean some survivorship bias remains, and "
    "we'll state that in the limitations section."
)

DATA = """
- Prices: Yahoo Finance (`yfinance`), adjusted for splits and dividends (`auto_adjust=True`). Monthly prices for the signal and returns, daily prices only for the volatility forecast.
- Benchmarks: SPY and SPMO, monthly, also from Yahoo Finance.
- Risk-free rate: 3-month T-bill yield from FRED (`DGS3MO`). We take the last value of each month, divide by 100 and 12, and lag it one month.
- Download window: 1 January 2016 to 30 November 2026 (last full month). Universe: S&P 100 members in May 2016.
- Backtest sample: September 2017 to November 2026 (111 months). The signal needs 13 months of prices and the volatility forecast needs 126 days of returns.
- Simple returns, and missing prices are never filled.
- Only manual adjustment: DHR, where Yahoo gets the 2016 Fortive spin-off wrong (see the DHR cells).
- Ticker changes: BK → BNY, EQR → VMRK, Facebook → META, Priceline → BKNG, United Technologies → RTX.
"""

DATA_CHECKS = "The 4 checks from Lecture 3, plus a check for late-starting stocks and for one-day moves above 25%."
LARGE_MOVES = "Date of each big move, to compare with real events. Only DHR (+61% on 5 July 2016) doesn't match one."
DHR = ("The jump is the Fortive spin-off, which Yahoo adjusted wrongly. We rescale DHR's prices before "
       "5 July 2016 so that day's return is zero. After the fix, DHR no longer shows up.")

RETURNS = "Simple returns, since portfolio returns are weighted sums of simple returns."
SIGNAL = "12-month momentum, skipping the last month. Top 10% are winners, bottom 10% are losers."
WEIGHTS = ("Performance-based weights (distance of each stock's momentum from the median), +1 long and -1 short. "
           "Weights set at the end of month t are held in month t+1, so there is no look-ahead.")
UNSCALED = "Monthly returns, plus daily returns for the volatility forecast."
VOL_SCALING = "Scaling factor = 12% / forecast volatility (last 126 days), capped at 2."
COSTS = ("5 bps on turnover, including trades from changes in the scaling factor. This also sets the "
         "backtest sample.")
RF = "3-month T-bill from FRED, used for excess returns and added to the WML return."

ASSUMPTIONS = """
Assumptions: monthly simple returns from September 2017 to November 2026, strategies net of costs, benchmarks without costs.
- Average return: 12 × monthly mean. Volatility: √12 × monthly standard deviation.
- Sharpe ratio: annualised mean excess return over T-bills / annualised volatility of excess returns.
- Beta: cov(excess return, SPY excess return) / var(SPY excess return), from monthly data. Not annualised.
- Alpha: 12 × (mean excess return − beta × mean SPY excess return).
- Information ratio: annualised mean of (R − R_SPY) / annualised tracking error.
- Max drawdown: largest fall from the high water mark, starting at 1.
- WML is self-financing, so the investor earns the T-bill rate on the capital plus the WML return.
- Costs: 5 bps × turnover, paid the month after the trade. No short-borrow fees or margin costs.
"""

FIGURES = "Cumulative performance, drawdowns, and scaling factor vs realised volatility."
COST_SENS = "Results for different transaction costs, and the breakeven cost."
THRESHOLD_SENS = ("We visualize the cumulative growth of $1 for each of the selection thresholds (from 5% to "
                  "30%) to observe how the path of returns behaves over the backtest sample.")
CURRENT = "Positions for the month after the sample, from the signal at the end of the last month."
SECTORS = ("To better understand what is driving the portfolio's bets, we can visualize how our long "
           "(Winners) and short (Losers) positions are distributed across the different sectors over "
           "time. The heatmaps display the average sector weights in our portfolio.")

REFERENCES = """
- Ammann, M., Moellenbeck, M., & Schmid, M. M. (2011). Feasible momentum strategies in the US stock market. *Journal of Asset Management*, 11(6), 362–374.
- Barroso, P., & Santa-Clara, P. (2015). Momentum has its moments. *Journal of Financial Economics*, 116(1), 111–120.
- Daniel, K., & Moskowitz, T. J. (2016). Momentum crashes. *Journal of Financial Economics*, 122(2), 221–247.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers: Implications for stock market efficiency. *Journal of Finance*, 48(1), 65–91.
- FRED, Federal Reserve Bank of St. Louis: 3-Month Treasury yield (DGS3MO).
- Yahoo Finance, via the `yfinance` package.
"""

# Short help texts for the controls (from the notebook's Variables & assumptions block and rule)
HELP = {
    'lookback': "Momentum formation window in months: each stock is scored on its return over this many months (notebook: 12).",
    'skip': "Most recent months skipped before the formation window, to avoid the short-term reversal effect (notebook: 1).",
    'threshold': "Top/bottom share of eligible stocks that go long (winners) and short (losers). Capped at 0.5 so the legs never overlap (notebook: 0.10).",
    'n_per_leg': "Fixed number of stocks in each leg instead of a percentage (at most half of the eligible stocks).",
    'transaction_cost': "Proportional cost per unit of turnover, including trades from changes in the scaling factor (notebook: 5 bps).",
    'target_vol': "Annual volatility the risk-managed portfolio aims for (notebook: 12%, Barroso & Santa-Clara, 2015).",
    'vol_window': "Trading days of daily WML returns used to forecast volatility (notebook: 126, about 6 months).",
    'max_leverage': "Ceiling on the scaling factor (notebook: 2×).",
    'trading_days': "Days per year used to annualise the daily volatility forecast (notebook: 252).",
    'benchmark': "Benchmark used for beta, alpha and the information ratio (notebook: SPY).",
}
