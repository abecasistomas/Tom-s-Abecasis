"""Plotly figures. Every figure only draws numbers produced by fm.engine / fm.data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config

# --------------------------------------------------------------------------- design tokens
INK = '#151936'
INK2 = '#5A6080'
GRID = '#E6E9F2'
AXIS = '#C2C7D6'
SURFACE = '#FFFFFF'
FONT = 'Hanken Grotesk, Helvetica, Arial, sans-serif'

# categorical slots (validated for colour-vision deficiency; benchmarks also get dash styles)
COLORS = {'Risk-managed WML': '#257de0', 'Unscaled WML': '#f47230', 'SPY': '#00b894', 'SPMO': '#6a4ce2'}
DASH = {'Risk-managed WML': 'solid', 'Unscaled WML': 'solid', 'SPY': 'dash', 'SPMO': 'dot'}
WIDTH = {'Risk-managed WML': 2.6, 'Unscaled WML': 2, 'SPY': 2, 'SPMO': 2}

LONG, SHORT, NEUTRAL = '#257de0', '#ec4647', '#D5DAE7'
BLUE_RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
ORANGE_RAMP = ['#fde3d3', '#fbc5a4', '#f8a374', '#f47230', '#d95a1c', '#b04512', '#86340d']
DIVERGING = [[0, '#b8292b'], [0.25, '#ec8a8a'], [0.5, '#EFEFEF'], [0.75, '#84b9f3'], [1, '#1757ac']]
SEQ_BLUE = [[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)]
SEQ_ORANGE = [[i / (len(ORANGE_RAMP) - 1), c] for i, c in enumerate(ORANGE_RAMP)]

PLOT_CONFIG = {'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d', 'autoScale2d']}


def ramp(colors, n):
    """n ordered steps from a sequential ramp (light -> dark), skipping the faintest step."""
    idx = np.linspace(2, len(colors) - 1, n).round().astype(int) if n > 1 else [len(colors) - 2]
    return [colors[i] for i in idx]


def base_layout(fig, height=420, title=None, ytitle=None, yfmt=None, xtitle=None, legend=True,
                hovermode='x unified'):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=56 if title else 16, b=8),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=INK2),
        title=dict(text=title, x=0.01, xanchor='left', yref='container', y=1, yanchor='top', pad=dict(t=16),
                   font=dict(family='Bricolage Grotesque, ' + FONT, size=17, color=INK)) if title else None,
        hovermode=hovermode,
        hoverlabel=dict(bgcolor='white', bordercolor=AXIS, font=dict(family=FONT, color=INK, size=12)),
        legend=dict(orientation='h', yanchor='bottom', y=1.0, xanchor='right', x=1,
                    bgcolor='rgba(0,0,0,0)', font=dict(color=INK)) if legend else None,
        showlegend=legend,
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, ticks='outside', tickcolor=AXIS, title=xtitle,
                     zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=AXIS, title=ytitle, tickformat=yfmt)
    return fig


def _hline(fig, y, text, color=INK2, dash='dash', row=None, col=None, pos='top left'):
    kw = dict(row=row, col=col) if row else {}
    fig.add_hline(y=y, line=dict(color=color, width=1.4, dash=dash), annotation_text=text,
                  annotation_position=pos, annotation_font=dict(color=color, size=12), **kw)


# --------------------------------------------------------------------------- performance
def cumulative(cum_plot: pd.DataFrame, series, log=False, cum_rf=None, first_trade=None, height=460,
               title='Growth of $1, net of costs'):
    fig = go.Figure()
    if cum_rf is not None:
        rf_line = pd.concat([pd.Series(1.0, index=[first_trade]), cum_rf])
        fig.add_trace(go.Scatter(x=rf_line.index, y=rf_line, name='T-bill', mode='lines',
                                 line=dict(color='#9AA1B9', width=1.6, dash='dashdot'),
                                 hovertemplate='%{y:.2f}'))
    for s in series:
        y = cum_plot[s]
        fig.add_trace(go.Scatter(x=y.index, y=y, name=s, mode='lines',
                                 line=dict(color=COLORS[s], width=WIDTH[s], dash=DASH[s]),
                                 hovertemplate='%{y:.2f}'))
        fig.add_annotation(x=y.index[-1], y=np.log10(y.iloc[-1]) if log else y.iloc[-1],
                           text=f"<b>{y.iloc[-1]:.2f}</b>", showarrow=False, xanchor='left', xshift=6,
                           font=dict(color=INK, size=12))
    base_layout(fig, height, title, ytitle='Value of $1 invested')
    fig.update_yaxes(type='log' if log else 'linear')
    fig.update_xaxes(range=[cum_plot.index[0], cum_plot.index[-1] + pd.Timedelta(days=150)])
    _hline(fig, 1, '', color=AXIS, dash='solid')
    return fig


def drawdown_panel(cum_plot: pd.DataFrame, drawdown: pd.DataFrame, first_trade, strategy, compare):
    nav = cum_plot[strategy]
    hwm = nav.cummax()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4], vertical_spacing=0.08,
                        subplot_titles=(f'{strategy}: value and high water mark',
                                        'Drawdown below the high water mark'))
    fig.add_trace(go.Scatter(x=hwm.index, y=hwm, name='High water mark', mode='lines',
                             line=dict(color=INK, width=1.4, dash='dash'), hovertemplate='%{y:.2f}'), 1, 1)
    fig.add_trace(go.Scatter(x=nav.index, y=nav, name=f'{strategy} value', mode='lines', fill='tonexty',
                             fillcolor='rgba(37,125,224,0.12)' if strategy == 'Risk-managed WML'
                             else 'rgba(244,114,48,0.12)',
                             line=dict(color=COLORS[strategy], width=2.2), hovertemplate='%{y:.2f}'), 1, 1)
    for s in [strategy] + [c for c in compare if c != strategy]:
        dd = pd.concat([pd.Series(0.0, index=[first_trade]), -drawdown[s]])
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=f'{s} drawdown', mode='lines',
                                 line=dict(color=COLORS[s], width=WIDTH[s] if s == strategy else 1.6,
                                           dash=DASH[s]),
                                 fill='tozeroy' if s == strategy else None,
                                 fillcolor='rgba(37,125,224,0.10)' if s == 'Risk-managed WML' else 'rgba(244,114,48,0.10)',
                                 hovertemplate='%{y:.1%}'), 2, 1)
    base_layout(fig, 600)
    fig.update_yaxes(title='Value of $1', row=1, col=1)
    fig.update_yaxes(title='Drawdown', tickformat='.0%', row=2, col=1)
    fig.update_annotations(font=dict(family='Bricolage Grotesque, ' + FONT, size=15, color=INK), x=0, xanchor='left')
    fig.update_layout(legend=dict(y=1.06), margin=dict(t=70))
    return fig


def metric_bars(metrics: pd.DataFrame, metric: str, fmt: str):
    vals = metrics.loc[metric]
    names = [s for s in config.SERIES_ORDER if pd.notna(vals[s])]
    text = [format(vals[s], fmt) for s in names]
    fig = go.Figure(go.Bar(x=names, y=[vals[s] for s in names], marker_color=[COLORS[s] for s in names],
                           marker_line=dict(color=SURFACE, width=2), text=text, textposition='outside',
                           textfont=dict(color=INK, size=13), hovertemplate='%{x}: %{text}<extra></extra>',
                           width=0.55))
    base_layout(fig, 340, metric, legend=False, hovermode='closest')
    fig.update_yaxes(tickformat=fmt.replace('2', '0').replace('3', '1') if '%' in fmt else None)
    fig.update_traces(marker_cornerradius=4)
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    return fig


def calendar_heatmap(series: pd.Series, title):
    df = pd.DataFrame({'y': series.index.year, 'm': series.index.month, 'r': series.values})
    piv = df.pivot(index='y', columns='m', values='r').reindex(columns=range(1, 13))
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    lim = np.nanmax(np.abs(piv.values))
    text = [[('' if np.isnan(v) else f'{v:+.1%}') for v in row] for row in piv.values]
    fig = go.Figure(go.Heatmap(z=piv.values, x=months, y=[str(y) for y in piv.index], colorscale=DIVERGING,
                               zmid=0, zmin=-lim, zmax=lim, text=text, texttemplate='%{text}',
                               textfont=dict(size=11), xgap=2, ygap=2,
                               hovertemplate='%{x} %{y}: %{text}<extra></extra>',
                               colorbar=dict(tickformat='.0%', thickness=10, outlinewidth=0)))
    base_layout(fig, 60 + 34 * len(piv), title, legend=False, hovermode='closest')
    fig.update_yaxes(autorange='reversed', gridcolor='rgba(0,0,0,0)', type='category')
    return fig


def return_histogram(total: pd.DataFrame, series):
    fig = go.Figure()
    for s in series:
        fig.add_trace(go.Histogram(x=total[s], name=s, opacity=0.6, marker_color=COLORS[s],
                                   xbins=dict(size=0.01), hovertemplate='%{x}: %{y} months<extra>' + s + '</extra>'))
    base_layout(fig, 360, 'Distribution of monthly returns', xtitle='Monthly return', ytitle='Months',
                hovermode='closest')
    fig.update_layout(barmode='overlay')
    fig.update_xaxes(tickformat='.0%')
    return fig


def beta_scatter(excess: pd.DataFrame, strategy: str, bench: str, beta: float):
    x, y = excess[bench], excess[strategy]
    a_m = y.mean() - beta * x.mean()
    xs = np.linspace(x.min(), x.max(), 50)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='markers', name='Months',
                             marker=dict(color=COLORS[strategy], size=9, opacity=0.75,
                                         line=dict(color=SURFACE, width=1.5)),
                             text=[d.strftime('%b %Y') for d in x.index],
                             hovertemplate='%{text}<br>' + bench + ': %{x:.2%}<br>Strategy: %{y:.2%}<extra></extra>'))
    fig.add_trace(go.Scatter(x=xs, y=a_m + beta * xs, mode='lines', name=f'Slope = beta = {beta:.2f}',
                             line=dict(color=INK, width=2), hoverinfo='skip'))
    base_layout(fig, 380, f'Monthly excess returns: {strategy} vs {bench}',
                xtitle=f'{bench} excess return', ytitle=f'{strategy} excess return', hovermode='closest')
    fig.update_xaxes(tickformat='.0%', showgrid=True, gridcolor=GRID)
    fig.update_yaxes(tickformat='.0%')
    return fig


# --------------------------------------------------------------------------- volatility scaling
def scaling_factor(scaling_held: pd.Series, max_leverage: float):
    fig = go.Figure(go.Scatter(x=scaling_held.index, y=scaling_held, mode='lines', line_shape='hv',
                               name='Scaling factor', line=dict(color=COLORS['Risk-managed WML'], width=2.4),
                               fill='tozeroy', fillcolor='rgba(37,125,224,0.10)', hovertemplate='%{y:.2f}×'))
    base_layout(fig, 340, 'Scaling factor held in each month', ytitle='Exposure multiplier', legend=False)
    _hline(fig, max_leverage, f'Cap {max_leverage:.1f}×', color='#b8292b')
    _hline(fig, 1, '1× = unscaled WML', color=INK2, dash='dot', pos='bottom left')
    return fig


def vol_forecast_chart(vol_daily: pd.Series, sample, target_vol):
    v = vol_daily.loc[vol_daily.index >= sample[0] - pd.offsets.MonthBegin(1)]
    fig = go.Figure(go.Scatter(x=v.index, y=v, mode='lines', name='Forecast volatility of WML',
                               line=dict(color=COLORS['Unscaled WML'], width=1.8), hovertemplate='%{y:.1%}'))
    base_layout(fig, 340, 'Volatility forecast of the unscaled WML (daily, annualised)', yfmt='.0%',
                legend=False)
    fig.update_yaxes(rangemode='tozero')
    _hline(fig, target_vol, f'Target {target_vol:.0%}', color=INK)
    return fig


def rolling_vol_chart(rolling_vol: pd.DataFrame, target_vol):
    fig = go.Figure()
    for s in rolling_vol.columns:
        fig.add_trace(go.Scatter(x=rolling_vol.index, y=rolling_vol[s], name=s, mode='lines',
                                 line=dict(color=COLORS[s], width=WIDTH[s]), hovertemplate='%{y:.1%}'))
    base_layout(fig, 360, 'Rolling 12-month realised volatility', yfmt='.0%')
    _hline(fig, target_vol, f'Target {target_vol:.0%}', color=INK)
    return fig


# --------------------------------------------------------------------------- signal & holdings
def momentum_bars(mom: pd.Series, win: pd.Series, los: pd.Series, date):
    mom = mom.dropna().sort_values(ascending=False)
    cat = np.where(win.reindex(mom.index).fillna(False), 'Winner (long)',
                   np.where(los.reindex(mom.index).fillna(False), 'Loser (short)', 'Not held'))
    fig = go.Figure()
    for name, color in [('Winner (long)', LONG), ('Not held', NEUTRAL), ('Loser (short)', SHORT)]:
        m = cat == name
        fig.add_trace(go.Bar(x=mom.index[m], y=mom.values[m], name=name, marker_color=color,
                             customdata=[config.TICKER_TO_SECTOR.get(t, '') for t in mom.index[m]],
                             hovertemplate='<b>%{x}</b> (%{customdata})<br>Momentum: %{y:.1%}<extra></extra>'))
    base_layout(fig, 420, f'Momentum score of every eligible stock, end of {date:%B %Y}', yfmt='.0%',
                hovermode='closest')
    fig.update_xaxes(categoryorder='array', categoryarray=list(mom.index), tickangle=-90,
                     tickfont=dict(size=9), dtick=1)
    fig.update_layout(bargap=0.15)
    return fig


def holdings_timeline(weights: pd.DataFrame, sample):
    w = np.sign(weights.loc[sample])
    held = w.columns[(w != 0).any()]
    order = sorted(held, key=lambda t: (list(config.UNIVERSE).index(config.TICKER_TO_SECTOR[t]), t))
    w = w[order]
    labels = [f'{t}' for t in order]
    hover = np.where(w.T.values > 0, 'Long', np.where(w.T.values < 0, 'Short', 'Not held'))
    fig = go.Figure(go.Heatmap(z=w.T.values, x=w.index, y=labels, zmin=-1, zmax=1,
                               colorscale=[[0, SHORT], [0.33, SHORT], [0.33, '#F1F3F8'], [0.67, '#F1F3F8'],
                                           [0.67, LONG], [1, LONG]],
                               showscale=False, xgap=1, ygap=1, customdata=hover,
                               text=[[config.TICKER_TO_SECTOR[t]] * len(w) for t in order],
                               hovertemplate='<b>%{y}</b> (%{text})<br>%{x|%b %Y}: %{customdata}<extra></extra>'))
    base_layout(fig, max(360, 15 * len(order) + 90),
                f'Positions held each month ({len(order)} stocks were held at some point)',
                legend=False, hovermode='closest')
    fig.update_yaxes(autorange='reversed', tickfont=dict(size=10), gridcolor='rgba(0,0,0,0)')
    return fig


def sector_heatmap(df: pd.DataFrame, title, scale):
    text = [[f'{v:.1%}' for v in row] for row in df.values]
    fig = go.Figure(go.Heatmap(z=df.values, x=[str(c) for c in df.columns], y=list(df.index),
                               colorscale=scale, zmin=0, text=text, texttemplate='%{text}',
                               textfont=dict(size=11), xgap=2, ygap=2,
                               hovertemplate='%{y}, %{x}: %{text}<extra></extra>',
                               colorbar=dict(tickformat='.0%', thickness=10, outlinewidth=0)))
    base_layout(fig, 470, title, legend=False, hovermode='closest')
    fig.update_yaxes(autorange='reversed', gridcolor='rgba(0,0,0,0)')
    fig.update_xaxes(type='category', tickangle=0)
    return fig


def position_bars(long: pd.Series, short: pd.Series):
    s = pd.concat([long, short]).sort_values()
    colors = [LONG if v > 0 else SHORT for v in s.values]
    fig = go.Figure(go.Bar(y=s.index, x=s.values, orientation='h', marker_color=colors,
                           customdata=[config.TICKER_TO_SECTOR.get(t, '') for t in s.index],
                           text=[f'{v:+.1%}' for v in s.values], textposition='outside',
                           textfont=dict(color=INK, size=11),
                           hovertemplate='<b>%{y}</b> (%{customdata})<br>Weight: %{x:.2%}<extra></extra>'))
    base_layout(fig, max(320, 22 * len(s) + 80), 'Weights per stock (share of capital)', legend=False,
                hovermode='closest')
    fig.update_xaxes(tickformat='.0%', showgrid=True, gridcolor=GRID)
    fig.update_traces(marker_cornerradius=3)
    return fig


# --------------------------------------------------------------------------- data tab
def normalized_prices(df_prices: pd.DataFrame, highlight):
    norm = df_prices / df_prices.iloc[0]
    fig = go.Figure()
    for t in norm.columns:
        if t in highlight:
            continue
        fig.add_trace(go.Scatter(x=norm.index, y=norm[t], name=t, mode='lines', showlegend=False,
                                 line=dict(color='#C9CEDD', width=1), opacity=0.8,
                                 hovertemplate=f'{t}: ' + '%{y:.2f}<extra></extra>'))
    hl_colors = ['#257de0', '#f47230', '#00b894', '#6a4ce2']
    for i, t in enumerate(highlight[:4]):
        fig.add_trace(go.Scatter(x=norm.index, y=norm[t], name=t, mode='lines',
                                 line=dict(color=hl_colors[i], width=2.4),
                                 hovertemplate=f'{t}: ' + '%{y:.2f}<extra></extra>'))
    base_layout(fig, 440, 'Monthly prices, start = 1', ytitle='Price relative to first month',
                hovermode='closest')
    fig.update_yaxes(type='log')
    return fig


def rf_chart(df_rf: pd.Series):
    fig = go.Figure(go.Scatter(x=df_rf.index, y=df_rf / 100, mode='lines', name='DGS3MO',
                               line=dict(color=INK, width=1.6), hovertemplate='%{y:.2%}'))
    base_layout(fig, 300, '3-month T-bill yield (per year)', yfmt='.1%', legend=False)
    return fig


def rf_growth(cum_rf: pd.Series, first_trade):
    s = pd.concat([pd.Series(1.0, index=[first_trade]), cum_rf])
    fig = go.Figure(go.Scatter(x=s.index, y=s, mode='lines', name='T-bill', line=dict(color=INK, width=2),
                               fill='tozeroy', fillcolor='rgba(21,25,54,0.05)', hovertemplate='%{y:.4f}'))
    base_layout(fig, 300, 'Growth of $1 in T-bills over the backtest', legend=False)
    fig.update_yaxes(range=[0.98, s.max() * 1.01])
    return fig


def dhr_chart(raw: pd.Series, fixed: pd.Series):
    raw = raw.loc['2016-05-01':'2016-09-30']
    fixed = fixed.loc['2016-05-01':'2016-09-30']
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raw.index, y=raw, name='Yahoo (before fix)', mode='lines',
                             line=dict(color=SHORT, width=2, dash='dash'), hovertemplate='%{y:.2f}'))
    fig.add_trace(go.Scatter(x=fixed.index, y=fixed, name='After the fix', mode='lines',
                             line=dict(color=LONG, width=2.4), hovertemplate='%{y:.2f}'))
    fig.add_vline(x=pd.Timestamp('2016-07-05'), line=dict(color=INK2, width=1, dash='dot'))
    base_layout(fig, 320, 'DHR daily price around the Fortive spin-off (5 July 2016)', ytitle='Price ($)')
    return fig


def sector_counts(tickers):
    counts = pd.Series([config.TICKER_TO_SECTOR[t] for t in tickers]).value_counts()
    counts = counts.reindex([s for s in config.UNIVERSE if s in counts.index]).sort_values()
    fig = go.Figure(go.Bar(y=counts.index, x=counts.values, orientation='h', marker_color='#2747C9',
                           text=counts.values, textposition='outside', textfont=dict(color=INK),
                           hovertemplate='%{y}: %{x} stocks<extra></extra>', width=0.6))
    base_layout(fig, 380, f'{len(tickers)} stocks by sector', legend=False, hovermode='closest')
    fig.update_traces(marker_cornerradius=4, cliponaxis=False)
    fig.update_xaxes(showticklabels=False, range=[0, counts.max() * 1.15])
    fig.update_yaxes(showgrid=False)
    return fig


# --------------------------------------------------------------------------- costs & sensitivity
def cost_lines(sens: pd.DataFrame, col_suffix: str, title, fmt, current_cost=None):
    fig = go.Figure()
    for name, full in [('Risk-managed', 'Risk-managed WML'), ('Unscaled', 'Unscaled WML')]:
        fig.add_trace(go.Scatter(x=sens.index, y=sens[f'{name} {col_suffix}'], name=full,
                                 mode='lines+markers', line=dict(color=COLORS[full], width=2.2),
                                 marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                                 hovertemplate='%{y:' + fmt + '}'))
    base_layout(fig, 360, title, xtitle='Transaction cost per unit traded', yfmt=fmt)
    fig.update_xaxes(tickformat='.2%')
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    if current_cost is not None:
        fig.add_vline(x=current_cost, line=dict(color=INK2, width=1, dash='dot'),
                      annotation_text='current', annotation_font=dict(color=INK2, size=11))
    return fig


def turnover_chart(turn_rm: pd.Series, turn_un: pd.Series):
    fig = go.Figure()
    for s, t in [('Unscaled WML', turn_un), ('Risk-managed WML', turn_rm)]:
        fig.add_trace(go.Scatter(x=t.index, y=t, name=s, mode='lines', line_shape='hv',
                                 line=dict(color=COLORS[s], width=WIDTH[s]), hovertemplate='%{y:.2f}'))
    base_layout(fig, 320, 'Turnover paid each month (sum of |change in weights|)', ytitle='Turnover')
    fig.update_yaxes(rangemode='tozero')
    return fig


def threshold_cum(cum_dict: dict, strategy: str):
    colors = ramp(BLUE_RAMP if strategy == 'Risk-managed WML' else ORANGE_RAMP, len(cum_dict))
    fig = go.Figure()
    for (th, s), c in zip(sorted(cum_dict.items()), colors):
        fig.add_trace(go.Scatter(x=s.index, y=s, name=f'{th:.0%}', mode='lines', line=dict(color=c, width=2.2),
                                 hovertemplate='%{y:.2f}'))
    base_layout(fig, 400, f'{strategy}: growth of $1 by threshold', ytitle='Value of $1 invested')
    return fig


def sweep_lines(df: pd.DataFrame, x_label: str, metric: str, fmt: str, current=None, xfmt=None):
    fig = go.Figure()
    for s in config.STRATEGIES:
        d = df[df['Strategy'] == s]
        fig.add_trace(go.Scatter(x=d['value'], y=d[metric], name=s, mode='lines+markers',
                                 line=dict(color=COLORS[s], width=2.2),
                                 marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                                 hovertemplate='%{y:' + fmt + '}'))
    base_layout(fig, 380, f'{metric} as {x_label} changes', xtitle=x_label, yfmt=fmt)
    if xfmt:
        fig.update_xaxes(tickformat=xfmt)
    if current is not None:
        fig.add_vline(x=current, line=dict(color=INK2, width=1, dash='dot'), annotation_text='current',
                      annotation_font=dict(color=INK2, size=11))
    if metric in ('Sharpe ratio', 'Ann. average return', 'Alpha (ann.)', 'Information ratio', 'Beta'):
        fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    return fig


def sweep_heatmap(piv: pd.DataFrame, x_label, y_label, metric, fmt, xfmt=None, yfmt=None):
    diverging = metric in ('Sharpe ratio', 'Ann. average return', 'Alpha (ann.)', 'Information ratio',
                           'Beta', 'Final value')
    mid = 1.0 if metric == 'Final value' else 0.0
    z = piv.values
    kw = {}
    if diverging:
        lim = np.nanmax(np.abs(z - mid))
        kw = dict(colorscale=DIVERGING, zmid=mid, zmin=mid - lim, zmax=mid + lim)
    else:
        kw = dict(colorscale=SEQ_BLUE)
    text = [[('' if np.isnan(v) else format(v, fmt)) for v in row] for row in z]
    xl = [format(v, xfmt) if xfmt else str(v) for v in piv.columns]
    yl = [format(v, yfmt) if yfmt else str(v) for v in piv.index]
    fig = go.Figure(go.Heatmap(z=z, x=xl, y=yl, text=text, texttemplate='%{text}', textfont=dict(size=12),
                               xgap=2, ygap=2, hovertemplate=f'{x_label}: ' + '%{x}<br>' + f'{y_label}: ' +
                               '%{y}<br>' + metric + ': %{text}<extra></extra>',
                               colorbar=dict(thickness=10, outlinewidth=0), **kw))
    base_layout(fig, 90 + 46 * len(yl), f'{metric}, Risk-managed WML', xtitle=x_label, ytitle=y_label,
                legend=False, hovermode='closest')
    fig.update_xaxes(type='category')
    fig.update_yaxes(type='category', gridcolor='rgba(0,0,0,0)')
    return fig
