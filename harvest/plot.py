import base64
import calendar
import copy
import html
from datetime import datetime

import lesley
import numpy as np
import pandas as pd
import altair as alt

from harvest.data import calc_div_projection_rate, project_dividends
from harvest.chart_style import (
    CHART_AMBER,
    CHART_BLUE,
    CHART_CATEGORY_RANGE,
    CHART_GRID,
    CHART_MUTED_TEXT,
    CHART_NEGATIVE,
    CHART_NEUTRAL,
    CHART_POSITIVE,
    CHART_PRIMARY,
    CHART_PRIMARY_DARK,
    CHART_PURPLE,
    CHART_SURFACE,
    CHART_TEXT,
    MARKET_HEATMAP_RANGE,
)


# Local copy of streamlit_echarts5.JsCode. Importing streamlit_echarts5 here would declare the component
# outside a script run (server.py imports this module through harvest.share), leaving it unregistered so
# every ECharts chart 404s. The placeholder must match the one the streamlit-echarts5 frontend looks for.
class JsCode:
    def __init__(self, js_code: str):
        js_placeholder = "--x_x--0_0--"
        self.js_code = f"{js_placeholder}{js_code}{js_placeholder}"


_ALTAIR_THEME_NAME = 'harvest-professional'


def _altair_theme() -> alt.theme.ThemeConfig:
    """Return the shared visual vocabulary for every Altair chart."""
    return alt.theme.ThemeConfig({'config': {
        # Streamlit otherwise fills each chart with the page colour, which shows on white cards.
        'background': 'transparent',
        'font': 'Inter, ui-sans-serif, system-ui, sans-serif',
        'view': {'stroke': None},
        'axis': {
            'domain': False,
            'gridColor': CHART_GRID,
            'gridOpacity': 0.58,
            'gridWidth': 0.8,
            'labelColor': CHART_MUTED_TEXT,
            'labelFontSize': 11,
            'labelPadding': 7,
            'tickColor': CHART_GRID,
            'tickSize': 4,
            'titleColor': CHART_TEXT,
            'titleFontSize': 12,
            'titleFontWeight': 600,
            'titlePadding': 12,
        },
        'axisX': {'grid': False},
        'axisY': {'grid': True},
        'legend': {
            'columns': 4,
            'labelColor': CHART_MUTED_TEXT,
            'labelFontSize': 11,
            'labelLimit': 180,
            'orient': 'top',
            'padding': 0,
            'symbolSize': 90,
            'titleColor': CHART_TEXT,
            'titleFontSize': 11,
            'titleFontWeight': 600,
        },
        'header': {
            'labelColor': CHART_TEXT,
            'labelFontSize': 12,
            'titleColor': CHART_TEXT,
            'titleFontSize': 12,
        },
        'title': {
            'anchor': 'start',
            'color': CHART_TEXT,
            'fontSize': 16,
            'fontWeight': 600,
            'offset': 16,
        },
        'range': {'category': list(CHART_CATEGORY_RANGE)},
        'mark': {'color': CHART_PRIMARY},
        'bar': {'cornerRadiusEnd': 3},
        'line': {'strokeWidth': 2.25},
        'point': {'filled': True, 'size': 55},
        'area': {'opacity': 0.18},
        'arc': {'stroke': '#FFFFFF', 'strokeWidth': 2},
        'concat': {'spacing': 16},
    }})


def enable_chart_theme() -> None:
    """Enable the shared Altair theme for the current Streamlit app process."""
    if _ALTAIR_THEME_NAME not in alt.theme.names():
        alt.theme.register(_ALTAIR_THEME_NAME, enable=False)(_altair_theme)
    alt.theme.enable(_ALTAIR_THEME_NAME)


def style_calendar_chart(chart):
    """Remove analytical grid and axis lines from calendar visualizations."""
    return (
        chart
        .configure_axis(grid=False, domain=False, ticks=False)
        .configure_axisX(grid=False, domain=False, ticks=False)
        .configure_axisY(grid=False, domain=False, ticks=False)
        .configure_view(stroke=None)
    )


def style_plotly_chart(fig):
    """Apply the app chart system to a Plotly or VectorBT figure in place."""
    fig.update_layout(
        template='plotly_white',
        autosize=True,
        colorway=list(CHART_CATEGORY_RANGE),
        font={
            'color': CHART_TEXT,
            'family': 'Inter, ui-sans-serif, system-ui, sans-serif',
            'size': 12,
        },
        hoverlabel={
            'bgcolor': '#0F172A',
            'bordercolor': '#0F172A',
            'font': {'color': '#F8FAFC', 'size': 12},
        },
        margin={'l': 36, 'r': 24, 't': 56, 'b': 40},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        title={'font': {'color': CHART_TEXT, 'size': 17}, 'x': 0.01, 'xanchor': 'left'},
        legend={
            'bgcolor': 'rgba(0,0,0,0)',
            'font': {'color': CHART_MUTED_TEXT, 'size': 11},
            'orientation': 'h',
            'x': 0,
            'xanchor': 'left',
            'y': 1.02,
            'yanchor': 'bottom',
        },
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=CHART_GRID,
        tickcolor=CHART_GRID,
        tickfont={'color': CHART_MUTED_TEXT},
        title={'font': {'color': CHART_TEXT}},
        zeroline=False,
    )
    fig.update_yaxes(
        gridcolor=CHART_GRID,
        gridwidth=0.8,
        linecolor=CHART_GRID,
        tickcolor=CHART_GRID,
        tickfont={'color': CHART_MUTED_TEXT},
        title={'font': {'color': CHART_TEXT}},
        zerolinecolor=CHART_GRID,
    )
    for trace in fig.data:
        if getattr(trace, 'type', None) == 'candlestick':
            trace.update(
                increasing={'line': {'color': CHART_POSITIVE}, 'fillcolor': CHART_POSITIVE},
                decreasing={'line': {'color': CHART_NEGATIVE}, 'fillcolor': CHART_NEGATIVE},
            )
    return fig


def style_echarts(option: dict, *, copy_option: bool = True) -> dict:
    """Apply shared ECharts typography and chrome, copying by default."""
    styled = copy.deepcopy(option) if copy_option else option
    targets = [styled]
    if isinstance(styled.get('baseOption'), dict):
        targets.append(styled['baseOption'])

    for target in targets:
        target.setdefault('backgroundColor', 'transparent')
        target.setdefault('animationDuration', 180)
        target.setdefault('animationDurationUpdate', 180)

        aria = target.setdefault('aria', {})
        aria.setdefault('enabled', True)

        text_style = target.setdefault('textStyle', {})
        text_style.setdefault('color', CHART_TEXT)
        text_style.setdefault('fontFamily', 'Inter, ui-sans-serif, system-ui, sans-serif')
        text_style.setdefault('fontSize', 12)

        title = target.get('title')
        if isinstance(title, dict):
            title_style = title.setdefault('textStyle', {})
            title_style.setdefault('color', CHART_TEXT)
            title_style.setdefault('fontSize', 16)
            title_style.setdefault('fontWeight', 600)

        legend = target.get('legend')
        if isinstance(legend, dict):
            legend_text = legend.setdefault('textStyle', {})
            legend_text.setdefault('color', CHART_MUTED_TEXT)
            legend_text.setdefault('fontSize', 11)

        tooltip = target.setdefault('tooltip', {})
        if isinstance(tooltip, dict):
            tooltip.setdefault('backgroundColor', '#0F172A')
            tooltip.setdefault('borderColor', '#0F172A')
            tooltip.setdefault('borderWidth', 0)
            tooltip.setdefault('padding', [9, 11])
            tooltip.setdefault('textStyle', {'color': '#F8FAFC', 'fontSize': 12})
            tooltip.setdefault(
                'extraCssText',
                'border-radius:8px;box-shadow:0 4px 8px rgba(15,23,42,.18);',
            )
    return styled


def format_currency():
    return  "datum.value >= 1000000000000 ? format(datum.value/1000000000000, ',.0f') + ' T' : " +\
            "datum.value <= -1000000000000 ? '-' + format(-datum.value/1000000000000, ',.0f') + ' T' : " +\
            "datum.value >= 1000000000 ? format(datum.value/1000000000, ',.0f') + ' B' : " +\
            "datum.value <= -1000000000 ? '-' + format(-datum.value/1000000000, ',.0f') + ' B' : " +\
            "datum.value >= 0 ? format(datum.value/1000000, ',.0f') + ' M' : " +\
            "'-' + format(-datum.value/1000000, ',.0f') + ' M'"


def format_tooltip_currency(val, currency):
        
        is_negative = val < 0
        abs_val = abs(val)
        
        if abs_val >= 1_000_000_000_000:
            formatted = f"{abs_val/1_000_000_000_000:.2f} T {currency.upper()}"
        elif abs_val >= 1_000_000_000:
            formatted = f"{abs_val/1_000_000_000:.2f} B {currency.upper()}"
        elif abs_val >= 1_000_000:
            formatted = f"{abs_val/1_000_000:.2f} M {currency.upper()}"
        else:
            formatted = f"{abs_val/1_000:.2f} K {currency.upper()}"
        
        return f"-{formatted}" if is_negative else formatted

def format_tooltip_currency_expr(currency):
    return  "datum.value >= 1000000000000 ? format(datum.value/1000000000000, ',.2f') + ' T " + currency.upper() + "' : " +\
            "datum.value <= -1000000000000 ? '-' + format(-datum.value/1000000000000, ',.2f') + ' T " + currency.upper() + "' : " +\
            "datum.value >= 1000000000 ? format(datum.value/1000000000, ',.2f') + ' B " + currency.upper() + "' : " +\
            "datum.value <= -1000000000 ? '-' + format(-datum.value/1000000000, ',.2f') + ' B " + currency.upper() + "' : " +\
            "datum.value >= 1000000 ? format(datum.value/1000000, ',.2f') + ' M " + currency.upper() + "' : " +\
            "datum.value <= -1000000 ? '-' + format(-datum.value/1000000, ',.2f') + ' M " + currency.upper() + "' : " +\
            "datum.value >= 0 ? format(datum.value/1000, ',.2f') + ' K " + currency.upper() + "' : " +\
            "'-' + format(-datum.value/1000, ',.2f') + ' K " + currency.upper() + "'"


def plot_fin_chart(fin_df, currency='idr'):

    fin_df = fin_df.groupby('calendarYear').sum().reset_index()
    fin_df['netProfitMargin'] = fin_df['netIncome'] / fin_df['revenue']
    combined_chart = alt.Chart(fin_df[['calendarYear', 'revenue', 'netIncome']]).transform_fold(
        ['revenue', 'netIncome']
    ).transform_calculate(
        value_fmt=format_tooltip_currency_expr(currency)
    ).mark_bar().encode(
        x='calendarYear:N',
        y=alt.Y('value:Q', axis=alt.Axis(
            labelExpr=format_currency()
        )),
        color='key:N',
        xOffset='key:N',
        tooltip=['calendarYear', alt.Tooltip('value_fmt:N', title='value')]
    )
    margin_chart = alt.Chart(fin_df).mark_line(point=True).encode(
        x='calendarYear:N',
        y=alt.Y('netProfitMargin:Q', axis=alt.Axis(format='%')),
        tooltip=['calendarYear', alt.Tooltip('netProfitMargin:Q', format='.2%')]
    )
    return (combined_chart+margin_chart).resolve_scale(y='independent')


def plot_fin_chart_enhanced(fin_df, currency='idr', height=320):
    """
    Polished annual financial chart:
      - Grouped bars: Revenue (blue) + Net Income (teal), side-by-side, shared y scale
      - Overlay line: Net Profit Margin % on an independent right axis
    """
    df = fin_df.groupby('calendarYear').agg(
        revenue=('revenue', 'sum'),
        netIncome=('netIncome', 'sum'),
    ).reset_index()
    df['netProfitMargin'] = (df['netIncome'] / df['revenue'] * 100).round(2)
    df['year_str']        = df['calendarYear'].astype(str)

    # ── Grouped bars (shared y scale, no overlap) ────────────────────────── #
    bars = alt.Chart(df).transform_fold(
        ['revenue', 'netIncome'],
        as_=['metric', 'value'],
    ).transform_calculate(
        value_fmt=format_tooltip_currency_expr(currency)
    ).mark_bar(
        cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
    ).encode(
        x=alt.X('year_str:O', title='', axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('metric:N'),
        y=alt.Y('value:Q', title='Value', axis=alt.Axis(labelExpr=format_currency())),
        color=alt.Color('metric:N', scale=alt.Scale(
            domain=['revenue', 'netIncome'],
            range=[CHART_BLUE, CHART_PRIMARY],
        ), legend=alt.Legend(
            title='',
            labelExpr="datum.label === 'revenue' ? 'Revenue' : 'Net Income'",
        )),
        tooltip=[
            alt.Tooltip('year_str:O',  title='Year'),
            alt.Tooltip('metric:N',    title='Metric'),
            alt.Tooltip('value_fmt:N', title='Value'),
        ]
    )

    # ── Net profit margin overlay line (independent right axis) ──────────── #
    margin_line = alt.Chart(df).mark_line(
        point=alt.OverlayMarkDef(filled=True, size=60),
        color=CHART_AMBER,
        strokeWidth=2.5,
    ).encode(
        x=alt.X('year_str:O'),
        y=alt.Y('netProfitMargin:Q', title='Net Profit Margin (%)',
                axis=alt.Axis(format='.0f', titleColor=CHART_AMBER, labelColor=CHART_AMBER)),
        tooltip=[
            alt.Tooltip('year_str:O',        title='Year'),
            alt.Tooltip('netProfitMargin:Q', title='Net Margin %', format='.1f'),
        ]
    )

    return (
        alt.layer(bars, margin_line)
        .resolve_scale(y='independent')
        .properties(height=height)
    )



def plot_profit_margin_trend(fin_df, currency='idr', height=220):
    """
    Rolling 4-quarter (TTM) net profit margin trend line with coloured area.
    Useful for spotting structural margin expansion or compression.
    """
    df = fin_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    rolling = df[['date', 'revenue', 'netIncome']].rolling(window=4, on='date').sum()
    rolling['date']             = df['date'].values
    rolling['netProfitMargin']  = (rolling['netIncome'] / rolling['revenue'] * 100).clip(-50, 100)
    rolling = rolling.dropna(subset=['netProfitMargin'])

    # Zero reference line
    zero_line = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(
        strokeDash=[4, 3], color=CHART_NEUTRAL, strokeWidth=1
    ).encode(y='y:Q')

    # Median reference
    med = float(rolling['netProfitMargin'].median())
    med_line = alt.Chart(pd.DataFrame({'y': [med]})).mark_rule(
        strokeDash=[5, 3], color=CHART_AMBER, strokeWidth=1.5, opacity=0.8
    ).encode(y='y:Q')

    # Area fill — green above 0, red below
    area = alt.Chart(rolling).mark_area(
        interpolate='monotone',
        opacity=0.25,
        color=CHART_PRIMARY,
    ).encode(
        x=alt.X('date:T', title=''),
        y=alt.Y('netProfitMargin:Q', title='TTM Net Margin (%)', scale=alt.Scale(zero=False)),
    )

    line = alt.Chart(rolling).mark_line(
        interpolate='monotone',
        color=CHART_PRIMARY,
        strokeWidth=2.5,
    ).encode(
        x=alt.X('date:T'),
        y=alt.Y('netProfitMargin:Q', scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('date:T',              title='Date'),
            alt.Tooltip('netProfitMargin:Q',   title='TTM Net Margin %', format='.1f'),
        ]
    )

    return alt.layer(area, zero_line, med_line, line).properties(height=height)


def plot_quarterly_breakdown(fin_df, metric='netIncome', currency='idr', height=280):
    """
    Clean quarterly bar chart for a single financial metric.
    Each bar is coloured by QoQ growth (green = improvement, red = decline).
    A thin YoY comparison line is overlaid to show structural trends.
    """
    df = fin_df.copy()
    df = df.sort_values('date', ascending=True).reset_index(drop=True)
    df['period_label'] = df['calendarYear'].astype(str) + ' ' + df['period']
    df['value_fmt']    = df[metric].apply(lambda x: format_tooltip_currency(x, currency))
    df['qoq_growth']   = df[metric].pct_change() * 100
    df['yoy_val']      = df[metric].shift(4)   # same quarter last year

    label_map = {'revenue': 'Revenue', 'netIncome': 'Net Income'}
    title = label_map.get(metric, metric)

    bars = alt.Chart(df).mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        x=alt.X('calendarYear:O', title='Year', axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset('period:O', sort=['Q1', 'Q2', 'Q3', 'Q4']),
        y=alt.Y(f'{metric}:Q', title=title, axis=alt.Axis(labelExpr=format_currency())),
        color=alt.Color('period:N', title='Quarter'),
        tooltip=[
            alt.Tooltip('calendarYear:O', title='Year'),
            alt.Tooltip('period:O',        title='Quarter'),
            alt.Tooltip('value_fmt:N',    title=title),
            alt.Tooltip('qoq_growth:Q',   title='QoQ Growth %', format='.1f'),
        ]
    )

    return bars.properties(height=height)


def plot_financial(fin_df, period='quarter', metric='netIncome', currency='idr'):
    
    if period == 'quarter':
        return plot_quarter_income(fin_df, metric, currency)
    else:
        return plot_yearly_income(fin_df, metric, currency)

def plot_yearly_income(fin_df, metric, currency='idr'):

    fin_df = fin_df.groupby('calendarYear').sum().reset_index()
    fin_df['value'] = fin_df[metric].apply(lambda x: format_tooltip_currency(x, currency))
    fin_df['growth'] = fin_df[metric].pct_change() * 100

    chart = alt.Chart(fin_df).mark_bar(
        cornerRadiusTopLeft=3,
        cornerRadiusTopRight=3
    ).encode(
        x=alt.X('calendarYear'),
        y=alt.Y(f'{metric}:Q', axis=alt.Axis(
            labelExpr=format_currency()
        )),
        color=alt.condition(
            alt.datum['growth'] < 0,
            alt.value(CHART_NEGATIVE),
            alt.value(CHART_POSITIVE),
        ),
        tooltip=['calendarYear', 'value', alt.Tooltip('growth', format='.2f')]
    ).properties(
        height=300
    )
    return chart


def plot_quarter_income(fin_df, metric, currency='idr'):
    
    fin_df['value'] = fin_df[metric].apply(lambda x: format_tooltip_currency(x, currency))

    chart = alt.Chart(fin_df).mark_bar().encode(
        x=alt.X('period'),
        y=alt.Y(metric, axis=alt.Axis(
            labelExpr=format_currency()
        )),
        color='period',
        column='calendarYear',
        tooltip='value'
    ).properties(
        height=300
    )

    return chart


# MA palette: window → (line colour, dash pattern)
_MA_STYLES = {
    20:  (CHART_AMBER, []),
    50:  (CHART_BLUE, []),
    200: (CHART_PURPLE, [4, 3]),
}


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder-smoothed RSI."""
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs  = avg_gain / avg_loss.replace(0, float('nan'))
    return 100 - 100 / (1 + rs)


# Streamlit stretches each panel of a stacked chart to the container's width and Vega then adds the
# y-axis to the left of it, so the chart overflows its card by the axis's width. Every y-axis of the
# candlestick chart gets this fixed label extent (which also lines the panels up), and the page
# narrows the chart's box by CANDLESTICK_AXIS_GUTTER: the extent plus the 12px title padding and
# the rotated 12px title.
CANDLESTICK_AXIS_EXTENT = 52
CANDLESTICK_AXIS_GUTTER = CANDLESTICK_AXIS_EXTENT + 28


def _candlestick_y_axis(**kwargs) -> alt.Axis:
    return alt.Axis(minExtent=CANDLESTICK_AXIS_EXTENT, maxExtent=CANDLESTICK_AXIS_EXTENT, **kwargs)


def plot_candlestick(
    price_df,
    width: int = 1000,
    height: int = 300,
    ma_windows: list | None = None,   # e.g. [20, 50, 200]
    show_rsi: bool = False,
    initial_range_days: int | None = 365,
):
    """
    Interactive candlestick chart with optional MA overlays and RSI panel.

    Parameters
    ----------
    price_df   : DataFrame with columns [date, open, high, low, close, volume]
    ma_windows : list of integers – moving-average windows to overlay (e.g. [20, 50, 200])
    show_rsi   : bool – append an RSI(14) panel below the volume bar
    initial_range_days : days selected in the volume navigator; None selects all data
    """
    df = price_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    # ── Compute MAs & RSI on the full series so brush filtering shows correct lines ── #
    if ma_windows:
        for w in ma_windows:
            df[f'ma{w}'] = df['close'].rolling(w, min_periods=max(1, w // 2)).mean()

    if show_rsi:
        df['rsi'] = _compute_rsi(df['close'])

    open_close_color = alt.condition(
        'datum.open <= datum.close',
        alt.value(CHART_POSITIVE),
        alt.value(CHART_NEGATIVE),
    )

    latest_date = df['date'].max()
    earliest_date = df['date'].min()
    if initial_range_days is None:
        selection_start = earliest_date
    else:
        selection_start = max(
            latest_date - pd.DateOffset(days=initial_range_days),
            earliest_date,
        )
    x_init = [
        selection_start.value // 1_000_000,
        latest_date.value // 1_000_000,
    ]
    interval = alt.selection_interval(encodings=['x'], value={'x': x_init})

    # ── Candlestick layers ──────────────────────────────────────────────── #
    base = alt.Chart(df).encode(
        alt.X('date:T', title='', scale=alt.Scale(domain=interval)),
        color=open_close_color,
    )

    rule = base.mark_rule().encode(
        alt.Y('low:Q',  title='Price', scale=alt.Scale(zero=False), axis=_candlestick_y_axis()),
        alt.Y2('high:Q'),
        tooltip=[
            alt.Tooltip('date:T',  title='Date'),
            alt.Tooltip('open:Q',  title='Open',  format=',.2f'),
            alt.Tooltip('high:Q',  title='High',  format=',.2f'),
            alt.Tooltip('low:Q',   title='Low',   format=',.2f'),
            alt.Tooltip('close:Q', title='Close', format=',.2f'),
        ],
    )

    bar = base.mark_bar().encode(
        alt.Y('open:Q',  scale=alt.Scale(zero=False, padding=10)),
        alt.Y2('close:Q'),
    )

    layers = [rule, bar]

    # ── Moving-average overlays ─────────────────────────────────────────── #
    for w in (ma_windows or []):
        style = _MA_STYLES.get(w, (CHART_NEUTRAL, []))
        col, dash = style
        ma_line = alt.Chart(df).mark_line(
            color=col,
            strokeWidth=1.5,
            strokeDash=dash,
            opacity=0.85,
        ).encode(
            x=alt.X('date:T', scale=alt.Scale(domain=interval)),
            y=alt.Y(f'ma{w}:Q', scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip('date:T',       title='Date'),
                alt.Tooltip(f'ma{w}:Q',     title=f'MA{w}', format=',.2f'),
            ],
        ).transform_filter(interval)
        layers.append(ma_line)

    candlestick = alt.layer(*layers).properties(width=width, height=height).transform_filter(interval)

    # ── Volume navigator bar ────────────────────────────────────────────── #
    volume_bar = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X('date:T'),
            y=alt.Y('volume:Q', title='Volume', axis=_candlestick_y_axis(labelFontSize=9, format='~s')),
            color=alt.condition(interval, alt.value(CHART_BLUE), alt.value(CHART_GRID)),
            tooltip=[
                alt.Tooltip('date:T',   title='Date'),
                alt.Tooltip('volume:Q', title='Volume', format=',.0f'),
            ],
        )
        .add_params(interval)
        .properties(width=width, height=50)
    )

    chart = candlestick & volume_bar

    # ── Optional RSI panel ──────────────────────────────────────────────── #
    if show_rsi:
        # Overbought / oversold reference bands
        ob_band = alt.Chart(pd.DataFrame({'y1': [70], 'y2': [100]})).mark_rect(
            color=CHART_NEGATIVE, opacity=0.08
        ).encode(y='y1:Q', y2='y2:Q')
        os_band = alt.Chart(pd.DataFrame({'y1': [0], 'y2': [30]})).mark_rect(
            color=CHART_POSITIVE, opacity=0.08
        ).encode(y='y1:Q', y2='y2:Q')
        ob_rule = alt.Chart(pd.DataFrame({'y': [70]})).mark_rule(
            strokeDash=[4, 3], color=CHART_NEGATIVE, strokeWidth=1, opacity=0.7
        ).encode(y='y:Q')
        os_rule = alt.Chart(pd.DataFrame({'y': [30]})).mark_rule(
            strokeDash=[4, 3], color=CHART_POSITIVE, strokeWidth=1, opacity=0.7
        ).encode(y='y:Q')
        mid_rule = alt.Chart(pd.DataFrame({'y': [50]})).mark_rule(
            strokeDash=[2, 4], color=CHART_NEUTRAL, strokeWidth=1, opacity=0.5
        ).encode(y='y:Q')

        rsi_line = (
            alt.Chart(df)
            .mark_line(color=CHART_PURPLE, strokeWidth=2)
            .encode(
                x=alt.X('date:T', scale=alt.Scale(domain=interval)),
                y=alt.Y('rsi:Q', title='RSI(14)', scale=alt.Scale(domain=[0, 100]), axis=_candlestick_y_axis()),
                tooltip=[
                    alt.Tooltip('date:T', title='Date'),
                    alt.Tooltip('rsi:Q',  title='RSI',  format='.1f'),
                ],
            )
            .transform_filter(interval)
        )

        rsi_panel = (
            alt.layer(ob_band, os_band, ob_rule, os_rule, mid_rule, rsi_line)
            .properties(width=width, height=90, title='')
        )
        chart = chart & rsi_panel

    return chart


def _clear(hex_color):
    """The same colour, fully transparent, so an area fill fades into whatever card it sits on."""
    value = str(hex_color)
    return value + '00' if value.startswith('#') and len(value) == 7 else 'rgba(255, 255, 255, 0)'


def plot_pe_distribution(df, pe, axis_label=None, height=300):
    valid = df['pe'].replace([float('inf'), -float('inf')], float('nan')).dropna() if 'pe' in df.columns else pd.Series()
    if valid.empty:
        return alt.Chart(pd.DataFrame({'x': [0], 'y': [0]})).mark_text(text="No valid historical multiple values available").properties(height=200)

    kde = alt.Chart(df).transform_density('pe', as_=['PE', 'DENSITY'])
    pes_dist = kde.mark_area(
        line={'color': CHART_PRIMARY_DARK},
        color=alt.Gradient(
            gradient='linear',
            stops=[alt.GradientStop(color=_clear(CHART_PRIMARY), offset=0),
                alt.GradientStop(color=CHART_PRIMARY, offset=1)],
            x1=1,
            x2=1,
            y1=1,
            y2=0
        ),
    ).encode(
        x=alt.X('PE:Q', title=axis_label),
        y=alt.Y('DENSITY:Q', title='', axis=alt.Axis(tickSize=0, domain=False, labelAngle=0, labelFontSize=0)),
        tooltip=(
            alt.Tooltip('PE:Q', format='.2f', title=axis_label),
        )
    )

    if pd.isna(pe) or (isinstance(pe, float) and np.isnan(pe)):
        return pes_dist.properties(height=height)

    x_zero = kde.mark_rule().encode(
        x=alt.datum(pe),
        color=alt.value(CHART_NEGATIVE),
        size=alt.value(2),
        tooltip=alt.Tooltip(format='.2f', title='Current val')
    )
   
    return (pes_dist + x_zero).properties(height=height)


def plot_pe_timeseries(pe_df, axis_label=None, height=300):

    # Compute median & band reference lines
    valid = pe_df['pe'].replace([float('inf'), -float('inf')], float('nan')).dropna() if 'pe' in pe_df.columns else pd.Series()
    if valid.empty:
        return alt.Chart(pd.DataFrame({'x': [0], 'y': [0]})).mark_text(text="No valid historical multiple values available").properties(height=300)

    median_pe = valid.median()
    p10 = valid.quantile(0.10)
    p90 = valid.quantile(0.90)

    base = alt.Chart(pe_df)

    # Shaded overvalued / undervalued regions
    p90_rule = alt.Chart(pd.DataFrame({'y': [p90]})).mark_rule(
        strokeDash=[4, 3], color=CHART_NEGATIVE, strokeWidth=1, opacity=0.7
    ).encode(y='y:Q')
    p10_rule = alt.Chart(pd.DataFrame({'y': [p10]})).mark_rule(
        strokeDash=[4, 3], color=CHART_POSITIVE, strokeWidth=1, opacity=0.7
    ).encode(y='y:Q')
    med_rule = alt.Chart(pd.DataFrame({'y': [median_pe]})).mark_rule(
        color=CHART_AMBER, strokeWidth=1.5, opacity=0.9
    ).encode(y='y:Q')

    line = base.mark_line(color=CHART_BLUE, strokeWidth=2).encode(
        x='date:T',
        y=alt.Y('pe', title=axis_label).scale(zero=False),
        tooltip=(
            alt.Tooltip('date:T', title='Date'),
            alt.Tooltip('pe:Q', format='.2f', title=axis_label)
        )
    )
    return (line + med_rule + p10_rule + p90_rule).properties(height=height)


def plot_price_vs_fair_value(pe_df, ratio_label='P/E'):
    """
    Overlay actual price with median-multiple-implied fair value and a 10th–90th
    percentile confidence band.  Areas where price < fair value are "cheap zones".

    Parameters
    ----------
    pe_df : DataFrame with columns ['date', 'close', 'pe'] plus the per-share metric column.
    ratio_label : str  – axis / tooltip label ('P/E' or 'P/S').
    """
    df = pe_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    valid_pe = df['pe'].replace([float('inf'), -float('inf')], float('nan')).dropna()
    if len(valid_pe) < 4:
        return None

    median_pe = float(valid_pe.median())
    p10_pe    = float(valid_pe.quantile(0.10))
    p90_pe    = float(valid_pe.quantile(0.90))

    # Detect per-share metric column (everything except date, close, pe)
    metric_col = [c for c in df.columns if c not in ('date', 'close', 'pe')]
    if not metric_col:
        return None
    metric_col = metric_col[0]

    df = df.dropna(subset=[metric_col])
    df['fair_value_median'] = median_pe * df[metric_col]
    df['fair_value_p10']    = p10_pe    * df[metric_col]
    df['fair_value_p90']    = p90_pe    * df[metric_col]

    base = alt.Chart(df)

    # Confidence band (p10–p90 multiple applied to current metric)
    band = base.mark_area(opacity=0.15, color=CHART_AMBER).encode(
        x=alt.X('date:T', title=''),
        y=alt.Y('fair_value_p10:Q', title='Price', scale=alt.Scale(zero=False)),
        y2=alt.Y2('fair_value_p90:Q'),
        tooltip=[
            alt.Tooltip('date:T', title='Date'),
            alt.Tooltip('fair_value_p10:Q', format=',.0f', title=f'Fair Value ({ratio_label}=p10)'),
            alt.Tooltip('fair_value_p90:Q', format=',.0f', title=f'Fair Value ({ratio_label}=p90)'),
        ]
    )

    # Median fair-value line
    fair_line = base.mark_line(strokeDash=[4, 3], color=CHART_AMBER, strokeWidth=2).encode(
        x='date:T',
        y=alt.Y('fair_value_median:Q', scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('date:T', title='Date'),
            alt.Tooltip('fair_value_median:Q', format=',.0f', title='Fair Value (median)'),
        ]
    )

    # Actual price line
    price_line = base.mark_line(color=CHART_BLUE, strokeWidth=2.5).encode(
        x='date:T',
        y=alt.Y('close:Q', scale=alt.Scale(zero=False)),
        tooltip=[
            alt.Tooltip('date:T', title='Date'),
            alt.Tooltip('close:Q', format=',.0f', title='Actual Price'),
        ]
    )

    return (band + fair_line + price_line).resolve_scale(y='shared').properties(height=260)


def plot_dividend_history(div_df, extrapolote=False, n_future_years=0, last_val=0, inc_val=0, eps_df=None, height=450):

    # aggregate to yearly basis for stock that paid interim during the year
    dividend_year_df = div_df.copy()
    dividend_year_df['year'] = div_df['date'].apply(lambda x: int(x.split('-')[0]))
    yearly = dividend_year_df.groupby('year')['adjDividend'].sum().to_frame().reset_index()

    # fill in the blank for the year when they do not pay dividend
    start_year = yearly.loc[0, 'year']
    end_year = max(yearly.loc[len(yearly)-1, 'year'], datetime.today().year-1)

    years = list(range(start_year, end_year + 1))
    df_temp = pd.DataFrame({'year': years, 'value': [0]*len(years)})
    df_train = pd.merge(df_temp, yearly, on='year', how='left')
    df_train = df_train.fillna(0)
    
    # plot the dividend green if it is increased from last year, and red if it is decreased.
    # The current year is still accumulating payments, so it is shown neutral instead of as a cut.
    df_train['inc'] = df_train['adjDividend'].shift(1) - df_train['adjDividend']
    df_train['status'] = np.where(df_train['inc'] > 0, 'Cut', 'Raised or held')
    df_train.loc[df_train['year'] == datetime.today().year, 'status'] = 'Year to date'
    div_bar = alt.Chart(df_train).mark_bar(
        cornerRadiusTopLeft=5,
        cornerRadiusTopRight=5
    ).encode(
        alt.X('year:N'),
        alt.Y('adjDividend'),
        color=alt.Color(
            'status:N',
            scale=alt.Scale(
                domain=['Raised or held', 'Cut', 'Year to date'],
                range=[CHART_POSITIVE, CHART_NEGATIVE, CHART_NEUTRAL],
            ),
            legend=None,
        ),
        tooltip=['year', alt.Tooltip('adjDividend', format='.2f'), alt.Tooltip('status:N', title='Status')]
    ).properties(
        height=height,
        width=600
    )

    if extrapolote:
        ext_years = list(range(end_year+1, end_year+1+n_future_years))
        ext_values = project_dividends(last_val, inc_val, n_future_years)

        if calc_div_projection_rate(last_val, inc_val) >= 0:
            ext_color = alt.value(CHART_POSITIVE)
        else:
            ext_color = alt.value(CHART_NEGATIVE)
        ext_df = pd.DataFrame({'year': ext_years, 'adjDividend': ext_values})
        div_bar2 = alt.Chart(ext_df).mark_bar(
            cornerRadiusTopLeft=5, 
            cornerRadiusTopRight=5
        ).encode(
            alt.X('year:N'),
            alt.Y('adjDividend:Q'),
            tooltip=['year', alt.Tooltip('adjDividend', format='.2f')],
            opacity=alt.value(0.4), 
            color=ext_color
        ).properties(
            height=height,
            width=600
        )

        div_bar = div_bar + div_bar2

    return div_bar


def plot_labels(price_df, label_df):
    
    price_chart = alt.Chart(price_df).mark_line().encode(
        x='date:T',
        y=alt.Y('close').scale(zero=False)
    )

    buy_chart = alt.Chart(label_df).mark_rule().encode(
        x='date:T',
        color=alt.value('green')
    )
    sell_chart = alt.Chart(label_df).mark_rule().encode(
        x='sell_date:T',
        color=alt.value('red')
    )

    return (price_chart + buy_chart + sell_chart).properties(
        height=450,
        width=1000
    ).interactive()


def plot_rsi(rsi_df):

    chart = alt.Chart(rsi_df).mark_line().encode(
        x='date:T',
        y='rsi'
    ).properties(
        height=100,
        width=1000
    ).interactive()

    return chart


def plot_bbands(bband_df):
    
    cols = ('BBL', 'BBM', 'BBU')
    bband_cols = [x for x in bband_df.columns.values.tolist() if x.startswith(cols)]

    m = bband_df[['date']+bband_cols].melt('date')
    c = alt.Chart(m).mark_line().encode(
        x='date:T',
        y='value',
        color='variable'
    ).properties(
        height=450,
        width=1000
    ).interactive()

    return c


def plot_supertrend(st_df):

    cols = ('SUPERTl', 'SUPERTs')
    bband_cols = [x for x in st_df.columns.values.tolist() if x.startswith(cols)]

    m = st_df[['date']+bband_cols].melt('date')
    c = alt.Chart(m).mark_line().encode(
        x='date:T',
        y='value',
        color=alt.Color('variable').scale(range=('green', 'red'))
    ).properties(
        height=450,
        width=1000
    ).interactive()

    return c


CALENDAR_DATE_COLOR = '#000000'
CALENDAR_CLOSED_COLOR = '#ED2939'


def month_plot(dates, values, labels=None, month=1, closed_dates=None, show_date=True, width=250, height=None,
               date_font_size=None, **kwargs):
    """lesley.month_plot whose date numbers are red on weekends and on closed_dates (e.g. exchange holidays).

    closed_dates is a list of dates, or a {date: name} dict whose names show as a tooltip on those days.
    The date layer mirrors lesley 0.4.0's grid: a fixed 7x6 cell grid with square cells of
    min(width / 7, height / 6), so width and height are upper bounds, not the drawn size.
    date_font_size overrides the date numbers' size, which otherwise shrinks with the width.
    """
    chart = lesley.month_plot(dates, values, labels=labels, month=month, width=width, height=height,
                              show_date=False, **kwargs)
    if not show_date:
        return chart

    if closed_dates is None:
        closed_dates = {}
    elif not isinstance(closed_dates, dict):
        closed_dates = dict.fromkeys(closed_dates, '')
    holiday_names = {pd.Timestamp(d).normalize(): name for d, name in closed_dates.items()}

    df = lesley.prep_data(dates, values, labels)
    df_month = df[df['months'] == calendar.month_name[month]].reset_index(drop=True)
    df_month['day'] = df_month['dates'].dt.day
    df_month['holiday'] = df_month['dates'].map(holiday_names)
    is_holiday = df_month['dates'].isin(holiday_names.keys())
    df_month['is_closed'] = (df_month['dates'].dt.weekday >= 5) | is_holiday

    # White numbers on cells whose (interpolated) color is too dark for black text
    df_month['on_dark'] = False
    if kwargs.get('domain') is not None:
        domain = list(kwargs['domain'])
        colors = lesley.color_palette(kwargs.get('cmap', 'YlGn'), len(domain), color_range=kwargs.get('color_range'))
        has_value = ~df_month['is_closed'] & (df_month['values'] > 0)
        if has_value.any():
            df_month.loc[has_value, 'on_dark'] = [
                readable_text_color(_scale_color(v, domain, colors)) == '#FFFFFF'
                for v in df_month.loc[has_value, 'values']
            ]

    # Same scales and sizes as lesley's own layers so the numbers sit in its cells
    days = list(calendar.day_abbr)
    weeks = df_month['weeks'].drop_duplicates().tolist()
    while len(weeks) < 6:
        weeks.append(f'_lesley_empty_week_{len(weeks)}')
    cell_size = min(width / len(days), (height or int(width * 0.8)) / len(weeks))
    font_size = date_font_size or min(width / 20, cell_size * 0.6)

    x = alt.X('days:N', sort=days, scale=alt.Scale(domain=days, paddingInner=0.1, paddingOuter=0.05))
    y = alt.Y('weeks:N', scale=alt.Scale(domain=weeks, paddingInner=0.1, paddingOuter=0.05))
    # Literal values only: a color field here would join the heatmap's yield color scale, which is
    # shared across the months of the 4x3 grid and cannot merge with an identity scale
    color = {
        'condition': [
            {'test': 'datum.is_closed', 'value': CALENDAR_CLOSED_COLOR},
            {'test': 'datum.on_dark', 'value': '#FFFFFF'},
        ],
        'value': CALENDAR_DATE_COLOR,
    }

    label = alt.Chart(df_month[~is_holiday]).mark_text(baseline='middle', fontSize=font_size).encode(
        x, y, alt.Text('day:N'), color=color, tooltip=alt.value(None),
    )
    layers = [chart, label]

    named = df_month[is_holiday & (df_month['holiday'] != '')]
    if not named.empty:
        tooltip = alt.Tooltip('holiday:N', title=' ')
        # Invisible target filling the cell so the whole holiday cell shows its name, not only the number
        hover_area = alt.Chart(named).mark_rect(opacity=0.001).encode(x, y, tooltip=tooltip)
        layers.append(hover_area)
    holiday_label = alt.Chart(df_month[is_holiday]).mark_text(baseline='middle', fontSize=font_size).encode(
        x, y, alt.Text('day:N'), color=color,
        tooltip=alt.Tooltip('holiday:N', title=' ') if not named.empty else alt.value(None),
    )
    layers.append(holiday_label)
    return alt.layer(*layers)


# Saturated greens from a light shade that still stands out on the white calendar card (and the
# #EFF1EF page background) to the brand's dark green; Matplotlib's 'Greens' starts near white and vanished
DIVIDEND_CALENDAR_COLORS = ['#B5E0A8', '#8ED288', '#5FBB6A', '#3C9F55', '#2A8547', '#1E6B3A', '#14532D']


def _relative_luminance(hex_color):
    channels = [int(hex_color.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _scale_color(value, domain, colors):
    """Hex color a piecewise-linear color scale gives value (clamped to the domain), interpolated in RGB."""
    if value <= domain[0]:
        return colors[0]
    if value >= domain[-1]:
        return colors[-1]
    i = int(np.searchsorted(domain, value)) - 1
    t = (value - domain[i]) / (domain[i + 1] - domain[i])
    lo, hi = ([int(c.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4)] for c in (colors[i], colors[i + 1]))
    return '#' + ''.join(f'{round(a + (b - a) * t):02x}' for a, b in zip(lo, hi))


def readable_text_color(hex_color):
    """Black or white, whichever contrasts more with the given background."""
    lum = _relative_luminance(hex_color)
    return '#000000' if (lum + 0.05) / 0.05 >= 1.05 / (lum + 0.05) else '#FFFFFF'


def dividend_calendar_domain(sl='JKSE'):
    """Yield (%) breakpoints for the calendar color scale, one per color.

    A calendar cell shows the highest yield on that date, so the breakpoints follow the spread of
    per-day highest yields in each market (2024 data, roughly the 10th to 95th percentile):
    JKSE about 2% to 13%, S&P 500 (quarterly payouts, many per day) about 0.4% to 1.8%.
    """
    if sl == 'JKSE':
        return [1, 2, 3, 4, 6, 8, 12]
    return [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]


def _color_values(div_df, sl):
    """Yields clamped to the color breakpoints. The heatmap scale extrapolates past its ends, so
    without this a 0.3% yield fades toward white and a 60% yield turns black; tooltips keep the real yield."""
    domain = dividend_calendar_domain(sl)
    return div_df['yield'].clip(lower=domain[0], upper=domain[-1])


def _dividend_labels(div_df):
    return div_df.apply(lambda x: f"{x['date'].strftime('%d %b')}: {x['symbol']} ({x['yield']:2.2f}%)", axis=1)


def plot_dividend_month(div_df, month, sl='JKSE', closed_dates=None, width=340, height=None, title=''):
    """Single month of the dividend calendar, colored on the same scale as plot_dividend_calendar."""
    chart = month_plot(
        div_df['date'],
        _color_values(div_df, sl),
        labels=_dividend_labels(div_df),
        title=title,
        color_range=DIVIDEND_CALENDAR_COLORS,
        domain=dividend_calendar_domain(sl),
        show_date=True,
        month=month,
        width=width,
        height=height,
        closed_dates=closed_dates,
    )
    return style_calendar_chart(chart)


def _calendar_legend(sl='JKSE', swatch_width=46):
    """Color key for the calendar heatmap: one swatch per yield breakpoint (unconfigured, for composing)."""
    domain = dividend_calendar_domain(sl)
    colors = lesley.color_palette(size=len(domain), color_range=DIVIDEND_CALENDAR_COLORS)
    keys = pd.DataFrame({
        'pos': range(len(domain)),
        'label': [f'{v:g}%' for v in domain],
        'color': colors,
    })
    keys.loc[keys.index[-1], 'label'] += '+'
    keys['text_color'] = [readable_text_color(c) for c in colors]

    # One 20px strip: each percentage is written inside its swatch
    base = alt.Chart(keys).encode(x=alt.X('pos:O', axis=None, scale=alt.Scale(paddingInner=0.08)))
    swatch = base.mark_rect(cornerRadius=4).encode(
        y=alt.value(0), y2=alt.value(20),
        color=alt.Color('color:N', scale=None),
        tooltip=alt.value(None),
    )
    label = base.mark_text(fontSize=10, fontWeight=600, baseline='middle').encode(
        y=alt.value(10), text='label:N', color=alt.Color('text_color:N', scale=None),
    )
    return (swatch + label).properties(width=swatch_width * len(domain), height=20)


def plot_dividend_calendar_legend(sl='JKSE'):
    # No chart title: Streamlit sizes the element to the chart height, so a title would push the labels out
    return _calendar_legend(sl).configure_view(stroke=None)


def plot_dividend_calendar(div_df, sl='JKSE', closed_dates=None, width=250, height=None, title=None, legend=False,
                           columns=4, date_font_size=None):
    """Full year as a 4x3 grid of months. With title/legend it is one self-explanatory image to share.

    width/height are per-month limits (see month_plot); the title and color key share one row below the grid.
    columns=2 gives a 2x6 grid for phones, with the title stacked above a narrower color key.
    """

    domain = dividend_calendar_domain(sl)
    labels = _dividend_labels(div_df)
    values = _color_values(div_df, sl)

    # Built in one pass: chaining & and | deep-copies everything accumulated so far on each step
    rows = 12 // columns
    grid = []
    for i in range(columns):
        months = []
        for j in range(rows):
            idx = (j*columns)+i+1
            months.append(month_plot(
                div_df['date'],
                values,
                labels=labels,
                title=calendar.month_name[idx],
                color_range=DIVIDEND_CALENDAR_COLORS,
                domain=domain,
                show_date=True,
                month=idx,
                width=width,
                height=height,
                closed_dates=closed_dates,
                date_font_size=date_font_size,
            ))
        grid.append(alt.vconcat(*months, spacing=6))
    full_chart = alt.hconcat(*grid, spacing=10)
    narrow = columns <= 2

    # Title and color key share one row under the grid, which keeps the whole image within one screen
    footer = []
    if title:
        footer.append(alt.Chart(pd.DataFrame({'text': [title]})).mark_text(
            align='left', baseline='middle', fontSize=16, fontWeight=600, color=CHART_TEXT,
        ).encode(text='text:N', x=alt.value(0), y=alt.value(10)).properties(width=280 if narrow else 320, height=20))
    if legend:
        footer.append(_calendar_legend(sl, swatch_width=40 if narrow else 46))
    if footer:
        # Each part keeps its own color scale: the key uses literal colors, the months the yield scale
        footer = alt.vconcat(*footer, spacing=6) if narrow else alt.hconcat(*footer, spacing=24)
        full_chart = alt.vconcat(full_chart, footer, spacing=6).resolve_scale(color='independent')
    # Compact month titles and weekday labels (the app theme's 16px title + 16px offset is sized for
    # standalone charts) so the 4x3 grid stays within one screen
    return (
        full_chart
        .configure_axis(grid=False, domain=False, ticks=False, labelPadding=2)
        .configure_axisX(grid=False, domain=False, ticks=False)
        .configure_axisY(grid=False, domain=False, ticks=False)
        .configure_view(stroke=None)
        .configure_title(fontSize=14, offset=4)
    )


TREEMAP_COLORMAPS = {
    'red_green': list(MARKET_HEATMAP_RANGE),
    'green_shade': ['#86B59E', CHART_PRIMARY_DARK],
    'dividend_green': [
        '#3F7D55',
        '#34764C',
        '#286F44',
        '#1D673D',
        '#125D36',
        '#064E3B',
    ],
    'red_shade': ['#475569', '#B36B73', '#991B1B'],
}


def treemap_bin_colors(colormap, n_bins):
    """
    Colors ECharts paints for each ``prep_treemap`` bin: bins sit at evenly
    spaced positions on 0-100 and the colormap is interpolated linearly in RGB.
    """
    ramp = TREEMAP_COLORMAPS[colormap]
    colors = []
    for i in range(n_bins):
        position = (i / (n_bins - 1) if n_bins > 1 else 0) * (len(ramp) - 1)
        start = int(position)
        end = min(start + 1, len(ramp) - 1)
        fraction = position - start
        a = ramp[start].lstrip('#')
        b = ramp[end].lstrip('#')
        rgb = [
            round(int(a[k:k + 2], 16) + (int(b[k:k + 2], 16) - int(a[k:k + 2], 16)) * fraction)
            for k in (0, 2, 4)
        ]
        colors.append('#{:02X}{:02X}{:02X}'.format(*rgb))
    return colors


def plot_treemap(tree_data, size_var='Market Cap', color_var='Dividend Yield', show_gradient=False, colormap='green_shade', group_secs=True):

    color = TREEMAP_COLORMAPS[colormap]
    
    levels = [
            # Level 0 → Root ALL
            {
                "itemStyle": {
                    "borderWidth": 1,
                    "gapWidth": 1,
                    "borderColor": CHART_SURFACE
                },
                "upperLabel": {
                    "show": True,
                    "color": CHART_TEXT,
                    "fontWeight": "bold",
                    "fontSize": 14
                },
                "label": {"show": False}
            },
            # Level 1 → Sector
            {
                "itemStyle": {
                    "borderWidth": 1,
                    "gapWidth": 1,
                    "borderColor": CHART_GRID,
                },
                "upperLabel": {
                    "show": True,
                    "color": CHART_TEXT,
                    "fontWeight": "600",
                    "fontSize": 12
                },
                "label": {"show": False} # hide stock labels at this level
            },
            # level 2 -> Industry
            {
                "itemStyle": {
                    "gapWidth": 1,
                    "borderWidth": 1,
                    "borderColor": CHART_GRID,
                },
                "upperLabel": {
                    "show": True,
                    "color": CHART_TEXT,
                    "fontWeight": "600",
                    "fontSize": 10
                },
            },
            # Level 3 → Individual stocks
            {
                "itemStyle": {
                    "borderWidth": 1,
                    "gapWidth": 1,
                    "borderColor": CHART_GRID,
                },
                "label": {
                    "show": True,
                    "color": "#fff",
                    "fontSize": 10,
                    'fontWeight': 'bold',
                    "overflow": "truncate"
                },
                "upperLabel": {"show": False}
            }
        ]
    
    if not group_secs:
         levels = [
            # Level 0 → Root ALL
            {
                "itemStyle": {
                    "borderWidth": 1,
                    "gapWidth": 1,
                    "borderColor": CHART_SURFACE
                },
                "upperLabel": {
                    "show": True,
                    "color": CHART_TEXT,
                    "fontWeight": "bold",
                    "fontSize": 14
                },
                "label": {"show": False}
            },
            # Level 1 → Individual Stocks (Leaves)
            {
                "itemStyle": {
                    "borderWidth": 1,
                    "gapWidth": 1,
                    "borderColor": CHART_GRID,
                },
                "label": {
                    "show": True,
                    "color": "#fff",
                    "fontSize": 10,
                    'fontWeight': 'bold',
                    "overflow": "truncate"
                },
                "upperLabel": {"show": False}
            }
         ]

    base_series = [
    {
        "name": "ALL",
        "type": "treemap",
        "visibleMin": 200,
        "width": "95%",
        "height": "90%",
        "label": {
            "show": True,
            "formatter": "{b}",
            "position": "inside",
            "verticalAlign": "middle",
            "align": "center",
            "fontSize": 11,
            "overflow": "truncate"
        },
        "labelLayout": JsCode(
                "function(params){if(params.rect.width<5||params.rect.height<5)return{fontSize:0};return{fontSize:Math.min(Math.sqrt(params.rect.width*params.rect.height)/7,25)};}"
            ).js_code,
        "upperLabel": {
            "show": True,
            "formatter": "{b}",
            "color": CHART_TEXT,
            "fontSize": 14,
            "fontWeight": "bold"
        },
        "itemStyle": {
            "borderColor": CHART_SURFACE,
            "borderWidth": 1,
            "gapWidth": 1
        },
        "levels": levels,
        "colorMappingBy": "index",
        "data": tree_data
    }
    ]

    gradient_series = copy.deepcopy(base_series)
    gradient_series[0]['visualMin'] = 0
    gradient_series[0]['visualMax'] = 100
    gradient_series[0]['visualDimension'] = 2
    gradient_series[0]['colorMappingBy'] = 'value'
    gradient_series[0]['color'] = color

    if show_gradient:
        series = gradient_series
    else:
        series = base_series


    title = f'{color_var} by {size_var}'
    option = {
        'aria': {
            'enabled': True,
            'decal': {'show': True},
            'description': (
                f'Stock market treemap. Tile size represents {size_var}; '
                f'tile color represents {color_var}.'
            ),
        },
        'title': {
        'text': title,
        'left': 12,
        'textStyle': {
            'fontSize': 17,
            'fontWeight': 600,
        }
    },
        'grid': {
            'left': '10%',
            'right': '10%',
            'top': 0,
            'bottom': 0
        },
        "tooltip": {
            "formatter": JsCode(
                f"function(info){{var value=info.value;var treePathInfo=info.treePathInfo;var treePath=[];for(var i=1;i<treePathInfo.length;i+=1){{treePath.push(treePathInfo[i].name)}}; var res = ['<div class=\"tooltip-title\">'+treePath.join('/')+'</div>','{size_var}: '+ (value[0] !== undefined ? (typeof value[0] === 'number' ? value[0].toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) : value[0]) : 'N/A')]; if ({str(show_gradient).lower()} && value.length > 1) {{ res.push('{color_var}: '+ (value[1] !== undefined ? (typeof value[1] === 'number' ? value[1].toLocaleString(undefined, {{minimumFractionDigits: 2, maximumFractionDigits: 2}}) : value[1]) : 'N/A')); }} return res.join('<br>');}};"
            ).js_code,
        },
        "series": series,
    }

    return style_echarts(option)


def plot_radar_chart(categories, data, title='Rating', color=CHART_POSITIVE, max_width=340):
    """Build a radar chart of 0-100 scores as inline SVG for ``st.html()``.

    Drawn as SVG rather than ECharts: the ECharts component runs in an iframe whose body takes
    the page colour, which shows as a grey box on the white cards. A missing score (None) sits at
    the centre and is labelled n/a. The SVG scales to the width of its container.
    """
    n = len(categories)
    cx, cy, radius = 170.0, 132.0, 84.0

    def _point(i: int, value: float) -> tuple[float, float]:
        angle = np.radians(90 - i * 360 / n)  # first axis at the top, then clockwise
        return cx + radius * value / 100 * np.cos(angle), cy - radius * value / 100 * np.sin(angle)

    def _polygon(points) -> str:
        return ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)

    parts = []
    for level in (25, 50, 75, 100):
        parts.append(
            f'<polygon points="{_polygon(_point(i, level) for i in range(n))}" '
            f'fill="none" stroke="{CHART_GRID}" stroke-width="1"/>'
        )
    for i in range(n):
        x, y = _point(i, 100)
        parts.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.2f}" y2="{y:.2f}" stroke="{CHART_GRID}" stroke-width="1"/>')

    values = [
        float(np.clip(v, 0, 100)) if v is not None and np.isfinite(v) else None
        for v in data
    ]
    shape = [_point(i, v or 0) for i, v in enumerate(values)]
    parts.append(
        f'<polygon points="{_polygon(shape)}" fill="{color}" fill-opacity="0.25" '
        f'stroke="{color}" stroke-width="2" stroke-linejoin="round"/>'
    )
    for (x, y), v in zip(shape, values):
        if v is not None:
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5" fill="{color}"/>')

    for i, (name, v) in enumerate(zip(categories, values)):
        angle = np.radians(90 - i * 360 / n)
        lx = cx + (radius + 14) * np.cos(angle)
        ly = cy - (radius + 14) * np.sin(angle)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        anchor = 'start' if cos_a > 0.3 else 'end' if cos_a < -0.3 else 'middle'
        # Labels above the centre grow upward, those below grow downward.
        name_y = ly - 18 if sin_a > 0.3 else ly + 12 if sin_a < -0.3 else ly - 3
        score = 'n/a' if v is None else f'{v:.0f}'
        parts.append(
            f'<text x="{lx:.2f}" y="{name_y:.2f}" text-anchor="{anchor}" font-size="13" '
            f'font-weight="600" fill="{CHART_TEXT}">{html.escape(name)}</text>'
            f'<text x="{lx:.2f}" y="{name_y + 15:.2f}" text-anchor="{anchor}" font-size="12" '
            f'fill="{CHART_MUTED_TEXT}">{score}</text>'
        )

    label = ', '.join(
        f"{name} {'n/a' if v is None else f'{v:.0f}'}" for name, v in zip(categories, values)
    )
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 340 256" '
        'font-family="Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif">'
        + ''.join(parts)
        + '</svg>'
    )
    return _svg_img(
        svg,
        f'width:100%;max-width:{max_width}px;height:auto;display:block;margin:0 auto',
        f'{title}: {label}',
    )


def plot_card_distribution(
    df,
    column,
    current_val=None,
    color=CHART_PRIMARY,
    height=180,
    show_axis=False,
    comparison_vals=None,
    comparison_colors=None,
    x_range=None,
    fill_opacity=0.3,
    show_median=False,
):
    """Plot a finite distribution with optional, caller-colored comparisons."""
    if column not in df.columns:
        valid_df = pd.DataFrame(columns=[column])
    else:
        valid_df = df[[column]].copy()
        valid_df[column] = pd.to_numeric(valid_df[column], errors='coerce')
        valid_df = valid_df.replace([np.inf, -np.inf], np.nan).dropna()

    if valid_df.empty:
        return alt.Chart(pd.DataFrame({'message': ['No valid data']})).mark_text(
            color=CHART_MUTED_TEXT, fontSize=13
        ).encode(text='message:N').properties(height=height)

    q05 = float(valid_df[column].quantile(0.05))
    q95 = float(valid_df[column].quantile(0.95))
    range_min, range_max = x_range if x_range is not None else (q05, q95)
    if not np.isfinite(range_min) or not np.isfinite(range_max):
        range_min, range_max = q05, q95
    if range_min > range_max:
        range_min, range_max = range_max, range_min

    plot_df = valid_df[
        (valid_df[column] >= range_min) & (valid_df[column] <= range_max)
    ]
    if plot_df.empty:
        plot_df = valid_df
    
    if color.startswith('#'):
        line_color = color
        fill_color_hex = color
    else:
        line_color = f'dark{color}'
        fill_color_hex = f'dark{color}'

    if range_min < range_max:
        x_scale = alt.Scale(domain=[range_min, range_max], clamp=True)
    else:
        x_scale = alt.Undefined

    if show_axis:
        x_axis = alt.X(f'{column}:Q', scale=x_scale)
    else:
        x_axis = alt.X(f'{column}:Q', title=None, axis=None, scale=x_scale)

    if fill_opacity <= 0:
        # No fill: just show the outline line
        kde = alt.Chart(plot_df).transform_density(
            column,
            as_=[column, 'density'],
        ).mark_line(
            color=line_color
        ).encode(
            x=x_axis,
            y=alt.Y('density:Q', axis=None),
            tooltip=[alt.Tooltip(column, format='.2f')]
        )
    else:
        stops = [
            alt.GradientStop(color=_clear(fill_color_hex), offset=0),
            alt.GradientStop(color=fill_color_hex, offset=1)
        ]
        kde = alt.Chart(plot_df).transform_density(
            column,
            as_=[column, 'density'],
        ).mark_area(
            line={'color': line_color},
            opacity=fill_opacity,
            color=alt.Gradient(
                gradient='linear',
                stops=stops,
                x1=1,
                x2=1,
                y1=1,
                y2=0
            )
        ).encode(
            x=x_axis,
            y=alt.Y('density:Q', axis=None),
            tooltip=[alt.Tooltip(column, format='.2f')]
        )
    
    layers = [kde]

    if show_median:
        median_val = valid_df[column].median()
        mean_val = valid_df[column].mean()
        
        median_df = pd.DataFrame({column: [median_val], 'label': ['Median']})
        mean_df = pd.DataFrame({column: [mean_val], 'label': ['Mean']})
        
        median_rule = alt.Chart(median_df).mark_rule(
            color=CHART_AMBER, strokeWidth=2, strokeDash=[4, 4]
        ).encode(
            x=column,
            tooltip=[alt.Tooltip(column, format='.2f', title='Median')]
        )
        mean_rule = alt.Chart(mean_df).mark_rule(
            color=CHART_NEGATIVE, strokeWidth=2, strokeDash=[4, 4]
        ).encode(
            x=column,
            tooltip=[alt.Tooltip(column, format='.2f', title='Mean')]
        )
        
        median_text = alt.Chart(median_df).mark_text(
            align='left', baseline='bottom', dy=-5, dx=2, color=CHART_AMBER, fontSize=10, fontWeight='bold'
        ).encode(
            x=column,
            y=alt.value(10),
            text='label'
        )
        mean_text = alt.Chart(mean_df).mark_text(
            align='right', baseline='bottom', dy=-5, dx=-2, color=CHART_NEGATIVE, fontSize=10, fontWeight='bold'
        ).encode(
            x=column,
            y=alt.value(10),
            text='label'
        )

        layers.extend([median_rule, mean_rule, median_text, mean_text])

    if current_val is not None and np.isfinite(current_val):
        display_val = max(min(current_val, range_max), range_min)
        
        rule = alt.Chart(pd.DataFrame({column: [display_val]})).mark_rule(color=color, strokeWidth=3).encode(
            x=column
        ).encode(
            tooltip=[alt.Tooltip(column, format='.2f')]
        )
        layers.append(rule)

    if comparison_vals:
        comparison_colors = comparison_colors or {}
        comp_data = []
        sorted_comp = sorted(
            (
                (label, float(value))
                for label, value in comparison_vals.items()
                if value is not None and np.isfinite(value)
            ),
            key=lambda item: item[1],
        )

        last_val = -float('inf')
        current_level = 0
        # Determine a proximity threshold based on the displayed range
        # If values are within 8% of the range, we stagger them
        threshold = (range_max - range_min) * 0.08 if range_max > range_min else 1.0

        for i, (label, val) in enumerate(sorted_comp):
            display_val = max(min(val, range_max), range_min)

            if display_val - last_val < threshold:
                current_level = (current_level + 1) % 4  # Cycle through 4 vertical levels
            else:
                current_level = 0

            y_pos = 10 + (current_level * 20)  # 20px spacing between levels
            stock_color = comparison_colors.get(label, color)
            outlier = 'Below displayed p5-p95 range' if val < range_min else (
                'Above displayed p5-p95 range' if val > range_max else 'Within displayed range'
            )
            comp_data.append({
                column: display_val,
                'actual_value': val,
                'label': label,
                'y_pos': y_pos,
                'color': stock_color,
                'range_status': outlier,
            })
            last_val = display_val

        comp_df = pd.DataFrame(comp_data)

        # Add one rule layer per stock so each can carry its own solid color
        # Note: use iterrows() instead of itertuples() because column names that are
        # Python reserved keywords (e.g. 'yield') get silently renamed by itertuples().
        for _, row in comp_df.iterrows():
            row_df = pd.DataFrame([{
                column: row[column],
                'actual_value': row['actual_value'],
                'label': row['label'],
                'y_pos': row['y_pos'],
                'range_status': row['range_status'],
            }])
            rule = alt.Chart(row_df).mark_rule(
                color=row.color, strokeWidth=2
            ).encode(
                x=alt.X(f'{column}:Q'),
                tooltip=[
                    alt.Tooltip('label:N', title='Stock'),
                    alt.Tooltip('actual_value:Q', title='Value', format='.2f'),
                    alt.Tooltip('range_status:N', title='Range'),
                ]
            )
            text = alt.Chart(row_df).mark_text(
                align='left',
                baseline='top',
                dx=5,
                dy=5,
                angle=0,
                fontSize=13,
                fontWeight='bold',
                color=row.color
            ).encode(
                x=alt.X(f'{column}:Q'),
                text='label:N',
                y=alt.Y('y_pos:Q', axis=None).scale(domain=[0, height], range=[0, height])
            )
            layers.append(rule)
            layers.append(text)

    return alt.layer(*layers).resolve_scale(y='independent').properties(height=height)


def plot_card_histogram(df, column, current_val, color=CHART_PRIMARY, height=180):
    
    if color.startswith('#'):
        bar_color = color
    else:
        bar_color = f'dark{color}'

    # Basic histogram with highlight
    base = alt.Chart(df).transform_bin(
        as_=['bin_min', 'bin_max'], field=column, bin=alt.Bin(maxbins=20, step=1)
    ).mark_bar(
        color=bar_color,
        stroke=bar_color,
        cursor='default'
    ).encode(
        x=alt.X('bin_min:Q', bin='binned', title=None, axis=None),
        x2=alt.X2('bin_max:Q'),
        y=alt.Y('count()', title=None, axis=None),
        opacity=alt.condition(
            f"datum.bin_min <= {current_val} && {current_val} < datum.bin_max",
            alt.value(1.0),
            alt.value(0.3)
        ),
        tooltip=[alt.Tooltip('bin_min:Q', title=column, format='.0f'), 'count()']
    )

    return base.properties(height=height)


def plot_scatter(
    df, 
    x_col, 
    y_col, 
    size_col, 
    color_col='sector', 
    x_title=None, 
    y_title=None, 
    size_title=None,
    remove_outliers=True,
    show_median_lines=True,
    height=500
):
    plot_df = df.copy()
    if remove_outliers:
        q95_x = plot_df[x_col].quantile(0.95)
        q05_x = plot_df[x_col].quantile(0.05)
        q95_y = plot_df[y_col].quantile(0.95)
        q05_y = plot_df[y_col].quantile(0.05)
        plot_df = plot_df[
            (plot_df[x_col] <= q95_x) & (plot_df[x_col] >= q05_x) &
            (plot_df[y_col] <= q95_y) & (plot_df[y_col] >= q05_y)
        ]
        
    x_title = x_title or x_col
    y_title = y_title or y_col
    size_title = size_title or size_col

    # Determine if color is nominal or quantitative based on dtype
    is_numeric_color = pd.api.types.is_numeric_dtype(plot_df[color_col])
    color_type = "Q" if is_numeric_color else "N"
    color_scale = alt.Scale(scheme='viridis') if is_numeric_color else alt.Scale(scheme='category20')

    # Base chart
    base = alt.Chart(plot_df.reset_index()).encode(
        x=alt.X(f"{x_col}:Q", title=x_title, scale=alt.Scale(zero=False)),
        y=alt.Y(f"{y_col}:Q", title=y_title, scale=alt.Scale(zero=False))
    )

    # Scatter points
    scatter = base.mark_circle(opacity=0.7, stroke='white', strokeWidth=0.5).encode(
        size=alt.Size(f"{size_col}:Q", title=size_title, scale=alt.Scale(range=[30, 800])),
        color=alt.Color(f"{color_col}:{color_type}", title=color_col.capitalize(), scale=color_scale, legend=alt.Legend(orient='right')),
        tooltip=[
            alt.Tooltip('stock:N', title='Stock'),
            alt.Tooltip('sector:N', title='Sector'),
            alt.Tooltip(f"{x_col}:Q", title=x_title, format='.2f'), 
            alt.Tooltip(f"{y_col}:Q", title=y_title, format='.2f'),
            alt.Tooltip(f"{size_col}:Q", title=size_title, format='.2f')
        ]
    )

    layers = [scatter]

    if show_median_lines:
        x_median = plot_df[x_col].median()
        y_median = plot_df[y_col].median()
        
        # Add vertical line for x median
        vline = alt.Chart(pd.DataFrame({x_col: [x_median]})).mark_rule(
            color=CHART_NEUTRAL, strokeDash=[5, 5], opacity=0.7, strokeWidth=1.5
        ).encode(x=f"{x_col}:Q")
        
        # Add horizontal line for y median
        hline = alt.Chart(pd.DataFrame({y_col: [y_median]})).mark_rule(
            color=CHART_NEUTRAL, strokeDash=[5, 5], opacity=0.7, strokeWidth=1.5
        ).encode(y=f"{y_col}:Q")
        
        layers.extend([vline, hline])

    return alt.layer(*layers).properties(height=height).interactive()


def _svg_img(svg: str, style: str, alt: str) -> str:
    """Wrap an SVG document in an <img> data URI for ``st.html()``.

    st.html sanitizes with DOMPurify's HTML-only profile, which strips <svg> elements;
    an <img> with a data: URI passes through.
    """
    encoded = base64.b64encode(svg.encode('utf-8')).decode('ascii')
    return f'<img src="data:image/svg+xml;base64,{encoded}" alt="{html.escape(alt)}" style="{style}">'


def plot_ddm_gauge(diff: float) -> str:
    """Build a semi-circle SVG gauge for DDM valuation zones.

    Drawn as SVG rather than ECharts: the ECharts component runs in an iframe whose body
    takes the page colour, which shows as a grey box on the white cards, and its fixed height
    clipped the arc.

    Parameters
    ----------
    diff : float
        Ratio of DDM intrinsic value to current market price (IV / Price).
        Values > 1 indicate undervaluation; < 1 indicate overvaluation.

    Returns
    -------
    str
        HTML for ``st.html()``; the SVG scales to the width of its container.

    Valuation zones
    ---------------
    * > 1.5x  → Very Undervalued  (dark green)
    * 1.05–1.5x → Undervalued    (light green)
    * 0.95–1.05x → Fair Price    (amber)
    * 0.5–0.95x → Overvalued    (red)
    * < 0.5x  → Very Overvalued  (dark red)
    """
    # ── Map IV/Price ratio to a 0-100 gauge scale ─────────────────────── #
    # Each zone occupies an equal 20-point band on the gauge.
    def _ratio_to_gauge(d: float) -> float:
        if d <= 0.5:
            return max(0.0, d / 0.5 * 20)           # 0–20
        elif d <= 0.95:
            return 20 + (d - 0.5) / 0.45 * 20       # 20–40
        elif d <= 1.05:
            return 40 + (d - 0.95) / 0.10 * 20      # 40–60
        elif d <= 1.5:
            return 60 + (d - 1.05) / 0.45 * 20      # 60–80
        else:
            return min(100.0, 80 + (d - 1.5) / 1.5 * 20)  # 80–100

    if diff > 1.5:
        zone_label = "Very Undervalued"
        zone_color = CHART_POSITIVE
    elif diff > 1.05:
        zone_label = "Undervalued"
        zone_color = '#16A34A'
    elif diff >= 0.95:
        zone_label = "Fair Price"
        zone_color = CHART_AMBER
    elif diff >= 0.5:
        zone_label = "Overvalued"
        zone_color = CHART_NEGATIVE
    else:
        zone_label = "Very Overvalued"
        zone_color = '#991B1B'

    gauge_val = _ratio_to_gauge(diff)

    cx, cy, r, band = 120.0, 112.0, 96.0, 20.0
    track_r = r - band / 2

    def _point(value: float, radius: float) -> tuple[float, float]:
        angle = np.radians(180 - value * 1.8)
        return cx + radius * np.cos(angle), cy - radius * np.sin(angle)

    zones = ['#991B1B', CHART_NEGATIVE, CHART_AMBER, '#16A34A', CHART_POSITIVE]
    gap = 0.6  # gauge points left blank between bands
    arcs = []
    for i, color in enumerate(zones):
        v0 = i * 20 + (gap if i else 0)
        v1 = (i + 1) * 20 - (gap if i < len(zones) - 1 else 0)
        x0, y0 = _point(v0, track_r)
        x1, y1 = _point(v1, track_r)
        arcs.append(
            f'<path d="M {x0:.2f} {y0:.2f} A {track_r} {track_r} 0 0 1 {x1:.2f} {y1:.2f}" '
            f'stroke="{color}" stroke-width="{band}" fill="none"/>'
        )

    nx, ny = _point(gauge_val, r - band - 10)
    return (
        '<div style="display:flex;flex-direction:column;align-items:center;'
        'font-family:Inter, ui-sans-serif, system-ui, sans-serif;padding:4px 0 2px">'
        + _svg_img(
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 122">'
            + ''.join(arcs)
            + f'<line x1="{cx}" y1="{cy}" x2="{nx:.2f}" y2="{ny:.2f}" stroke="{zone_color}" '
            'stroke-width="4" stroke-linecap="round"/>'
            f'<circle cx="{cx}" cy="{cy}" r="7" fill="{zone_color}"/>'
            '</svg>',
            'width:100%;max-width:280px;height:auto;display:block',
            f'{zone_label}, IV/Price {diff:.2f}x',
        )
        +
        f'<div style="font-weight:700;font-size:15px;color:{zone_color};margin-top:6px">{zone_label}</div>'
        f'<div style="font-size:12px;color:{CHART_MUTED_TEXT}">IV/Price = {diff:.2f}x</div>'
        '</div>'
    )
