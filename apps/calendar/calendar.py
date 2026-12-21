import os
import calendar
from datetime import datetime

import redis
import pandas as pd
import altair as alt
import streamlit as st


import harvest.plot as hp
from harvest import calendar_grid as cg
from harvest import chart_style as cs
from harvest import page_ui as ui
from harvest import share
from harvest.calendar_data import add_yield, decode_frame, market_holidays, project_to_next_year, syariah_symbols
from harvest.calendar_grid import format_dividend
from harvest.screener_table import table
from harvest.viewport import is_phone
from harvest.utils import setup_logging


current_year = datetime.today().year
current_month = datetime.today().month

st.set_page_config(page_title='Dividend Calendar - Panen Dividen', page_icon=':material/calendar_month:')
hp.enable_chart_theme()

# The full-year calendar should fit the first screen, so this page trims Streamlit's default top
# padding and uses a compact title, like the Market Heatmap page. Scoped to this page's elements.
st.html("""
<style>
    [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; }
    /* Single Month: tighter cards so the month grid fits the first screen. The main-block prefix
       outranks the shared card padding in page_ui, which is injected after this block */
    [data-testid="stMainBlockContainer"] .st-key-pdx-card-cal-controls { padding: 8px 16px; }
    [data-testid="stMainBlockContainer"] .st-key-pdx-card-cal-grid { padding: 14px 16px; }
    /* Full Year: the same tight padding, so the 4x3 image fits the card inside the content width */
    [data-testid="stMainBlockContainer"] .st-key-pdx-card-cal-year { padding: 14px 16px; }
    /* Month Tables: tighter cards, so the twelve tables fit the first screen */
    [data-testid="stMainBlockContainer"] [class*="st-key-pdx-card-cal-table-"] { padding: 10px 12px; }
    /* Previous/Next 32px tall instead of 40px, so the card's heading row is 32px */
    [data-testid="stMainBlockContainer"] :is(.st-key-cal_prev, .st-key-cal_next) button {
        min-height: 32px; padding-top: 0; padding-bottom: 0;
    }
    @media (max-width: 640px) {
        [data-testid="stMainBlockContainer"] .st-key-pdx-card-cal-grid { padding: 14px 14px; }
        /* Room for the phone's two-month-wide Full Year grid */
        [data-testid="stMainBlockContainer"] .st-key-pdx-card-cal-year { padding: 12px 10px; }
    }
</style>
""")
ui.inject_styles()

VIEW_OPTIONS = ['Full Year', 'Single Month', 'Month Tables']
VIEW_KEY = 'cal_view'
MONTH_KEY = 'cal_month'
YEAR_KEY = 'cal_year'
# Not 'list'/'syariah': main.py copies every query param into st.session_state under its own name
LIST_KEY = 'cal_list'
SYARIAH_KEY = 'cal_syariah'
STOCK_LISTS = ['JKSE', 'S&P500']
MONTH_NAMES = list(calendar.month_name)[1:]


def view_index(qp):
    """0 (Full Year), 1 (Single Month) or 2 (Month Tables) from ?view=yearly|monthly|tables."""
    return {'monthly': 1, 'tables': 2}.get(str(qp.get('view', 'yearly')).lower(), 0)


def selected_view(state, qp):
    """The view this run shows, known before its control renders: the widget state, else the URL."""
    view = state.get(VIEW_KEY)
    return view if view in VIEW_OPTIONS else VIEW_OPTIONS[view_index(qp)]


def shift_month(state, step):
    """Previous/Next callback: move the month selectbox by step months, staying inside the year."""
    i = MONTH_NAMES.index(state[MONTH_KEY]) + step
    state[MONTH_KEY] = MONTH_NAMES[min(max(i, 0), len(MONTH_NAMES) - 1)]


def seed_year(state, available_years, url_year):
    """Seed the year selectbox from the URL on first load, or when the stored year is not in this stock list."""
    if state.get(YEAR_KEY) not in available_years:
        state[YEAR_KEY] = url_year


def list_from_url(qp):
    """'JKSE' or 'S&P500' from ?list=jkse|sp500 (any case); anything else is JKSE."""
    return 'S&P500' if str(qp.get('list', 'jkse')).lower() == 'sp500' else 'JKSE'


def syariah_from_url(qp):
    """True for ?syariah=1."""
    return str(qp.get('syariah', '')) == '1'


def seed_stock_list(state, qp):
    """Seed the stock list control from the URL on first load (keyed and seeded like the year)."""
    if state.get(LIST_KEY) not in STOCK_LISTS:
        state[LIST_KEY] = list_from_url(qp)


def seed_syariah(state, qp):
    """Seed the Syariah toggle from the URL on first load; call it only where the toggle is shown (JKSE)."""
    if SYARIAH_KEY not in state:
        state[SYARIAH_KEY] = syariah_from_url(qp)


# Title and warning go first; they depend on the year picked in the controls below them
header = st.container(key='cal_header')
# All options on one row: stock list, calendar view, year, month and the Syariah filter.
# Single Month puts the row in a card (the colour key sits under the month grid); Full Year keeps it bare so the
# 4x3 image still starts as high on the page
if selected_view(st.session_state, st.query_params) == 'Single Month':
    controls = ui.card('cal-controls').container(horizontal=True, vertical_alignment='bottom', gap='medium')
else:
    controls = st.container(horizontal=True, vertical_alignment='bottom', gap='medium')

# Keyed and seeded from ?list= instead of default=, for the same widget-identity reason as the year below
seed_stock_list(st.session_state, st.query_params)
sl = controls.segmented_control('Stock list', STOCK_LISTS, required=True, key=LIST_KEY)

if sl == 'JKSE':
    exch = 'jkse'
    market = 'ID'
else:
    exch = 'sp500'
    market = 'US'

div_years_key = f'div_cal_years_{exch}'
div_score_key = f'div_score_{exch}'

url = os.environ['REDIS_URL']
SITE_URL = os.getenv('SITE_URL', 'https://panendividen.com').rstrip('/')

logger = setup_logging('calendar')


@st.cache_resource
def connect_redis(redis_url):
    r = redis.from_url(redis_url, socket_connect_timeout=10, socket_timeout=30, socket_keepalive=True, retry_on_timeout=True)
    return r

r = connect_redis(url)


class MissingDataError(Exception):
    """A Redis key the page needs is not there yet (e.g. the pipeline has not run)."""


@st.cache_data(max_entries=4, ttl=60*60, show_spinner='Downloading dividend data')
def get_data_from_redis(key):
    # Raising instead of returning None keeps a missing key out of the cache,
    # so the page recovers as soon as the pipeline writes it
    j = r.get(key)
    if j is None:
        raise MissingDataError(key)

    return decode_frame(j)


# cache_resource so the chart is not pickled and copied on every rerun: the cached object is shared
# across sessions and must not be mutated. The arguments are hashed, so a data refresh or a change
# of year, list or Syariah filter gives a new entry
@st.cache_resource(max_entries=8, ttl=60*60, show_spinner=False)
def full_year_chart(df, sl, closed_dates, title, phone=False):
    if phone:
        return hp.plot_dividend_calendar(df, sl=sl, closed_dates=closed_dates, width=CALENDAR_PHONE_MONTH_WIDTH,
                                         height=CALENDAR_PHONE_MONTH_HEIGHT, title=title, legend=True,
                                         columns=2, date_font_size=CALENDAR_PHONE_DATE_FONT)
    return hp.plot_dividend_calendar(df, sl=sl, closed_dates=closed_dates, width=CALENDAR_MONTH_WIDTH,
                                     height=CALENDAR_MONTH_HEIGHT, title=title, legend=True)


def load_data(key):
    try:
        return get_data_from_redis(key)
    except MissingDataError:
        logger.error(f'Missing redis key: {key}')
        st.error('Dividend calendar data is not available. Please refresh after the pipeline finishes.')
        st.stop()


def prep_div_table(df, month, market='ID'):
    """One month's dividends ranked by yield.

    Yield and ex-date stay numeric/datetime so the table sorts them correctly.
    """
    table = df[df['date'].dt.month == month].sort_values('yield', ascending=False).reset_index(drop=True)
    table['rank'] = range(1, len(table) + 1)
    table['url_link'] = table['symbol'].map(lambda x: f'{SITE_URL}/stock_picker?market={market}&stock={x}')
    table = table.rename(columns={'date': 'ex_date', 'yield': 'div_yield', 'adjDividend': 'dividend'})
    return table[['rank', 'url_link', 'ex_date', 'div_yield', 'dividend', 'price']]


PAYOUT_FREQUENCIES = [
    # (label, min payments, max payments)
    ('Once per year', 1, 1),
    ('Twice per year', 2, 2),
    ('3 times per year', 3, 3),
    ('4 or more times per year', 4, None),
]


def payout_frequency_label(payments):
    for label, low, high in PAYOUT_FREQUENCIES:
        if payments >= low and (high is None or payments <= high):
            return label
    return None


def payout_frequency(df):
    """Companies per payout-frequency bucket, with their tickers; empty buckets are left out."""
    columns = ['frequency', 'count', 'stocks']
    if df.empty:
        return pd.DataFrame(columns=columns)

    # Count events, not unique dates: two ex-dates rolled onto the same trading day are still two payouts
    events = df.drop_duplicates(subset=['symbol', 'date', 'adjDividend'])
    freq_df = events.groupby('symbol').size().reset_index(name='payments')
    freq_df['frequency'] = freq_df['payments'].map(payout_frequency_label)

    order = [label for label, _, _ in PAYOUT_FREQUENCIES]
    summary = (
        freq_df.groupby('frequency')
        .agg(count=('symbol', 'size'), stocks=('symbol', lambda s: ', '.join(sorted(s))))
        .reindex(order)
        .dropna(subset=['count'])
        .reset_index()
    )
    summary['count'] = summary['count'].astype(int)
    return summary[columns]


def parse_query_params(qp, available_years, default_year, current_month):
    """Widget defaults from the URL: (view index, year index, month index), falling back on bad values.

    Supported params:
      ?view=yearly|monthly|tables   (default: yearly)
      ?year=2025             (source year; defaults to latest completed year)
      ?month=3               (1-12, only relevant when view=monthly)
    Example: ?view=monthly&year=2025&month=6

    Read elsewhere (list_from_url, syariah_from_url), since their controls come first:
      ?list=jkse|sp500       (stock list; default: jkse)
      ?syariah=1             (Syariah only; JKSE only)
    """
    view_idx = view_index(qp)

    try:
        year = int(qp.get('year', default_year))
    except ValueError:
        year = default_year
    year_idx = available_years.index(year if year in available_years else default_year)

    try:
        month = int(qp.get('month', current_month))
    except ValueError:
        month = current_month
    month_idx = (month if 1 <= month <= 12 else current_month) - 1

    return view_idx, year_idx, month_idx


def yield_summary(stats_df, by):
    """Events and average yield per month ('month') or per day of month ('day')."""
    key = stats_df['date'].dt.month if by == 'month' else stats_df['date'].dt.day
    summary = (
        stats_df
        .assign(**{by: key})
        .groupby(by)['yield']
        .agg(['mean', 'count'])
        .reset_index()
        .rename(columns={'mean': 'avg_yield', 'count': 'events'})
    )
    if by == 'month':
        summary['month_name'] = summary['month'].map(lambda m: calendar.month_abbr[m])
    return summary


def yield_combo_chart(summary, x_field, x_title, sort=None):
    """Dividend count bars with the average yield line on a second axis."""
    x = alt.X(x_field, sort=sort, title=x_title)
    x_tooltip = alt.Tooltip(x_field, title=x_title)
    base = alt.Chart(summary)
    events_bar = base.mark_bar(color=cs.CHART_PRIMARY).encode(
        x=x,
        y=alt.Y('events:Q', title='Dividend count'),
        tooltip=[x_tooltip, alt.Tooltip('events:Q', title='Count')]
    )
    yield_line = base.mark_line(color=cs.CHART_AMBER, point=True).encode(
        x=x,
        y=alt.Y('avg_yield:Q', title='Avg yield (%)', axis=alt.Axis(titleColor=cs.CHART_AMBER), scale=alt.Scale(zero=False)),
        tooltip=[x_tooltip, alt.Tooltip('avg_yield:Q', format='.2f', title='Avg yield %')]
    )
    return (events_bar + yield_line).resolve_scale(y='independent').properties(height=260)


def yield_histogram(stats_df):
    """How many dividends fall in each yield range, with the average marked."""
    bars = alt.Chart(stats_df[['yield']]).mark_bar(color=cs.CHART_PRIMARY, cornerRadiusEnd=2).encode(
        x=alt.X('yield:Q', bin=alt.Bin(maxbins=30), title='Dividend yield (%)'),
        y=alt.Y('count():Q', title='Dividend count'),
        tooltip=[
            alt.Tooltip('yield:Q', bin=alt.Bin(maxbins=30), title='Yield range (%)'),
            alt.Tooltip('count():Q', title='Count'),
        ],
    )
    mean_rule = alt.Chart(pd.DataFrame({'mean_yield': [stats_df['yield'].mean()]})).mark_rule(
        color=cs.CHART_AMBER, strokeWidth=2, strokeDash=[5, 3]
    ).encode(
        x='mean_yield:Q',
        tooltip=[alt.Tooltip('mean_yield:Q', format='.2f', title='Average yield (%)')]
    )
    return (bars + mean_rule).properties(height=260)


def highest_yield_caption(stats_df):
    top_row = stats_df.loc[stats_df['yield'].idxmax()]
    return (
        f"Highest yield: {top_row['symbol']} on {top_row['date'].strftime('%d %b')} at {top_row['yield']:.2f}% "
        f"(dividend {format_dividend(top_row['adjDividend'])} per share)."
    )


def payout_frequency_table(df):
    table(
        payout_frequency(df),
        key='cal_frequency_table',
        hide_index=True,
        bare=True,
        column_config={
            'frequency': st.column_config.TextColumn('Frequency'),
            'count': st.column_config.NumberColumn('Companies', format='%d'),
            'stocks': st.column_config.TextColumn('Stocks')
        }
    )


def card_heading(title, note='', chip=''):
    """A card's title, with an optional note under it and a chip on the right."""
    note_html = f'<p class="pdx-note" style="margin-top:3px">{ui.esc(note)}</p>' if note else ''
    chip_html = f'<span class="pdx-chip">{ui.esc(chip)}</span>' if chip else ''
    ui.render(f'<div class="pdx-hd"><div><h2 class="pdx-h2">{ui.esc(title)}</h2>{note_html}</div>{chip_html}</div>')


# Full-year calendar month size limits in pixels. lesley 0.4.0 draws square date cells of
# min(width / 7, height / 6) = 32px (29px squares after padding). On a 13" MacBook (1440x800 window,
# sidebar open) the image is ~940px wide, so with the white card's 16px padding and border it fits
# the 980px content area. The page trims its top padding and title (see the style block at the top)
# so the image starts higher and the 4x3 grid fits the first screen on taller windows
CALENDAR_MONTH_WIDTH = 250
CALENDAR_MONTH_HEIGHT = 192
# Phones get a 2x6 grid instead: two 148px months side by side fit a 375px-wide screen inside the
# card (21px square cells), with the date numbers kept at 10px instead of shrinking with the width
CALENDAR_PHONE_MONTH_WIDTH = 148
CALENDAR_PHONE_MONTH_HEIGHT = 128
CALENDAR_PHONE_DATE_FONT = 10

# Ticker after stock=, without the .JK suffix; allows class shares like BRK.B or BF-B
TICKER_DISPLAY_PATTERN = r"[?&]stock=([A-Z0-9.\-]+?)(?:\.JK)?$"

column_config = {
    'url_link': st.column_config.LinkColumn(
        'Stock',
        help='The code of the stock',
        max_chars=10,

        display_text=TICKER_DISPLAY_PATTERN
    ),
    'rank': st.column_config.NumberColumn(
        'Rank',
        help='Rank of the stock based on yield for this month',
        format='%d',
    ),
    'ex_date': st.column_config.DateColumn(
        'Ex date',
        help='Projected ex-dividend date',
        format='DD MMM',
    ),
    'div_yield': st.column_config.NumberColumn(
        'Yield',
        help='Dividend as a percentage of the price',
        format='%.2f%%',
    ),
    # No fixed format: Streamlit's default shows up to 4 decimals with trailing zeros trimmed,
    # so US cents (0.24, 0.2635) and split-adjusted IDR amounts (0.009) keep their precision
    'dividend': st.column_config.NumberColumn(
        'Dividend',
        help='Dividend amount per share',
    ),
    'price': st.column_config.NumberColumn(
        'Price',
        help='Stock price',
        format='localized'
    ),
}


years_df = load_data(div_years_key)
available_years = sorted(years_df['year'].astype(int).unique().tolist())
if len(available_years) == 0:
    available_years = [current_year]
completed_years = [year for year in available_years if year < current_year]
default_year = max(completed_years) if completed_years else max(available_years)

_default_view_idx, _default_year_idx, _default_month_idx = parse_query_params(
    st.query_params, available_years, default_year, current_month
)

view_control = controls.segmented_control(
    'Calendar view', VIEW_OPTIONS, default=VIEW_OPTIONS[_default_view_idx], required=True, key=VIEW_KEY
)

# Keyed and seeded instead of index=: the URL follows the widget, so an index from the URL changed
# the widget's identity on the next run and Streamlit dropped every other year change
seed_year(st.session_state, available_years, available_years[_default_year_idx])
selected_year = controls.selectbox('Based on year', available_years, key=YEAR_KEY, width=140)

month_index = None
if view_control == 'Single Month':
    # Seeded from the URL instead of index=, so Previous/Next can set the state without the
    # "default value and Session State API" warning
    if MONTH_KEY not in st.session_state:
        st.session_state[MONTH_KEY] = MONTH_NAMES[_default_month_idx]
    select_month = controls.selectbox('Month', MONTH_NAMES, key=MONTH_KEY, width=160)
    month_index = MONTH_NAMES.index(select_month) + 1

# Keep URL params in sync with the current widget state
if month_index is not None:
    st.query_params.update({'view': 'monthly', 'year': str(selected_year), 'month': str(month_index)})
else:
    st.query_params.update({'view': 'tables' if view_control == 'Month Tables' else 'yearly',
                            'year': str(selected_year)})
    st.query_params.pop('month', None)
# JKSE is the default, so only S&P500 shows in the URL
if exch == 'sp500':
    st.query_params['list'] = 'sp500'
else:
    st.query_params.pop('list', None)

projected_year = selected_year + 1
projection_note = (
    f'Projected from {selected_year} ex-dividend dates: each date is moved to the same day in {projected_year}, '
    'or to the next trading day when that is a weekend or exchange holiday.'
)
with header:
    if view_control == 'Single Month':
        # Title and subtitle share one line (wrapping on narrow screens) so the month grid starts higher
        ui.page_title(f'Dividend Calendar {projected_year}',
                      f'Projected ex-dates, based on what each company paid in {selected_year}',
                      subtitle_inline=True)
    else:
        ui.page_title(f'Dividend Calendar {projected_year}')
    if selected_year >= current_year:
        st.warning(f'{selected_year} is not over yet, so this projection only includes ex-dividend dates up to today.')

div_cal_key = f'div_cal_{exch}_{selected_year}'
df = load_data(div_cal_key)
# The page projects next year's calendar from this year's ex-dates
df['date'] = project_to_next_year(df['date'], market=market)
# Exchange holidays in the projected year, marked red on the calendar like weekends with the name on hover
closed_dates = market_holidays(market, [projected_year])
df = add_yield(df)

div_score_df = load_data(div_score_key)

syariah_only = False
if sl == 'JKSE':
    _syariah = syariah_symbols(div_score_df)
    if _syariah is None:
        logger.warning(f'{div_score_key} has no symbol/is_syariah columns; Syariah filter hidden')
    else:
        # Seeded here, where the toggle is drawn, so ?syariah=1 never carries over to S&P500
        seed_syariah(st.session_state, st.query_params)
        syariah_only = controls.toggle('Syariah only', key=SYARIAH_KEY)
        if syariah_only:
            # Filter by membership rather than merging, so duplicate score rows cannot duplicate dividend events
            df = df[df['symbol'].isin(_syariah)]
# Off, or no toggle (S&P500, missing flags), leaves it out of the URL
if syariah_only:
    st.query_params['syariah'] = '1'
else:
    st.query_params.pop('syariah', None)

if df.empty:
    # The calendar charts cannot be drawn without at least one dividend date
    st.info('No dividend data available for this selection.')
    st.stop()


COLOR_NOTE = ('Darker green means a higher dividend yield. '
              ':red[Red dates] are weekends and exchange holidays; hover a holiday for its name.')


if view_control == 'Full Year':
    # One fixed 4x3 image, color key and title underneath, so it can be screenshotted and shared as is.
    # Sized to fill the content width beside the open sidebar on a 1440px-wide (13" MacBook) window
    # while the whole grid still fits in one screen height
    # In a white card like the other views, as wide as the image; the chart itself stays transparent.
    # Phones get two months per row instead of four, so the grid fits the screen width
    with ui.card('cal-year', width='content'):
        st.altair_chart(
            full_year_chart(df, sl, closed_dates, f'Dividend Calendar {projected_year} · {sl}', phone=is_phone()),
            width='content', theme=None,
        )
    # Below the image, so the grid still starts as high and fits the first screen. The image is the
    # same chart rendered on the server (server.py's /share/calendar routes) with the site name on it
    _share = share.parse_share_id(share.make_share_id(exch, selected_year, syariah=syariah_only))
    ui.share_bar(
        share.image_path(_share.share_id), share.share_path(_share.share_id),
        filename=share.share_filename(_share), text=share.share_text(_share), title=share.share_title(_share),
        key='cal_share',
    )
    st.caption(f'{COLOR_NOTE} {projection_note}')

    st.subheader('Dividend statistics')

    ui.kpi_row([
        ui.kpi('Dividends', f'{len(df):,}'),
        ui.kpi('Average yield', f"{df['yield'].mean():.2f}%"),
        ui.kpi('Median yield', f"{df['yield'].median():.2f}%"),
    ], columns=3)

    st.caption(highest_yield_caption(df))

    charts = st.columns(2, gap='medium')
    with charts[0], ui.card('cal-year-months'):
        card_heading('Dividends and average yield per month')
        combo = yield_combo_chart(yield_summary(df, 'month'), 'month_name:N', 'Month', sort=list(calendar.month_abbr[1:]))
        st.altair_chart(combo, width='stretch', theme=None)
    with charts[1], ui.card('cal-year-yields'):
        card_heading('Yield distribution', note='Dashed line: average yield')
        st.altair_chart(yield_histogram(df), width='stretch', theme=None)

    # Frequency covers the whole year
    with ui.card('cal-year-frequency'):
        card_heading('Payout frequency per year')
        payout_frequency_table(df)

elif view_control == 'Month Tables':
    # Month tables in the same 4x3 order as the calendar, each ranked by yield. No subheader and compact
    # tables, so all twelve fit the first screen; the month names head the cards
    for first_month in (1, 5, 9):
        row = st.columns(4, gap='small')
        for col, month in zip(row, range(first_month, first_month + 4)):
            with col, ui.card(f'cal-table-{month}', gap='xsmall'):
                month_table = prep_div_table(df, month, market=market)
                # The month's total, since the table shows only its first five rows
                count = len(month_table)
                card_heading(calendar.month_name[month], chip=f"{count} dividend{'' if count == 1 else 's'}" if count else '')
                if month_table.empty:
                    st.caption('No ex-dividend dates.')
                else:
                    # Five rows per table, so the twelve months stay scannable; the rest scrolls inside the table.
                    # Rank (the row order already ranks by yield) and Price are left out so four tables fit across
                    table(month_table, key=f'cal_month_table_{month}', hide_index=True, visible_rows=5, bare=True,
                          compact=True, column_order=['url_link', 'ex_date', 'div_yield', 'dividend'],
                          column_config=column_config)
    st.caption(projection_note)

else:
    month_df = df[df['date'].dt.month == month_index]

    # Calendar card on the left, month numbers on the right; the right column wraps below on narrow screens
    grid_pane, side_pane = ui.split('cal-month', wide_left=True)
    # 8px between heading, grid and colour key, so a six-week month fits the first screen
    with grid_pane, ui.card('cal-grid', gap=8):
        with st.container(horizontal=True, vertical_alignment='center'):
            card_heading(f'{select_month} {projected_year}')
            st.button('Previous', key='cal_prev', icon=':material/chevron_left:', disabled=month_index == 1,
                      on_click=shift_month, args=(st.session_state, -1))
            st.button('Next', key='cal_next', icon=':material/chevron_right:', icon_position='right',
                      disabled=month_index == 12, on_click=shift_month, args=(st.session_state, 1))
        cells = cg.month_cells(df, projected_year, month_index, closed_dates, today=datetime.today().date())
        ui.render(cg.month_grid_html(cells, sl, market, SITE_URL))
        ui.render(cg.legend_html(sl))
    with grid_pane:
        ui.render(
            '<p class="pdx-note"><span class="pdx-tone-down">Red dates</span> are weekends and exchange holidays; '
            f'hover a holiday for its name and a ticker for its yield and dividend. {ui.esc(projection_note)}</p>'
        )

    with side_pane:
        if month_df.empty:
            st.info(f'No ex-dividend dates in {select_month}, so there are no statistics for this month.')
        else:
            ui.kpi_row([
                ui.kpi('Dividends', f'{len(month_df):,}'),
                ui.kpi('Average yield', f"{month_df['yield'].mean():.2f}%"),
                ui.kpi('Median yield', f"{month_df['yield'].median():.2f}%"),
            ], columns=3)
            with ui.card('cal-month-table'):
                card_heading(f'Ex-dates in {select_month}', note='Ranked by yield')
                month_table = prep_div_table(df, month_index, market=market)
                # Default height shows ten rows; the rest of the month scrolls inside the table
                table(month_table, key='cal_month_table', hide_index=True, bare=True, column_config=column_config)
                if len(month_table) > 10:
                    st.caption(f'{len(month_table)} dividends this month, ranked by yield. Scroll the table to see them all.')

    if not month_df.empty:
        st.caption(highest_yield_caption(month_df))
