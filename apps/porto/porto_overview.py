import os
import html
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import calendar
import redis
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from st_vortree import st_vortree
from st_supabase_connection import SupabaseConnection

import harvest.plot as hp
import harvest.data as hd
import harvest.portfolio as hpf
from harvest import analytics
from harvest import chart_style as cs
from harvest import page_ui as ui
from harvest.screener_table import table
from harvest.utils import setup_logging

# Must be the very first Streamlit command
st.set_page_config(page_title='Portfolio Analytics - Panen Dividen', layout='wide')
hp.enable_chart_theme()

PROJECTION_MAX_GROWTH = 50.0  # upper bound for the income growth input (%)
DIVIDEND_FETCH_WORKERS = 8
# How each input method is named in the GA portfolio_load event
_GA_METHODS = {'Form': 'form', 'Upload CSV': 'csv', 'Paste from Stockbit': 'stockbit'}


def render_dividend_timeline(div_lists: list[pd.DataFrame], view_type: str) -> None:
    """Render timeline views without controlling the rest of the page flow."""
    all_divs = pd.concat(div_lists, ignore_index=True)
    all_divs['total_dividend'] = (
        all_divs['Lot'] * all_divs['adjDividend'] * 100
    ).astype('int')
    all_divs['Date'] = pd.to_datetime(all_divs['date']).dt.tz_localize(None)
    all_divs['month'] = all_divs['Date'].dt.month

    month_div = all_divs.groupby('month')['total_dividend'].sum().reset_index()
    month_div['month_name'] = month_div['month'].map(lambda month: calendar.month_name[month])

    if view_type == 'Calendar':
        calendar_year = datetime.today().year - 1

        def normalize_calendar_year(date):
            try:
                return date.replace(year=calendar_year)
            except ValueError:
                return date.replace(year=calendar_year, day=28)

        calendar_df = all_divs.copy(deep=True)
        calendar_df['date'] = calendar_df['Date'].map(normalize_calendar_year)
        calendar_df['symbol'] = calendar_df['Symbol']
        st.altair_chart(hp.plot_dividend_calendar(calendar_df), width='stretch', theme=None)
    elif view_type == 'Monthly bar':
        bar_cols = st.columns([1, 2])
        with bar_cols[0]:
            table(
                month_div[['month_name', 'total_dividend']],
                key='porto_month_table',
                column_config={
                    'month_name': 'Month',
                    'total_dividend': st.column_config.NumberColumn(
                        'Total Div (IDR)', format='%,d'
                    ),
                },
                hide_index=True,
                width='stretch',
            )

        with bar_cols[1]:
            month_bar = alt.Chart(month_div).mark_bar(
                cornerRadiusTopLeft=5, cornerRadiusTopRight=5
            ).encode(
                x=alt.X('month_name:N', sort=month_div['month_name'].tolist(), title='Month'),
                y=alt.Y('total_dividend:Q', title='Total Dividend (IDR)'),
                color=alt.value(cs.CHART_PRIMARY),
                tooltip=['month_name', alt.Tooltip('total_dividend', format=',d')],
            ).properties(height=300)
            st.altair_chart(month_bar, width='stretch', theme=None)
    else:
        for first_month in (1, 5, 9):
            month_cols = st.columns(4)
            for column, month in zip(month_cols, range(first_month, first_month + 4)):
                monthly_payments = all_divs[all_divs['month'] == month]
                column.markdown(f'**{calendar.month_name[month]}**')
                column.dataframe(
                    monthly_payments[['Symbol', 'total_dividend']].sort_values(
                        'total_dividend', ascending=False
                    ),
                    hide_index=True,
                    width='stretch',
                    column_config={
                        'total_dividend': st.column_config.NumberColumn('Div', format='%,d'),
                    },
                    height=200,
                )


@st.cache_resource
def get_logger(name, level=logging.INFO):

    logger = setup_logging(name, level)
    return logger

logger = get_logger('porto')


@st.cache_resource(show_spinner=False)
def get_db_connection() -> SupabaseConnection:
    """
    Establish and cache a connection to the Supabase database.

    Returns:
        SupabaseConnection: Authenticated connection to Supabase
    """
    conn = st.connection("supabase", type=SupabaseConnection)
    conn.auth.sign_in_with_password(
        {
            "email": st.secrets["connections"]["supabase"]["EMAIL_ADDRESS"],
            "password": st.secrets["connections"]["supabase"]["PASSWORD"],
        }
    )
    logger.info('connection to supabase established')
    return conn


def run_db(operation):
    """Run ``operation(conn)``; if the cached connection fails (e.g. expired session), reconnect once."""
    try:
        return operation(get_db_connection())
    except Exception:
        logger.warning('Supabase call failed; reconnecting and retrying once', exc_info=True)
        get_db_connection.clear()
        return operation(get_db_connection())


def get_user_record(conn: SupabaseConnection, user_email: str) -> dict | None:
    """The user's saved row (portfolio and income goal), or None if they have never saved anything."""
    # select("*") so the page still loads before the goal columns exist (pipeline/porto_goals.sql).
    user_in_db = conn.table("users").select("*").eq("email", user_email).execute()
    if len(user_in_db.data) > 0:
        logger.info('user record found in db')
        return user_in_db.data[0]
    else:
        logger.info('user has nothing saved in db')
        return None


def update_user_portfolio(conn: SupabaseConnection, portfolio: dict, user_email: str) -> None:

    conn.table("users").upsert(
        {"email": user_email, "portfolio": portfolio, 'modified_at': datetime.now().isoformat()},
        on_conflict="email",
    ).execute()
    logger.info('portfolio updated in db')


def update_user_goals(conn: SupabaseConnection, target_income: int, benchmark_yield: float, user_email: str) -> None:
    # Upsert only touches the columns sent, so a saved portfolio is left as it is.
    conn.table("users").upsert(
        {
            "email": user_email,
            "target_income": target_income,
            "benchmark_yield": benchmark_yield,
            'modified_at': datetime.now().isoformat(),
        },
        on_conflict="email",
    ).execute()
    logger.info('income goal updated in db')


DEFAULT_TARGET = 240        # IDR million a year
DEFAULT_BENCHMARK = 6.35    # % yield
TARGET_BOUNDS = (1, 10_000)
BENCHMARK_BOUNDS = (0.01, 99.99)


def goals_from_record(record: dict | None) -> dict:
    """Saved goal values from a user row, falling back to the defaults and kept inside the inputs' bounds."""
    record = record or {}
    goals = {'porto_saved_target': DEFAULT_TARGET, 'porto_saved_benchmark': DEFAULT_BENCHMARK}
    try:
        if record.get('target_income') is not None:
            goals['porto_saved_target'] = min(max(int(round(float(record['target_income']))), TARGET_BOUNDS[0]), TARGET_BOUNDS[1])
        if record.get('benchmark_yield') is not None:
            goals['porto_saved_benchmark'] = min(max(round(float(record['benchmark_yield']), 2), BENCHMARK_BOUNDS[0]), BENCHMARK_BOUNDS[1])
    except (TypeError, ValueError):
        logger.warning('Ignoring malformed saved income goal: %r', record, exc_info=True)
    return goals


def save_goals() -> None:
    """on_change for the goal inputs: remember them for this session and, when logged in, in the cloud."""
    target = st.session_state['porto_target']
    benchmark = st.session_state['porto_benchmark']
    st.session_state['porto_saved_target'] = target
    st.session_state['porto_saved_benchmark'] = benchmark
    if not st.user.is_logged_in:
        return
    try:
        run_db(lambda conn: update_user_goals(conn, target, benchmark, st.user.email))
        st.toast('Income goal saved.', icon=':material/cloud_done:')
    except Exception:
        logger.exception('Failed to save income goal')
        st.toast('Your income goal could not be saved to the cloud.', icon=':material/warning:')


@st.cache_resource
def connect_redis(redis_url):
    r = redis.from_url(redis_url, socket_connect_timeout=10, socket_timeout=30, socket_keepalive=True, retry_on_timeout=True)
    return r


# --- UI Styling ---
st.html("""
<style>
    /* Less empty space above the header, so the holdings table fits the first screen */
    [data-testid="stMainBlockContainer"] {
        padding-top: 3.5rem;
    }

    h1 {
        font-weight: 700 !important;
        color: color-mix(in srgb, var(--text-color) 78%, #16845b);
        letter-spacing: -0.035em;
        padding-bottom: 0.35rem;
    }

    /* KPI row: white tiles like the screener's cards; the income tile leads in the brand green */
    .porto-kpis {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
        gap: 12px;
        margin-bottom: 0.5rem;
        font-variant-numeric: tabular-nums;
    }
    @media (min-width: 1100px) {
        .porto-kpis { grid-template-columns: 1.3fr 1fr 1fr 1fr 1.1fr; }
    }
    /* Each tile keeps its accent colour from the earlier design as a strip along the top */
    .porto-kpi {
        --accent: #16845b;
        background: #ffffff;
        border: 1px solid #dbe3df;
        border-top: 3px solid var(--accent);
        border-radius: 16px;
        padding: 14px 16px;
        display: flex;
        flex-direction: column;
        gap: 4px;
        min-width: 0;
    }
    .porto-kpi-label {
        font-size: 11.5px;
        font-weight: 800;
        letter-spacing: .06em;
        text-transform: uppercase;
        color: #5c6d66;
    }
    .porto-kpi-value {
        font-size: clamp(1.25rem, 1.8vw, 1.6rem);
        font-weight: 800;
        letter-spacing: -.02em;
        line-height: 1.15;
        color: #10251d;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .porto-kpi-note {
        font-size: 12.5px;
        font-weight: 700;
        color: #5c6d66;
        margin-top: auto;
    }
    .porto-kpi-note.up { color: #15803d; }
    .porto-kpi-note.down { color: #c2410c; }

    .porto-kpi.income { --accent: #149766; }
    .porto-kpi.target { --accent: #d39219; }
    .porto-kpi.yield { --accent: #2878c8; }
    .porto-kpi.invested { --accent: #7656b5; }
    .porto-kpi.market { --accent: #168f9c; }

    .porto-kpi.lead { background: #073f2e; border-color: #073f2e; border-top-color: var(--accent); }
    .porto-kpi.lead .porto-kpi-label { color: #a7c7b8; }
    .porto-kpi.lead .porto-kpi-value { color: #ffffff; font-size: clamp(1.45rem, 2.2vw, 1.95rem); }
    .porto-kpi.lead .porto-kpi-note { color: #d7f35a; }

    .porto-kpi-bar { height: 6px; border-radius: 3px; background: #e2e9e5; overflow: hidden; margin: 4px 0 2px; }
    .porto-kpi-bar span { display: block; height: 100%; border-radius: 3px; background: var(--accent); }
    .porto-kpi-bar.done span { background: #15803d; }

    @media (max-width: 640px) {
        .porto-kpis { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
        .porto-kpi.lead { grid-column: 1 / -1; }
        .porto-kpi { padding: 12px 14px; }
    }
</style>
""")

def kpi_tile(label, value, note=None, change=None, lead=False, progress=None, accent=''):
    """One KPI tile's markup. change colours the note (gain green, loss orange); progress (0-100+)
    draws a bar under the value; accent ('income', 'target', 'yield', 'invested' or 'market') picks
    the colour of the strip along the top."""
    note_cls = ''
    if change is not None and change != 0:
        note_cls = ' up' if change > 0 else ' down'
    note_html = f'<div class="porto-kpi-note{note_cls}">{html.escape(note)}</div>' if note else ''
    bar_html = ''
    if progress is not None:
        width = max(0.0, min(100.0, progress))
        done = ' done' if progress >= 100 else ''
        bar_html = (f'<div class="porto-kpi-bar{done}" role="progressbar" aria-valuenow="{width:.0f}" '
                    f'aria-valuemin="0" aria-valuemax="100"><span style="width:{width:.1f}%"></span></div>')
    return (
        f'<div class="porto-kpi{" lead" if lead else ""}{f" {accent}" if accent else ""}">'
        f'<div class="porto-kpi-label">{html.escape(label)}</div>'
        f'<div class="porto-kpi-value" title="{html.escape(value)}">{html.escape(value)}</div>'
        f'{bar_html}{note_html}</div>'
    )

if 'porto_df' not in st.session_state:
    if st.user.is_logged_in:
        try:
            record = run_db(lambda conn: get_user_record(conn, st.user.email))
            data = record.get('portfolio') if record else None
            st.session_state['porto_df'] = hpf.normalize_portfolio(data) if data else None
            st.session_state.update(goals_from_record(record))
        except Exception:
            logger.exception('Failed to load cloud portfolio')
            st.warning('Your cloud portfolio could not be loaded. You can still enter a portfolio locally.')
            st.session_state['porto_df'] = None
    else:
        st.session_state['porto_df'] = None

# Saved goals live under non-widget keys, so they survive reruns where the goal inputs aren't drawn.
st.session_state.setdefault('porto_saved_target', DEFAULT_TARGET)
st.session_state.setdefault('porto_saved_benchmark', DEFAULT_BENCHMARK)

# Keep the input panel open until a portfolio exists, regardless of reruns
data_input_expand_flag = st.session_state['porto_df'] is None


# --- Header ---
# One row: title on the left, actions on the right, so the holdings table fits the first screen.
with st.container(horizontal=True, vertical_alignment='center', gap='small'):
    if st.user.is_logged_in:
        porto_subtitle = f"Welcome back, {st.user.name.split()[0]}! Here's your harvest overview for today."
    else:
        porto_subtitle = 'Analyze your portfolio performance and dividend growth.'
    ui.page_title('Portfolio Analytics', porto_subtitle, subtitle_inline=True)

    with st.container(horizontal=True, horizontal_alignment='right', vertical_alignment='center',
                      gap='xsmall', width='content'):
        # Filled once market data has loaded, further down the script
        goal_slot = st.container(width='content')
        if st.user.is_logged_in:
            if st.session_state.get('porto_df') is not None:
                if st.button('Sync to cloud', icon=':material/cloud_upload:', width='content'):
                    try:
                        payload = hpf.portfolio_to_records(st.session_state['porto_df'])
                        run_db(lambda conn: update_user_portfolio(conn, payload, st.user.email))
                        st.toast('Portfolio synced to the cloud.', icon=':material/cloud_done:')
                    except Exception:
                        logger.exception('Failed to sync cloud portfolio')
                        st.toast('Portfolio sync failed. Your local portfolio is unchanged.', icon=':material/warning:')
            st.button('Log out', icon=':material/logout:', on_click=st.logout, width='content')
        else:
            st.button('Log in with Google', icon=':material/login:', on_click=lambda: st.login('google'), width='content')


with st.expander('Portfolio data', icon=':material/edit_note:', expanded=data_input_expand_flag):

    method = st.segmented_control(
        'Import method',
        ['Form', 'Upload CSV', 'Paste from Stockbit'],
        default='Form',
        required=True,
        key='porto_import_method',
    )
    method_help = {
        'Form': 'Edit holdings directly. Lots are in units of 100 shares; average price is per share.',
        'Upload CSV': 'CSV with columns Symbol, Available Lot and Average Price.',
        'Paste from Stockbit': 'Copy the holdings table from the Stockbit portfolio page and paste it here.',
    }
    st.caption(method_help[method])

    with st.form('portfolio_input_form', border=False):
        if method == 'Upload CSV':
            uploaded_file = st.file_uploader('Select your portfolio CSV', type='csv')
            if uploaded_file:
                st.session_state['porto_file'] = uploaded_file
            
        elif method == 'Paste from Stockbit':
            raw = st.text_area('Stockbit holdings table', height=200, placeholder='BBCA 10 ... 9,500 ...')
        
        elif method == 'Form':
            if st.session_state['porto_df'] is None:
                # Load default template from the data folder
                try:
                    example_df = pd.read_csv('data/porto_sample1.csv')
                except Exception:
                    example_df = pd.DataFrame(columns=['Symbol', 'Available Lot', 'Average Price'])
                    example_df.loc[0] = ['BBCA', 10, 10000]
            else:
                example_df = st.session_state['porto_df'].copy(deep=True)
            
            example_df = example_df.reset_index(drop=True)
            edited_df = st.data_editor(example_df, num_rows='dynamic', hide_index=True, width='stretch')

        submit = st.form_submit_button('Load portfolio', icon=':material/upload:', type='primary', width='stretch')
        
        if submit:
            submitted_df = None
            if method == 'Upload CSV':
                porto_file = st.session_state.get('porto_file')
                if porto_file is None or porto_file == 'EMPTY':
                    st.error('Select a CSV file before loading your portfolio.')
                else:
                    try:
                        porto_file.seek(0)
                        uploaded_df = pd.read_csv(porto_file, sep=',', dtype='str')
                        submitted_df = hpf.normalize_portfolio(uploaded_df)
                    except Exception as e:
                        st.error(f'Could not load the CSV: {e}')
                        logger.exception('CSV upload parsing failed')

            elif method == 'Paste from Stockbit':
                try:
                    submitted_df = hpf.parse_raw_portfolio(raw)
                except Exception as e:
                    st.error(f'Could not parse the pasted portfolio: {e}')
                    logger.exception('Paste Raw parsing failed')

            elif method == 'Form':
                try:
                    submitted_df = hpf.normalize_portfolio(edited_df)
                except Exception as e:
                    st.error(f'Could not load the form data: {e}')

            if submitted_df is not None:
                st.session_state['porto_df'] = submitted_df
                # Toast stays visible even after the input panel collapses
                st.toast(f'Loaded {len(submitted_df)} portfolio holdings.', icon=':material/check_circle:')
                logger.info(f'Porto data submitted via {method}: {len(submitted_df)} holdings')
                analytics.track('portfolio_load', method=_GA_METHODS.get(method, method),
                                holdings=len(submitted_df))
                # Rerun so the input panel collapses and the dashboard comes into view
                st.rerun()


def fetch_dividend_history(stock: str):
    """Return a stock's dividend history, or None when it has none or the lookup fails."""
    try:
        return hd.get_dividend_history_single_stock_dag(stock)
    except Exception as e:
        logger.warning('Dividend history lookup failed for %s: %s', stock, e)
        return None


def fetch_live_profiles(symbols: list[str]) -> pd.DataFrame | None:
    """Fetch FMP profiles for symbols missing from the cache, with the pipeline's dividend definition."""
    market_symbols = [f'{symbol}.JK' for symbol in symbols]
    try:
        live_profiles = hd.get_company_profile(market_symbols)
    except Exception as e:
        logger.warning('Live company profile fallback failed for %s: %s', ', '.join(market_symbols), e)
        return None
    if live_profiles is None or live_profiles.empty:
        return None

    live_profiles = hpf.with_symbol_column(live_profiles)
    # Match the pipeline's definition: latest finalized fiscal-year sum
    with ThreadPoolExecutor(max_workers=DIVIDEND_FETCH_WORKERS) as pool:
        histories = list(pool.map(fetch_dividend_history, [f'{s}.JK' for s in live_profiles['Symbol']]))
    live_profiles['lastDiv'] = [
        hpf.annual_dividend_from_history(history, fmp_last_div)
        for history, fmp_last_div in zip(histories, live_profiles['lastDiv'])
    ]
    return live_profiles


@st.cache_data(max_entries=64, ttl=60*60)
def get_company_profile_data(porto):
    porto = hpf.normalize_portfolio(porto)
    redis_url = os.environ.get('REDIS_URL')
    if not redis_url:
        raise EnvironmentError('REDIS_URL environment variable is not set.')

    try:
        r = connect_redis(redis_url)
        raw = r.get('div_score_jkse')
    except Exception as e:
        raise ConnectionError(f'Failed to connect to Redis or fetch data: {e}') from e

    if raw is None:
        raise ValueError('No data found in Redis for key "div_score_jkse". Please ensure the data pipeline has run.')

    profiles = hpf.parse_company_profiles(raw)

    missing_symbols = porto.loc[~porto['Symbol'].isin(profiles['Symbol']), 'Symbol'].tolist()
    if missing_symbols:
        live_profiles = fetch_live_profiles(missing_symbols)
        if live_profiles is not None:
            profiles = pd.concat(
                [profiles, live_profiles[['Symbol'] + hpf.PROFILE_COLUMNS]],
                ignore_index=True,
            ).drop_duplicates(subset='Symbol', keep='first')

    return hpf.merge_market_data(porto, profiles)


@st.cache_data(max_entries=64, ttl=60*60)
def get_dividend_data(porto):
    """Fetch dividend histories for all holdings in parallel, excluding special dividends."""
    stock_list = [x + '.JK' for x in porto['Symbol']]
    with ThreadPoolExecutor(max_workers=DIVIDEND_FETCH_WORKERS) as pool:
        histories = pool.map(fetch_dividend_history, stock_list)

    divs = {}
    for stock, div_df in zip(stock_list, histories):
        if div_df is None:
            logger.info(f'stock {stock} does not have dividend history')
            continue
        if 'dividend_type' in div_df.columns:
            div_df = div_df[div_df['dividend_type'] != 'special']
        divs[stock] = div_df
    return divs


if st.session_state.get('porto_df') is None:
    st.info('Upload or enter your portfolio data above to get started.')
    st.stop()

try:
    st.session_state['porto_df'] = hpf.normalize_portfolio(st.session_state['porto_df'])
except ValueError as e:
    st.error(f'Your portfolio could not be loaded: {e}')
    st.stop()

try:
    df, unknown_symbols = get_company_profile_data(st.session_state['porto_df'])
    df, invalid_symbols = hpf.validate_market_data(df)
except (ConnectionError, EnvironmentError) as e:
    st.error(f'**Connection error:** {e}')
    logger.exception('Failed to connect to data source')
    st.stop()
except ValueError as e:
    st.error(f'**Data error:** {e}')
    logger.exception('Data error in company profile fetch')
    st.stop()
except KeyError as e:
    st.error(f'**Schema error:** Missing expected column {e}')
    logger.exception('Schema mismatch in company profile data')
    st.stop()
except Exception as e:
    st.error(f'**Unexpected error loading company profile data:** {e}')
    logger.exception('Unexpected error in get_company_profile_data')
    st.stop()

excluded_symbols = unknown_symbols + invalid_symbols
if excluded_symbols:
    st.warning(
        f'Market data is unavailable for **{", ".join(excluded_symbols)}**. '
        'These holdings are excluded from the totals below; check the symbols in Portfolio data.',
        icon=':material/warning:',
    )

try:
    divs = get_dividend_data(st.session_state['porto_df'])
except Exception as e:
    st.warning(f'Could not load dividend history: {e}. Some features may be limited.')
    logger.exception('Failed to load dividend data')
    divs = {}

# --- Goals (in the header's action row) ---
with goal_slot:
    with st.popover('Income goal', icon=':material/flag:'):
        st.session_state.setdefault('porto_target', st.session_state['porto_saved_target'])
        st.session_state.setdefault('porto_benchmark', st.session_state['porto_saved_benchmark'])
        target = st.number_input(
            'Target annual income (IDR million)',
            step=1, min_value=TARGET_BOUNDS[0], max_value=TARGET_BOUNDS[1],
            format='%d',
            key='porto_target',
            on_change=save_goals,
            help='The yearly dividend income you are working towards',
        )
        baseline = st.number_input(
            'Benchmark yield (%)',
            step=0.01, min_value=BENCHMARK_BOUNDS[0], max_value=BENCHMARK_BOUNDS[1],
            key='porto_benchmark',
            on_change=save_goals,
            help='Yield to compare against, e.g. a government bond or deposit rate',
        )
        if st.user.is_logged_in:
            st.caption(':material/cloud_done: Saved to your account when you change it.')
        else:
            st.caption(':material/info: Log in to keep your goal between visits.')

df = hpf.enrich_holdings(df)
summary = hpf.summarize_portfolio(df, target)
annual_dividend = summary['annual_dividend']
total_investment = summary['total_invested']
total_yield_on_cost = summary['yield_on_cost']

df_display = df[['Symbol', 'Available Lot', 'avg_price', 'total_invested', 'div_rate', 'last_price',
                 'yield_on_cost', 'yield_on_price', 'total_dividend']].copy(deep=True)


# --- KPIs ---
delta_val = total_yield_on_cost - baseline
market_delta = summary['market_delta']
market_return = market_delta / total_investment * 100 if total_investment else 0.0
st.html('<div class="porto-kpis">' + ''.join([
    kpi_tile(
        'Annual dividend income',
        hpf.format_idr(annual_dividend),
        f'{hpf.format_idr(annual_dividend / 12)} per month',
        lead=True, accent='income',
    ),
    kpi_tile(
        'Goal progress',
        f"{summary['target_progress']:.1f}%",
        f'of {hpf.format_idr(target * 1_000_000)} per year',
        progress=summary['target_progress'], accent='target',
    ),
    kpi_tile(
        'Yield on cost',
        f'{total_yield_on_cost:.2f}%',
        f'{delta_val:+.2f} pts vs {baseline:.2f}% benchmark',
        change=delta_val, accent='yield',
    ),
    kpi_tile(
        'Total invested',
        hpf.format_idr(total_investment),
        f"{len(df)} holdings · {df['sector'].nunique()} sectors",
        accent='invested',
    ),
    kpi_tile(
        'Market value',
        hpf.format_idr(summary['market_value']),
        f'{hpf.format_idr(market_delta, signed=True)} ({market_return:+.2f}%)',
        change=market_delta, accent='market',
    ),
]) + '</div>')


# --- Holdings ---
with ui.card('porto-holdings', gap='xsmall'):

    # Lazy tabs: only compute the treemap layout while its tab is open
    tabs = st.tabs(
        [':material/table: Holdings', ':material/bar_chart: Income by holding', ':material/bubble_chart: Allocation map'],
        key='porto_view_tabs',
        on_change='rerun',
    )

    with tabs[0]:
        with st.container(horizontal=True, horizontal_alignment='distribute', gap='small'):
            st.caption(':material/touch_app: Click a row to see that holding\'s dividend history and 5-year outlook.', width='content')
            st.caption(f':material/update: {hpf.market_data_caption(df)}', width='content')

        cfig = {
            'Symbol': st.column_config.TextColumn('Symbol', pinned=True),
            'Available Lot': st.column_config.NumberColumn('Lots', format='%,d'),
            'avg_price': st.column_config.NumberColumn('Avg price', format='%,d'),
            'last_price': st.column_config.NumberColumn('Market price', format='%,d'),
            'total_invested': st.column_config.NumberColumn('Invested (IDR)', format='%,d'),
            'div_rate': st.column_config.NumberColumn(
                'Dividend / share',
                format='%,.0f',
                help='Total dividend per share for the latest finalized fiscal year (interim + final)'
            ),
            'yield_on_cost': st.column_config.NumberColumn(
                'Yield on cost',
                format='%.2f%%',
                help='Dividend yield based on your average purchase price'
            ),
            'yield_on_price': st.column_config.NumberColumn(
                'Yield on price',
                format='%.2f%%',
                help='Dividend yield based on the current market price'
            ),
            'total_dividend': st.column_config.ProgressColumn(
                'Annual dividend (IDR)',
                format='%,d',
                min_value=0,
                max_value=int(df_display['total_dividend'].max()) or 1,
                help='Bar length is relative to your largest income holding'
            ),
        }

        main_event = table(
            df_display,
            bare=True,
            on_select='rerun',
            selection_mode='single-row',
            column_config=cfig,
            hide_index=True,
            width='stretch',
            key='porto_holdings_table',
        )

    with tabs[1]:
        income_df = df_display.assign(
            share=lambda d: d['total_dividend'] / d['total_dividend'].sum() * 100 if d['total_dividend'].sum() else 0
        ).sort_values('total_dividend', ascending=False)
        income_base = alt.Chart(income_df).encode(
            y=alt.Y('Symbol:N', sort=income_df['Symbol'].tolist(), title=None),
            x=alt.X(
                'total_dividend:Q', title='Annual dividend (IDR)',
                axis=alt.Axis(format='~s', tickCount=5),
                # Headroom for the share labels at the end of the longest bar
                scale=alt.Scale(domain=[0, max(income_df['total_dividend'].max(), 1) * 1.12]),
            ),
        )
        income_bar = income_base.mark_bar(
            color=cs.CHART_PRIMARY, cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height={'band': 0.7},
        ).encode(
            tooltip=[
                alt.Tooltip('Symbol:N', title='Holding'),
                alt.Tooltip('total_dividend:Q', title='Annual dividend (IDR)', format=',.0f'),
                alt.Tooltip('share:Q', title='Share of income (%)', format='.1f'),
                alt.Tooltip('yield_on_cost:Q', title='Yield on cost (%)', format='.2f'),
                alt.Tooltip('yield_on_price:Q', title='Yield on price (%)', format='.2f'),
            ],
        )
        income_labels = income_base.mark_text(align='left', dx=4, color=cs.CHART_MUTED_TEXT, fontSize=11).transform_calculate(
            label="format(datum.share, '.1f') + '%'"
        ).encode(text='label:N')
        st.altair_chart(
            (income_bar + income_labels).properties(height=max(240, 26 * len(income_df))),
            width='stretch',
            theme=None,
        )
        st.caption('Labels show each holding\'s share of annual income. Hover a bar for its yields.')

    if tabs[2].open:
        with tabs[2]:
            value_metric = st.segmented_control(
                'Size by',
                options=['total_invested', 'total_dividend'],
                format_func=lambda x: 'Amount invested' if x == 'total_invested' else 'Annual dividend',
                default='total_invested',
                required=True,
                key='vortree_metric',
            )
            treemap_df = df_display[['Symbol', value_metric]].copy()
            treemap_df['sector'] = df['sector'].values
            st_vortree(
                treemap_df,
                name_col='Symbol',
                value_col=value_metric,
                group_col='sector',
                color_scheme='tableau10',
                show_pct_only=True,
                label_scale=1.5,
                border_color='#24332c',
                border_width=1,
                show_legend=True,
                height=520,
                key='porto_vortree',
            )
            st.caption('Cells are grouped by sector; area shows each holding\'s share.')


if main_event.selection.get('rows'):

    selected = df_display.iloc[main_event.selection['rows'][0]]
    symbol = selected['Symbol']

    with st.expander(f'Dividend history · {symbol}', icon=':material/history:', expanded=True):

        if not divs:
            st.warning('Dividend history could not be loaded. Please check your connection.')
        elif symbol+'.JK' not in divs.keys():
            st.info(f'No dividend history available for **{symbol}**.', icon=':material/event_busy:')
        else:
            try:
                div_df = pd.DataFrame(divs[symbol+'.JK'])

                if div_df.empty or 'date' not in div_df.columns or 'adjDividend' not in div_df.columns:
                    st.info(f'Dividend history for **{symbol}** has no payable records.', icon=':material/event_busy:')
                else:
                    div_hist_cols = st.columns([2, 5])
                    with div_hist_cols[0]:
                        table(
                            div_df[['date', 'adjDividend']],
                            key=f'porto_div_history_{symbol}',
                            column_config={
                                'date': st.column_config.DateColumn('Ex-date'),
                                'adjDividend': st.column_config.NumberColumn('Dividend / share', format='%,.1f')
                            },
                            height=420,
                            hide_index=True
                        )

                    with div_hist_cols[1]:
                        try:
                            stats = hd.calc_div_stats(hd.preprocess_div(div_df))
                            div_bar = hp.plot_dividend_history(
                                div_df,
                                extrapolote=True,
                                n_future_years=5,
                                last_val=selected['div_rate'],
                                inc_val=stats['historical_mean_flat']
                            )
                            st.altair_chart(div_bar, width="stretch", theme=None)
                        except Exception as e:
                            st.warning(f'Could not render the dividend history chart: {e}')
                            logger.exception(f'Dividend history chart failed for {symbol}')
            except Exception as e:
                st.error(f'Failed to display dividend history for {symbol}: {e}')
                logger.exception(f'Dividend history display error for {symbol}')

with st.expander('Sector exposure', icon=':material/donut_small:', expanded=False):

    sector_df = (
        df.groupby('sector')['total_dividend'].sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    total_income = sector_df['total_dividend'].sum()
    sector_df['share'] = sector_df['total_dividend'] / total_income * 100 if total_income else 0.0
    sector_df['holdings'] = sector_df['sector'].map(df['sector'].value_counts())

    sector_cols = st.columns([3, 2])
    with sector_cols[0]:
        st.markdown('**Dividend by sector**')
        st.caption(
            f'{len(sector_df)} sectors · IDR {total_income:,.0f} a year. '
            'Click a row to see its holdings.'
        )
        sector_event = table(
            sector_df[['sector', 'holdings', 'total_dividend', 'share']],
            on_select='rerun',
            selection_mode='single-row',
            hide_index=True,
            width='stretch',
            key='porto_sector_table',
            column_config={
                'sector': st.column_config.TextColumn('Sector'),
                'holdings': st.column_config.NumberColumn('Stocks', format='%d', width='small'),
                'total_dividend': st.column_config.NumberColumn('Dividend (IDR)', format='%,d'),
                'share': st.column_config.ProgressColumn(
                    'Share',
                    format='%.1f%%',
                    min_value=0,
                    max_value=float(sector_df['share'].max()) or 1.0,
                    help='Bar length is relative to your largest income sector',
                ),
            },
        )

    with sector_cols[1]:
        selected_rows = sector_event.selection.rows
        if not selected_rows:
            st.markdown('**Income mix**')
            st.caption('Share of your annual dividend from each sector.')
            sector_colors = [
                cs.CHART_CATEGORY_RANGE[i % len(cs.CHART_CATEGORY_RANGE)] for i in range(len(sector_df))
            ]
            donut_base = alt.Chart(sector_df).encode(
                theta=alt.Theta('total_dividend:Q', stack=True),
                order=alt.Order('total_dividend:Q', sort='descending'),
            )
            # Radii follow the plot size so the ring never outgrows a narrow column
            donut = donut_base.mark_arc(
                innerRadius=alt.ExprRef('min(width, height) * 0.3'),
                outerRadius=alt.ExprRef('min(width, height) * 0.5 - 4'),
                stroke='white',
                strokeWidth=2,
            ).encode(
                color=alt.Color(
                    'sector:N',
                    scale=alt.Scale(domain=sector_df['sector'].tolist(), range=sector_colors),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip('sector:N', title='Sector'),
                    alt.Tooltip('total_dividend:Q', title='Annual dividend (IDR)', format=',.0f'),
                    alt.Tooltip('share:Q', title='Share of income (%)', format='.1f'),
                ],
            )
            center_base = alt.Chart(pd.DataFrame({'total': [f'IDR {total_income / 1e6:,.1f}M'], 'unit': ['per year']}))
            center = (
                center_base.mark_text(dy=-8, fontSize=15, fontWeight='bold', color=cs.CHART_TEXT).encode(text='total:N')
                + center_base.mark_text(dy=11, fontSize=11, color=cs.CHART_MUTED_TEXT).encode(text='unit:N')
            )
            st.altair_chart(
                (donut + center).properties(height=240).configure_view(stroke=None),
                width='stretch',
                theme=None,
            )
            # HTML legend wraps on narrow columns instead of clipping like a Vega legend
            legend_items = ''.join(
                f'<span style="display:inline-flex;align-items:center;gap:6px;margin:2px 12px 2px 0;'
                f'font-size:0.8rem;color:{cs.CHART_TEXT};white-space:nowrap">'
                f'<span style="width:10px;height:10px;border-radius:50%;background:{color};flex:none"></span>'
                f'{html.escape(str(name))} <span style="color:{cs.CHART_MUTED_TEXT}">{share:.1f}%</span></span>'
                for name, share, color in zip(sector_df['sector'], sector_df['share'], sector_colors)
            )
            st.markdown(f'<div style="display:flex;flex-wrap:wrap">{legend_items}</div>', unsafe_allow_html=True)
        else:
            sector_name = sector_df['sector'].iloc[selected_rows[0]]
            sector_row = sector_df.iloc[selected_rows[0]]
            st.markdown(f'**{sector_name} holdings**')
            st.caption(
                f'{int(sector_row["holdings"])} stock{"s" if sector_row["holdings"] != 1 else ""} · '
                f'{sector_row["share"]:.1f}% of your dividend income. Click the row again to see the mix.'
            )
            table(
                df[df['sector'] == sector_name][['Symbol', 'total_dividend']].sort_values('total_dividend', ascending=False),
                key='porto_sector_holdings_table',
                hide_index=True,
                width='stretch',
                column_config={
                    'total_dividend': st.column_config.NumberColumn('Dividend (IDR)', format='%,d'),
                }
            )

with st.expander('Dividend timeline', icon=':material/calendar_month:', expanded=False):

    view_type = st.segmented_control(
        'View',
        ['Monthly bar', 'Calendar', 'Grid table'],
        default='Monthly bar',
        required=True,
        key='porto_timeline_view',
    )
    st.caption('Payments received in the last 12 months, at your current lot sizes.')

    div_lists = hpf.build_last_year_dividends(df, divs)

    if not div_lists:
        st.info('No dividend payment data was found in the past 12 months.')
    else:
        render_dividend_timeline(div_lists, view_type)

# Project future earnings
with st.expander('Compounding projection', icon=':material/trending_up:', expanded=False):
    st.caption('Estimate future income if every dividend is reinvested and income grows at a steady rate.')

    proj_input_cols = st.columns([1, 1, 3])
    with proj_input_cols[0]:
        number_of_year = st.number_input('Years', value=25, min_value=1, max_value=50)
    with proj_input_cols[1]:
        inc = st.number_input(
            'Expected annual income growth (%)',
            value=round(float(np.clip(summary['yield_on_price'], 0.0, PROJECTION_MAX_GROWTH)), 2),
            min_value=0.0,
            max_value=PROJECTION_MAX_GROWTH,
            step=0.1,
            help=(
                'Defaults to your current yield at market price: reinvesting dividends at '
                "today's prices grows income by roughly this rate. Add expected company "
                'dividend growth on top if you want to include it.'
            ),
        )

    df_future = hpf.project_income(annual_dividend, total_investment, inc, number_of_year)
    target_idr = target * 1_000_000
    reached = df_future[df_future['returns'] >= target_idr]
    if annual_dividend >= target_idr:
        st.markdown(f':material/check_circle: You already earn your goal of **{hpf.format_idr(target_idr)}** a year.')
    elif not reached.empty:
        years_to_goal = int(reached.index[0]) + 1
        st.markdown(
            f':material/flag: At this rate you reach **{hpf.format_idr(target_idr)}** a year in '
            f'**{years_to_goal} year{"s" if years_to_goal > 1 else ""}**.'
        )
    else:
        st.markdown(f':material/flag: At this rate you don\'t reach **{hpf.format_idr(target_idr)}** within {number_of_year} years.')

    base_chart = alt.Chart(df_future)
    return_chart = base_chart.mark_bar(
        color=cs.CHART_PRIMARY, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
    ).encode(
        x=alt.X('years:N', title=None, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y('returns:Q', title='Annual income (IDR)', axis=alt.Axis(format='~s')),
        tooltip=[
            alt.Tooltip('years:N', title='Year'),
            alt.Tooltip('returns:Q', title='Annual income (IDR)', format=',.0f'),
            alt.Tooltip('yield:Q', title='Yield on total cost (%)', format='.2f'),
        ],
    )
    target_rule = alt.Chart(pd.DataFrame({'target': [target_idr]})).mark_rule(
        color=cs.CHART_AMBER, strokeDash=[6, 4], strokeWidth=2,
    ).encode(y='target:Q')
    target_label = alt.Chart(pd.DataFrame({'target': [target_idr], 'label': ['Income goal']})).mark_text(
        align='left', baseline='bottom', dx=4, dy=-4, color=cs.CHART_TEXT, fontSize=11,
    ).encode(y='target:Q', x=alt.value(0), text='label:N')

    future_chart = (return_chart + target_rule + target_label).properties(height=400)
    st.altair_chart(future_chart, width="stretch", theme=None)
