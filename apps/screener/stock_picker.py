import os
import io
import json
import re
import html
import time
import hashlib
import inspect
import logging
import concurrent.futures
from urllib.parse import quote
from pythonjsonlogger.jsonlogger import JsonFormatter

import redis
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from datetime import date, datetime, timedelta

import harvest.plot as hp
from harvest import analytics
import harvest.data as hd
from harvest import chart_style as cs
from harvest import dscore
from harvest.dscore import MC_PENALTY_MIDPOINT
from harvest import page_ui as ui
from harvest import screens
from harvest.screener_table import data_table, screener_table
from harvest.utils import setup_logging
from harvest.viewport import is_phone


st.set_page_config(page_title='Dividend Ranking - Panen Dividen', layout='wide')
hp.enable_chart_theme()
# The title row also holds the market switch and the stock search (filled in further down),
# so the table's own toolbar fits on one line and the search is visible without scrolling.
page_header = st.container(horizontal=True, vertical_alignment='center', gap='medium')
with page_header:
    ui.page_title('Dividend Ranking',
                  'Rank stocks by dividend score, then open any one for its full analysis.')

api_key = os.getenv('FMP_API_KEY')
redis_url = os.getenv('REDIS_URL')
missing_config = [name for name, value in {'FMP_API_KEY': api_key, 'REDIS_URL': redis_url}.items() if not value]
if missing_config:
    st.error(f"Missing required configuration: {', '.join(missing_config)}.")
    st.stop()

# The DScore formula and its constants live in harvest/dscore.py, shared with the static list pages
MIN_VALUATION_OBSERVATIONS = 30
MIN_SECTOR_PEERS = 3
# Ranking styles for the screener table. Each is a different DScore formula over the same factors.
RANK_OPTIONS = ['Balanced', 'Income', 'Growth', 'Potential']
RANK_HELP = {
    'Balanced': (
        'Risk-adjusted projected forward yield: projected 5y dividend yield (growth capped at '
        '+5%/yr, decline floored at -20%/yr, yield capped at 12%), scaled by dividend-track-record '
        'maturity, all 10y dividend cuts compounded, normalized payout sustainability (earnings are capped '
        'at 125% of the historical median margin and payout above 80% is penalized), organic '
        'revenue/income growth (reward up to +25%, decline to -100%), and market cap '
        '(small caps are structurally discounted)'
    ),
    'Income': (
        'Covered current yield: the dividend yield (capped at 15%) scaled by normalized payout '
        'sustainability, with a light discount for past dividend cuts (a skipped year keeps 75% '
        'of the score). Company size and dividend growth are ignored, so smaller high-yielders '
        'can rank high. Stocks with fewer than 3 paying years are scaled down.'
    ),
    'Growth': (
        'Dividend growth rate: the average yearly dividend increase (capped at +15%/yr, weighted '
        'by the share of paying years with a raise), scaled by payout sustainability and organic '
        'revenue/income growth, with lighter discounts for past cuts and small market cap. The '
        'yield itself does not add to the score. Only stocks with a growing dividend, at least 5 '
        'paying years and a yield of at least 1% are scored.'
    ),
    'Potential': (
        'Earnings-backed yield: the latest dividend yield, counted only as far as normalized '
        'earnings cover it at an 80% payout and capped at 12%, scaled by organic revenue/income '
        'growth (reward up to +25%, decline to -100%), with a lighter discount for small market cap. '
        'Past dividend cuts are ignored and the latest dividend is not smoothed, so payers that cut '
        'before but now earn enough to pay well can rank high. Stocks with fewer than 3 paying '
        'years are scaled down.'
    ),
}
# Dividend discount model defaults. Terminal growth is perpetual, so it is capped near
# long-run nominal growth and kept DDM_MIN_SPREAD points below the cost of equity,
# where the Gordon formula stops being hypersensitive to small input changes.
DDM_DEFAULTS = {
    'JKSE':   {'rf': 6.5, 'erp': 7.0, 'g_cap': 5.0},  # ERP includes a country risk premium
    'S&P500': {'rf': 4.5, 'erp': 5.0, 'g_cap': 3.0},
}
DDM_MIN_SPREAD = 3.0
DDM_FALLBACK_GROWTH = 2.5
DDM_RANGE_STEP = 1.0  # points that r and g each move for the low/high range estimate
_RESEARCH_SECTIONS = {
    'dividends': 'Dividends',
    'financials': 'Financials',
    'multiples': 'Multiples',
    'intrinsic-value': 'Intrinsic value',
    'price-technicals': 'Price and technicals',
    'buy-timing': 'Buy timing',
    'compounding': 'Compounding simulation',
}
_RESEARCH_SECTION_KEYS = {label: key for key, label in _RESEARCH_SECTIONS.items()}
# One line under each section heading saying what question the section answers.
_RESEARCH_SECTION_INTROS = {
    'dividends': 'How much the company pays, how reliably, and how fast the payout has grown.',
    'financials': 'Revenue, earnings and margins, and how they are trending.',
    'multiples': "Today's P/E or P/S against the stock's own history, and the price that history implies.",
    'intrinsic-value': 'What the dividend stream is worth under the Gordon growth model, using your assumptions.',
    'price-technicals': 'Price levels, recent returns, moving averages and RSI.',
    'buy-timing': 'Seasonal and ex-dividend price patterns from past years.',
    'compounding': 'What a regular investment with dividends reinvested would have grown to.',
}
### Start of Function definition


@st.cache_resource
def get_logger(name, level=logging.INFO):

    logger = setup_logging(name, level)
    return logger


@st.cache_resource
def connect_redis(redis_url):
    r = redis.from_url(redis_url, socket_connect_timeout=10, socket_timeout=30, socket_keepalive=True, retry_on_timeout=True)
    return r


@st.cache_data(max_entries=4, ttl=60*10, show_spinner='Downloading dividend data')
def get_div_score_table(key='jkse_div_score', show_spinner='Downloading dividend table...'):

    # try from cache from redis first
    start = time.time()

    r = connect_redis(redis_url)
    rjson = r.get(key)

    end = time.time()
    # logger.info(f'redis get {key} took {end-start:.04f} seconds')

    if rjson is not None:
        if isinstance(rjson, bytes) and rjson.startswith(b'PAR1'):
            final_df = pd.read_parquet(io.BytesIO(rjson))
            # logger.info("dividend table loaded from parquet")
        else:
            div_score_json = json.loads(rjson)
            if 'date' in div_score_json:
                last_updated = div_score_json['date']
                logger.info(f'dividend table last updated: {last_updated}')
                final_df = pd.DataFrame(json.loads(div_score_json['content']))
            else:
                final_df = pd.DataFrame(div_score_json)
    else:
        final_df = pd.read_csv('dividend_historical.csv')

    final_df.rename(columns={'symbol': 'stock'}, inplace=True)

    cp_df = hd.get_company_profile(final_df['stock'].to_list())
    final_df.drop(columns=['price'], inplace=True)
    profile_cols = [c for c in ['price', 'changes', 'beta', 'companyName'] if c in cp_df.columns]
    final_df = final_df.drop(columns=[c for c in ['companyName'] if c in final_df.columns])
    final_df = final_df.merge(cp_df[profile_cols], left_on='stock', right_on='symbol')

    return final_df.set_index('stock')


@st.cache_data(max_entries=64, ttl=60 * 60, show_spinner=False)
def get_specific_stock_detail(stock_name, sl):
    """Pure data-fetching function — no UI side-effects so cache is safe to share."""
    start_time = time.time()

    source = 'dag' if sl == 'JKSE' else 'fmp'
    n_share = hd.get_shares_outstanding(stock_name)['outstandingShares'].tolist()[0]
    fin     = hd.get_financial_data(stock_name, source=source)
    cp_df   = hd.get_company_profile([stock_name])

    start_date = '2010-01-01'
    price_df   = hd.get_daily_stock_price(stock_name, start_from=start_date)

    sdf    = hd.get_dividend_history_single_stock(stock_name, source=source)

    end_time = time.time()
    logger.info(f'Total download time for {stock_name}: {end_time-start_time:.04f}')

    return fin, cp_df, price_df, sdf, n_share


def calculate_missing_stats(stock_name, fin, cp_df, price_df, sdf, n_share):
    """
    Calculate metrics for a stock that is not in the pre-computed table.
    """
    stats = {}
    
    # 1. Basic Info from Company Profile
    if stock_name in cp_df.index:
        cp = cp_df.loc[stock_name]
        stats['price'] = cp.get('price', 0)
        stats['changes'] = cp.get('changes', 0)
        stats['mktCap'] = cp.get('mktCap', 0)
        stats['sector'] = cp.get('sector', 'Unknown')
        stats['industry'] = cp.get('industry', 'Unknown')
        stats['beta'] = cp.get('beta', 1.0)
        
        # Calculate years since IPO if available
        ipo_date = cp.get('ipoDate')
        if ipo_date:
            try:
                ipo_dt = datetime.strptime(ipo_date, '%Y-%m-%d')
                stats['numOfYear'] = (datetime.now() - ipo_dt).days / 365.25
            except (ValueError, TypeError) as e:
                logger.error(f"Error parsing IPO date '{ipo_date}' for {stock_name}: {e}")
                stats['numOfYear'] = 10  # Default fallback
        else:
            stats['numOfYear'] = 10
    else:
        stats['price'] = price_df['close'].iloc[0] if not price_df.empty else 0
        stats['changes'] = 0
        stats['mktCap'] = stats['price'] * n_share
        stats['sector'] = 'Unknown'
        stats['industry'] = 'Unknown'
        stats['numOfYear'] = 10

    # 2. Dividend Stats
    if sdf is not None and not sdf.empty:
        div_pp = hd.preprocess_div(sdf)
        div_stats = hd.calc_div_stats(div_pp)
        
        if stock_name.endswith('.JK'):
            annual_dividend = hd.calc_latest_finalized_dividend_sum(sdf)
        else:
            profile_dividend = cp_df.loc[stock_name].get('lastDiv', 0) if stock_name in cp_df.index else 0
            annual_dividend = profile_dividend if hd.is_dividend_schedule_current(sdf) else 0
        stats['yield'] = (annual_dividend / stats['price'] * 100) if stats['price'] > 0 else 0
        stats['lastDiv'] = annual_dividend
            
        stats['numDividendYear'] = div_stats.get('num_dividend_year', 0)
        stats['positiveYear'] = div_stats.get('num_positive_year', 0)
        stats['avgFlatAnnualDivIncrease'] = div_stats.get('historical_mean_flat', 0)
    else:
        stats['yield'] = 0
        stats['numDividendYear'] = 0
        stats['positiveYear'] = 0
        stats['avgFlatAnnualDivIncrease'] = 0
        stats['lastDiv'] = 0

    # 3. Financial Stats
    if fin is not None and not fin.empty:
        # Determine target currency based on company profile or stock suffix
        if stock_name in cp_df.index and 'currency' in cp_df.columns:
            target_curr = cp_df.loc[stock_name, 'currency']
        else:
            target_curr = 'IDR' if stock_name.endswith('.JK') else 'USD'
            
        fin_stats = hd.calc_fin_stats(fin, target_currency=target_curr)
        
        stats['revenueGrowth'] = fin_stats.get('median_5y_revenue_growth', 0)
        stats['netIncomeGrowth'] = fin_stats.get('median_5y_netIncome_growth', 0)
        stats['medianProfitMargin'] = fin_stats.get('median_profit_margin', 0)
        stats['earningTTM'] = fin_stats.get('earningTTM', 0)
        stats['revenueTTM'] = fin_stats.get('revenueTTM', 0)
        stats['marginTTM'] = fin_stats.get('marginTTM', 0)
        stats['revenueGrowthTTM'] = fin_stats.get('revenue_growth_TTM', 0)
        stats['netIncomeGrowthTTM'] = fin_stats.get('netIncome_growth_TTM', 0)
        
        if stats['earningTTM'] > 0:
            stats['peRatio'] = stats['mktCap'] / stats['earningTTM']
        else:
            stats['peRatio'] = -1
            
        if stats['revenueTTM'] > 0:
            stats['psRatio'] = stats['mktCap'] / stats['revenueTTM']
        else:
            stats['psRatio'] = -1
    else:
        stats['revenueGrowth'] = 0
        stats['netIncomeGrowth'] = 0
        stats['medianProfitMargin'] = 0
        stats['peRatio'] = -1
        stats['psRatio'] = -1
        stats['earningTTM'] = 0
        stats['revenueTTM'] = 0

    return pd.Series(stats, name=stock_name)


def _dataframe_version(*frames):
    digest = hashlib.sha256()
    for frame in frames:
        if frame is None:
            digest.update(b'none')
            continue
        normalized = frame.to_frame() if isinstance(frame, pd.Series) else frame
        digest.update(repr(tuple(normalized.columns)).encode())
        digest.update(pd.util.hash_pandas_object(normalized, index=True).values.tobytes())
    return digest.hexdigest()


# Columns from filtered_df that rating logic actually needs — serialise only these as the cache key
_RATING_COLS = ['peRatio', 'numDividendYear', 'yield', 'revenueGrowth', 'netIncomeGrowth', 'medianProfitMargin', 'sector']


@st.cache_data(max_entries=64, ttl=6 * 60 * 60, show_spinner=False)
def _calculate_stock_ratings_cached(stock_name, data_version, _ranking_df, _stock_data):
    """
    Cached implementation keyed by a compact digest of the ranking inputs.
    """
    del data_version
    ranking_df = _ranking_df
    stock_data = _stock_data

    # 1. Valuation Rating (inverted PE, lower is better)
    # Every stock with a P/E counts. A zero or negative P/E (a loss) ranks below every positive one,
    # so those stocks score 0 and a positive P/E is better than all of them plus the positive P/Es
    # above it. Stocks without a P/E are left out.
    pe = pd.to_numeric(ranking_df['peRatio'], errors='coerce')
    rated_pe = pe[np.isfinite(pe)]
    positive_pe = rated_pe[rated_pe > 0]
    loss_count = len(rated_pe) - len(positive_pe)
    val_score_series = pd.Series(0.0, index=ranking_df.index)
    if len(positive_pe):
        # 1 for the highest P/E up to len(positive_pe) for the lowest, so the cheapest stock scores 100.
        positive_ranks = positive_pe.rank(ascending=False)
        val_score_series.loc[positive_pe.index] = (loss_count + positive_ranks) / len(rated_pe) * 100

    if stock_name in val_score_series.index:
        val_score = val_score_series[stock_name]
    else:
        stock_pe = pd.to_numeric(stock_data['peRatio'], errors='coerce')
        if np.isfinite(stock_pe) and stock_pe > 0 and len(rated_pe):
            better_than = loss_count + (positive_pe > stock_pe).sum()
            val_score = better_than / len(rated_pe) * 100
        else:
            val_score = 0

    # 2. Dividend Rating (Consistency & Yield)
    # Every stock with a yield counts. Non-payers (yield 0) rank below every payer, so they score 0
    # and a payer is better than all of them plus the payers it beats on years paid and on yield.
    # Stocks without a yield are left out.
    yields = pd.to_numeric(ranking_df['yield'], errors='coerce')
    rated_yield = yields[np.isfinite(yields)]
    payer_index = rated_yield[rated_yield > 0].index
    non_payer_count = len(rated_yield) - len(payer_index)
    div_score_series = pd.Series(0.0, index=ranking_df.index)
    if len(payer_index):
        payer_dy_rank = ranking_df.loc[payer_index, 'numDividendYear'].rank()
        payer_y_rank  = ranking_df.loc[payer_index, 'yield'].rank()
        div_score_series.loc[payer_index] = (
            ((non_payer_count + payer_dy_rank) + (non_payer_count + payer_y_rank)) / 2 / len(rated_yield) * 100
        )

    if stock_name in div_score_series.index:
        div_score = div_score_series[stock_name]
    else:
        stock_yield = pd.to_numeric(stock_data['yield'], errors='coerce')
        if np.isfinite(stock_yield) and stock_yield > 0 and len(rated_yield):
            payers = ranking_df.loc[payer_index]
            dy_better = non_payer_count + (payers['numDividendYear'] < stock_data['numDividendYear']).sum()
            y_better  = non_payer_count + (payers['yield'] < stock_yield).sum()
            div_score = (dy_better + y_better) / 2 / len(rated_yield) * 100
        else:
            div_score = 0

    # 3. Growth Rating (Revenue & Net Income)
    rev_growth_rank = ranking_df['revenueGrowth'].rank(pct=True)
    inc_growth_rank = ranking_df['netIncomeGrowth'].rank(pct=True)
    if stock_name in rev_growth_rank.index:
        growth_score = (rev_growth_rank[stock_name] + inc_growth_rank[stock_name]) / 2 * 100
    else:
        rg_rank      = (ranking_df['revenueGrowth'] < stock_data['revenueGrowth']).mean()
        ig_rank      = (ranking_df['netIncomeGrowth'] < stock_data['netIncomeGrowth']).mean()
        growth_score = (rg_rank + ig_rank) / 2 * 100

    # 4. Profitability Rating (Margin)
    margin_rank = ranking_df['medianProfitMargin'].rank(pct=True)
    if stock_name in margin_rank.index:
        profit_score = margin_rank[stock_name] * 100
    else:
        profit_score = (ranking_df['medianProfitMargin'] < stock_data['medianProfitMargin']).mean() * 100

    # 5. Sector & Industry Rating
    sector    = stock_data['sector']
    sector_df = ranking_df[
        (ranking_df['sector'] == sector)
        & np.isfinite(pd.to_numeric(ranking_df['peRatio'], errors='coerce'))
        & (ranking_df['peRatio'] > 0)
    ]
    if len(sector_df) >= MIN_SECTOR_PEERS:
        sector_pos_mask = sector_df['peRatio'] > 0
        sector_scores   = pd.Series(0.0, index=sector_df.index)
        if sector_pos_mask.any():
            sector_ranks = sector_df.loc[sector_pos_mask, 'peRatio'].rank(pct=True, ascending=False)
            sector_scores.loc[sector_pos_mask] = sector_ranks * 100
        if stock_name in sector_scores.index:
            sector_score = sector_scores[stock_name]
        else:
            pass_sector = sector_df[sector_df['peRatio'] > 0]
            if not pass_sector.empty and stock_data['peRatio'] > 0:
                better = pass_sector[pass_sector['peRatio'] > stock_data['peRatio']].shape[0]
                sector_score = better / len(pass_sector) * 100
            else:
                sector_score = 0
    else:
        sector_score = np.nan

    # 6. Overall Rating
    overall_score = np.nanmean([val_score, div_score, growth_score, profit_score, sector_score])

    return {
        'overall': overall_score,
        'valuation': val_score,
        'dividend': div_score,
        'growth': growth_score,
        'profitability': profit_score,
        'sector': sector_score,
        'metrics': {
            'pe':         stock_data['peRatio'],
            'yield':      stock_data['yield'],
            'div_years':  stock_data['numDividendYear'],
            'rev_growth': stock_data['revenueGrowth'],
            'net_growth': stock_data['netIncomeGrowth'],
            'margin':     stock_data['medianProfitMargin'],
            'sector':     sector,
            'sector_peer_count': len(sector_df),
        }
    }


def calculate_stock_ratings(stock_name, filtered_df, final_df=None, stock_data=None):
    """
    Public wrapper: resolves stock_data and narrows inputs to the rating columns.
    """
    if stock_data is None:
        if stock_name in filtered_df.index:
            stock_data = filtered_df.loc[stock_name]
        elif final_df is not None and stock_name in final_df.index:
            stock_data = final_df.loc[stock_name]
        else:
            return None

    # Build a narrow ranking DataFrame — only the 7 columns the algorithm uses
    available_rating_cols = [c for c in _RATING_COLS if c in filtered_df.columns]
    ranking_df = filtered_df[available_rating_cols]

    # Serialise stock_data as a Series keeping only rating columns
    stock_series = stock_data[available_rating_cols] if hasattr(stock_data, '__getitem__') else stock_data

    return _calculate_stock_ratings_cached(
        stock_name,
        _dataframe_version(ranking_df, pd.Series(stock_series)),
        ranking_df,
        pd.Series(stock_series),
    )

def get_rating_color(score):
    if score is None or not np.isfinite(score):
        return cs.CHART_NEUTRAL
    if score >= 80:
        return cs.CHART_POSITIVE
    elif score >= 60:
        return '#16A34A'
    elif score >= 40:
        return cs.CHART_AMBER
    elif score >= 20: 
        return '#C2410C'
    else:
        return cs.CHART_NEGATIVE

def add_anchor(name):
    """Adds an invisible HTML anchor for direct URL linking."""
    # 4rem clears Streamlit's fixed top toolbar
    st.markdown(f"<div id='{name}' style='scroll-margin-top:4rem'></div>", unsafe_allow_html=True)


_T = ui.TOKENS
# Scoped to the research section. The section itself is a white card (main.py); the cards and
# tiles inside it are outlined, with the type styles from harvest/page_ui.py.
_RESEARCH_CARD_BORDER = '#cdd8d3'
_RESEARCH_STYLES = f"""
<style>
.st-key-research-body [class*="st-key-research-card-"] {{
  background: transparent; border: 1px solid {_RESEARCH_CARD_BORDER}; border-radius: 16px;
  padding: 14px 18px;
}}
.st-key-research-body [class*="st-key-research-card-"] [data-testid="stMarkdownContainer"] strong {{
  color: {_T['ink']}; font-weight: 800; letter-spacing: -.01em;
}}
.st-key-research-body [data-testid="stMetric"] {{
  background: transparent; border: 1px solid {_RESEARCH_CARD_BORDER}; border-radius: 14px;
  padding: 12px 16px; min-height: 106px;
}}
.st-key-research-body [data-testid="stMetricValue"] {{
  font-size: 1.5rem; font-weight: 800; letter-spacing: -.02em; color: {_T['ink']};
}}
.st-key-research-body [data-testid="stMetricDelta"] {{ font-size: 12.5px; font-weight: 700; }}
/* Tiles and cards that sit alone in a column grow to the row's tallest, so a row's boxes line up
   whether or not each one has a delta line, a wrapped label or a shorter chart. */
.st-key-research-body [data-testid="stColumn"] {{ display: flex; flex-direction: column; }}
.st-key-research-body [data-testid="stColumn"] > [data-testid="stVerticalBlock"] {{ flex: 1 1 auto; }}
.st-key-research-body [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > :only-child {{
  flex: 1 1 auto; display: flex; flex-direction: column;
}}
.st-key-research-body [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > :only-child > [data-testid="stMetric"],
.st-key-research-body [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > :only-child > [class*="st-key-research-card-"],
.st-key-research-body [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [class*="st-key-research-card-"]:only-child {{
  flex: 1 1 auto;
}}
/* Vega draws the price chart's y-axes outside the width Streamlit measures here; see plot.py. */
.st-key-research-card-daily-price .stVegaLiteChart {{
  width: calc(100% - {hp.CANDLESTICK_AXIS_GUTTER}px) !important;
}}
@media (max-width: 640px) {{
  .st-key-research-body [class*="st-key-research-card-"] {{ padding: 12px 14px; }}
  .st-key-research-body [data-testid="stMetric"] {{ min-height: 0; }}
}}
</style>
"""


def _card(icon, title, caption=None):
    """Rounded card with an icon and bold title, used to group a chart or a set of inputs.

    The caption shares the title's line in small grey text, so a card costs one line of
    height above its chart. Sections are kept short enough to screenshot in one screen.
    The styling comes from _RESEARCH_STYLES through the card's key.
    """
    slug = re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
    card = st.container(key=f'research-card-{slug}', gap='xsmall')
    card.markdown(
        f':primary[{icon}] **{title}**' + (f' &nbsp; :small[:gray[{caption}]]' if caption else '')
    )
    return card


def _metric_grid(items, per_row=4):
    """Metric tiles in rows of equal-width columns. Each item is a dict of st.metric kwargs."""
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, item in zip(cols, items[start:start + per_row]):
            col.metric(**item)


def _normalize_research_section(value):
    normalized = str(value or '').strip().lower().replace('_', '-').replace(' ', '-')
    aliases = {
        'price-and-technicals': 'price-technicals',
        'compounding-simulation': 'compounding',
        'valuation': 'multiples',
        'ddm': 'intrinsic-value',
        'dividend-discount': 'intrinsic-value',
        'dividend-discount-model': 'intrinsic-value',
    }
    normalized = aliases.get(normalized, normalized)
    return normalized if normalized in _RESEARCH_SECTIONS else 'dividends'


def _scroll_to_anchor(name):
    """Scroll the parent Streamlit page to an anchor after the rerun completes."""
    target_id = json.dumps(name)
    st.iframe(
        f"""
        <script>
        const targetId = {target_id};
        const reducedMotion = window.parent.matchMedia('(prefers-reduced-motion: reduce)').matches;
        window.requestAnimationFrame(() => {{
            window.setTimeout(() => {{
                const target = window.parent.document.getElementById(targetId);
                if (target) {{
                    target.scrollIntoView({{
                        behavior: reducedMotion ? 'auto' : 'smooth',
                        block: 'start'
                    }});
                }}
            }}, 100);
        }});
        </script>
        """,
        height=1,
    )

# Band chip colours by the st.metric delta colour each band uses
_BAND_CHIP = {
    'green': ('#dcf2e3', '#166534'),
    'orange': ('#fdf0d5', '#8a4207'),
    'red': ('#fde6db', '#9a3412'),
    'gray': ('#f1f5f3', '#3c5148'),
}


def _score_card_head_html(title, score):
    """Card title with its band chip, then the score out of 100 above a bar."""
    esc = html.escape
    band_label, band = _rating_band(score)
    bg, fg = _BAND_CHIP.get(band, _BAND_CHIP['gray'])
    rated = score is not None and np.isfinite(score)
    value = f'{score:.0f}' if rated else 'N/A'
    out_of = '<span style="font-size:15px;font-weight:700;color:#5c6d66">/100</span>' if rated else ''
    width = max(2, min(100, round(score))) if rated else 0
    return (
        '<div style="font-family:Manrope,sans-serif;display:flex;flex-direction:column;gap:6px">'
        '<div style="display:flex;align-items:center;justify-content:space-between;gap:8px">'
        f'<span style="font-size:15px;font-weight:800;letter-spacing:-.01em;color:#10251d">{esc(title)}</span>'
        f'<span style="font-size:12px;font-weight:700;padding:3px 10px;border-radius:99px;background:{bg};'
        f'color:{fg};white-space:nowrap">{esc(band_label)}</span></div>'
        f'<div style="font-size:28px;font-weight:800;letter-spacing:-.03em;line-height:1;color:#10251d">'
        f'{value}{out_of}</div>'
        '<div style="height:6px;border-radius:3px;background:#e2e9e5">'
        f'<div style="width:{width}%;height:6px;border-radius:3px;background:#073f2e"></div></div>'
        '</div>'
    )


def _score_rows_html(rows):
    """Label on the left, value on the right, one line each."""
    esc = html.escape
    lines = []
    for label, value in rows.items():
        shown = f'{value:,.2f}' if isinstance(value, float) else str(value)
        lines.append(
            '<div style="display:flex;justify-content:space-between;gap:12px;padding:3px 0;'
            'border-bottom:1px solid #edf1ef">'
            f'<span style="color:#5c6d66">{esc(label)}</span>'
            f'<span style="color:#10251d;font-weight:700;text-align:right">{esc(shown)}</span></div>'
        )
    return f'<div style="font-family:Manrope,sans-serif;font-size:13px">{"".join(lines)}</div>'


def render_rating_card(title, score, metrics_dict, chart=None, color=None, key=None):
    st.html(_score_card_head_html(title, score))
    st.html(_score_rows_html(metrics_dict))
    if chart:
        st.altair_chart(chart, width='stretch', key=key, theme=None)


def resolve_stock_data(stock_name, filtered_df, final_df, fin, cp_df, price_df, sdf, n_share):
    """Row from the ranking table, or stats computed on the fly for stocks outside it."""
    if stock_name in filtered_df.index:
        return filtered_df.loc[stock_name]
    if final_df is not None and stock_name in final_df.index:
        return final_df.loc[stock_name]
    return calculate_missing_stats(stock_name, fin, cp_df, price_df, sdf, n_share)


def render_dashboard_view(stock_name, filtered_df, fin, cp_df, price_df, sdf, n_share, final_df, stock_data):

    ratings = calculate_stock_ratings(stock_name, filtered_df, final_df, stock_data=stock_data)
    
    if ratings is None:
        st.warning(f"Dashboard View could not be generated for {stock_name}. Please try Classic View.")
        return

    metrics = ratings['metrics']
    
    # Row 1
    r1c1, r1c2, r1c3 = st.columns(3)
    
    # Short enough for both rows to fit on one screen for a screenshot; still tall enough for the
    # Dividend card's head, three rows and two stacked charts.
    card_height = 320
    single_chart_height = 110
    stacked_chart_height = 50
    with r1c1.container(key='score-card-overall', height=card_height, border=False, gap='xsmall'):
        score = ratings['overall']
        color = get_rating_color(score)
        st.html(_score_card_head_html('Overall rating', score))
        
        categories = ['Valuation', 'Dividend', 'Growth', 'Profitability', 'Sector']
        data = [
            value if np.isfinite(value) else None
            for value in [ratings['valuation'], ratings['dividend'], ratings['growth'], ratings['profitability'], ratings['sector']]
        ]
        st.html(hp.plot_radar_chart(categories, data, color=color, max_width=300))
        
    with r1c2.container(key='score-card-valuation', height=card_height, border=False, gap='xsmall'):
        color = get_rating_color(ratings['valuation'])
        # Loss-making stocks have a negative P/E that says nothing about price, so the curve leaves them out.
        positive_pe_df = filtered_df[filtered_df['peRatio'] > 0]
        dist_chart = hp.plot_card_distribution(positive_pe_df, 'peRatio', metrics['pe'], color=color,
                                               height=single_chart_height)
        render_rating_card('Valuation', ratings['valuation'], {
            'Current P/E': metrics['pe'],
            'Assessment': 'Better than {:.0f}% of stocks'.format(ratings['valuation'])
        }, chart=dist_chart, color=color, key=f"chart_val_{stock_name}")
        
    with r1c3.container(key='score-card-dividend', height=card_height, border=False, gap='xsmall'):
        color = get_rating_color(ratings['dividend'])
        
        zero_yield_stocks = (filtered_df['yield'] == 0).sum()
        yield_df = filtered_df[filtered_df['yield'] > 0]
        
        yield_chart = hp.plot_card_distribution(yield_df, 'yield', metrics['yield'], color=color,
                                                height=stacked_chart_height)
        years_chart = hp.plot_card_histogram(yield_df, 'numDividendYear', metrics['div_years'], color=color,
                                             height=stacked_chart_height)
        dist_chart = alt.vconcat(yield_chart, years_chart, spacing=8)
        render_rating_card('Dividend', ratings['dividend'], {
            'Yield': f"{metrics['yield']:.2f}%",
            'Years paid': f"{metrics['div_years']:.0f}",
            'Assessment': 'Better than {:.0f}% of stocks'.format(ratings['dividend'])
        }, chart=dist_chart, color=color, key=f"chart_div_{stock_name}")
        
    # Row 2
    r2c1, r2c2, r2c3 = st.columns(3)
    
    with r2c1.container(key='score-card-sector', height=card_height, border=False, gap='xsmall'):
        color = get_rating_color(ratings['sector'])
        sector_df = filtered_df[
            (filtered_df['sector'] == metrics['sector'])
            & (filtered_df['peRatio'] > 0)
        ]
        if len(sector_df) >= MIN_SECTOR_PEERS:
            dist_chart = hp.plot_card_distribution(sector_df, 'peRatio', metrics['pe'], color=color,
                                                   height=single_chart_height)
        else:
            dist_chart = None

        sector_assessment = (
            'Better than {:.0f}% of peers'.format(ratings['sector'])
            if np.isfinite(ratings['sector'])
            else f"Insufficient evidence ({metrics['sector_peer_count']} valid peers)"
        )
            
        render_rating_card('Sector', ratings['sector'], {
            'Sector': metrics['sector'],
            'In-sector rank': sector_assessment,
        }, chart=dist_chart, color=color, key=f"chart_sect_{stock_name}")
        
    with r2c2.container(key='score-card-growth', height=card_height, border=False, gap='xsmall'):
        color = get_rating_color(ratings['growth'])
        rev_chart = hp.plot_card_distribution(filtered_df, 'revenueGrowth', metrics['rev_growth'], color=color,
                                              height=stacked_chart_height)
        inc_chart = hp.plot_card_distribution(filtered_df, 'netIncomeGrowth', metrics['net_growth'], color=color,
                                              height=stacked_chart_height)
        dist_chart = alt.vconcat(rev_chart, inc_chart, spacing=8)
        render_rating_card('Growth', ratings['growth'], {
            'Revenue growth': f"{metrics['rev_growth']:.2f}%",
            'Net income growth': f"{metrics['net_growth']:.2f}%"
        }, chart=dist_chart, color=color, key=f"chart_growth_{stock_name}")
        
    with r2c3.container(key='score-card-profitability', height=card_height, border=False, gap='xsmall'):
        color = get_rating_color(ratings['profitability'])
        dist_chart = hp.plot_card_distribution(filtered_df, 'medianProfitMargin', metrics['margin'], color=color,
                                               height=single_chart_height)
        render_rating_card('Profitability', ratings['profitability'], {
            'Net margin': f"{metrics['margin']:.2f}%",
            'Assessment': 'Better than {:.0f}% of stocks'.format(ratings['profitability'])
        }, chart=dist_chart, color=color, key=f"chart_profit_{stock_name}")

_LOGO_BASE = {
    'JKSE': 'https://raw.githubusercontent.com/mitbal/daguerreo-data/refs/heads/main/jkse/logos',
    'S&P500': 'https://raw.githubusercontent.com/mitbal/daguerreo-data/refs/heads/main/sp500/logos',
}

# (minimum score, label, st.metric delta colour) — scores are percentiles within the list
_RATING_BANDS = [
    (80, 'Top tier', 'green'),
    (60, 'Above average', 'green'),
    (40, 'Average', 'orange'),
    (20, 'Below average', 'red'),
    (0, 'Bottom tier', 'red'),
]


def _rating_band(score):
    if score is None or not np.isfinite(score):
        return 'Not rated', 'gray'
    for threshold, label, color in _RATING_BANDS:
        if score >= threshold:
            return label, color
    return _RATING_BANDS[-1][1:]


def _format_price(value, currency):
    """IDR trades in whole rupiah; other currencies keep cents."""
    return f'{value:,.0f}' if currency == 'IDR' else f'{value:,.2f}'


def _profile_text(profile, field):
    value = profile.get(field)
    return str(value) if isinstance(value, str) and value.strip() else ''


# Sector dots, the same colours as the screener table's (harvest/screener_table.py)
_SECTOR_COLORS = {
    'Energy': '#d97706', 'Basic Materials': '#7c3aed', 'Industrials': '#2563eb',
    'Financial Services': '#0e7490', 'Consumer Cyclical': '#db2777', 'Consumer Defensive': '#16a34a',
    'Communication Services': '#ca8a04', 'Healthcare': '#0d9488', 'Real Estate': '#8b7355',
    'Technology': '#4f46e5', 'Utilities': '#0891b2',
}


def _stock_identity_html(stock_name, sl, profile, stock_data, company_name, has_logo):
    """Round logo (or initials), company name, then ticker · sector · industry and the S/BUMN tags."""
    esc = html.escape
    short = stock_name.removesuffix('.JK')
    if has_logo:
        ticker = quote(stock_name.split('.')[0], safe='')
        badge = (f'<img src="{_LOGO_BASE[sl]}/{ticker}.svg" alt="{esc(company_name, quote=True)} logo" '
                 'style="width:56px;height:56px;border-radius:50%;object-fit:cover;flex:none;'
                 'background:#f1f5f3;box-shadow:0 0 0 1px #dbe3df">')
    else:
        badge = ('<span aria-hidden="true" style="width:56px;height:56px;border-radius:50%;flex:none;'
                 'display:grid;place-items:center;background:#e3f1eb;color:#0b5c55;font-weight:800;'
                 f'font-size:18px">{esc(short[:2])}</span>')

    sector = _profile_text(profile, 'sector')
    industry = _profile_text(profile, 'industry')
    parts = [f'<span style="font-weight:800;color:#10251d">{esc(short)}</span>']
    if sector:
        dot = _SECTOR_COLORS.get(sector, '#8a9a93')
        parts.append(f'<span style="display:inline-flex;align-items:center;gap:6px">'
                     f'<span style="width:8px;height:8px;border-radius:50%;background:{dot}"></span>{esc(sector)}</span>')
    if industry:
        parts.append(esc(industry))
    tag = ('<span style="font-size:11px;font-weight:800;line-height:18px;padding:0 6px;border-radius:5px;'
           'background:{bg};color:{fg}">{text}</span>')
    if stock_data.get('is_syariah') in (True, 1):
        parts.append(tag.format(bg='#e3f1eb', fg='#0b5c55', text='Syariah'))
    if stock_data.get('state_owned') in (True, 1):
        parts.append(tag.format(bg='#f1f5f3', fg='#3c5148', text='BUMN'))
    sep = '<span aria-hidden="true" style="color:#a8bcb2">·</span>'

    return (
        '<div style="display:flex;align-items:center;gap:16px;min-width:0;font-family:Manrope,sans-serif">'
        f'{badge}<div style="min-width:0">'
        f'<h2 style="margin:0;padding:0;font-size:24px;font-weight:800;letter-spacing:-.02em;'
        f'line-height:1.2;color:#10251d">{esc(company_name)}</h2>'
        '<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;margin-top:4px;'
        f'font-size:13.5px;color:#5c6d66">{sep.join(parts)}</div>'
        '</div></div>'
    )


def _view_identity_html(stock_name, cp_df):
    """Company name in bold with its ticker in grey, on one line, for beside the view switch."""
    esc = html.escape
    profile = cp_df.loc[stock_name] if cp_df is not None and stock_name in cp_df.index else pd.Series(dtype=object)
    company_name = _profile_text(profile, 'companyName')
    ticker = (f'<span style="font-size:13.5px;font-weight:700;color:#5c6d66;flex:none">{esc(stock_name)}</span>'
              if company_name else '')
    return (
        '<div style="display:flex;align-items:baseline;gap:8px;min-width:0;padding-bottom:8px;'
        'font-family:Manrope,sans-serif">'
        '<span style="font-size:18px;font-weight:800;letter-spacing:-.01em;color:#10251d;white-space:nowrap;'
        f'overflow:hidden;text-overflow:ellipsis;min-width:0">{esc(company_name or stock_name)}</span>'
        f'{ticker}</div>'
    )


def render_stock_header(stock_name, sl, cp_df, stock_data, filtered_df, final_df, currency):
    """Summary card for the selected stock: identity, price, yield, rank and overall rating."""
    profile = cp_df.loc[stock_name] if cp_df is not None and stock_name in cp_df.index else pd.Series(dtype=object)
    company_name = _profile_text(profile, 'companyName') or stock_name

    price = float(stock_data.get('price', 0) or 0)
    change = float(stock_data.get('changes', 0) or 0)
    prev_close = price - change
    change_pct = change / prev_close * 100 if prev_close > 0 else 0

    ratings = calculate_stock_ratings(stock_name, filtered_df, final_df, stock_data=stock_data)
    overall = ratings['overall'] if ratings else None
    band_label, band_color = _rating_band(overall)

    # Logos are only published for stocks in the ranking universe.
    has_logo = final_df is not None and stock_name in final_df.index

    with st.container(key='stock-header'):
        identity_col, price_col, yield_col, rank_col, rating_col = st.columns(
            [5, 2, 2, 2, 2], vertical_alignment='center'
        )
        with identity_col:
            st.html(_stock_identity_html(stock_name, sl, profile, stock_data, company_name, has_logo))

        price_col.metric(
            'Price', _format_price(price, currency),
            delta=f'{_format_price(change, currency)} ({change_pct:+.2f}%)' if change else None,
        )
        yield_col.metric(
            'Dividend yield', f"{stock_data.get('yield', 0):.2f}%",
            help='Latest finalized annual dividend divided by the current price.',
        )
        if stock_name in filtered_df.index:
            rank_col.metric(
                'Dividend Score', f"{filtered_df.loc[stock_name, 'DScore']:.2f}",
                delta=f"Rank #{int(filtered_df.loc[stock_name, 'Rank'])} of {len(filtered_df):,}",
                delta_color='off', delta_arrow='off',
            )
        else:
            rank_col.metric(
                'Dividend Score', 'N/A', delta='Not ranked',
                delta_color='off', delta_arrow='off',
            )
        rating_col.metric(
            'Overall rating', f'{overall:.0f}/100' if band_label != 'Not rated' else 'N/A',
            delta=band_label, delta_color=band_color, delta_arrow='off',
            help='Average of valuation, dividend, growth, profitability and sector percentiles '
                 'against the ranking list. See Score overview for the breakdown.',
        )

        description = _profile_text(profile, 'description')
        if description:
            with st.expander(f'About {company_name}'):
                st.write(description)


def render_dividend_history(sdf, stock_name, filtered_df, fin=None, n_share=None, currency='IDR', cp_df=None, price_df=None):
    if sdf is not None and not sdf.empty:
        annual_eps_df = None
        if fin is not None and not fin.empty and 'calendarYear' in fin.columns and 'netIncome' in fin.columns and n_share is not None:
            f = fin.copy()
            reported_currency = f.loc[0, 'reportedCurrency'] if 'reportedCurrency' in f.columns else currency
            exchange_rate = hd.get_usd_idr_rate() if currency == 'IDR' and reported_currency == 'USD' else 1
            f['year'] = f['calendarYear'].astype(int)
            f = f.groupby('year')['netIncome'].sum().reset_index()
            # Calculate EPS
            f['eps'] = f['netIncome'] * exchange_rate / n_share
            annual_eps_df = f[['year', 'eps']]

        avg_pr = None
        if annual_eps_df is not None:
            sdf_yr = sdf.copy()
            sdf_yr['year'] = sdf_yr['date'].apply(lambda x: int(x.split('-')[0]))
            yearly_div = sdf_yr.groupby('year')['adjDividend'].sum().reset_index()
            payout_df = pd.merge(yearly_div, annual_eps_df, on='year', how='inner')
            
            payout_ratios = []
            for _, row in payout_df.iterrows():
                if pd.notna(row['eps']) and row['eps'] > 0:
                    pr = (row['adjDividend'] / row['eps']) * 100
                    payout_ratios.append(pr)
            if payout_ratios:
                avg_pr = sum(payout_ratios) / len(payout_ratios)

        if stock_name in filtered_df.index:
            stock_data = filtered_df.loc[stock_name]
        else:
            stock_data = calculate_missing_stats(stock_name, fin, cp_df, price_df, sdf, n_share)
            
        last_div = stock_data['lastDiv']
        inc_val = stock_data['avgFlatAnnualDivIncrease']
        curr_price = stock_data['price']
        pe_ratio = stock_data['peRatio']
        
        next_div = hd.project_dividends(last_div, inc_val, 1)[0]
        next_change = next_div - last_div
        next_yield = next_div / curr_price * 100 if curr_price > 0 else 0

        payout_ratio = None
        if pe_ratio and pe_ratio > 0:
            eps = curr_price / pe_ratio if pe_ratio > 0 else 0
            if eps > 0:
                payout_ratio = (last_div / eps) * 100

        stats = hd.calc_div_stats(hd.preprocess_div(sdf))
        
        div_years = stats['num_dividend_year']
        pos_years = stats['num_positive_year']
        consistency = pos_years/div_years*100 if div_years > 0 else 0

        cagr_5y = stats.get('cagr_5y')
        cagr_10y = stats.get('cagr_10y')

        # ── KPI cards ───────────────────────────────────────────────────────── #
        # US dividends are fractions of a dollar (e.g. 0.2625), so they need more decimals than IDR.
        div_decimals = 1 if currency == 'IDR' else 4
        next_decimals = min(div_decimals, 2)

        if payout_ratio is not None and avg_pr is not None:
            # A lower payout ratio leaves more room to keep paying, so a rise shows red.
            payout_delta = dict(delta=f'{payout_ratio - avg_pr:+.1f} pts vs average', delta_color='inverse')
        elif avg_pr is not None:
            payout_delta = dict(delta=f'Average {avg_pr:.1f}%', delta_color='off', delta_arrow='off')
        else:
            payout_delta = {}

        _metric_grid([
            dict(label='Next dividend (est.)', value=f'{next_div:,.{next_decimals}f}',
                 delta=f'{next_change:+.{next_decimals}f} vs last' if next_change != 0 else None,
                 help='Latest annual dividend plus its average yearly increase.'),
            dict(label='Forward yield', value=f'{next_yield:.2f}%',
                 help='Estimated next dividend divided by the current price.'),
            dict(label='Payout ratio', value=f'{payout_ratio:.1f}%' if payout_ratio is not None else 'N/A',
                 help='Share of earnings paid out as dividends, against its yearly average.',
                 **payout_delta),
            dict(label='Years paid', value=f'{div_years:,}',
                 delta=f'{pos_years:,} raised or held', delta_color='off', delta_arrow='off'),
            dict(label='Consistency', value=f'{consistency:.0f}%',
                 help='Share of dividend years in which the payout was raised or held.'),
            dict(label='Dividend CAGR (5y)', value=f'{cagr_5y:.1f}%' if cagr_5y is not None else 'N/A',
                 delta=f'10y: {cagr_10y:.1f}%' if cagr_10y is not None else None,
                 delta_color='off', delta_arrow='off'),
        ], per_row=6)

        # ── Chart and payment log ───────────────────────────────────────────── #
        col_chart, col_table = st.columns([3, 1])

        with col_chart, _card(':material/bar_chart:',
            'Dividend per share by year',
            'Green = raised or held · Red = cut · '
            f'Grey = {datetime.now().year} so far · Faded = 5-year projection',
        ):
            yearly_dividend_chart = hp.plot_dividend_history(sdf, extrapolote=True, n_future_years=5, last_val=last_div, inc_val=inc_val, height=370)
            st.altair_chart(yearly_dividend_chart, width='stretch', theme=None)

        with col_table, _card(':material/receipt_long:', 'Payment log', f'{len(sdf):,} ex-dates'):
            payments = pd.DataFrame({
                'date': pd.to_datetime(sdf['date']).dt.strftime('%Y-%m-%d'),
                'adjDividend': sdf['adjDividend'],
            })
            # Nine rows (about 370px) sit level with the chart beside it; older ex-dates scroll.
            data_table(
                payments,
                [
                    dict(key='date', label='Ex-date', kind='date'),
                    dict(key='adjDividend', label='Dividend', decimals=div_decimals, strong=True),
                ],
                key=f'payment_log_{stock_name}',
                visible_rows=9,
            )
    else:
        st.warning('No dividend history available for this stock.')

def has_income_statements(fin):
    """ETFs and funds have no income statements, so their financial data comes back empty."""
    return (
        fin is not None
        and not fin.empty
        and {'date', 'revenue', 'netIncome', 'reportedCurrency'}.issubset(fin.columns)
    )


def render_financial_info(fin, currency, stock_name, filtered_df):
    """Redesigned financial section with Hero KPI row, polished charts, and rich context."""

    if not has_income_statements(fin):
        st.info(
            f'No financial statements are available for {stock_name}. '
            'ETFs and funds do not report revenue or net income.'
        )
        return

    # ── Column selection & currency conversion ──────────────────────────── #
    cols_needed = [c for c in ['date', 'calendarYear', 'revenue', 'netIncome', 'reportedCurrency',
                               'period', 'eps'] if c in fin.columns]
    fin = fin[cols_needed].copy()
    if not fin.empty and 'reportedCurrency' in fin.columns:
        reported_currency = fin.loc[0, 'reportedCurrency']
        if currency == 'IDR' and reported_currency == 'USD':
            exchange_rate = hd.get_usd_idr_rate()
            if 'revenue' in fin.columns:
                fin['revenue'] = fin['revenue'] * exchange_rate
            if 'netIncome' in fin.columns:
                fin['netIncome'] = fin['netIncome'] * exchange_rate
            fin['reportedCurrency'] = currency

    fin_stats = cached_calc_fin_stats(
        stock_name, _dataframe_version(fin), fin, currency
    )

    if stock_name in filtered_df.index:
        stock_data = filtered_df.loc[stock_name]
    else:
        stock_data = calculate_missing_stats(stock_name, fin, pd.DataFrame(), pd.DataFrame(), None, 0)

    # ── Hero KPI row ────────────────────────────────────────────────────── #
    def _fmt_currency(val):
        """Format large numbers as T / B / M."""
        return hp.format_tooltip_currency(val, currency)

    rev_ttm  = fin_stats.get('revenueTTM', 0)
    inc_ttm  = fin_stats.get('earningTTM', 0)
    mar_ttm  = fin_stats.get('marginTTM', 0)
    rev_g    = fin_stats.get('revenue_growth_TTM', 0)
    inc_g    = fin_stats.get('netIncome_growth_TTM', 0)
    avg_rev  = stock_data.get('revenueGrowth', 0)
    avg_inc  = stock_data.get('netIncomeGrowth', 0)
    avg_mar  = stock_data.get('medianProfitMargin', 0)

    def _signed(value, suffix):
        """'+4.2% YoY', or None when a newly listed stock has too few quarters for it."""
        return f'{value:+.1f}{suffix}' if pd.notna(value) else None

    # Deltas use the default colouring: a rise is green and a fall is red.
    _metric_grid([
        dict(label='Revenue (TTM)', value=_fmt_currency(rev_ttm)),
        dict(label='Net income (TTM)', value=_fmt_currency(inc_ttm),
             delta=_signed(inc_g, '% YoY')),
        dict(label='Net margin (TTM)', value=f'{mar_ttm:.1f}%',
             delta=_signed(mar_ttm - avg_mar, ' pts vs median'),
             help='Compared with the median historical net margin.'),
        dict(label='Revenue growth (TTM)', value=_signed(rev_g, '%') or 'N/A',
             delta=_signed(rev_g - avg_rev, ' pts vs 5y avg')),
        dict(label='Income growth (TTM)', value=_signed(inc_g, '%') or 'N/A',
             delta=_signed(inc_g - avg_inc, ' pts vs 5y avg')),
    ], per_row=5)

    # ── Period and metric selectors ─────────────────────────────────────── #
    controls = st.container(horizontal=True, gap='medium', vertical_alignment='bottom')
    period = controls.segmented_control(
        'Period', ['Annual', 'Quarterly'], required=True, default='Annual',
        key=f'period_{stock_name}', label_visibility='collapsed',
    )

    if period == 'Annual':
        with _card(
            ':material/monitoring:', 'Annual revenue and net income',
            'Blue = revenue · Teal = net income · Orange line = net margin · Red bars = decline from the prior year',
        ):
            fin_chart = hp.plot_fin_chart_enhanced(fin, currency=currency, height=350)
            st.altair_chart(fin_chart, width='stretch', theme=None)
    else:
        metric_choice = controls.segmented_control(
            'Metric', ['Revenue', 'Net Income'], required=True, default='Revenue',
            format_func=lambda m: m.capitalize(),
            key=f'qmetric_{stock_name}', label_visibility='collapsed',
        )
        metric_col = 'revenue' if metric_choice == 'Revenue' else 'netIncome'

        with _card(':material/calendar_view_month:', f'Quarterly {metric_choice.lower()}', 'Bars are coloured by quarter.'):
            q_chart = hp.plot_quarterly_breakdown(fin, metric=metric_col, currency=currency, height=350)
            st.altair_chart(q_chart, width='stretch', theme=None)


def render_price_movement(price_df, stock_name='', stock_row=None, currency=None):
    """
    Enhanced Price Movement section with:
      - Hero KPI row (price, 52W H/L, drawdown, returns)
      - Time-range selector (3M / 6M / 1Y / 3Y / All)
      - Moving-average overlays (MA20 / MA50 / MA200)
      - RSI(14) panel toggle
    """
    df = price_df.copy()
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')

    if df.empty:
        st.warning('No price data available.')
        return

    # ── Derived stats from the full history ────────────────────────────── #
    current_price = float(df['close'].iloc[-1])
    ath           = float(df['high'].max())
    atl           = float(df['low'].min())

    w52_df        = df[df['date'] >= df['date'].max() - pd.DateOffset(weeks=52)]
    high_52w      = float(w52_df['high'].max())
    low_52w       = float(w52_df['low'].min())
    drawdown_ath  = (current_price / ath - 1) * 100

    # Pre-computed returns from filtered_df (may not be present)
    ret_7d  = float(stock_row['return_7d'])  if stock_row is not None and 'return_7d'  in stock_row.index else None
    ret_1m  = float(stock_row['return_1m'])  if stock_row is not None and 'return_1m'  in stock_row.index else None
    ret_1y  = float(stock_row['return_1y'])  if stock_row is not None and 'return_1y'  in stock_row.index else None

    def _px(value):
        return _format_price(value, currency) if currency else f'{value:,.2f}'

    # ── KPI cards: price levels, then drawdown and returns ─────────────── #
    # The header card already shows the price, so the row starts at the 52-week range.
    kpis = [
        dict(label='52-week high', value=_px(high_52w),
             delta=f'{(current_price / high_52w - 1) * 100:+.1f}% vs high'),
        dict(label='52-week low', value=_px(low_52w),
             delta=f'{(current_price / low_52w - 1) * 100:+.1f}% vs low'),
        dict(label='Drawdown from ATH', value=f'{drawdown_ath:.1f}%',
             delta=f'ATH {_px(ath)}', delta_color='off', delta_arrow='off',
             help='How far the last close is below the all-time high.'),
    ]
    for label, ret in [('7-day return', ret_7d), ('1-month return', ret_1m), ('1-year return', ret_1y)]:
        if ret is not None and np.isfinite(ret):
            kpis.append(dict(label=label, value=f'{ret:+.2f}%'))
    _metric_grid(kpis, per_row=6)

    # ── Chart controls ─────────────────────────────────────────────────── #
    controls = st.container(horizontal=True, gap='medium', vertical_alignment='bottom')

    time_range = controls.segmented_control(
        'Time range',
        required=True,
        options=['3M', '6M', '1Y', '3Y', 'All'],
        default='1Y',
        key=f'pm_range_{stock_name}',
        label_visibility='collapsed',
    )

    ma_options = controls.pills(
        'Moving averages',
        options=['MA20', 'MA50', 'MA200'],
        selection_mode='multi',
        default=['MA50', 'MA200'],
        key=f'pm_ma_{stock_name}',
        label_visibility='collapsed',
    )

    show_rsi = controls.toggle('Show RSI', value=True, key=f'pm_rsi_{stock_name}')

    # ── Set the initial volume-navigator selection ─────────────────────── #
    range_map = {'3M': 90, '6M': 180, '1Y': 365, '3Y': 365 * 3}
    initial_range_days = range_map.get(time_range)

    ma_windows = [int(m.replace('MA', '')) for m in (ma_options or [])]

    chart_kwargs = {
        'width': 900,
        'height': 220,
        'ma_windows': ma_windows if ma_windows else None,
        'show_rsi': show_rsi,
    }
    # Streamlit can retain an imported module across script reruns after plot.py changes.
    if 'initial_range_days' in inspect.signature(hp.plot_candlestick).parameters:
        chart_kwargs['initial_range_days'] = initial_range_days
    candlestick_chart = hp.plot_candlestick(df, **chart_kwargs)

    # The coloured dots in the legend match the line colours in the chart.
    colours = {20: '🟡 MA20', 50: '🔵 MA50', 200: '🟣 MA200'}
    legend_parts = [colours.get(w, f'MA{w}') for w in sorted(ma_windows)]
    if show_rsi:
        legend_parts.append('RSI overbought > 70 (🔴) · oversold < 30 (🟢)')
    with _card(':material/candlestick_chart:', 'Daily price', ' · '.join(legend_parts) or None):
        st.altair_chart(candlestick_chart, width='stretch', theme=None)


@st.cache_data(max_entries=64, ttl=6 * 60 * 60, show_spinner=False)
def cached_calc_ratio_history(
    stock_name, period, data_version, _price_df, _fin, n_shares,
    ratio, reported_currency, target_currency,
):
    """Cache ratio history by stock, period, and source-data digest."""
    del stock_name, period, data_version
    return hd.calc_ratio_history(_price_df, _fin, n_shares=n_shares, ratio=ratio,
                                 reported_currency=reported_currency, target_currency=target_currency)

@st.cache_data(max_entries=128, ttl=6 * 60 * 60, show_spinner=False)
def cached_calc_fin_stats(stock_name, data_version, _fin, target_currency):
    """Cache financial stats by stock and source-data digest."""
    del stock_name, data_version
    return hd.calc_fin_stats(_fin, target_currency=target_currency)

VALUATION_MAX_LOOKBACK_YEARS = 15


def _valuation_max_lookback_years(stock_name, cp_df, price_df, today=None):
    """Longest multiples look-back, in whole years: 15, or fewer to reach back only to the IPO.

    Rounds up so the window still covers the IPO date itself. Without a usable
    IPO date, the first price in the history stands in for it.
    """
    today = pd.Timestamp(today or datetime.now()).normalize()
    listed = pd.NaT
    if cp_df is not None and stock_name in cp_df.index and 'ipoDate' in cp_df.columns:
        listed = pd.to_datetime(cp_df.loc[stock_name, 'ipoDate'], errors='coerce')
    if pd.isna(listed) and price_df is not None and not price_df.empty:
        listed = pd.to_datetime(price_df['date'], errors='coerce').min()
    if pd.isna(listed) or listed >= today:
        return VALUATION_MAX_LOOKBACK_YEARS
    years_listed = int(np.ceil((today - listed).days / 365))
    return int(min(VALUATION_MAX_LOOKBACK_YEARS, max(1, years_listed)))


def render_valuation_analysis(price_df, fin, n_share, sl, stock_name, filtered_df, cp_df=None, sdf=None):
    if not has_income_statements(fin):
        st.info(
            f'P/E and P/S valuation is unavailable for {stock_name} because it has no financial '
            'statements. ETFs and funds do not report earnings or revenue.'
        )
        return

    cols = st.columns([1, 2], gap='large', vertical_alignment='bottom')
    val_metric = cols[0].segmented_control(
        'Multiple', ['P/E', 'P/S'], required=True, default='P/E',
        format_func={'P/E': 'Price to earnings', 'P/S': 'Price to sales'}.get,
        key=f'val_ratio_{stock_name}',
    )
    max_years = _valuation_max_lookback_years(stock_name, cp_df, price_df)
    if max_years > 1:
        year = cols[1].slider('Lookback (years)', min_value=1, max_value=max_years, key=f"val_year_{stock_name}")
    else:
        # A slider needs min < max; a stock listed under a year ago has one choice.
        year = 1
        cols[1].caption('Lookback: 1 year (listed less than a year ago)')

    start_date = datetime.now() - timedelta(days=365*year)
    last_year_df = price_df[price_df['date']>= str(start_date)]
    fin_currency = fin.loc[0, 'reportedCurrency']
    target_currency = 'IDR' if sl == 'JKSE' else 'USD'

    valuation_version = _dataframe_version(last_year_df, fin)

    if val_metric == 'P/E':
        ratio = 'P/E'
        pe_df = cached_calc_ratio_history(
            stock_name, year, valuation_version, last_year_df, fin,
            n_share, 'pe', fin_currency, target_currency,
        )
    else:
        ratio = 'P/S'
        pe_df = cached_calc_ratio_history(
            stock_name, year, valuation_version, last_year_df, fin,
            n_share, 'ps', fin_currency, target_currency,
        )

    pe_df['date'] = pd.to_datetime(pe_df['date'], errors='coerce')

    # Non-positive multiples are not economically comparable and must not
    # influence historical ranges or valuation labels.
    pe_df['pe'] = pd.to_numeric(pe_df['pe'], errors='coerce')
    valid_mask = pe_df['date'].notna() & np.isfinite(pe_df['pe']) & (pe_df['pe'] > 0)
    pe_df = pe_df.loc[valid_mask].sort_values('date').copy()
    valid_pe = pe_df['pe']

    if len(valid_pe) < MIN_VALUATION_OBSERVATIONS:
        st.warning(
            f'Insufficient evidence for {ratio} valuation: {len(valid_pe)} valid observations '
            f'(minimum {MIN_VALUATION_OBSERVATIONS}).'
        )
        return

    price_history = price_df[['date', 'close']].copy()
    price_history['date'] = pd.to_datetime(price_history['date'], errors='coerce')
    price_history['close'] = pd.to_numeric(price_history['close'], errors='coerce')
    price_history = price_history[
        price_history['date'].notna()
        & np.isfinite(price_history['close'])
        & (price_history['close'] > 0)
    ].sort_values('date')
    if price_history.empty:
        st.warning('Current price is unavailable, so fair-value estimates cannot be calculated.')
        return

    pe_ttm        = float(valid_pe.iloc[-1])
    current_price = float(price_history['close'].iloc[-1])
    median_pe     = float(valid_pe.median())
    ci            = valid_pe.quantile([.05, .10, .90, .95]).values   # p5, p10, p90, p95
    percentile    = float((valid_pe < pe_ttm).mean() * 100)          # % of days cheaper than today

    fair_price     = (median_pe / pe_ttm) * current_price if pe_ttm > 0 else current_price
    fair_price_p10 = (ci[1]    / pe_ttm) * current_price if pe_ttm > 0 else current_price
    fair_price_p90 = (ci[2]    / pe_ttm) * current_price if pe_ttm > 0 else current_price
    upside_pct     = (fair_price / current_price - 1) * 100
    fair_threshold = valid_pe.quantile([.45, .55]).values
    if pe_ttm >= fair_threshold[0] and pe_ttm <= fair_threshold[1]:
        assessment, badge_color, badge_icon = 'Fairly valued against its history', 'blue', ':material/balance:'
    elif pe_ttm < fair_threshold[0]:
        assessment, badge_color, badge_icon = 'Below its historical range', 'green', ':material/trending_down:'
    else:
        assessment, badge_color, badge_icon = 'Above its historical range', 'orange', ':material/trending_up:'

    # ── Assessment and KPI cards ─────────────────────────────────────────── #
    st.markdown(
        f':{badge_color}-badge[{badge_icon} {assessment}] &nbsp; '
        f':small[:gray[Based on {len(valid_pe):,} positive {ratio} observations over the last {year} year(s). '
        'A historical comparison, not an investment recommendation.]]'
    )
    _metric_grid([
        # A multiple above its median is more expensive, so a rise shows red.
        dict(label=f'Current {ratio}', value=f'{pe_ttm:,.2f}',
             delta=f'{pe_ttm - median_pe:+.2f} vs median', delta_color='inverse'),
        dict(label=f'Median {ratio} ({year}y)', value=f'{median_pe:,.2f}'),
        dict(label='Percentile', value=f'{percentile:.0f}th',
             help=(
                 f'The current {ratio} is higher than on {percentile:.0f}% of trading days '
                 f'in the last {year} year(s). Lower means historically cheaper.'
             )),
        dict(label='Fair value (median)', value=_format_price(fair_price, target_currency),
             delta=f'{upside_pct:+.1f}% vs price'),
        # Two prices do not fit a fifth-width metric, so the upper bound goes on the sub-line.
        dict(label='Fair value range', value=_format_price(fair_price_p10, target_currency),
             delta=f'to {_format_price(fair_price_p90, target_currency)}',
             delta_color='off', delta_arrow='off',
             help=f'Implied price range from the 10th to 90th percentile {ratio}.'),
    ], per_row=5)

    # ── Multiple over time and its distribution ─────────────────────────── #
    chart_cols = st.columns([3, 2])
    with chart_cols[0], _card(':material/show_chart:',
        f'{ratio} over time',
        'Orange = median · Green dashed = 10th percentile (cheap) · Red dashed = 90th percentile (expensive)',
    ):
        pe_ts_chart = hp.plot_pe_timeseries(pe_df, axis_label=ratio, height=240)
        st.altair_chart(pe_ts_chart, width='stretch', theme=None)

    with chart_cols[1], _card(':material/area_chart:',
        f'{ratio} distribution',
        f'Red line = current {ratio}. The left tail is the historically cheap zone.',
    ):
        pe_dist_chart = hp.plot_pe_distribution(pe_df, pe_ttm, axis_label=ratio, height=240)
        st.altair_chart(pe_dist_chart, width='stretch', theme=None)


def adjusted_beta(raw_beta):
    """Blume adjustment: measured betas drift toward the market average of 1 over time."""
    if raw_beta is None or not np.isfinite(raw_beta):
        return 1.0
    return max(0.0, 0.67 * raw_beta + 0.33)


def default_ddm_inputs(market, raw_beta, dividend_cagr):
    """Default CAPM and terminal-growth inputs (all rates in percent)."""
    defaults = DDM_DEFAULTS[market]
    beta = adjusted_beta(raw_beta)
    cost_of_equity = defaults['rf'] + beta * defaults['erp']
    if dividend_cagr is not None and np.isfinite(dividend_cagr) and dividend_cagr > 0:
        growth = min(dividend_cagr, defaults['g_cap'])
    else:
        growth = DDM_FALLBACK_GROWTH
    growth = max(0.0, min(growth, cost_of_equity - DDM_MIN_SPREAD))
    return {
        'rf': defaults['rf'],
        'erp': defaults['erp'],
        'beta': beta,
        'cost_of_equity': cost_of_equity,
        'growth': growth,
        'growth_cap': defaults['g_cap'],
    }


def gordon_value(last_div, r_pct, g_pct):
    """Gordon growth value from the latest annual dividend; None when growth reaches r."""
    if r_pct <= g_pct:
        return None
    return last_div * (1 + g_pct / 100) / ((r_pct - g_pct) / 100)


def ddm_value_range(last_div, r_pct, g_pct, step=DDM_RANGE_STEP):
    """Low case: r up and g down by `step` points. High case: the reverse.

    The high case is None when it would put growth at or above the discount rate.
    Floors match the sensitivity grid (r >= 1%, g >= 0%).
    """
    low = gordon_value(last_div, r_pct + step, max(0.0, g_pct - step))
    high = gordon_value(last_div, max(1.0, r_pct - step), g_pct + step)
    return low, high


def render_ddm_valuation(sdf, stock_name, filtered_df, fin=None, cp_df=None, price_df=None, n_share=None):
    if stock_name in filtered_df.index:
        stock_data = filtered_df.loc[stock_name]
    else:
        stock_data = calculate_missing_stats(stock_name, fin, cp_df, price_df, sdf, n_share)
        
    last_div = stock_data['lastDiv']
    current_price = stock_data['price']
    
    if sdf is not None and not sdf.empty:
        stats = hd.calc_div_stats(hd.preprocess_div(sdf))
        cagr_5y = stats.get('cagr_5y', None)
    else:
        cagr_5y = None
    
    raw_beta = pd.to_numeric(stock_data.get('beta', np.nan), errors='coerce')
    market = 'JKSE' if stock_name.endswith('.JK') else 'S&P500'
    defaults = default_ddm_inputs(market, raw_beta, cagr_5y)

    # ── Assumptions: CAPM cost of equity, then the model inputs ─────────── #
    input_cols = st.columns([3, 2])
    with input_cols[0], _card(':material/percent:', 'Cost of equity (CAPM)'):
        capm_cols = st.columns(3)
        rf_pct = capm_cols[0].number_input('Risk-free rate (%)', value=defaults['rf'], step=0.1, key=f"ddm_rf_{stock_name}", help="Yield of the 10-year government bond.")
        erp_pct = capm_cols[1].number_input(
            'Equity risk premium (%)', value=defaults['erp'], step=0.1, key=f"ddm_erp_{stock_name}",
            help='Extra return expected from stocks over the risk-free rate'
                 + (', including a country risk premium for Indonesia.' if market == 'JKSE' else '.'),
        )
        raw_beta_text = f'{raw_beta:.2f}' if np.isfinite(raw_beta) else 'unavailable, so 1.0 is used'
        beta_val = capm_cols[2].number_input(
            'Beta (adjusted)', value=round(defaults['beta'], 2), step=0.01, key=f"ddm_beta_{stock_name}",
            help=f'Stock volatility relative to the market. Defaults to the Blume-adjusted beta '
                 f'(0.67 × raw beta + 0.33); raw beta is {raw_beta_text}.',
        )
        capm_ke = rf_pct + (beta_val * erp_pct)
        st.caption(f'$K_e$ = {rf_pct:g}% + {beta_val:.2f} × {erp_pct:g}% = **{capm_ke:.2f}%**')

    cagr_text = f'{cagr_5y:.1f}%' if cagr_5y is not None and np.isfinite(cagr_5y) else 'unavailable'
    with input_cols[1], _card(':material/tune:', 'Model inputs'):
        cols = st.columns(2)
        # Keyed on Ke so edits to the CAPM inputs flow into the required return.
        r_pct = cols[0].number_input(
            label='Required return (%)', value=round(float(capm_ke), 2), min_value=1.0, max_value=50.0, step=0.5,
            key=f"ddm_r_{stock_name}_{capm_ke:.2f}",
            help='Discount rate for future dividends. Defaults to the CAPM cost of equity.',
        )
        g_pct = cols[1].number_input(
            label='Terminal growth (%)', value=round(defaults['growth'], 2),
            min_value=0.0, max_value=20.0, step=0.5, key=f"ddm_g_{stock_name}",
            help=f'Perpetual growth rate. Defaults to the 5-year dividend CAGR ({cagr_text}), capped at '
                 f"{defaults['growth_cap']:.1f}% and kept at least {DDM_MIN_SPREAD:.0f} points below "
                 'the cost of equity.',
        )

    if g_pct >= r_pct:
        st.error('The Gordon growth model needs terminal growth to be below the required return.',
                 icon=':material/error:')
        return

    next_div = last_div * (1 + g_pct / 100)
    intrinsic_value = gordon_value(last_div, r_pct, g_pct)

    if current_price > 0:
        margin_of_safety = (intrinsic_value - current_price) / current_price
    else:
        margin_of_safety = 0

    diff = intrinsic_value / current_price if current_price > 0 else 1

    if intrinsic_value > current_price * 1.05:
        assessment, badge_color, badge_icon = 'Undervalued', 'green', ':material/trending_down:'
    elif intrinsic_value < current_price * 0.95:
        assessment, badge_color, badge_icon = 'Overvalued', 'red', ':material/trending_up:'
    else:
        assessment, badge_color, badge_icon = 'Fairly valued', 'blue', ':material/balance:'

    price_currency = 'IDR' if stock_name.endswith('.JK') else 'USD'
    value_format = ',.0f' if price_currency == 'IDR' else ',.2f'
    range_low, range_high = ddm_value_range(last_div, r_pct, g_pct)
    range_high_text = _format_price(range_high, price_currency) if range_high is not None else 'no upper bound'

    # ── Result ─────────────────────────────────────────────────────────── #
    st.markdown(f':{badge_color}-badge[{badge_icon} {assessment}]')
    _metric_grid([
        dict(label='Intrinsic value', value=_format_price(intrinsic_value, price_currency),
             delta=f'{margin_of_safety * 100:+.1f}% vs price',
             help='Positive means the model value is above the current price (a margin of safety).'),
        dict(label='Current price', value=_format_price(current_price, price_currency)),
        dict(label='Value range', value=_format_price(range_low, price_currency),
             delta=f'to {range_high_text}', delta_color='off', delta_arrow='off',
             help=(
                 f'Low case: required return {r_pct + DDM_RANGE_STEP:.2f}%, growth {max(0.0, g_pct - DDM_RANGE_STEP):.2f}%. '
                 f'High case: required return {max(1.0, r_pct - DDM_RANGE_STEP):.2f}%, growth {g_pct + DDM_RANGE_STEP:.2f}%.'
                 + ('' if range_high is not None else
                    ' The high case has growth at or above the required return, where the model has no finite value.')
             )),
        dict(label='Next dividend (D1)', value=f'{next_div:,.2f}',
             help='Latest annual dividend grown by one year of terminal growth.'),
    ], per_row=4)

    res_cols = st.columns([2, 3])
    with res_cols[0], _card(':material/speed:', 'Value against price'):
        st.html(hp.plot_ddm_gauge(diff))

    # Sensitivity heatmap generation
    data = []
    g_range = [max(0.0, g_pct + i) for i in [-2, -1, 0, 1, 2]]
    r_range = [max(1.0, r_pct + i) for i in [-2, -1, 0, 1, 2]]

    for r_val in r_range:
        for g_val in g_range:
            val = gordon_value(last_div, r_val, g_val)
            if val is not None:
                data.append({
                    'Cost of Equity (r)': f"{r_val:.2f}%",
                    'Growth Rate (g)': f"{g_val:.2f}%",
                    'Intrinsic Value': val,
                    'r_val': r_val,
                    'g_val': g_val
                })

    if data:
        heatmap_df = pd.DataFrame(data)
        # Fills are computed here so each label can take the colour that contrasts with its cell.
        # The ramp is centred on the current price: yellow is near it, red below, green above.
        value_low = min(heatmap_df['Intrinsic Value'].min(), current_price)
        value_high = max(heatmap_df['Intrinsic Value'].max(), current_price)
        heatmap_df['fill'] = heatmap_df['Intrinsic Value'].apply(
            lambda v: cs.diverging_color(v, value_low, current_price, value_high)
        )
        heatmap_df['label_color'] = heatmap_df['fill'].apply(cs.readable_text_color)

        # The theme's y-axis grid would run through the middle of each row of cells and their labels.
        base = alt.Chart(heatmap_df).encode(
            x=alt.X('Growth Rate (g):O', sort=alt.EncodingSortField(field='g_val', order='ascending'),
                    axis=alt.Axis(grid=False)),
            y=alt.Y('Cost of Equity (r):O', sort=alt.EncodingSortField(field='r_val', order='descending'),
                    axis=alt.Axis(grid=False)),
        )

        heatmap = base.mark_rect().encode(
            color=alt.Color('fill:N', scale=None),
            tooltip=['Cost of Equity (r)', 'Growth Rate (g)', alt.Tooltip('Intrinsic Value:Q', format=value_format)]
        )

        text = base.mark_text(baseline='middle', fontSize=11).encode(
            text=alt.Text('Intrinsic Value:Q', format=value_format),
            color=alt.Color('label_color:N', scale=None),
        )

        chart = (heatmap + text).properties(height=190)

        with res_cols[1], _card(':material/grid_on:',
            'Sensitivity of intrinsic value',
            'Green cells are above the current price, red cells below it.',
        ):
            st.altair_chart(chart, width='stretch', theme=None)


@st.cache_data(max_entries=64, ttl=6 * 60 * 60, show_spinner=False)
def _calc_best_buy_cached(stock_name, data_version, _price_df, _sdf):
    """Cache buy-timing results by stock and source-data digest."""
    del stock_name, data_version
    return hd.calc_best_buy_timing(_price_df, _sdf)


def render_best_buy_timing(price_df, sdf, stock_name):
    """
    Render two charts that answer "When is the best time to buy?":
      1. Monthly price seasonality (bar + IQR error band)
      2. Average price trajectory relative to ex-dividend date
    """
    import calendar as _cal

    try:
        seasonality_df, pre_ex_df, ex_drop_stats = _calc_best_buy_cached(
            stock_name, _dataframe_version(price_df, sdf), price_df, sdf
        )
    except Exception as e:
        st.warning(f'Could not compute buy-timing analysis: {e}')
        return

    if seasonality_df is None and pre_ex_df is None:
        st.info('Not enough historical data to compute buy-timing analysis (need ≥ 2 years of price data).')
        return

    chart_cols = st.columns(2)

    # ------------------------------------------------------------------ #
    # Chart 1 — Monthly Seasonality                                        #
    # ------------------------------------------------------------------ #
    with chart_cols[0], _card(':material/calendar_month:',
        'Monthly price seasonality',
        'Price relative to the annual average. Below 100 means cheaper than average.',
    ):

        if seasonality_df is not None:
            month_order = list(_cal.month_abbr[1:])
            best_month_row = seasonality_df.loc[seasonality_df['mean'].idxmin()]
            best_month = best_month_row['month_name']
            best_val = best_month_row['mean']

            base = alt.Chart(seasonality_df)

            # IQR band
            band = base.mark_area(opacity=0.18, color=cs.CHART_PRIMARY).encode(
                x=alt.X('month_name:O', sort=month_order, title='Month'),
                y=alt.Y('q25:Q', title='Relative price (%)'),
                y2=alt.Y2('q75:Q'),
            )

            # Median line
            line = base.mark_line(point=True, color=cs.CHART_PRIMARY, strokeWidth=2.25).encode(
                x=alt.X('month_name:O', sort=month_order),
                y=alt.Y('median:Q', scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip('month_name:O', title='Month'),
                    alt.Tooltip('mean:Q', title='Avg Relative Price', format='.2f'),
                    alt.Tooltip('median:Q', title='Median', format='.2f'),
                    alt.Tooltip('q25:Q', title='Q25', format='.2f'),
                    alt.Tooltip('q75:Q', title='Q75', format='.2f'),
                ]
            )

            # Reference line at 100
            ref = alt.Chart(pd.DataFrame({'y': [100]})).mark_rule(
                color=cs.CHART_NEUTRAL, strokeDash=[6, 4], strokeWidth=1
            ).encode(y='y:Q')

            # Highlight bar for cheapest month
            best_data = seasonality_df[seasonality_df['month_name'] == best_month]
            best_bar = alt.Chart(best_data).mark_bar(
                color=cs.CHART_PRIMARY_DARK, opacity=0.28, width=30
            ).encode(
                x=alt.X('month_name:O', sort=month_order),
                y=alt.Y('q25:Q'),
                y2=alt.Y2('q75:Q'),
            )

            chart = (band + best_bar + line + ref).properties(height=230)
            st.altair_chart(chart, width='stretch', theme=None)

            years_observed = pd.to_datetime(price_df['date'], errors='coerce').dt.year.nunique()
            st.info(
                f'**Historically cheapest month: {best_month}**, at {best_val:.1f}% '
                f'of the annual average across {years_observed} years. Seasonality may not persist.',
                icon=':material/calendar_month:',
            )
        else:
            st.caption('Not enough price history for monthly seasonality (needs at least 2 years).')

    # ------------------------------------------------------------------ #
    # Chart 2 — Pre-Ex-Date Trajectory                                     #
    # ------------------------------------------------------------------ #
    with chart_cols[1], _card(':material/event:',
        'Price around the ex-dividend date',
        'Normalised to the ex-date price = 100. Below 100 before day 0 means a dip ahead of the ex-date.',
    ):

        if pre_ex_df is not None and not pre_ex_df.empty:
            # Clip to only days with meaningful coverage (avoid sparse edges)
            pre_ex_plot = pre_ex_df[
                (pre_ex_df['days_to_ex'] >= -180) & (pre_ex_df['days_to_ex'] <= 30)
            ].copy()

            base = alt.Chart(pre_ex_plot)

            band = base.mark_area(opacity=0.18, color=cs.CHART_BLUE).encode(
                x=alt.X('days_to_ex:Q', title='Days to ex-date'),
                y=alt.Y('q25:Q', title='Relative price (ex-date = 100)'),
                y2=alt.Y2('q75:Q'),
            )

            line = base.mark_line(color=cs.CHART_BLUE, strokeWidth=2.25).encode(
                x=alt.X('days_to_ex:Q'),
                y=alt.Y('mean:Q', scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip('days_to_ex:Q', title='Days to ex-date'),
                    alt.Tooltip('mean:Q', title='Avg Relative Price', format='.2f'),
                    alt.Tooltip('median:Q', title='Median', format='.2f'),
                ]
            )

            # Ex-date vertical rule
            ex_rule = alt.Chart(pd.DataFrame({'x': [0]})).mark_rule(
                color=cs.CHART_NEGATIVE, strokeDash=[5, 4], strokeWidth=2
            ).encode(x='x:Q')

            ex_label = alt.Chart(pd.DataFrame({'x': [2], 'y': [pre_ex_plot['mean'].max()], 'text': ['Ex-Date']})).mark_text(
                align='left', color=cs.CHART_NEGATIVE, fontSize=11
            ).encode(x='x:Q', y='y:Q', text='text:N')

            ref = alt.Chart(pd.DataFrame({'y': [100]})).mark_rule(
                color=cs.CHART_NEUTRAL, strokeDash=[6, 4], strokeWidth=1
            ).encode(y='y:Q')

            chart = (band + line + ref + ex_rule + ex_label).properties(height=230)
            st.altair_chart(chart, width='stretch', theme=None)

            # Find the best dip point
            pre_only = pre_ex_plot[pre_ex_plot['days_to_ex'] < 0]
            if not pre_only.empty:
                best_dip = pre_only.loc[pre_only['mean'].idxmin()]
                dip_day = int(best_dip['days_to_ex'])
                dip_val = best_dip['mean']
                msg = (
                    f'**Lowest point before the ex-date: about {abs(dip_day)} days before**, '
                    f'on average {100 - dip_val:.1f}% below the ex-date price'
                )
                if ex_drop_stats:
                    msg += (
                        f". Median ex-date move: **{ex_drop_stats['median']:.1f}%** "
                        f"across {ex_drop_stats['count']} events."
                    )
                st.info(msg + ' Historical patterns are descriptive, not a recommendation.',
                        icon=':material/event:')
        else:
            st.caption('No dividend history to compute the price path around ex-dates.')


def render_compounding_simulation(stock_name, price_df, sdf, cp_df=None, currency='IDR'):

    this_year = datetime.now().year
    
    # Determine minimum start year and maximum end year based on data availability and IPO
    price_min_year = 2010
    price_max_year = this_year - 1
    if not price_df.empty:
        try:
            price_dates = pd.to_datetime(price_df['date'])
            price_min_year = price_dates.min().year
            price_max_year = price_dates.max().year
        except:
            pass
            
    ipo_year = 0
    if cp_df is not None and stock_name in cp_df.index:
        ipo_date = cp_df.loc[stock_name, 'ipoDate']
        if pd.notna(ipo_date) and ipo_date:
            try:
                ipo_year = int(str(ipo_date).split('-')[0])
            except:
                pass
                
    min_start_year = max(price_min_year, ipo_year)
    max_start_year = min(this_year - 2, price_max_year - 1)

    if min_start_year > max_start_year:
        st.warning(f"Stock {stock_name} does not have enough historical data (needs to exist since {max_start_year} or earlier) for a compounding simulation.")
        return

    # ── Currency display config ────────────────────────────────────────── #
    if currency == 'IDR':
        curr_symbol   = 'Rp'
        unit_label    = 'million'
        unit_divisor  = 1_000_000
        unit_suffix   = 'M'
        invest_mult   = 1_000_000
        init_default  = 10
        topup_default = 1
        init_max      = 10000
        topup_max     = 100
    else:
        curr_symbol   = '$'
        unit_label    = 'thousand'
        unit_divisor  = 1_000
        unit_suffix   = 'K'
        invest_mult   = 1_000
        init_default  = 10
        topup_default = 1
        init_max      = 1_000_000
        topup_max     = 100_000

    cols = st.columns(4)
    start_year = cols[0].number_input(
        label='Start year', 
        value=max(2011, min_start_year), 
        min_value=min_start_year, 
        max_value=max_start_year, 
        key=f"sim_start_{stock_name}"
    )
    end_year = cols[1].number_input(
        label='End year', 
        value=min(this_year-1, price_max_year), 
        min_value=start_year+1, 
        max_value=price_max_year, 
        key=f"sim_end_{stock_name}"
    )
    initial_value = cols[2].number_input(label=f'Initial investment ({curr_symbol} {unit_label})', value=init_default, min_value=1, max_value=init_max, key=f"sim_init_{stock_name}")
    monthly_topup = cols[3].number_input(label=f'Monthly top-up ({curr_symbol} {unit_label})', value=topup_default, min_value=0, max_value=topup_max, key=f"sim_monthly_{stock_name}")

    porto, activities = hd.simulate_dividend_compounding(
        stock_name, price_df, sdf,
        start_year, end_year,
        initial_value * invest_mult,
        monthly_topup * invest_mult,
    )

    if not porto:
        st.warning('No simulation data available for the selected period.')
        return

    # ── Build portfolio timeline DataFrame ─────────────────────────────── #
    porto_df = pd.DataFrame(porto)
    porto_df['date']      = pd.to_datetime(porto_df['date'])
    porto_df['cost']      = porto_df['num_stock'] * porto_df['price'] * 100
    porto_df['cum_stock'] = porto_df['num_stock'].cumsum()
    porto_df['cum_cost']  = porto_df['cost'].cumsum()
    porto_df['mkt_value'] = porto_df['price'] * porto_df['cum_stock'] * 100

    # Calculate cumulative top-up (Out-of-pocket investment)
    # NOTE: porto_df dates can be unreliable (price_df is sorted newest-first,
    # so buy dates recorded by buy_stock() may not reflect true chronology).
    # Compute total invested directly from the known start/end years instead.
    init_val = initial_value * invest_mult
    topup_val = monthly_topup * invest_mult
    total_months = (end_year - start_year + 1) * 12 - 1  # first month = initial investment
    porto_df['months_passed'] = range(len(porto_df))  # approximate for chart shape
    porto_df['cum_topup'] = init_val + porto_df['months_passed'] * topup_val

    # ── Parse dividend income from activity log ─────────────────────────── #
    div_rows = []
    for act in activities:
        if 'receive dividend' in act:
            try:
                parts = act.split()
                act_date = pd.to_datetime(parts[0])
                total_idx = parts.index('Total') + 1
                total_div = float(parts[total_idx])
                div_rows.append({'date': act_date, 'dividend_income': total_div})
            except Exception:
                pass
    div_income_df = pd.DataFrame(div_rows) if div_rows else pd.DataFrame(columns=['date', 'dividend_income'])

    # ── Key metrics ────────────────────────────────────────────────────── #
    n_years         = end_year - start_year + 1
    total_invested  = init_val + total_months * topup_val
    final_mkt_value = porto_df['mkt_value'].iloc[-1]
    total_dividends = div_income_df['dividend_income'].sum() if not div_income_df.empty else 0
    final_lots      = int(porto_df['cum_stock'].iloc[-1])
    avg_price       = porto_df['price'].mean()
    div_lots_approx = int(total_dividends / (avg_price * 100)) if avg_price > 0 else 0

    if not div_income_df.empty:
        div_income_df['year'] = div_income_df['date'].dt.year
        _annual_div = div_income_df.groupby('year')['dividend_income'].sum()
        latest_annual_div = _annual_div.iloc[-1]
    else:
        latest_annual_div = 0

    yoc             = (latest_annual_div / total_invested) * 100 if total_invested > 0 else 0
    total_return_pct = (final_mkt_value / total_invested - 1) * 100 if total_invested > 0 else 0

    # ── Hero KPI row ───────────────────────────────────────────────────── #
    def _fmt(val):
        return f'{curr_symbol} {val/unit_divisor:,.1f}{unit_suffix}'

    pct_from_div = div_lots_approx / final_lots * 100 if final_lots > 0 else 0

    _metric_grid([
        dict(label='Total invested', value=_fmt(total_invested),
             help='Out-of-pocket cash: the initial investment plus monthly top-ups.'),
        dict(label='Portfolio value', value=_fmt(final_mkt_value),
             delta=f'{total_return_pct:+.1f}% total return'),
        dict(label='Dividends received', value=_fmt(total_dividends)),
        dict(label='Yield on cost', value=f'{yoc:.1f}%',
             help='Dividends received in the final year divided by the total invested.'),
        dict(label='Lots bought with dividends', value=f'~{div_lots_approx:,}',
             delta=f'{pct_from_div:.0f}% of {final_lots:,} lots' if div_lots_approx > 0 else None,
             delta_color='off', delta_arrow='off',
             help=f'Approximate lots bought over {n_years} years by reinvesting dividends, '
                  'with no extra cash from your pocket.'),
    ], per_row=5)

    chart_col1, chart_col2 = st.columns([3, 2])

    # ── Chart 1: Stacked area — cost basis vs gains ─────────────────────── #
    with chart_col1, _card(':material/trending_up:',
        'Portfolio growth',
        'Green = market value · Blue dashed = total cost including reinvested dividends · Grey dashed = out-of-pocket cash',
    ):

        topup_area = alt.Chart(porto_df).mark_area(
            opacity=0.16, color=cs.CHART_NEUTRAL, interpolate='monotone'
        ).encode(
            x=alt.X('date:T', title='Date'),
            y=alt.Y('cum_topup:Q', stack=None),
        )

        cost_area = alt.Chart(porto_df).mark_area(
            opacity=0.28, color=cs.CHART_BLUE, interpolate='monotone'
        ).encode(
            x=alt.X('date:T', title='Date'),
            y=alt.Y('cum_cost:Q', title=f'Value ({curr_symbol})', stack=None),
        )
        mkt_area = alt.Chart(porto_df).mark_area(
            opacity=0.24, color=cs.CHART_PRIMARY, interpolate='monotone'
        ).encode(
            x=alt.X('date:T'),
            y=alt.Y('mkt_value:Q', stack=None),
        )
        mkt_line = alt.Chart(porto_df).mark_line(
            color=cs.CHART_PRIMARY_DARK, strokeWidth=2.5, interpolate='monotone'
        ).encode(
            x=alt.X('date:T'),
            y=alt.Y('mkt_value:Q'),
            tooltip=[
                alt.Tooltip('date:T', title='Date'),
                alt.Tooltip('mkt_value:Q', title='Portfolio Value', format=',.0f'),
                alt.Tooltip('cum_cost:Q', title='Total Cost (incl. Div)', format=',.0f'),
                alt.Tooltip('cum_topup:Q', title='Out-of-pocket Investment', format=',.0f'),
            ]
        )
        cost_line = alt.Chart(porto_df).mark_line(
            color=cs.CHART_BLUE, strokeWidth=1.5, strokeDash=[5, 3], interpolate='monotone'
        ).encode(
            x=alt.X('date:T'),
            y=alt.Y('cum_cost:Q'),
        )
        topup_line = alt.Chart(porto_df).mark_line(
            color=cs.CHART_NEUTRAL, strokeWidth=1.5, strokeDash=[2, 2], interpolate='monotone'
        ).encode(
            x=alt.X('date:T'),
            y=alt.Y('cum_topup:Q'),
        )
        st.altair_chart((topup_area + cost_area + mkt_area + mkt_line + cost_line + topup_line).properties(height=240), width='stretch', theme=None)

    # ── Chart 2: Annual dividend income snowball ─────────────────────────── #
    with chart_col2, _card(':material/savings:',
        'Annual dividend income',
        'Grows as reinvested dividends add to the number of shares held.',
    ):

        if not div_income_df.empty:
            div_income_df['year'] = div_income_df['date'].dt.year
            annual_div = div_income_df.groupby('year')['dividend_income'].sum().reset_index()
            annual_div['year_str'] = annual_div['year'].astype(str)

            bar = alt.Chart(annual_div).mark_bar(
                cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color=cs.CHART_AMBER
            ).encode(
                x=alt.X('year_str:O', title='Year', sort=None),
                y=alt.Y('dividend_income:Q', title=f'Dividend income ({curr_symbol})'),
                tooltip=[
                    alt.Tooltip('year_str:O', title='Year'),
                    alt.Tooltip('dividend_income:Q', title='Annual Dividend', format=',.0f'),
                ]
            )
            trend = alt.Chart(annual_div).mark_line(
                color=cs.CHART_PRIMARY, strokeWidth=2, strokeDash=[4, 2]
            ).encode(
                x=alt.X('year_str:O', sort=None),
                y=alt.Y('dividend_income:Q'),
            )
            st.altair_chart((bar + trend).properties(height=240), width='stretch', theme=None)
        else:
            st.caption('No dividends were paid in this period.')

    with st.expander('Transaction log', icon=':material/receipt_long:'):
        st.dataframe(pd.DataFrame({'Activity': activities}), hide_index=True)

def render_classic_view(stock_name, filtered_df, fin, cp_df, price_df, sdf, n_share, sl, allow_section_scroll=True):
    currency = (
        cp_df.loc[stock_name, 'currency']
        if stock_name in cp_df.index and 'currency' in cp_df.columns
        else ('IDR' if sl == 'JKSE' else 'USD')
    )

    section_param = st.query_params.get('section')
    requested_section_key = _normalize_research_section(section_param)
    requested_section = _RESEARCH_SECTIONS[requested_section_key]
    widget_key = f'research_section_{stock_name}'
    query_state_key = f'_research_section_query_{stock_name}'
    query_signature = requested_section_key if section_param is not None else None

    # Widget state outlives URL navigation, so refresh it when a deep link changes.
    if widget_key not in st.session_state or st.session_state.get(query_state_key) != query_signature:
        st.session_state[widget_key] = requested_section
        st.session_state[query_state_key] = query_signature

    def _research_section_changed():
        selected = st.session_state.get(widget_key, requested_section)
        selected_key = _RESEARCH_SECTION_KEYS.get(selected, 'dividends')
        if st.query_params.get('section') != selected_key:
            st.query_params['section'] = selected_key
        st.session_state[query_state_key] = selected_key

    section = st.segmented_control(
        'Research section',
        required=True,
        options=list(_RESEARCH_SECTIONS.values()),
        key=widget_key,
        on_change=_research_section_changed,
        help='Choose one analysis at a time. The selection is saved in the URL for sharing.',
        width='stretch',
    )

    section_key = _RESEARCH_SECTION_KEYS.get(section, 'dividends')
    anchor_name = f'research-{section_key}'
    body = st.container(key='research-body')
    body.html(_RESEARCH_STYLES)
    with body:
        add_anchor(anchor_name)

        # tests/live/smoke.spec.js finds these headings by their exact text.
        headings = {
            'dividends': f'Dividend history: {stock_name}',
            'financials': f'Financial information: {stock_name}',
            'multiples': f'Valuation multiples: {stock_name}',
            'intrinsic-value': f'Dividend discount model: {stock_name}',
            'price-technicals': f'Price movement: {stock_name}',
            'buy-timing': f'Historical buy timing: {stock_name}',
            'compounding': f'Compounding simulation: {stock_name}',
        }
        st.subheader(headings[section_key])
        st.caption(_RESEARCH_SECTION_INTROS[section_key])

        if section == 'Dividends':
            render_dividend_history(sdf, stock_name, filtered_df, fin=fin, n_share=n_share, currency=currency, cp_df=cp_df, price_df=price_df)
        elif section == 'Financials':
            render_financial_info(fin, currency, stock_name, filtered_df)
        elif section == 'Multiples':
            render_valuation_analysis(price_df, fin, n_share, sl, stock_name, filtered_df, cp_df=cp_df, sdf=sdf)
        elif section == 'Intrinsic value':
            render_ddm_valuation(sdf, stock_name, filtered_df, fin=fin, cp_df=cp_df, price_df=price_df, n_share=n_share)
        elif section == 'Price and technicals':
            _stock_row = filtered_df.loc[stock_name] if stock_name in filtered_df.index else None
            render_price_movement(price_df, stock_name=stock_name, stock_row=_stock_row, currency=currency)
        elif section == 'Buy timing':
            render_best_buy_timing(price_df, sdf, stock_name)
        else:
            render_compounding_simulation(stock_name, price_df, sdf, cp_df=cp_df, currency=currency)

    scroll_target = (stock_name, section_key)
    if section_param is not None and st.session_state.get('_last_research_scroll_target') != scroll_target:
        if allow_section_scroll:
            _scroll_to_anchor(anchor_name)
        st.session_state['_last_research_scroll_target'] = scroll_target




default_sl = 0
if 'market' in st.query_params:
    market_param = st.query_params['market']
    if market_param in ['S&P500', 'SP500', 'US']:
        default_sl = 1


logger = get_logger('screener')

# The stock shown on the previous run. A deep link on the first run keeps its own scroll
# behaviour; later changes of stock scroll the page down to the stock header.
_is_first_run = '_stock_picker_viewed' not in st.session_state
st.session_state.setdefault('_stock_picker_viewed', None)

full_table_section = st.container(border=True)

header_controls = page_header.container(
    horizontal=True, width='content', vertical_alignment='center', gap='small',
)

# The table's toolbar is one row: quick screen, "Add filter" and the filter chips on the left;
# ranking and table view right-aligned. Labels are hidden since the options name themselves.
# It wraps on narrow screens.
table_controls = full_table_section.container(
    horizontal=True,
    vertical_alignment='center',
    gap='small',
    key='screen-filters',
)

# The stock search is the page's main way into a stock, so it stands out from the other
# controls: a forest outline with a mint ring, a magnifier icon and a taller box.
_SEARCH_ICON = (
    "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18' "
    "viewBox='0 0 24 24' fill='none' stroke='%23073f2e' stroke-width='2.4' stroke-linecap='round'%3E"
    "%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E\")"
)
_SEARCH_STYLES = f"""
<style>
.st-key-stock-search [data-baseweb="select"] > div,
.st-key-stock-search [data-baseweb="input"] {{
  min-height: 2.75rem; border: 1.5px solid {_T['forest']}; border-radius: 12px;
  background: #fff {_SEARCH_ICON} no-repeat 13px center;
  padding-left: 30px; box-shadow: 0 0 0 4px {_T['mint']};
}}
.st-key-stock-search [data-baseweb="input"] > div {{ background: transparent; }}
.st-key-stock-search input {{ font-weight: 600; color: {_T['ink']}; }}
.st-key-stock-search input::placeholder {{ color: {_T['muted']}; }}
</style>
"""

stock_options = ['Indonesian Stock', 'S&P 500 (US and World Stock)']
# Short display labels keep the title row compact.
_STOCK_LIST_LABELS = {
    'Indonesian Stock': 'Indonesia',
    'S&P 500 (US and World Stock)': 'S&P 500',
}


def _market_changed():
    # Keep the URL shareable; a ticker from the other market would not resolve.
    st.query_params['market'] = 'US' if st.session_state.get('sl') == stock_options[1] else 'ID'
    st.query_params.pop('stock', None)
    # Each market keeps its own filters; the other market's params would not apply
    for name in screens.param_names():
        st.query_params.pop(name, None)


with header_controls:
    stock_select = st.segmented_control(
        'Stock List Selection',
        required=True,
        options=stock_options,
        default=stock_options[default_sl],
        format_func=_STOCK_LIST_LABELS.get,
        key='sl',
        on_change=_market_changed,
        width='content',
        label_visibility='collapsed',
    )
    # The stock search is drawn here once the table has run, since a clicked row fills it in.
    st.html(_SEARCH_STYLES)
    stock_search_slot = st.container(width=320, key='stock-search')

if stock_select == 'Indonesian Stock':
    sl = 'JKSE'
else:
    sl = 'S&P500'

if sl == 'JKSE':
    key = 'div_score_jkse'
    currency = 'IDR'
else:
    key = 'div_score_sp500'
    currency = 'USD'

final_df = get_div_score_table(key)
if sl != 'JKSE':
    final_df = final_df.drop('GOOGL', errors='ignore')

# ---------------------------------------------------------------------------
# Column pruning — keep only columns actually used in the page
# ---------------------------------------------------------------------------
_KEEP_COLS = [
    # Identifiers / display
    'companyName', 'price', 'changes', 'sector', 'industry', 'mktCap', 'ipoDate',
    # Dividend
    'yield', 'lastDiv', 'scoreDiv', 'avgFlatAnnualDivIncrease', 'numDividendYear',
    'positiveYear', 'numOfYear', 'maximumCutPct', 'max10CutPct', 'cum10CutPct',
    # Financial
    'peRatio', 'psRatio', 'revenueGrowth', 'netIncomeGrowth',
    'medianProfitMargin', 'recentProfitMargin', 'earningTTM', 'revenueTTM',
    'revenueGrowthTTM', 'netIncomeGrowthTTM', 'beta',
    # Returns
    'return_7d', 'return_1m', 'return_1y', 'return_10y',
    'total_return_1y', 'total_return_10y',
    # Syariah and state ownership tags (JKSE only)
    'is_syariah', 'state_owned',
]

_TABLE_PRESETS = {
    'Essentials': [
        'Rank', 'sector', 'industry', 'price', 'lastDiv', 'yield', 'DScore', 'numDividendYear',
        'peRatio', 'medianProfitMargin', 'total_return_1y',
    ],
    'Fundamentals': [
        'Rank', 'price', 'mktCapDisplay', 'peRatio', 'psRatio',
        'revenueGrowth', 'netIncomeGrowth', 'medianProfitMargin',
        'earningTTMDisplay', 'revenueTTMDisplay',
    ],
    'Returns and risk': [
        'Rank', 'price', 'beta', 'return_7d', 'return_1m', 'return_1y',
        'total_return_1y', 'return_10y', 'total_return_10y',
    ],
}
_TABLE_PRESET_LABELS = {
    'Returns and risk': 'Returns',
}
# On phones only a column or two fits beside the pinned rank and stock, so yield and score come
# first there and the wide sector and industry text goes last
_PHONE_FIRST = ['yield', 'DScore']
_PHONE_LAST = ['sector', 'industry']


def phone_column_order(columns):
    """A preset's columns reordered for phones: Rank, then yield and score, then the rest, sector and industry last."""
    lead = [c for c in columns if c == 'Rank'] + [c for c in _PHONE_FIRST if c in columns]
    tail = [c for c in _PHONE_LAST if c in columns]
    return lead + [c for c in columns if c not in lead and c not in tail] + tail
_keep = [c for c in _KEEP_COLS if c in final_df.columns]
final_df = final_df[_keep]

# ---------------------------------------------------------------------------
# Filter bar: quick screens, an "Add filter" picker and one chip per active filter.
# The filters themselves (columns, defaults, URL params, presets) live in harvest/screens.py.
# Callbacks get every name they need as arguments: they run at the start of the next run.
# ---------------------------------------------------------------------------
_CHIP_STYLES = f"""
<style>
.st-key-screen-filters [class*="st-key-chip-"] [data-testid="stPopoverButton"] {{
  border-radius: 999px; min-height: 2.25rem; padding: 0.2rem 0.9rem;
  background: {_T['mint']}; border: 1px solid {_T['line']}; color: {_T['forest']}; font-weight: 600;
}}
.st-key-screen-filters [class*="st-key-chip-"] [data-testid="stPopoverButton"]:hover {{
  border-color: {_T['forest']};
}}
/* The "+ Filter" box is 120px and Streamlit sizes its list to the box, cutting names such as
   "Classification · No BUMN (+Anak)". The list is attached to the page body, so it is picked out by
   the listbox's name (the selectbox label "Add filter"). Its virtual list also pins every row to
   the box's width, so the rows are stretched too. Other dropdowns keep their own width.
   No angle brackets in here: st.html drops a style block whose text looks like a tag. */
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Add filter"]) {{
  min-width: min(300px, calc(100vw - 16px));
}}
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Add filter"]) [role="listbox"] > div,
[data-testid="stSelectboxVirtualDropdown"]:has([role="listbox"][aria-label="Add filter"]) [role="listbox"] > div > div {{
  width: 100% !important;
}}
</style>
"""


def _chip_key(market_slug, filter_key):
    return f'chip-{market_slug}-{filter_key}'


def _input_key(market_slug, filter_key):
    return f'filter-input-{market_slug}-{filter_key}'


def _pick_preset(filters_key, preset_key, presets):
    name = st.session_state.get(preset_key)
    if name in presets:
        st.session_state[filters_key] = dict(presets[name])


def _add_filter(filters_key, picker_key, market, market_slug):
    filter_key = st.session_state.get(picker_key)
    st.session_state[picker_key] = None
    spec = screens.SPECS.get(filter_key)
    if spec is None:
        return
    default = spec.default_for(market)
    st.session_state[filters_key].setdefault(filter_key, list(default) if isinstance(default, list) else default)
    if spec.kind in ('min', 'max', 'multi'):
        # Open the new chip so its value can be set straight away
        st.session_state[_chip_key(market_slug, filter_key)] = True


def _apply_filter(filters_key, market_slug, filter_key):
    spec = screens.SPECS[filter_key]
    value = st.session_state.get(_input_key(market_slug, filter_key))
    filters = st.session_state[filters_key]
    if spec.kind == 'multi':
        value = sorted(value or [])
        if value:
            filters[filter_key] = value
        else:
            filters.pop(filter_key, None)
    elif value is not None:
        filters[filter_key] = int(value) if isinstance(spec.step, int) else float(value)
    st.session_state[_chip_key(market_slug, filter_key)] = False


def _remove_filter(filters_key, filter_key):
    st.session_state[filters_key].pop(filter_key, None)


def _filter_editor(spec, value, filters_key, market_slug, sector_options):
    """The inside of a chip: the filter's input and Apply, or just its note for on/off filters."""
    if spec.help:
        st.caption(spec.help)
    if spec.kind in ('min', 'max', 'multi'):
        input_key = _input_key(market_slug, spec.key)
        if input_key not in st.session_state:
            # Start from the active value each time the chip opens; unapplied edits are dropped on close
            if spec.kind == 'multi':
                st.session_state[input_key] = list(value)
            else:
                st.session_state[input_key] = int(value) if isinstance(spec.step, int) else float(value)
        with st.form(f'filter-form-{market_slug}-{spec.key}', border=False):
            if spec.kind == 'multi':
                st.multiselect(
                    spec.label, sorted(set(sector_options) | set(value)),
                    placeholder='Any sector', key=input_key,
                )
            else:
                bound = 'min' if spec.kind == 'min' else 'max'
                unit = f', {spec.unit}' if spec.unit else ''
                st.number_input(
                    f'{spec.label} ({bound}{unit})',
                    min_value=spec.min_value, max_value=spec.max_value, step=spec.step,
                    format=None if isinstance(spec.step, int) else '%.1f',
                    key=input_key,
                )
            st.form_submit_button(
                'Apply', type='primary', on_click=_apply_filter, args=(filters_key, market_slug, spec.key),
            )
    st.button(
        'Remove filter', icon=':material/close:', type='tertiary', key=f'filter-remove-{market_slug}-{spec.key}',
        on_click=_remove_filter, args=(filters_key, spec.key),
    )


def render_filter_bar(container, df, market):
    """Draw the filter bar into ``container`` and return the active filters for ``market``."""
    market_slug = 'jkse' if market == 'JKSE' else 'us'
    filters_key = f'screen_filters_{market_slug}'
    preset_key = f'screen_preset_{market_slug}'
    picker_key = f'screen_add_filter_{market_slug}'
    columns = list(df.columns)

    if filters_key not in st.session_state:
        # Open on the URL's filters, so links such as /stock_picker?syariah=1 arrive filtered
        st.session_state[filters_key] = screens.from_params(st.query_params, market, columns)
    active = st.session_state[filters_key]

    # Keep the URL shareable: one param per filter that differs from the default view
    for name, value in screens.to_params(active, market, columns).items():
        if value is None:
            if name in st.query_params:
                st.query_params.pop(name)
        elif st.query_params.get(name) != value:
            st.query_params[name] = value

    presets = screens.presets_for(market, columns)
    # The quick screen shows which preset the filters match, or none once they are edited
    st.session_state[preset_key] = screens.matching_preset(active, presets)
    sector_options = sorted(s for s in df['sector'].dropna().unique() if isinstance(s, str) and s) \
        if 'sector' in df.columns else []

    with container:
        st.html(_CHIP_STYLES)
        st.selectbox(
            'Quick screen', list(presets), index=None, key=preset_key,
            format_func=lambda name: f'Screen: {name}', placeholder='Screen: Custom',
            on_change=_pick_preset, args=(filters_key, preset_key, presets),
            label_visibility='collapsed', width=170,
        )
        st.selectbox(
            'Add filter',
            [spec.key for spec in screens.available_filters(market, columns) if spec.key not in active],
            index=None, placeholder='+ Filter', key=picker_key,
            format_func=lambda k: f'{screens.SPECS[k].group} · {screens.SPECS[k].label}',
            on_change=_add_filter, args=(filters_key, picker_key, market, market_slug),
            label_visibility='collapsed', width=120,
        )
        for filter_key, value in list(active.items()):
            spec = screens.SPECS.get(filter_key)
            if spec is None or not spec.available(market, columns):
                continue
            chip = st.popover(spec.chip(value), key=_chip_key(market_slug, filter_key), on_change='rerun')
            if chip.open:
                with chip:
                    _filter_editor(spec, value, filters_key, market_slug, sector_options)
    return active


active_filters = render_filter_bar(table_controls, final_df, sl)

# Ranking and table view end the control row, pushed right. The Dividend score column's
# header tooltip explains the chosen ranking.
with table_controls:
    st.space('stretch')
    rank_by = st.selectbox(
        'Rank by',
        RANK_OPTIONS,
        key='rank_by',
        format_func=lambda option: f'Rank: {option}',
        label_visibility='collapsed',
        width=155,
    ) or RANK_OPTIONS[0]
    table_preset = st.selectbox(
        'Table view',
        list(_TABLE_PRESETS),
        key='table_view',
        format_func=lambda preset: f'View: {_TABLE_PRESET_LABELS.get(preset, preset)}',
        label_visibility='collapsed',
        width=170,
    ) or 'Essentials'

# ---------------------------------------------------------------------------
# Cached compute pipeline — only re-runs when final_df changes
# ---------------------------------------------------------------------------
@st.cache_data(max_entries=24, ttl=6 * 60 * 60, show_spinner=False)
def _get_processed_df_cached(data_version, _df, mc_midpoint, rank_by='Balanced'):
    """Compute all derived columns and sort. Cached so it only runs when data changes."""
    del data_version
    return dscore.score_table(_df, mc_midpoint, rank_by)


def get_processed_df(df, currency='IDR', rank_by='Balanced'):
    return _get_processed_df_cached(_dataframe_version(df), df, MC_PENALTY_MIDPOINT[currency], rank_by)


with full_table_section:

    # Universe filters (Syariah, no BUMN) run before ranking, so Rank is recomputed among the stocks they keep
    final_df = screens.apply(final_df, active_filters, 'universe')

    filtered_df = get_processed_df(final_df, currency, rank_by)

    # Market cap, earning and revenue are shown in trillions of IDR or billions of USD
    divisor = 1_000_000_000_000 if sl == 'JKSE' else 1_000_000_000

    # Build display-only columns without mutating the cached filtered_df
    display_df = filtered_df.copy()
    mcap_pos    = display_df.columns.get_loc('mktCap')
    earning_pos = display_df.columns.get_loc('earningTTM')
    revenue_pos = display_df.columns.get_loc('revenueTTM')
    display_df.insert(mcap_pos,         'mktCapDisplay',    display_df['mktCap']     / divisor)
    display_df.insert(earning_pos + 1,  'earningTTMDisplay', display_df['earningTTM'] / divisor)
    display_df.insert(revenue_pos + 2,  'revenueTTMDisplay', display_df['revenueTTM'] / divisor)

    # View filters narrow the visible rows only; Rank stays relative to the full list.
    display_df = screens.apply(display_df, active_filters, 'view')

    if True:

        fin_suffix = ' T' if sl == 'JKSE' else ' B'
        currency_word = 'trillion IDR' if sl == 'JKSE' else 'billion USD'
        # One entry per table column: label, tooltip and how the cell is drawn (see harvest.screener_table).
        column_specs = {
            'Rank': dict(label='#', kind='rank', help=f'Rank based on the {rank_by} Dividend Score'),
            'price': dict(label='Price', help='Current Stock Price', decimals=0 if sl == 'JKSE' else 2, strong=True),
            'lastDiv': dict(
                label='Last div',
                help='Total ordinary dividends per share for the latest finalized fiscal year. '
                     'Dividend yield is this amount divided by the current price.',
                decimals=2,
            ),
            'yield': dict(label='Div yield', kind='yield', help='The dividend yield on the current price (in pct)'),
            'DScore': dict(label='Dividend score', kind='score', help=RANK_HELP[rank_by]),
            'numDividendYear': dict(label='Years paid', decimals=0, help='Number of years the stock has paid dividend'),
            'peRatio': dict(label='P/E', help='Price to Earnings Ratio'),
            'psRatio': dict(label='P/S', help='Price to Sales/Revenue Ratio'),
            'medianProfitMargin': dict(label='Profit margin', kind='pct', help='Median profit margin in the last 5 years'),
            'sector': dict(label='Sector', kind='sector', help='The sector of the stock'),
            'industry': dict(label='Industry', kind='text', help='The industry of the stock'),
            'mktCapDisplay': dict(label='Market cap', suffix=fin_suffix,
                                  help=f'Market Capitalization on the current price, in {currency_word}'),
            'revenueGrowth': dict(label='Revenue growth', kind='signed',
                                  help='Average revenue growth in the last 5 years'),
            'netIncomeGrowth': dict(label='Income growth', kind='signed',
                                    help='Average net income growth in the last 5 years'),
            'earningTTMDisplay': dict(label='Earning TTM', suffix=fin_suffix,
                                      help=f'Earning in the last twelve months, in {currency_word}'),
            'revenueTTMDisplay': dict(label='Revenue TTM', suffix=fin_suffix,
                                      help=f'Revenue in the last twelve months, in {currency_word}'),
            'beta': dict(label='Beta', help='Stock Beta (Risk relative to market)'),
            'return_7d': dict(label='7D', kind='signed', help='Price return in the last week'),
            'return_1m': dict(label='1M', kind='signed', help='Price return in the last month'),
            'return_1y': dict(label='1Y', kind='signed', help='Price return in the last 1 year'),
            'return_10y': dict(label='10Y', kind='signed', help='Price return in the last 10 years'),
            'total_return_1y': dict(label='Total 1Y', kind='signed',
                                    help='Total return (Price + Dividend) in the last 1 year'),
            'total_return_10y': dict(label='Total 10Y', kind='signed',
                                     help='Total return (Price + Dividend) in the last 10 years'),
        }

        column_order = [column for column in _TABLE_PRESETS[table_preset] if column in display_df.columns]
        if is_phone():
            column_order = phone_column_order(column_order)
        if len(display_df) < len(filtered_df):
            st.caption(
                f'Showing {len(display_df):,} of {len(filtered_df):,} stocks. '
                'Rank is relative to the full list.'
            )
        selected_input_key = 'stock_picker_input_jkse' if sl == 'JKSE' else 'stock_picker_input_us'
        clicked_stock = screener_table(
            display_df,
            [dict(key=column, **column_specs[column]) for column in column_order if column in column_specs],
            key=f'screener_table_{sl}',
            selected=st.session_state.get(selected_input_key),
            logo_base=_LOGO_BASE.get(sl),
        )



# The ticker box keeps a fixed key. Without one, Streamlit derives the widget's identity
# from its default value, so changing that default rebuilt the box and threw away
# whatever was typed, and a new ticker had to be entered twice. The box now owns the
# selection; a newly clicked table row or an outside change to ?stock= is pushed into it.
is_jkse = sl == 'JKSE'
input_key = 'stock_picker_input_jkse' if is_jkse else 'stock_picker_input_us'


def _normalize_ticker(ticker):
    ticker = ticker.strip().upper()
    if is_jkse and '.JK' not in ticker:
        ticker += '.JK'
    return ticker


# The table reports a click once, on the rerun it causes; otherwise this is None.
row_stock = clicked_stock
url_stock = st.query_params.get('stock')

incoming = None
if row_stock is not None and row_stock != st.session_state.get('_stock_picker_row'):
    incoming = row_stock
elif url_stock and (
    input_key not in st.session_state
    or url_stock != st.session_state.get('_stock_picker_url')
):
    incoming = url_stock
st.session_state['_stock_picker_row'] = row_stock

if is_jkse:
    ticker_options = sorted(final_df.index.tolist())
    if incoming is not None:
        incoming = _normalize_ticker(incoming)
        st.session_state[input_key] = incoming if incoming in ticker_options else None

    with stock_search_slot:
        select_stock = st.selectbox(
            label='Selected stock',
            options=ticker_options,
            index=None,
            key=input_key,
            placeholder='Search a stock, e.g. BBCA',
            label_visibility='collapsed',
        )
else:
    if incoming is not None:
        st.session_state[input_key] = _normalize_ticker(incoming)

    with stock_search_slot:
        select_stock = st.text_input(
            label='Selected stock',
            key=input_key,
            placeholder='Search a stock, e.g. AAPL or D05.SI',
            label_visibility='collapsed',
        )

stock_name = _normalize_ticker(select_stock) if select_stock and select_stock.strip() else None
if not stock_name:
    st.query_params.pop('stock', None)
    st.session_state['_stock_picker_url'] = None
    st.session_state['_stock_picker_viewed'] = None
    st.stop()

# Mirror the selection into the URL so the page can be shared or bookmarked.
if st.query_params.get('stock') != stock_name:
    st.query_params['stock'] = stock_name
st.session_state['_stock_picker_url'] = stock_name
# GA: one stock_view per stock per session (reruns on the same stock do not count again)
analytics.track_once('stock_view', f'stock:{sl}:{stock_name}', symbol=stock_name, market=sl)

try:
    with st.spinner(f'Loading data for {stock_name}...'):
        fin, cp_df, price_df, sdf, n_share = get_specific_stock_detail(stock_name, sl)
except Exception as e:
    logger.exception(f'Error downloading data for {stock_name}')
    st.error(
        f'Could not load {stock_name}. Check the ticker and exchange suffix, then try again. '
        'Examples: BBCA.JK, D05.SI, or 7203.T.'
    )
    st.stop()

# ── Per-stock SEO: dynamic title, meta, and JSON-LD ─────────────────────── #
_company_name = stock_name  # fallback
_sector = ''
_description_text = f'Analisis saham {stock_name}'
if cp_df is not None and not cp_df.empty and stock_name in cp_df.index:
    _cp = cp_df.loc[stock_name]
    _company_name = _cp.get('companyName', stock_name)
    _sector = _cp.get('sector', '')
    _sector_str = f' di sektor {_sector}' if _sector else ''
    _description_text = (
        f'Analisis lengkap saham {_company_name} ({stock_name}){_sector_str}: '
        f'riwayat dividen, laporan keuangan, harga saham, dan valuasi. '
        f'Temukan potensi dividen di Panen Dividen.'
    )

_seo_title = f'{_company_name} ({stock_name}) - Analisis Saham | Panen Dividen'
_seo_url = f"https://panendividen.com/stock_picker?stock={quote(stock_name, safe='')}"
_schema = json.dumps({
    '@context': 'https://schema.org',
    '@type': 'WebPage',
    'name': f'{_company_name} ({stock_name}) - Analisis Saham',
    'description': _description_text,
    'url': _seo_url,
    'isPartOf': {
        '@type': 'WebSite',
        'name': 'Panen Dividen',
        'url': 'https://panendividen.com',
    },
}, ensure_ascii=True).replace('</', '<\\/')
_seo_title_html = html.escape(_seo_title, quote=True)
_seo_description_html = html.escape(_description_text, quote=True)
_seo_url_html = html.escape(_seo_url, quote=True)
st.html(f"""
<title>{_seo_title_html}</title>
<meta name="description" content="{_seo_description_html}">
<meta property="og:title" content="{_seo_title_html}">
<meta property="og:description" content="{_seo_description_html}">
<meta property="og:url" content="{_seo_url_html}">
<meta name="twitter:card" content="summary">
<meta name="twitter:title" content="{_seo_title_html}">
<meta name="twitter:description" content="{_seo_description_html}">
<script type="application/ld+json">
{_schema}
</script>
""")
# ── End SEO ──────────────────────────────────────────────────────────────── #

stock_changed = not _is_first_run and st.session_state['_stock_picker_viewed'] != stock_name
st.session_state['_stock_picker_viewed'] = stock_name

stock_data = resolve_stock_data(stock_name, filtered_df, final_df, fin, cp_df, price_df, sdf, n_share)
add_anchor('stock-detail')
render_stock_header(stock_name, sl, cp_df, stock_data, filtered_df, final_df, currency)


default_dashboard = False
if 'overview' in st.query_params and st.query_params['overview'].lower() == 'true':
    default_dashboard = True

default_view = 'Score overview' if default_dashboard else 'Research'
view_row = st.container(horizontal=True, vertical_alignment='bottom', gap='medium')
mode = view_row.segmented_control(
    'Analysis view',
    required=True,
    options=['Research', 'Score overview'],
    default=default_view,
    help='Research shows one detailed analysis at a time. Score overview summarizes relative rankings.',
)
if mode == 'Score overview':
    # Names the stock beside the switch, so a screenshot of the overview says which stock it is.
    view_row.html(_view_identity_html(stock_name, cp_df))

if mode == 'Research':
    render_classic_view(stock_name, filtered_df, fin, cp_df, price_df, sdf, n_share, sl,
                        allow_section_scroll=not stock_changed)
else:
    render_dashboard_view(stock_name, filtered_df, fin, cp_df, price_df, sdf, n_share, final_df, stock_data)

# Scroll last, once the content below the header exists; earlier the page is too short
# for the header to reach the top.
if stock_changed:
    _scroll_to_anchor('stock-detail')
