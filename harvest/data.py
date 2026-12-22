import os
import io
import re
import time
import random
import tarfile
import threading
import datetime
import logging
import tempfile
import contextlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
from requests.adapters import HTTPAdapter

session = requests.Session()
adapter = HTTPAdapter(pool_connections=10, pool_maxsize=10)
session.mount('https://', adapter)
session.mount('http://', adapter)
requests.get = session.get
from typing import Dict

logger = logging.getLogger(__name__)

_DAGUERREO_DATA_BASE = 'https://cdn.jsdelivr.net/gh/mitbal/daguerreo-data@main'
_DAGUERREO_TARBALL_URL = 'https://codeload.github.com/mitbal/daguerreo-data/tar.gz/refs/heads/main'
_DAG_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_dag_not_found_cache: set = set()
_FMP_TIMEOUT = (10, 30)
_FMP_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_FMP_RETRIES = 4
_FMP_RETRY_BASE_DELAY = 1.5
_FMP_MAX_RETRY_AFTER = 30.0
_API_KEY_PATTERN = re.compile(r'(apikey=)[^&\s]+', re.IGNORECASE)
# Indirection so tests can skip real waits without patching time.sleep globally.
_fmp_sleep = time.sleep
_YAHOO_PROFILE_TTL = 60 * 60
_YAHOO_PROFILE_WORKERS = 8
_YAHOO_RETRY_DELAY = 2.0
# A stock whose last trade is older than this counts as not actively trading.
_YAHOO_STALE_AFTER = 30 * 24 * 60 * 60
# symbol -> (time fetched, profile dict or None when Yahoo has no such stock)
_yahoo_profile_cache: dict = {}


def redact_api_key(text):
    """``text`` with the value of every ``apikey=`` query parameter replaced."""
    return _API_KEY_PATTERN.sub(r'\1REDACTED', str(text))


class RateLimiter:
    """Spaces calls at least ``60 / per_minute`` seconds apart across threads."""

    def __init__(self, per_minute):
        self.interval = 60.0 / per_minute if per_minute > 0 else 0.0
        self.lock = threading.Lock()
        self.next_call = 0.0

    def wait(self):
        if self.interval <= 0:
            return
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_call)
            self.next_call = slot + self.interval
        _fmp_sleep(max(0.0, slot - now))


# One budget for every FMP request in this process (SEO routes, Streamlit pages,
# pipeline workers). FMP answers 429 when calls exceed the plan's per-minute quota.
fmp_limiter = RateLimiter(int(os.environ.get('FMP_CALLS_PER_MINUTE', '240')))


def _fmp_retry_delay(response, attempt):
    """Seconds to wait before retrying: FMP's ``Retry-After`` when given, else exponential backoff."""
    retry_after = response.headers.get('Retry-After') if response is not None else None
    if isinstance(retry_after, str):
        try:
            return min(float(retry_after), _FMP_MAX_RETRY_AFTER)
        except ValueError:
            pass
    return _FMP_RETRY_BASE_DELAY * (2 ** attempt) + random.uniform(0, 0.5)


def _fmp_get(url, check=True, timeout=_FMP_TIMEOUT, retries=_FMP_RETRIES):
    """GET an FMP URL under the shared rate limit, retrying 429 and 5xx responses.

    With ``check``, a status that is still an error after the retries raises
    ``HTTPError`` whose message has the API key redacted (the original quotes the URL).
    """
    r = None
    for attempt in range(retries):
        fmp_limiter.wait()
        r = requests.get(url, timeout=timeout)
        if r.status_code not in _FMP_RETRYABLE_STATUS or attempt == retries - 1:
            break
        _fmp_sleep(_fmp_retry_delay(r, attempt))
    if check:
        try:
            r.raise_for_status()
        except requests.exceptions.HTTPError as exc:
            raise requests.exceptions.HTTPError(
                redact_api_key(exc), response=exc.response, request=exc.request
            ) from None
    return r


def _dag_fetch_with_retry(url, retries=4, base_delay=0.8):
    """GET a Daguerreo file, retrying transient statuses; raises HTTPError if they persist.

    Raising (instead of returning the response) keeps a CDN outage from looking
    like a stock with no data, and lets callers' own retries run.
    """
    r = None
    for attempt in range(retries):
        r = requests.get(url, timeout=30)
        if r.status_code in (200, 404) or r.status_code not in _DAG_RETRYABLE_STATUS:
            return r
        if attempt == retries - 1:
            break
        retry_after = r.headers.get('Retry-After')
        if retry_after:
            try:
                delay = float(retry_after)
            except ValueError:
                delay = base_delay * (2 ** attempt)
        else:
            delay = base_delay * (2 ** attempt)
        time.sleep(delay + random.uniform(0, 0.4))
    r.raise_for_status()
    return r


@contextlib.contextmanager
def daguerreo_snapshot():
    """Download the latest Daguerreo commit once and yield its local directory.

    Bulk jobs read every stock from this instead of one CDN request per file:
    a single tarball is far faster, avoids jsDelivr's 503s, and is never served
    from a stale ``@main`` cache.
    """
    r = _dag_fetch_with_retry(_DAGUERREO_TARBALL_URL)
    r.raise_for_status()
    with tempfile.TemporaryDirectory(prefix='daguerreo-') as tmp:
        with tarfile.open(fileobj=io.BytesIO(r.content), mode='r:gz') as archive:
            archive.extractall(tmp, filter='data')
        (root,) = Path(tmp).iterdir()
        # An empty snapshot would read as "no stock pays dividends", so fail loudly.
        for folder in ('jkse/dividends', 'jkse/income_statements'):
            if not any((root / folder).glob('*.csv')):
                raise RuntimeError(f'Daguerreo snapshot has no {folder} files')
        yield root


def _read_dag_snapshot_file(data_dir, relative_path):
    """Text of a file in a daguerreo_snapshot, or None when it is missing or empty."""
    path = Path(data_dir) / relative_path
    if not path.is_file():
        return None
    text = path.read_text()
    return text if text.strip() else None


def snapshot_dividend_symbols(data_dir):
    """Sorted IDX symbols (``BBRI.JK``) that have a dividend file in a daguerreo_snapshot."""
    return sorted(f'{path.stem}.JK' for path in (Path(data_dir) / 'jkse/dividends').glob('*.csv'))

# from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import PIL.Image as Image


def get_all_idx_stocks(api_key=None):
    
    if api_key is None:
        try:
            import streamlit as st
            api_key = st.secrets.get("FMP_API_KEY") or os.environ.get('FMP_API_KEY')
        except Exception:
            api_key = os.environ.get('FMP_API_KEY')

    if not api_key:
        raise ValueError("FMP_API_KEY not found in environment or st.secrets")

    url = f'https://financialmodelingprep.com/api/v3/stock/list?apikey={api_key}'
    r = _fmp_get(url)
    sl = r.json()

    sdf = pd.DataFrame(sl)
    idx = sdf[sdf['exchangeShortName'] == 'JKT'].reset_index(drop=True)

    return idx


def get_all_sp500_stocks(api_key=None):
    if api_key is None:
        try:
            import streamlit as st
            api_key = st.secrets.get("FMP_API_KEY") or os.environ.get('FMP_API_KEY')
        except Exception:
            api_key = os.environ.get('FMP_API_KEY')
            
    if not api_key:
        raise ValueError("FMP_API_KEY not found in environment or st.secrets")

    url = f'https://financialmodelingprep.com/api/v3/sp500_constituent?apikey={api_key}'
    r = _fmp_get(url)
    
    sp_df = pd.DataFrame(r.json())
    return sp_df


def _fetch_yahoo_profile(stock):
    """FMP-style profile of one stock from Yahoo Finance, or None when Yahoo has no price or market cap."""
    import yfinance as yf

    info = yf.Ticker(stock).info or {}
    price, market_cap = info.get('regularMarketPrice'), info.get('marketCap')
    if not price or not market_cap:
        return None

    first_trade = info.get('firstTradeDateMilliseconds')
    # Yahoo's timestamps are UTC; IDX trades 02:00-09:00 UTC, so the date is the same in Jakarta
    ipo_date = pd.Timestamp(first_trade, unit='ms').strftime('%Y-%m-%d') if first_trade else None
    last_trade = info.get('regularMarketTime')
    low, high = info.get('fiftyTwoWeekLow'), info.get('fiftyTwoWeekHigh')
    return {
        'symbol': stock,
        'price': price,
        'beta': info.get('beta'),
        'volAvg': info.get('averageVolume'),
        'mktCap': int(market_cap),
        'lastDiv': info.get('dividendRate') or 0,
        'range': f'{low:g}-{high:g}' if low and high else None,
        'changes': info.get('regularMarketChange') or 0,
        'companyName': info.get('longName') or info.get('shortName') or stock,
        'currency': info.get('currency') or 'IDR',
        'exchange': 'Indonesia Stock Exchange',
        'exchangeShortName': 'JKT',
        'sector': info.get('sector'),
        'industry': info.get('industry'),
        'website': info.get('website'),
        'description': info.get('longBusinessSummary'),
        'fullTimeEmployees': info.get('fullTimeEmployees'),
        'country': 'ID',
        'ipoDate': ipo_date,
        'isEtf': info.get('quoteType') == 'ETF',
        'isFund': info.get('quoteType') == 'MUTUALFUND',
        'isAdr': False,
        'isActivelyTrading': bool(last_trade) and time.time() - last_trade < _YAHOO_STALE_AFTER,
    }


def _yahoo_profile(stock):
    """Cached ``_fetch_yahoo_profile``; None when Yahoo doesn't know the stock or keeps failing."""
    cached = _yahoo_profile_cache.get(stock)
    if cached and time.time() - cached[0] < _YAHOO_PROFILE_TTL:
        return cached[1]
    try:
        try:
            profile = _fetch_yahoo_profile(stock)
        except Exception:
            _fmp_sleep(_YAHOO_RETRY_DELAY)
            profile = _fetch_yahoo_profile(stock)
    except Exception as exc:
        logger.warning('Yahoo profile failed for %s: %s', stock, exc)
        return None
    _yahoo_profile_cache[stock] = (time.time(), profile)
    return profile


def _yahoo_profiles(stocks):
    """Yahoo profiles of the ``stocks`` it knows, fetched in parallel."""
    if not stocks:
        return []
    with ThreadPoolExecutor(max_workers=_YAHOO_PROFILE_WORKERS) as executor:
        return [profile for profile in executor.map(_yahoo_profile, stocks) if profile]


def get_company_profile(stocks, api_key=None):
    """FMP profiles indexed by symbol. IDX stocks FMP doesn't carry (e.g. CDIA.JK) come from Yahoo Finance."""
    
    if api_key is None:
        try:
            import streamlit as st
            api_key = st.secrets.get("FMP_API_KEY") or os.environ.get('FMP_API_KEY')
        except Exception:
            api_key = os.environ.get('FMP_API_KEY')
            
    if not api_key:
        raise ValueError("FMP_API_KEY not found in environment or st.secrets")
    
    stock_param = ','.join(stocks)
    url = f'https://financialmodelingprep.com/api/v3/profile/{stock_param}?apikey={api_key}'
    r = _fmp_get(url)
    cp = r.json()

    if isinstance(cp, list):
        known = {row['symbol'] for row in cp}
        cp += _yahoo_profiles([s for s in dict.fromkeys(stocks) if s.endswith('.JK') and s not in known])

    cp_df = pd.DataFrame(cp).set_index('symbol')
    return cp_df


def _yahoo_daily_prices(stock, start_from):
    """Daily OHLCV from Yahoo Finance in FMP's shape: string dates, newest first."""
    import yfinance as yf

    history = yf.Ticker(stock).history(start=start_from, auto_adjust=False)
    if history is None or history.empty:
        return pd.DataFrame()
    history = history.dropna(subset=['Close']).sort_index(ascending=False)
    prices = history.rename(columns={
        'Open': 'open', 'High': 'high', 'Low': 'low', 'Close': 'close', 'Adj Close': 'adjClose', 'Volume': 'volume',
    })
    prices.insert(0, 'date', prices.index.strftime('%Y-%m-%d'))
    return prices[['date', 'open', 'high', 'low', 'close', 'adjClose', 'volume']].reset_index(drop=True)


def get_daily_stock_price(stock, api_key=None, n_days=365, start_from=None):
    """Daily prices from FMP, newest first. IDX stocks FMP has no prices for come from Yahoo Finance."""
    if api_key is None:
        api_key = os.environ['FMP_API_KEY']

    if start_from is None:
        start_date = (datetime.datetime.today() - datetime.timedelta(days=n_days)).strftime('%Y-%m-%d')
    else:
        start_date = start_from
    url = f'https://financialmodelingprep.com/api/v3/historical-price-full/{stock}?apikey={api_key}&from={start_date}'
    r = _fmp_get(url)
    intraday  = r.json()

    historical = intraday.get('historical', [])
    if not historical and stock.endswith('.JK'):
        return _yahoo_daily_prices(stock, start_date)
    return pd.DataFrame(historical)


def get_daily_stock_history_yahoo(stock, start_from=None, end_at=None):
    """Return daily prices and dividend actions from Yahoo Finance.

    ``end_at`` is inclusive to match the date filtering used by the apps.
    The returned columns use the FMP-style names expected by callers:
    ``date``, ``close``, ``adjClose``, and ``dividend``.
    """
    import yfinance as yf

    if start_from is None:
        start_from = (
            datetime.datetime.today() - datetime.timedelta(days=365)
        ).strftime('%Y-%m-%d')

    history_kwargs = {
        'start': start_from,
        'auto_adjust': False,
        'actions': True,
    }
    if end_at is not None:
        exclusive_end = pd.Timestamp(end_at) + pd.Timedelta(days=1)
        history_kwargs['end'] = exclusive_end.strftime('%Y-%m-%d')

    history = yf.Ticker(stock).history(**history_kwargs)
    if history is None or history.empty:
        return pd.DataFrame(columns=['date', 'close', 'adjClose', 'dividend'])

    history = history.copy()
    if isinstance(history.index, pd.DatetimeIndex) and history.index.tz is not None:
        history.index = history.index.tz_localize(None)
    history = history.reset_index()
    date_column = 'Date' if 'Date' in history.columns else history.columns[0]
    history = history.rename(columns={
        date_column: 'date',
        'Close': 'close',
        'Adj Close': 'adjClose',
        'Dividends': 'dividend',
    })
    if 'adjClose' not in history.columns and 'close' in history.columns:
        history['adjClose'] = history['close']
    if 'dividend' not in history.columns:
        history['dividend'] = 0.0
    required = ['date', 'close', 'adjClose', 'dividend']
    if not {'date', 'close'}.issubset(history.columns):
        return pd.DataFrame(columns=required)
    return history.reindex(columns=required)


def get_sector_industry_pe(date=None, api_key=None):

    if date is None:
        date = datetime.datetime.now().strftime('%Y-%m-%d')
    
    sector_url = f'https://financialmodelingprep.com/api/v4/sector_price_earning_ratio?date={date}&exchange=JKT&apikey={api_key}'
    industry_url = f'https://financialmodelingprep.com/api/v4/industry_price_earning_ratio?date={date}&exchange=JKT&apikey={api_key}'

    sector = _fmp_get(sector_url, check=False).json()
    industry = _fmp_get(industry_url, check=False).json()

    sector_df = pd.DataFrame(sector)
    industry_df = pd.DataFrame(industry)

    return sector_df, industry_df


def get_company_ratio(stock, api_key):
    
    url = f'https://financialmodelingprep.com/api/v3/ratios/{stock}?period=quarter&apikey={api_key}'
    ratio = _fmp_get(url, check=False).json()
    return pd.DataFrame(ratio)


def get_dividend_history_single_stock(stock, api_key=None, source='fmp', raise_errors=False):

    if source == 'fmp':
        return get_dividend_history_single_stock_fmp(stock, api_key, raise_errors=raise_errors)
    elif source == 'dag':
        return get_dividend_history_single_stock_dag(stock)
    else:
        raise ValueError("Invalid source. Currently only 'fmp' is supported.")


def get_dividend_history_single_stock_fmp(stock, api_key=None, raise_errors=False):
    """
    Downloads dividend history for a single stock from Financial Modeling Prep and returns it as a Pandas DataFrame.

    Args:
        stock (str): The stock symbol (e.g., "AAPL").
        api_key (str, optional): Your Financial Modeling Prep API key.
                                 If not provided, it will be read from the
                                 'FMP_API_KEY' environment variable. Defaults to None.
        raise_errors (bool, optional): Raise on request failures (e.g. HTTP 429)
                                 instead of returning None, so callers can retry
                                 rather than mistake a failure for a non-payer.

    Returns:
        pandas.DataFrame: A DataFrame containing the dividend history, indexed by date,
                          with columns 'dividend' and 'adjDividend'. Returns None
                          if no dividends are found or if an error occurs.
    """
    if api_key is None:
        api_key = os.environ['FMP_API_KEY']

    dividend_history_url = f'https://financialmodelingprep.com/api/v3/historical-price-full/stock_dividend/{stock}?apikey={api_key}'
    try:
        dr = _fmp_get(dividend_history_url)
        drj = dr.json()
    except requests.exceptions.RequestException as e:
        status = e.response.status_code if e.response is not None else 'network error'
        print(f"Error fetching dividend history for {stock}: HTTP {status}")
        if raise_errors:
            # Re-raise without the original message, which contains the API key.
            raise RuntimeError(f"FMP dividend request for {stock} failed: HTTP {status}") from None
        return None

    if raise_errors and isinstance(drj, dict) and 'Error Message' in drj:
        raise RuntimeError(f"FMP dividend request for {stock} failed: {drj['Error Message']}")

    if drj and 'historical' in drj:
        try:
            div_list = drj['historical']
            df = pd.DataFrame(div_list)
            if not df.empty:
                return df
            else:
                print(f"No historical dividend data found for {stock}.")
                return None
        except KeyError:
            print(f"No historical dividend data found for {stock}.")
            return None

    else:
        print(f"No data received for {stock}.")
        return None


def _parse_dag_dividends(text):
    df = pd.read_csv(io.StringIO(text))
    return df.rename(columns={'ex_date': 'date', 'dividend': 'adjDividend'})


def get_dividend_history_single_stock_dag(stock, data_dir=None):
    """Daguerreo dividends for one IDX stock, from ``data_dir`` (a daguerreo_snapshot) or the CDN."""

    relative_path = f'jkse/dividends/{stock[:4]}.csv'
    if data_dir is not None:
        text = _read_dag_snapshot_file(data_dir, relative_path)
        if text is None:
            print(f"No dividend data available for {stock} (not in snapshot).")
            return None
        return _parse_dag_dividends(text)

    if stock in _dag_not_found_cache:
        return None

    url = f'{_DAGUERREO_DATA_BASE}/{relative_path}'
    r = _dag_fetch_with_retry(url)
    if r.status_code == 200 and r.text.strip() and '404: Not Found' not in r.text:
        df = _parse_dag_dividends(r.text)
    else:
        if r.status_code == 404:
            _dag_not_found_cache.add(stock)
        print(f"No dividend data available for {stock} (HTTP {r.status_code}).")
        df = None

    return df


def get_dividend_history(stocks, api_key=None):
    
    if api_key is None:
        api_key = os.environ['FMP_API_KEY']

    divs = []
    for i in range(int(len(stocks)/5)+1):
        stock_list = [s for s in stocks[i*5:(i+1)*5]]
        stocks_param = ','.join(stock_list)
        dividend_history_url = f'https://financialmodelingprep.com/api/v3/historical-price-full/stock_dividend/{stocks_param}?apikey={api_key}'
        dr = _fmp_get(dividend_history_url, check=False)
        drj = dr.json()
        
        if len(stock_list) > 1:
            div = drj['historicalStockList']
        else:
            if drj:
               div = [drj]
        divs.append(div)
    
    div_df = pd.concat([pd.DataFrame(div) for div in divs])
    div_df.set_index('symbol', inplace=True)
    divs = {x: y for x, y in zip(div_df.index, div_df['historical'])}

    return divs


def get_financial_data(stock, period='quarter', api_key=None, source='fmp'):

    if source == 'fmp':
        return get_financial_data_fmp(stock, period, api_key)
    elif source == 'dag':
        if period != 'quarter':
            raise ValueError("Daguerreo financial data only supports period='quarter'.")
        return get_financial_data_dag(stock)
    else:
        raise ValueError("Invalid source. Currently only 'fmp' and 'dag' are supported.")


def get_financial_data_fmp(stock, period='quarter', api_key=None):

    if api_key is None:
        api_key = os.environ['FMP_API_KEY']

    url = f'https://financialmodelingprep.com/api/v3/income-statement/{stock}?period={period}&apikey={api_key}'
    r = _fmp_get(url)
    fs = r.json()
    return pd.DataFrame(fs)


def _parse_dag_financials(text):
    df = pd.read_csv(io.StringIO(text))
    df.rename(columns={
        'reported_currency': 'reportedCurrency',
        'calendar_year': 'calendarYear',
        'gross_profit': 'grossProfit',
        'net_income': 'netIncome',
    }, inplace=True)
    return df.sort_values('date', ascending=False).reset_index(drop=True)


def get_financial_data_dag(stock, data_dir=None):
    """Daguerreo quarterly income statements, from ``data_dir`` (a daguerreo_snapshot) or the CDN."""
    ticker = stock.upper().removesuffix('.JK')
    relative_path = f'jkse/income_statements/{ticker}.csv'
    if data_dir is not None:
        text = _read_dag_snapshot_file(data_dir, relative_path)
        if text is None:
            print(f"No financial data available for {stock} (not in snapshot).")
            return None
        return _parse_dag_financials(text)

    cache_key = f'income_statements/{ticker}'
    if cache_key in _dag_not_found_cache:
        return None

    url = f'{_DAGUERREO_DATA_BASE}/{relative_path}'
    r = _dag_fetch_with_retry(url)
    if r.status_code == 200 and r.text.strip() and '404: Not Found' not in r.text:
        return _parse_dag_financials(r.text)

    if r.status_code == 404:
        _dag_not_found_cache.add(cache_key)
    print(f"No financial data available for {stock} (HTTP {r.status_code}).")
    return None


def get_fmp_statement(stock, statement, period='quarter', limit=80, api_key=None):
    """One FMP financial statement ('income-statement', 'balance-sheet-statement' or
    'cash-flow-statement'), newest first."""
    if api_key is None:
        try:
            import streamlit as st
            api_key = st.secrets.get("FMP_API_KEY") or os.environ.get('FMP_API_KEY')
        except Exception:
            api_key = os.environ.get('FMP_API_KEY')
    if not api_key:
        raise ValueError("FMP_API_KEY not found in environment or st.secrets")

    url = f'https://financialmodelingprep.com/api/v3/{statement}/{stock}?period={period}&limit={limit}&apikey={api_key}'
    r = _fmp_get(url)
    return pd.DataFrame(r.json())


def get_shares_outstanding(stock, api_key=None):

    if api_key is None:
        api_key = os.environ['FMP_API_KEY']

    url = f'https://financialmodelingprep.com/api/v4/shares_float?symbol={stock}&apikey={api_key}'
    r = _fmp_get(url, check=False)
    fs = r.json()
    if not fs and stock.endswith('.JK'):
        profile = _yahoo_profile(stock)
        if profile:
            fs = [{'symbol': stock, 'outstandingShares': round(profile['mktCap'] / profile['price'])}]
    return pd.DataFrame(fs)


def get_company_logo(stock, api_key=None):
    if api_key is None:
        api_key = os.environ['FMP_API_KEY']
    url = f'https://financialmodelingprep.com/image-stock/{stock}.png?apikey={api_key}'
    r = _fmp_get(url, check=False)
    img = Image.open(io.BytesIO(r.content))

    return img


_usd_idr_cache = {'rate': None, 'timestamp': None}
_USD_IDR_FALLBACK = 16_618


def get_usd_idr_rate(api_key=None, fallback=None, cache_ttl_seconds=3600):
    """
    Fetch the current USD/IDR exchange rate from Financial Modeling Prep.
    Results are cached in-memory for `cache_ttl_seconds` (default 1 hour) to
    avoid redundant API calls. Falls back to the last known value (or the
    built-in constant) if the request fails.

    Args:
        api_key (str, optional): FMP API key. Reads from FMP_API_KEY env var if None.
        fallback (float, optional): Explicit fallback rate. Uses last cached value
                                    or _USD_IDR_FALLBACK constant when None.
        cache_ttl_seconds (int): How long to reuse a cached result (default 3600).

    Returns:
        float: USD to IDR exchange rate.
    """
    import time as _time

    now = _time.time()
    cached = _usd_idr_cache

    # Return cached value if still fresh
    if cached['rate'] is not None and cached['timestamp'] is not None:
        if now - cached['timestamp'] < cache_ttl_seconds:
            return cached['rate']

    if api_key is None:
        try:
            api_key = os.environ['FMP_API_KEY']
        except KeyError:
            print('Warning: FMP_API_KEY not set. Using fallback USD/IDR rate.')
            return fallback if fallback is not None else (cached['rate'] or _USD_IDR_FALLBACK)

    try:
        url = f'https://financialmodelingprep.com/api/v3/quote/USDIDR?apikey={api_key}'
        r = _fmp_get(url, timeout=5, retries=1)
        data = r.json()
        if data and isinstance(data, list) and 'price' in data[0]:
            rate = float(data[0]['price'])
            _usd_idr_cache['rate'] = rate
            _usd_idr_cache['timestamp'] = now
            # print(f'Fetched live USD/IDR rate: {rate:.2f}')
            return rate
        else:
            raise ValueError(f'Unexpected FMP forex response: {data}')
    except Exception as e:
        last_known = cached['rate'] or _USD_IDR_FALLBACK
        print(f'Warning: Could not fetch USD/IDR rate ({e}). Using fallback: {last_known}')
        return fallback if fallback is not None else last_known


def preprocess_div(div_df):
    """
    Aggregate dividend payment in yearly basis (in case there is/are one or more interim)
    and fill in the year where it does not pay dividend with 0
    """
    div_year_df = div_df.copy()
    div_year_df['year'] = div_df.apply(lambda x: int(x['date'].split('-')[0]), axis=1)
    div_year_df = div_year_df.groupby('year')['adjDividend'].sum().to_frame().reset_index()
    
    start_year = div_year_df.loc[0, 'year']
    end_year = max(div_year_df.loc[len(div_year_df)-1, 'year'], datetime.datetime.today().year-1)

    years = list(range(start_year, end_year + 1))
    df_temp = pd.DataFrame({'year': years, 'value': [0]*len(years)})
    full_div_df = pd.merge(df_temp, div_year_df, on='year', how='left')
    full_div_df = full_div_df.fillna(0)

    return full_div_df


def calc_fiscal_year_dividend_sum(div_df, fiscal_year, as_of=None, require_final=True):
    """Return ordinary dividends assigned to one fiscal year."""
    required = {'date', 'adjDividend', 'fiscal_year'}
    if div_df is None or div_df.empty or not required.issubset(div_df.columns):
        return 0.0

    dates = pd.to_datetime(div_df['date'], errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()
    values = pd.to_numeric(div_df['adjDividend'], errors='coerce').fillna(0)
    fiscal_years = pd.to_numeric(div_df['fiscal_year'], errors='coerce')
    end_date = pd.Timestamp.now() if as_of is None else pd.Timestamp(as_of)
    if end_date.tzinfo is not None:
        end_date = end_date.tz_convert('UTC').tz_localize(None)
    eligible = dates.le(end_date.normalize()) & fiscal_years.eq(fiscal_year) & values.gt(0)

    dividend_types = div_df.get('dividend_type', pd.Series('', index=div_df.index)).astype(str).str.strip().str.lower()
    if require_final and not (eligible & dividend_types.eq('final')).any():
        return 0.0

    eligible &= ~dividend_types.eq('special')
    return float(values[eligible].sum())


def _latest_settled_fiscal_year(div_df, end_date, grace_month=6):
    """Return the latest settled fiscal year within reporting grace, or None.

    A year is settled once it has a final dividend, or once its reporting grace has
    passed with ordinary dividends but no final (the interims are then the whole year).
    """
    required = {'date', 'adjDividend', 'fiscal_year', 'dividend_type'}
    if div_df is None or div_df.empty or not required.issubset(div_df.columns):
        return None

    dates = pd.to_datetime(div_df['date'], errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()
    values = pd.to_numeric(div_df['adjDividend'], errors='coerce').fillna(0)
    fiscal_years = pd.to_numeric(div_df['fiscal_year'], errors='coerce')
    dividend_types = div_df['dividend_type'].astype(str).str.strip().str.lower()
    paid = dates.le(end_date)
    minimum_fiscal_year = end_date.year - (2 if end_date.month <= grace_month else 1)
    # A year's final-dividend window has closed exactly when it is at or before the
    # freshness minimum, i.e. its reporting grace has passed.
    window_closed = fiscal_years.le(minimum_fiscal_year)
    ordinary = paid & values.gt(0) & ~dividend_types.eq('special')
    settled = (paid & dividend_types.eq('final')) | (ordinary & window_closed)
    settled_years = fiscal_years[settled].dropna()
    if settled_years.empty:
        return None

    latest_fiscal_year = int(settled_years.max())
    if latest_fiscal_year < minimum_fiscal_year:
        return None
    return latest_fiscal_year


def _normalized_end_date(as_of):
    end_date = pd.Timestamp.now() if as_of is None else pd.Timestamp(as_of)
    if end_date.tzinfo is not None:
        end_date = end_date.tz_convert('UTC').tz_localize(None)
    return end_date.normalize()


def calc_latest_finalized_dividend_sum(div_df, as_of=None, grace_month=6):
    """Return the latest settled fiscal-year dividend within reporting grace.

    A year without a final counts once its reporting grace has passed with interims paid.
    """
    end_date = _normalized_end_date(as_of)
    latest_fiscal_year = _latest_settled_fiscal_year(div_df, end_date, grace_month)
    if latest_fiscal_year is None:
        return 0.0

    return calc_fiscal_year_dividend_sum(
        div_df,
        fiscal_year=latest_fiscal_year,
        as_of=end_date,
        require_final=False,
    )


# A latest fiscal-year dividend above this multiple of the prior years' median is a spike.
DIV_SPIKE_MULTIPLE = 1.5


def calc_smoothed_dividend_sum(div_df, as_of=None, grace_month=6, n_years=3):
    """Return the latest settled fiscal-year dividend, damped when it is a one-off spike.

    One-off gains such as a business disposal are often paid out as ordinary interim and
    final dividends, so excluding 'special' dividends doesn't catch them. When the latest
    year exceeds DIV_SPIKE_MULTIPLE times the median of the paying years before it, the
    median of the last n_years fiscal years is returned instead.
    """
    end_date = _normalized_end_date(as_of)
    latest_fiscal_year = _latest_settled_fiscal_year(div_df, end_date, grace_month)
    if latest_fiscal_year is None:
        return 0.0

    latest = calc_fiscal_year_dividend_sum(
        div_df, fiscal_year=latest_fiscal_year, as_of=end_date, require_final=False
    )
    prior = [
        calc_fiscal_year_dividend_sum(
            div_df, fiscal_year=latest_fiscal_year - offset, as_of=end_date, require_final=False
        )
        for offset in range(1, n_years)
    ]
    # Skipped years are already penalized through the cut statistics, and a new payer has
    # no baseline to compare against, so only paying years set the normal level.
    prior = [value for value in prior if value > 0]
    if not prior or latest <= DIV_SPIKE_MULTIPLE * float(np.median(prior)):
        return latest
    return float(np.median([latest, *prior]))


def is_dividend_schedule_current(div_df, as_of=None, grace_days=60):
    """Return whether the latest payment is still within its inferred cadence."""
    if div_df is None or div_df.empty or not {'date', 'adjDividend'}.issubset(div_df.columns):
        return False

    end_date = pd.Timestamp.now() if as_of is None else pd.Timestamp(as_of)
    if end_date.tzinfo is not None:
        end_date = end_date.tz_convert('UTC').tz_localize(None)
    end_date = end_date.normalize()
    dates = pd.to_datetime(div_df['date'], errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()
    values = pd.to_numeric(div_df['adjDividend'], errors='coerce').fillna(0)
    eligible = dates.le(end_date) & values.gt(0)
    if 'dividend_type' in div_df.columns:
        dividend_types = div_df['dividend_type'].astype(str).str.strip().str.lower()
        eligible &= ~dividend_types.eq('special')

    payment_dates = dates[eligible].dropna().drop_duplicates().sort_values()
    if payment_dates.empty:
        return False

    intervals = payment_dates.diff().dt.days.dropna().tail(6)
    expected_days = float(intervals.median()) if not intervals.empty else 365.0
    expected_days = min(max(expected_days, 30.0), 365.0)
    return bool((end_date - payment_dates.iloc[-1]).days <= expected_days + grace_days)


# Yearly growth bounds for dividend projections, shared by the screener's score and charts.
DIV_PROJECTION_MIN_GROWTH = -0.20
DIV_PROJECTION_MAX_GROWTH = 0.05


def calc_div_projection_rate(last_div, annual_increase):
    """Turn the flat average yearly increase into a capped fractional growth rate."""
    last_div = pd.to_numeric(last_div, errors='coerce')
    annual_increase = pd.to_numeric(annual_increase, errors='coerce')
    if not np.isfinite(last_div) or last_div <= 0 or not np.isfinite(annual_increase):
        return 0.0
    return float(np.clip(annual_increase / last_div, DIV_PROJECTION_MIN_GROWTH, DIV_PROJECTION_MAX_GROWTH))


def project_dividends(last_div, annual_increase, n_years):
    """Compound the latest dividend forward for n_years at its capped growth rate.

    Compounding a cut shrinks the dividend toward zero instead of a flat cut driving it negative.
    """
    last_div = pd.to_numeric(last_div, errors='coerce')
    if not np.isfinite(last_div) or last_div <= 0:
        return [0.0] * n_years
    rate = calc_div_projection_rate(last_div, annual_increase)
    return [float(last_div * (1 + rate) ** (i + 1)) for i in range(n_years)]


def calc_div_stats(div_df_input):

    stats = {}
    
    current_year = datetime.datetime.today().year
    
    # Use only fully completed years for historical stats to avoid incomplete year bias
    div_df = div_df_input[div_df_input['year'] < current_year].copy()
    
    if div_df.empty:
        div_df = div_df_input.copy()

    if div_df.empty:
        return {
            'maximum_cut_pct': 0, 'max_10y_cut_pct': 0, 'cum_10y_cut_pct': 0, 'historical_mean_flat': 0,
            'div_inc_2y_mean_flat': 0, 'div_inc_5y_mean_flat': 0, 'exponential_weighted_mean_flat': 0,
            'historical_mean_pct': 0, 'div_inc_2y_mean_pct': 0, 'div_inc_5y_mean_pct': 0,
            'exponential_weighted_mean_pct': 0, 'num_positive_year': 0, 'num_dividend_year': 0,
            'pct_positive_year': 0, 'cagr_5y': None, 'cagr_10y': None
        }

    div_df.reset_index(drop=True, inplace=True)

    div_df['inc_flat'] = div_df['adjDividend'] - div_df['adjDividend'].shift(1)
    div_df['inc_pct'] = div_df['inc_flat'] / div_df['adjDividend'].shift(1) * 100

    stats['maximum_cut_pct'] = div_df['inc_pct'].min()
    # The current year is already dropped above, so the last row is a completed year and counts.
    stats['max_10y_cut_pct'] = div_df['inc_pct'][-10:].min()
    # Every cut in the same window compounded, so repeated cuts weigh more than the worst one alone.
    cuts_10y = div_df['inc_pct'][-10:]
    cuts_10y = cuts_10y[cuts_10y < 0]
    stats['cum_10y_cut_pct'] = (np.prod(1 + cuts_10y / 100) - 1) * 100

    stats['historical_mean_flat'] = div_df['inc_flat'].mean()
    stats['div_inc_2y_mean_flat'] = div_df['inc_flat'][-2:].mean()
    stats['div_inc_5y_mean_flat'] = div_df['inc_flat'][-5:].mean()
    stats['exponential_weighted_mean_flat'] = div_df['inc_flat'].ewm(com=0.5).mean().mean()

    stats['historical_mean_pct'] = div_df['inc_pct'].mean()
    stats['div_inc_2y_mean_pct'] = div_df['inc_pct'][-2:].mean()
    stats['div_inc_5y_mean_pct'] = div_df['inc_pct'][-5:].mean()
    stats['exponential_weighted_mean_pct'] = div_df['inc_pct'].ewm(com=0.5).mean().mean()

    stats['num_positive_year'] = np.sum(div_df['inc_flat'] > 0) + 1 #the first year is considered positive
    stats['num_dividend_year'] = len(div_df[div_df['adjDividend'] > 0])
    stats['pct_positive_year'] = stats['num_positive_year'] / stats['num_dividend_year'] * 100

    vals = div_df['adjDividend'].values
    if len(vals) >= 6 and vals[-6] > 0:
        stats['cagr_5y'] = ((vals[-1] / vals[-6]) ** (1/5) - 1) * 100
    else:
        stats['cagr_5y'] = None
        
    if len(vals) >= 11 and vals[-11] > 0:
        stats['cagr_10y'] = ((vals[-1] / vals[-11]) ** (1/10) - 1) * 100
    else:
        stats['cagr_10y'] = None

    return stats


def calc_div_score(df):

    score = (df['lastDiv'] + df['avgFlatAnnualDivIncrease']*5)/df['price'] \
            * ((df['numDividendYear']*2) / (25+df['numOfYear'])) \
            * ((df['positiveYear']*2 / (25+df['numOfYear']))) \
            * (1+(df['revenueGrowth']*0.5)*5)*df['lastDiv'] / 100
            
    return score


def calc_ratio_history(price_df, fin_df, n_shares=None, ratio='pe', reported_currency='IDR', target_currency='IDR'):

    pdf = price_df[['date', 'close']].copy()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.sort_values('date')

    if ratio == 'pe':
        fin_metric = 'netIncome'
    elif ratio == 'ps':
        fin_metric = 'revenue'

    if reported_currency == 'USD' and target_currency == 'IDR':
        exchange_rate = get_usd_idr_rate()
    else:
        exchange_rate = 1

    k = f'{fin_metric}_per_share'
    fin_df[k] = fin_df[fin_metric] * exchange_rate / n_shares
    ratio_df = fin_df[['date', k]].sort_values(ascending=True, by='date').rolling(window=4, on='date').sum()
    ratio_df['date'] = pd.to_datetime(ratio_df['date'])
    ratio_df = ratio_df.sort_values('date')

    pratio_df = pd.merge_asof(pdf, ratio_df, on='date', direction='backward')
    pratio_df['pe'] = pratio_df['close'] / pratio_df[k]

    return pratio_df


def calc_pe_history(price_df, fin_df, n_shares=None, currency='IDR', exchange_rate=None):

    pdf = price_df[['date', 'close']].copy()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.sort_values('date')

    if exchange_rate is None:
        exchange_rate = get_usd_idr_rate() if currency == 'IDR' else 1

    if n_shares is not None:
        if currency == 'IDR':
            fin_df['converted_eps'] = fin_df.apply(lambda x: x['netIncome']/n_shares*exchange_rate if x['reportedCurrency'] == 'USD' else x['eps'], axis=1)
        else:
            fin_df['converted_eps'] = fin_df['eps']
    else:
        if currency == 'IDR':
            fin_df['converted_eps'] = fin_df.apply(lambda x: x['eps']*exchange_rate if x['reportedCurrency'] == 'USD' else x['eps'], axis=1)
        else:
            fin_df['converted_eps'] = fin_df['eps']

    edf = fin_df[['date', 'converted_eps']].sort_values(ascending=True, by='date').rolling(window=4, on='date').sum()
    edf['date'] = pd.to_datetime(edf['date'])
    edf = edf.sort_values('date')

    pe_df = pd.merge_asof(pdf, edf, on='date', direction='backward')
    pe_df['pe'] = pe_df['close'] / pe_df['converted_eps']

    return pe_df


def calc_pe_stats(pe_df):
    
    stats = {}

    last_date = pe_df['date'].max()
    periods = [1, 2, 3, 5, 10]

    for p in periods:
        start_date = last_date - datetime.timedelta(days=p*365)
        pe_period = pe_df[pe_df['date'] > start_date].reset_index(drop=True).copy()

        mean = pe_period['pe'].mean()
        ci = pe_period['pe'].quantile([.05, 0.95]).values

        stats[f'last_{p}y_mean'] = mean
        stats[f'last_{p}y_min_ci'] = ci[0]
        stats[f'last_{p}y_max_ci'] = ci[1]

    return stats


def calc_growth_stats(fin_df, metric='revenue'):

    rolling_metric = fin_df[['date', metric]].sort_values(ascending=True, by='date').rolling(window=4, on='date').sum()

    stats = {}
    periods = [2, 5, 10]
    for p in periods:
        growth = (rolling_metric[metric] / rolling_metric.shift(4)[metric])[::-1] -1
        growth = growth[:p*4].dropna()
        
        if growth.empty:
            stats[f'median_{p}y_{metric}_growth'] = np.nan
            stats[f'trim_mean_{p}y_{metric}_growth'] = np.nan
            stats[f'cagr_{p}y_{metric}'] = None
            continue
        stats[f'median_{p}y_{metric}_growth'] = np.median(growth) *100
        ordered_growth = np.sort(growth.to_numpy(dtype=float))
        trim_count = int(len(ordered_growth) * 0.1)
        trimmed_growth = ordered_growth[trim_count:-trim_count] if trim_count else ordered_growth
        stats[f'trim_mean_{p}y_{metric}_growth'] = np.mean(trimmed_growth) * 100

        # Compounded annual growth rate over p years:
        # (current rolling TTM value / value p years ago) ^ (1/p) - 1
        cagr_ratio = (rolling_metric[metric] / rolling_metric.shift(p * 4)[metric])[::-1]
        cagr_ratio = cagr_ratio.dropna()
        if not cagr_ratio.empty and cagr_ratio.iloc[0] > 0:
            stats[f'cagr_{p}y_{metric}'] = (cagr_ratio.iloc[0] ** (1.0 / p) - 1) * 100
        else:
            stats[f'cagr_{p}y_{metric}'] = None

    # Year-over-year growth needs eight quarters; a newly listed stock has none yet
    stats[f'{metric}_growth_TTM'] = growth.iloc[0] * 100 if not growth.empty else np.nan
    return stats


# Trailing-twelve-month margins in the last three years, the "recent" profit margin.
RECENT_MARGIN_QUARTERS = 12


def calc_fin_stats(fin_df, target_currency='IDR'):

    stats = {}
    stats = stats | calc_growth_stats(fin_df, metric='revenue')
    stats = stats | calc_growth_stats(fin_df, metric='netIncome')

    rolling_revenue = fin_df[['date', 'revenue']].sort_values(ascending=True, by='date').rolling(window=4, on='date').sum()
    rolling_income = fin_df[['date', 'netIncome']].sort_values(ascending=True, by='date').rolling(window=4, on='date').sum()
    profit_margin = rolling_income['netIncome'] / rolling_revenue['revenue'] * 100

    stats['median_profit_margin'] = np.nanmedian(profit_margin)
    stats['recent_profit_margin'] = np.nanmedian(profit_margin.tail(RECENT_MARGIN_QUARTERS))
    stats['earningTTM'] = rolling_income.loc[0, 'netIncome']
    stats['revenueTTM'] = rolling_revenue.loc[0, 'revenue']
    stats['marginTTM'] = (stats['earningTTM'] / stats['revenueTTM'] * 100) if stats['revenueTTM'] > 0 else 0

    reported_currency = fin_df.loc[0, 'reportedCurrency']
    if target_currency == 'IDR' and reported_currency == 'USD':
        usd_idr = get_usd_idr_rate()
        stats['earningTTM'] *= usd_idr
        stats['revenueTTM'] *= usd_idr

    return stats


def calc_labels_stats(price_df, labels):
    
    buy = price_df[np.where(labels == 'buy', True, False)].copy()
    sell = price_df[np.where(labels == 'sell', True, False)].copy()

    buy['date'] = pd.to_datetime(buy['date'])
    sell['date'] = pd.to_datetime(sell['date'])
    sell['sell_date'] = sell['date']

    trades = pd.merge_asof(buy[['date', 'close']], sell[['date', 'close', 'sell_date']], on='date', direction='forward', suffixes=['_buy', '_sell'])
    trades['gain'] = (trades['close_sell'] / trades['close_buy'])*100 - 100
    trades['duration'] = trades['sell_date'] - trades['date']

    return trades


def calc_valuation(stock_list, price_dict, fin_dict):
    
    pe_dict = {}
    pe_stats_dict = {}
    rev_growth_dict = {}
    for stock in stock_list:
        try:
            price_df = price_dict[stock]
            fin_df = fin_dict[stock]

            pe_dict[stock] = calc_pe_history(price_df, fin_df)
            pe_stats_dict[stock] = calc_pe_stats(pe_dict[stock])

            rev_growth = calc_growth_stats(fin_dict[stock], 'revenue')
            rev_growth_dict[stock] = rev_growth

        except Exception as e:
            print(f'Error {e} data for {stock}')
            continue

        # if len(price_df) > 0 and len(fin_df) > 0:
    
    pe_stats_df = pd.DataFrame(pe_stats_dict).transpose()
    rev_growth_df = pd.DataFrame(rev_growth_dict).transpose()

    watchlist = pe_stats_df.copy()
    proc_stock_list = list(pe_dict.keys())
    watchlist['current_pe'] = [pe_dict[s]['pe'].values[-1] for s in proc_stock_list]
    watchlist['target'] = (watchlist['last_2y_mean'] / watchlist['current_pe']) - 1
    watchlist['risk'] = 1 - watchlist['last_2y_min_ci'] / watchlist['current_pe']
    watchlist['upside'] = watchlist['last_2y_max_ci'] / watchlist['current_pe'] - 1

    val_df = rev_growth_df.join(watchlist)
    return val_df


def prep_div_cal(div_dict, cp, year=2025):

    div_df = pd.DataFrame()
    for key, val in div_dict.items():
        if key in ['GGRP.JK', 'IKBI.JK', 'RCCC.JK']:
            continue
        temp = pd.DataFrame(val)
        temp['ticker'] = key

        if key in ['ISAT.JK', 'KDSI.JK']:
            temp['adjDividend'] = temp['adjDividend'] / 4

        div_df = pd.concat([div_df, temp])
    
    div_df.reset_index(drop=True, inplace=True)
    div_df['date'] = pd.to_datetime(div_df['date'])

    div_year = div_df[div_df['date'].dt.year == year]
    merged = div_year.merge(cp[['symbol', 'price']], left_on='ticker', right_on='symbol')
    merged['yield'] = merged['adjDividend'] / merged['price'] * 100

    div_df = merged[['date', 'symbol', 'adjDividend', 'price']].copy()
    div_df['date'] = div_df['date'].dt.strftime('%Y-%m-%d')

    return div_df


def prep_treemap(df, size_var='mktCap', color_var=None, color_threshold=[-2, 0, 2], add_label=None, group_secs=True):
    df = df.copy()
    if color_var is not None:
        if color_threshold is None:
            yields = df[color_var]
            threshold = np.percentile(yields, [25, 50, 75])
        else:
            threshold = color_threshold

        bins = [-float('inf'), *threshold, float('inf')]
        labels = np.linspace(0, 100, len(threshold) + 1).tolist()
        df['color_grad'] = pd.cut(df[color_var],
                                    bins=bins,
                                    labels=labels).astype(float)

        if group_secs:
            def aggregate_group(group):
                values = pd.to_numeric(group[color_var], errors='coerce')
                weights = pd.to_numeric(group[size_var], errors='coerce')
                valid = values.notna() & weights.notna() & np.isfinite(values) & np.isfinite(weights)
                values = values[valid]
                weights = weights[valid]
                if values.empty:
                    weighted_color = np.nan
                elif weights.sum() > 0:
                    weighted_color = float(np.average(values, weights=weights))
                else:
                    weighted_color = float(values.mean())
                return pd.Series({
                    '_aggregate_size': float(weights.sum()),
                    '_aggregate_color': weighted_color,
                })

            sector_df = df.groupby('sector').apply(aggregate_group, include_groups=False)
            industry_df = df.groupby(['sector', 'industry']).apply(aggregate_group, include_groups=False)
            sector_df['color_grad'] = pd.cut(
                sector_df['_aggregate_color'], bins=bins, labels=labels
            ).astype(float)
            industry_df['color_grad'] = pd.cut(
                industry_df['_aggregate_color'], bins=bins, labels=labels
            ).astype(float)
    
    else:
        if group_secs:
            sector_df = df.groupby('sector')[size_var].sum().to_frame()
            industry_df = df.groupby(['sector', 'industry'])[size_var].sum().to_frame()

    tree_data = []

    if not group_secs:
        stock_nodes = []
        for stock in df.index:
            value = [df.loc[stock, size_var]]
            if color_var is not None:
                value += [float(df.loc[stock, color_var]), int(df.loc[stock, 'color_grad'])]

            name = stock
            if add_label is not None:
                if add_label == 'color_var':
                    name = stock+'\n'+f'{float(df.loc[stock, color_var]):.2f}'
                    if 'Ratio' not in color_var:
                        name += '%'
                else:
                        name = stock+'\n'+f'{float(df.loc[stock, size_var]):.2f} B'
            
            stock_nodes.append({
                'value': value,
                'name': name,
                'path': stock
            })
        
        return [{
            'name': 'ALL',
            'children': stock_nodes,
            'path': 'ALL'
        }]

    map_sec_ind = df.groupby('sector')['industry'].apply(list).to_frame()
    df_reset = df.reset_index()

    sectors = sector_df.index.to_list()
    for sector in sectors:
        children = []
        industries = set(map_sec_ind.loc[sector, 'industry'])
        for industry in industries:
            gc = []
            stocks = set(df_reset[
                (df_reset['sector'] == sector) &
                (df_reset['industry'] == industry)
            ]['stock'])
            for stock in stocks:

                value = [df.loc[stock, size_var]]
                if color_var is not None:
                    value += [float(df.loc[stock, color_var]), int(df.loc[stock, 'color_grad'])]

                path = sector+'/'+industry+'/'+stock
                name = stock
                if add_label is not None:
                    if add_label == 'color_var':
                        name = stock+'\n'+f'{float(df.loc[stock, color_var]):.2f}'
                        if 'Ratio' not in color_var:
                            name += '%'
                    else:
                        name = stock+'\n'+f'{float(df.loc[stock, size_var]):.2f} B'
                gc += [{
                    'value': value,
                    'name': name,
                    'path': path
                }]

            if color_var is not None:
                value = [
                    float(industry_df.loc[(sector, industry), '_aggregate_size']),
                    float(industry_df.loc[(sector, industry), '_aggregate_color']),
                    int(industry_df.loc[(sector, industry), 'color_grad']),
                ]
            else:
                value = [industry_df.loc[(sector, industry), size_var]]

            path = sector+'/'+industry
            children += [{
                'value': value,
                'name': industry,
                'path': path,
                'children': gc
            }]
        
        if color_var is not None:
            value = [
                float(sector_df.loc[sector, '_aggregate_size']),
                float(sector_df.loc[sector, '_aggregate_color']),
                int(sector_df.loc[sector, 'color_grad']),
            ]
        else:
            value = [sector_df.loc[sector, size_var]]
        tree_data += [{
            'value': value,
            'name': sector,
            'path': sector,
            'children': children
        }]

    return tree_data


def simulate_simple_compounding(initial_value, num_year, avg_yield):
    if num_year < 1:
        raise ValueError('num_year must be at least 1')
    if initial_value < 0:
        raise ValueError('initial_value must be non-negative')
    if avg_yield < 0:
        raise ValueError('avg_yield must be non-negative')

    balance = float(initial_value)
    rows = []
    for year in range(1, num_year + 1):
        annual_return = int(balance * avg_yield)
        balance += annual_return
        rows.append({
            'year': f'Year {year:02d}',
            'holdings_value': balance,
            'cash': 0.0,
            'portfolio_value': balance,
            'dividend_income': annual_return,
            'investment': balance,
            'returns': annual_return,
        })

    return pd.DataFrame(rows)


def simulate_dividend_compounding(
        stock_name,
        price_df,
        div_df,
        start_year=2014,
        end_year=2024,
        initial_investment=100,
        monthly_topup=0,
):
    
    cash = initial_investment
    num_stock = 0
    activities = []
    porto = []
    
    # Sort a copy of price_df ascending to make closest-date queries clean and simple
    pdf = price_df.copy()
    pdf['date'] = pdf['date'].astype(str)
    pdf = pdf.sort_values('date', ascending=True).reset_index(drop=True)
    
    def buy_stock(cash, pdf, date):
        if pdf.empty:
            return 0, cash
            
        matches = pdf[pdf['date'] >= date]
        if matches.empty:
            buy_date = pdf.iloc[-1]
        else:
            buy_date = matches.iloc[0]
            
        price = buy_date['close']
        buy = cash / price / 100
        cash -= int(buy) * price * 100
        
        activities.append(f'{buy_date["date"]}: buy {int(buy)} lots of {stock_name} @ {price}')
        porto.append({'date': buy_date['date'], 'num_stock': int(buy), 'price': price})

        return int(buy), cash

    for y in range(start_year, end_year+1):

        if y == start_year:
            buy_lot, cash = buy_stock(cash, pdf, f'{y}-01-01')
            num_stock += buy_lot

        for m in range(1, 13):

            if y == start_year and m == 1:
                continue

            cash += monthly_topup

            if pdf.empty:
                continue
                
            matches = pdf[pdf['date'] >= f'{y}-{m:02d}-01']
            if matches.empty:
                buy_date = pdf.iloc[-1]
            else:
                buy_date = matches.iloc[0]
            
            if div_df is None:
                div_date = None
            else:
                div_date = div_df[(div_df['date'] >= f'{y}-{m:02d}-01') & (div_df['date'] <= f'{y}-{m:02d}-31')]
            
            if div_df is None or len(div_date) == 0:
                # no dividend this month
                buy_lot, cash = buy_stock(cash, pdf, f'{y}-{m:02d}-01')
                num_stock += buy_lot

            elif str(buy_date['date']) < str(div_date['date'].iloc[0]):
                # buy first and then get dividend with the new number of stock
                buy_lot, cash = buy_stock(cash, pdf, f'{y}-{m:02d}-01')
                num_stock += buy_lot

                div_payment = div_date['adjDividend'].sum()
                div = int(div_payment * num_stock * 100)
                cash += div
                activities.append(f'{div_date["date"].iloc[0]} receive dividend {div_payment} for {num_stock}. Total {div}')
            
            else:
                # get dividend first and then buy with the new cash
                div_payment = div_date['adjDividend'].sum()
                div = int(div_payment * num_stock * 100)
                cash += div

                close_price = buy_date['close']
                buy_lot = cash / close_price / 100
                num_stock += int(buy_lot)
                cash -= int(buy_lot) * close_price * 100
                activities.append(f'buy {int(buy_lot)} lots of {stock_name} @ {close_price} at {buy_date["date"]}')

    return porto, activities



def calc_price_changes(
    stock_dataframes: Dict[str, pd.DataFrame], 
    price_column: str = 'price',
    date_column: str = 'date'
) -> Dict[str, pd.DataFrame]:
    """
    Transform stock price dataframes into daily price change dataframes with multiple time period calculations.
    
    Args:
        stock_dataframes: Dictionary with stock symbols as keys and DataFrames as values
                         Each DataFrame should have columns for date and price
        price_column: Name of the column containing prices (default: 'price')
        date_column: Name of the column containing dates (default: 'date')
    
    Returns:
        Dictionary with dates as keys and DataFrames as values
        Each DataFrame contains price changes for all stocks on that date, including:
        - daily, weekly, monthly, and yearly price changes (absolute and percentage)
    """
    
    def get_lookback_price(df, current_idx, days_back):
        """Get the price from the specified number of days ago"""
        current_date = df.iloc[current_idx][date_column]
        target_date = current_date - datetime.timedelta(days=days_back)
        
        # Find the closest date that's not later than target_date
        valid_dates = df[df[date_column] <= target_date]
        if valid_dates.empty:
            return None
        
        closest_idx = valid_dates.iloc[-1].name
        return df.loc[closest_idx, price_column]
    
    # Dictionary to collect all price changes by date
    daily_changes_data = {}
    
    # Process each stock's dataframe
    for stock_symbol, df in stock_dataframes.items():
        # Make a copy to avoid modifying original
        stock_df = df.copy()
        
        # Ensure date column is datetime
        if date_column in stock_df.columns:
            stock_df[date_column] = pd.to_datetime(stock_df[date_column])
        else:
            # If date is in index, reset it to a column
            if stock_df.index.name == date_column or isinstance(stock_df.index, pd.DatetimeIndex):
                stock_df = stock_df.reset_index()
                if date_column not in stock_df.columns:
                    stock_df.rename(columns={stock_df.columns[0]: date_column}, inplace=True)
        
        # Sort by date and reset index
        stock_df = stock_df.sort_values(date_column).reset_index(drop=True)
        
        # Calculate all price changes for each row
        for idx in range(len(stock_df)):
            current_price = stock_df.iloc[idx][price_column]
            current_date = stock_df.iloc[idx][date_column]
            
            # Initialize change data
            change_data = {
                'stock': stock_symbol,
                'current_price': current_price,
            }
            
            # Daily changes (skip first row)
            if idx > 0:
                previous_price_1d = stock_df.iloc[idx-1][price_column]
                change_data.update({
                    'price_change': current_price - previous_price_1d,
                    'price_change_pct': ((current_price - previous_price_1d) / previous_price_1d) * 100 if previous_price_1d != 0 else 0,
                    'previous_price': previous_price_1d
                })
            else:
                # First row - no daily change available
                change_data.update({
                    'price_change': None,
                    'price_change_pct': None,
                    'previous_price': None
                })
            
            # Weekly changes (7 days back)
            previous_price_7d = get_lookback_price(stock_df, idx, 7)
            if previous_price_7d is not None:
                change_data.update({
                    'weekly_price_change': current_price - previous_price_7d,
                    'weekly_price_change_pct': ((current_price - previous_price_7d) / previous_price_7d) * 100 if previous_price_7d != 0 else 0,
                    'previous_price_7d': previous_price_7d
                })
            else:
                change_data.update({
                    'weekly_price_change': None,
                    'weekly_price_change_pct': None,
                    'previous_price_7d': None
                })
                
            # Monthly changes (30 days back)
            previous_price_30d = get_lookback_price(stock_df, idx, 30)
            if previous_price_30d is not None:
                change_data.update({
                    'monthly_price_change': current_price - previous_price_30d,
                    'monthly_price_change_pct': ((current_price - previous_price_30d) / previous_price_30d) * 100 if previous_price_30d != 0 else 0,
                    'previous_price_30d': previous_price_30d
                })
            else:
                change_data.update({
                    'monthly_price_change': None,
                    'monthly_price_change_pct': None,
                    'previous_price_30d': None
                })
                
            # Yearly changes (365 days back)
            previous_price_365d = get_lookback_price(stock_df, idx, 365)
            if previous_price_365d is not None:
                change_data.update({
                    'yearly_price_change': current_price - previous_price_365d,
                    'yearly_price_change_pct': ((current_price - previous_price_365d) / previous_price_365d) * 100 if previous_price_365d != 0 else 0,
                    'previous_price_365d': previous_price_365d
                })
            else:
                change_data.update({
                    'yearly_price_change': None,
                    'yearly_price_change_pct': None,
                    'previous_price_365d': None
                })
            
            # Add to dictionary using string date as key
            date_str = current_date.strftime('%Y-%m-%d')
            if date_str not in daily_changes_data:
                daily_changes_data[date_str] = []
            
            daily_changes_data[date_str].append(change_data)
            
    # Convert lists to DataFrames
    result = {}
    for date_str, data_list in daily_changes_data.items():
        result[date_str] = pd.DataFrame(data_list)
        
    return result

def calc_best_buy_timing(price_df, sdf, pre_ex_days=180, post_ex_days=30):
    """
    Compute two datasets that reveal the best time to buy a dividend stock:

    1. **Monthly seasonality** — for each calendar month, what is the average
       stock price relative to that year's annual mean?  A value < 100 means
       the month is historically cheaper than the yearly average.

    2. **Pre-ex-date trajectory** — for every historical dividend ex-date,
       normalise the price series so that the price on ex-date = 100, then
       aggregate the price path from ``pre_ex_days`` before to ``post_ex_days``
       after.  The result shows whether and when prices tend to dip ahead of
       a dividend payment.

    Args:
        price_df (pd.DataFrame): Daily OHLCV with at least ``date`` and
            ``close`` columns.  Rows should be sorted newest-first (as
            returned by FMP) but the function handles either direction.
        sdf (pd.DataFrame | None): Dividend history with at least ``date``
            (str ``YYYY-MM-DD``) and ``adjDividend`` columns.
        pre_ex_days (int): Days before ex-date included in the trajectory
            (default 90).
        post_ex_days (int): Days after ex-date included in the trajectory
            (default 30).

    Returns:
        tuple[pd.DataFrame, pd.DataFrame, dict]:
            - ``seasonality_df``: columns ``month`` (1–12), ``month_name``,
              ``mean``, ``median``, ``std``, ``q25``, ``q75``
              (all expressed as % relative to annual mean price).
            - ``pre_ex_df``: columns ``days_to_ex``, ``mean``, ``median``,
              ``std``, ``q25``, ``q75``
              (price normalised so that ex-date = 100).
            - ``ex_drop_stats``: dict with keys ``median``, ``mean``, ``count``
              representing the price drop on ex-date relative to cum-date.
            Returns ``(None, None, None)`` if inputs are insufficient.
    """
    import calendar as _cal

    if price_df is None or price_df.empty:
        return None, None, None

    # ------------------------------------------------------------------ #
    # Prepare price series                                                 #
    # ------------------------------------------------------------------ #
    pdf = price_df[['date', 'close']].copy()
    pdf['date'] = pd.to_datetime(pdf['date'])
    pdf = pdf.sort_values('date').reset_index(drop=True)

    # ------------------------------------------------------------------ #
    # 1. Monthly seasonality                                               #
    # ------------------------------------------------------------------ #
    pdf['year'] = pdf['date'].dt.year
    pdf['month'] = pdf['date'].dt.month

    # Use monthly median price to reduce intra-month noise
    monthly = pdf.groupby(['year', 'month'])['close'].median().reset_index(name='monthly_price')
    annual_mean = pdf.groupby('year')['close'].mean().reset_index(name='annual_mean')
    monthly = monthly.merge(annual_mean, on='year')
    monthly['rel_price'] = monthly['monthly_price'] / monthly['annual_mean'] * 100

    # Need at least 2 years of data to be meaningful
    if monthly['year'].nunique() < 2:
        seasonality_df = None
    else:
        agg = monthly.groupby('month')['rel_price'].agg(
            mean='mean', median='median', std='std',
            q25=lambda x: x.quantile(0.25),
            q75=lambda x: x.quantile(0.75),
        ).reset_index()
        agg['month_name'] = agg['month'].apply(lambda m: _cal.month_abbr[m])
        seasonality_df = agg[['month', 'month_name', 'mean', 'median', 'std', 'q25', 'q75']]

    # ------------------------------------------------------------------ #
    # 2. Pre-ex-date price trajectory                                     #
    # ------------------------------------------------------------------ #
    if sdf is None or sdf.empty:
        pre_ex_df = None
        ex_drop_stats = None
    else:
        # Reindex pdf to calendar days and forward-fill to prevent weekend gaps from causing sawtooth patterns
        cal_pdf = pdf.set_index('date').resample('D').ffill().reset_index()

        trajectories = []
        drop_pcts = []
        ex_dates = pd.to_datetime(sdf['date']).sort_values().unique()

        for ex_date in ex_dates:
            window_start = ex_date - datetime.timedelta(days=pre_ex_days)
            window_end   = ex_date + datetime.timedelta(days=post_ex_days)
            window = cal_pdf[(cal_pdf['date'] >= window_start) & (cal_pdf['date'] <= window_end)].copy()

            if window.empty:
                continue

            # Price on or nearest to ex-date
            on_ex = cal_pdf[cal_pdf['date'] <= ex_date]
            if on_ex.empty:
                continue
            ex_price = on_ex.iloc[-1]['close']
            if ex_price == 0:
                continue
                
            # Cum-date price (using the trading days pdf to get the exact last trading day before ex_date)
            on_cum = pdf[pdf['date'] < ex_date]
            if not on_cum.empty:
                cum_price = on_cum.iloc[-1]['close']
                if cum_price > 0:
                    drop_pct = (ex_price / cum_price - 1) * 100
                    drop_pcts.append(drop_pct)

            window['days_to_ex'] = (window['date'] - ex_date).dt.days
            window['rel_price'] = window['close'] / ex_price * 100
            trajectories.append(window[['days_to_ex', 'rel_price']])

        if not trajectories:
            pre_ex_df = None
        else:
            all_traj = pd.concat(trajectories, ignore_index=True)
            pre_ex_df = (
                all_traj.groupby('days_to_ex')['rel_price']
                .agg(mean='mean', median='median', std='std',
                     q25=lambda x: x.quantile(0.25),
                     q75=lambda x: x.quantile(0.75))
                .reset_index()
            )
            
        if drop_pcts:
            ex_drop_stats = {
                'median': float(np.median(drop_pcts)),
                'mean': float(np.mean(drop_pcts)),
                'count': len(drop_pcts)
            }
        else:
            ex_drop_stats = None

    return seasonality_df, pre_ex_df, ex_drop_stats


def calc_pre_ex_best_days(price_df, sdf, pre_ex_days=180, detail=False):
    """
    For each historical dividend ex-date, find how many calendar days before
    the ex-date the stock price reached its lowest point within the look-back
    window.

    Args:
        price_df (pd.DataFrame): Daily prices with ``date`` and ``close``.
        sdf (pd.DataFrame): Dividend history with a ``date`` column
            (str ``YYYY-MM-DD``).
        pre_ex_days (int): Look-back window in calendar days (default 90).
        detail (bool): When True, return a list of dicts with keys ``ex_date``
            and ``days_before`` (and ``low_date``) instead of plain ints.

    Returns:
        list[int] | list[dict]: One entry per dividend event — the number of
            calendar days before ex-date when the price was cheapest (or, in
            ``detail`` mode, a dict describing the event). Only events where a
            clear pre-ex low exists are included.
    """
    if price_df is None or price_df.empty or sdf is None or sdf.empty:
        return []

    pdf = price_df[['date', 'close']].copy()
    pdf['date'] = pd.to_datetime(pdf['date'], errors='coerce', format='mixed')
    pdf['close'] = pd.to_numeric(pdf['close'], errors='coerce')
    pdf = pdf.replace([np.inf, -np.inf], np.nan).dropna(subset=['date', 'close'])
    pdf = pdf[pdf['close'] > 0]
    if pdf.empty:
        return []
    pdf = pdf.sort_values('date').reset_index(drop=True)

    best_days = []
    ex_dates = pd.to_datetime(
        sdf['date'], errors='coerce', format='mixed'
    ).dropna().sort_values().unique()

    for ex_date in ex_dates:
        window_start = ex_date - datetime.timedelta(days=pre_ex_days)
        window = pdf[(pdf['date'] >= window_start) & (pdf['date'] < ex_date)].copy()

        if window.empty:
            continue

        min_idx = window['close'].idxmin()
        min_date = window.loc[min_idx, 'date']
        days_before = (ex_date - min_date).days

        if 0 < days_before <= pre_ex_days:
            if detail:
                on_ex = pdf[pdf['date'] <= ex_date]
                ex_price = float(on_ex.iloc[-1]['close']) if not on_ex.empty else None
                best_days.append({
                    'ex_date': pd.Timestamp(ex_date).strftime('%Y-%m-%d'),
                    'ex_price': ex_price,
                    'low_date': min_date.strftime('%Y-%m-%d'),
                    'days_before': int(days_before),
                    'low_price': float(window.loc[min_idx, 'close']),
                })
            else:
                best_days.append(days_before)

    return best_days


def calc_post_ex_recovery_days(price_df, sdf, max_lookforward=365, detail=False):
    """
    For each historical dividend ex-date, find how many calendar days after
    the ex-date the stock price first recovers to (or exceeds) the cum-date
    price (the close on the last trading day before the ex-date).

    Events where the price **never recovers** are **right-censored**: they are
    included with ``days_after`` set to the number of calendar days actually
    observed, capped by ``max_lookforward``, and ``recovered`` set to ``False``
    in detail mode.

    Args:
        price_df (pd.DataFrame): Daily prices with ``date`` and ``close``.
        sdf (pd.DataFrame): Dividend history with a ``date`` column
            (str ``YYYY-MM-DD``).
        max_lookforward (int): Maximum calendar days to look forward from
            ex-date when searching for price recovery (default 365).
        detail (bool): When True, return a list of dicts with keys ``ex_date``,
            ``cum_date``, ``cum_price``, ``recover_date``, ``recover_price``,
            ``days_after`` and ``recovered`` instead of plain ints.

    Returns:
        list[int] | list[dict]: One entry per dividend event — the number of
            calendar days after ex-date when the price first returned to the
            cum-date price, or observed follow-up time for right-censored
            events that never recovered (in ``detail`` mode, a dict describing
            the event with a ``recovered`` flag).
    """
    if price_df is None or price_df.empty or sdf is None or sdf.empty:
        return []

    pdf = price_df[['date', 'close']].copy()
    pdf['date'] = pd.to_datetime(pdf['date'], errors='coerce', format='mixed')
    pdf['close'] = pd.to_numeric(pdf['close'], errors='coerce')
    pdf = pdf.replace([np.inf, -np.inf], np.nan).dropna(subset=['date', 'close'])
    pdf = pdf[pdf['close'] > 0]
    if pdf.empty:
        return []
    pdf = pdf.sort_values('date').reset_index(drop=True)

    recovery_days = []
    ex_dates = pd.to_datetime(
        sdf['date'], errors='coerce', format='mixed'
    ).dropna().sort_values().unique()

    for ex_date in ex_dates:
        on_cum = pdf[pdf['date'] < ex_date]
        if on_cum.empty:
            continue
        cum_price = on_cum.iloc[-1]['close']
        cum_date = on_cum.iloc[-1]['date']

        window_end = ex_date + datetime.timedelta(days=max_lookforward)
        forward = pdf[(pdf['date'] >= ex_date) & (pdf['date'] <= window_end)].copy()
        if forward.empty or cum_price <= 0:
            continue

        forward['days_after'] = (forward['date'] - ex_date).dt.days
        recovered = forward[forward['close'] >= cum_price]

        if recovered.empty:
            # Right-censor at the end of the data actually observed. Recent
            # events must not be represented as if 365 days had elapsed.
            observation_end = min(pdf['date'].max(), window_end)
            observed_days = max(0, int((observation_end - ex_date).days))
            if detail:
                recovery_days.append({
                    'ex_date': pd.Timestamp(ex_date).strftime('%Y-%m-%d'),
                    'cum_date': cum_date.strftime('%Y-%m-%d'),
                    'cum_price': float(cum_price),
                    'recover_date': None,
                    'recover_price': None,
                    'days_after': observed_days,
                    'recovered': False,
                })
            else:
                recovery_days.append(observed_days)
        else:
            rec_row = recovered.iloc[0]
            days_after = int(rec_row['days_after'])
            if detail:
                recovery_days.append({
                    'ex_date': pd.Timestamp(ex_date).strftime('%Y-%m-%d'),
                    'cum_date': cum_date.strftime('%Y-%m-%d'),
                    'cum_price': float(cum_price),
                    'recover_date': rec_row['date'].strftime('%Y-%m-%d'),
                    'recover_price': float(rec_row['close']),
                    'days_after': days_after,
                    'recovered': True,
                })
            else:
                recovery_days.append(days_after)

    return recovery_days


def calc_aggregate_seasonality(price_records):

    """
    Compute aggregate monthly price seasonality across multiple stocks.

    Args:
        price_records (list[dict]): Each dict has keys ``symbol`` and
            ``price_df`` (a DataFrame with ``date`` and ``close`` columns,
            sorted newest-first).

    Returns:
        pd.DataFrame: columns ``month``, ``month_name``, ``mean``,
            ``median``, ``std``, ``q25``, ``q75`` — the pooled relative
            detrended price distribution for each calendar month across all
            stocks. Only complete stock-years are used, and every stock has
            equal weight regardless of history length.
            Returns an empty DataFrame if no usable data is found.
    """
    import calendar as _cal

    all_monthly = []
    for rec in price_records:
        pdf = rec['price_df'][['date', 'close']].copy()
        pdf['date'] = pd.to_datetime(pdf['date'], errors='coerce')
        pdf['close'] = pd.to_numeric(pdf['close'], errors='coerce')
        pdf = pdf.replace([np.inf, -np.inf], np.nan).dropna(subset=['date', 'close'])
        pdf = pdf[pdf['close'] > 0]
        pdf = pdf.sort_values('date')
        if pdf.empty:
            continue
        pdf['year'] = pdf['date'].dt.year
        pdf['month'] = pdf['date'].dt.month

        complete_years = pdf.groupby('year')['month'].nunique()
        complete_years = complete_years[complete_years == 12].index
        pdf = pdf[pdf['year'].isin(complete_years)]
        if pdf.empty:
            continue

        detrended_years = []
        for year, year_df in pdf.groupby('year'):
            year_df = year_df.copy()
            x = (year_df['date'] - year_df['date'].min()).dt.days.to_numpy(dtype=float)
            if len(year_df) < 2 or np.ptp(x) == 0:
                continue
            log_close = np.log(year_df['close'].to_numpy(dtype=float))
            slope, intercept = np.polyfit(x, log_close, 1)
            year_df['rel_price'] = np.exp(log_close - (slope * x + intercept)) * 100
            detrended_years.append(
                year_df.groupby('month', as_index=False)['rel_price'].median()
            )

        if not detrended_years:
            continue
        symbol_monthly = (
            pd.concat(detrended_years, ignore_index=True)
            .groupby('month', as_index=False)['rel_price']
            .median()
        )
        symbol_monthly['symbol'] = rec['symbol']
        all_monthly.append(symbol_monthly)

    if not all_monthly:
        return pd.DataFrame()

    combined = pd.concat(all_monthly, ignore_index=True)
    agg = combined.groupby('month')['rel_price'].agg(
        mean='mean', median='median', std='std',
        q25=lambda x: x.quantile(0.25),
        q75=lambda x: x.quantile(0.75),
    ).reset_index()
    agg['month_name'] = agg['month'].apply(lambda m: _cal.month_abbr[m])
    return agg[['month', 'month_name', 'mean', 'median', 'std', 'q25', 'q75']]


def calculate_returns(df):
    """
    df should have ['symbol', 'date', 'close']
    date should be datetime type
    """
    results = df.copy()
    if 'date' in results.columns and not pd.api.types.is_datetime64_any_dtype(results['date']):
        results['date'] = pd.to_datetime(results['date'])
    results = results.sort_values(['symbol', 'date'])
    
    offsets = {
        '7d': pd.Timedelta(days=7),
        '1m': pd.Timedelta(days=30),
        '1y': pd.Timedelta(days=365),
        '10y': pd.Timedelta(days=3650)
    }

    for label, delta in offsets.items():
        past_df = results[['symbol', 'date', 'close']].copy()
        past_df['date'] = past_df['date'] + delta
        
        merged = pd.merge_asof(
            results, past_df, 
            on='date', 
            by='symbol', 
            direction='backward',
            suffixes=('', '_past')
        )
        
        results[f'return_{label}'] = (merged['close'] / merged['close_past']) - 1

    return results
