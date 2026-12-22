"""Server-rendered, crawlable pages that sit in front of the Streamlit app.

Streamlit renders everything client-side over a websocket, so search engines
see an empty shell. These helpers build plain HTML stock pages
(``/stock_picker/<ticker>``) and sitemaps from the same Redis data the
screener uses. Nothing here imports Streamlit, so it is safe to call from
Starlette route handlers.
"""
import io
import os
import json
import time
import logging
import threading
from pathlib import Path
from xml.sax.saxutils import escape

import redis
import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

import harvest.data as hd


logger = logging.getLogger(__name__)

SITE_URL = os.getenv('SITE_URL', 'https://panendividen.com').rstrip('/')
SCORE_TABLE_KEY = 'div_score_jkse'  # same key the screener reads

_TEMPLATE_DIR = Path(__file__).resolve().parent.parent / 'templates'
_env = Environment(
    loader=FileSystemLoader(_TEMPLATE_DIR),
    autoescape=select_autoescape(['html']),
)


# ---------------------------------------------------------------------------
# Site structure (docs/seo-static-pages-plan.md)
# ---------------------------------------------------------------------------

# Every Streamlit tool, with the crawlable page that stands in for it once that page is built (None until
# then). Building one means setting ``static`` here and adding its rule to server.CANONICAL_RULES.
# - nav: shown in the static pages' header (the footer lists every tool)
# - section: the ``section`` a template sets to mark its header link as the current page
# - sitemap: list the page in sitemap_pages.xml; False when another sitemap already covers it
APP_PAGES = [
    {'app': '/stock_picker', 'static': '/saham-dividen', 'label': 'Screener Saham Dividen', 'nav': True,
     'section': 'stocks'},
    {'app': '/calendar', 'static': '/kalender-dividen', 'label': 'Kalender Dividen', 'nav': True,
     'section': 'calendar', 'sitemap': False},  # in sitemap_calendar.xml
    {'app': '/best_timing', 'static': None, 'label': 'Waktu Beli Saham Dividen'},
    {'app': '/simulator', 'static': None, 'label': 'Simulasi Dividen'},
    {'app': '/porto_overview', 'static': None, 'label': 'Portofolio Saham'},
    {'app': '/market_watch', 'static': None, 'label': 'Heatmap Saham'},
    {'app': '/stock_comparison', 'static': None, 'label': 'Bandingkan Saham'},
    {'app': '/my_trades', 'static': None, 'label': 'My Trades'},
    {'app': '/dividend_play', 'static': None, 'label': 'Dividend Play'},
    {'app': '/backtester', 'static': None, 'label': 'Value Play'},
    {'app': '/day_trading', 'static': None, 'label': 'Swing Play'},
]

# Crawlable pages with no Streamlit tool behind them; listed in the static pages' footer and sitemap_pages.xml.
TAX_PATH = '/pajak-dividen'
GUIDE_PAGES = [
    {'static': TAX_PATH, 'label': 'Atlas Pajak Dividen'},
]

# Child sitemaps in the /sitemap.xml index, each served by its own route in server.py.
SITEMAPS = ['sitemap_pages.xml', 'sitemap_stocks.xml', 'sitemap_calendar.xml']


# FMP sector -> (URL slug, Indonesian name) of its /saham-dividen/sektor/<slug> page
SECTORS = {
    'Financial Services': ('keuangan', 'Keuangan & Perbankan'),
    'Basic Materials': ('bahan-baku', 'Bahan Baku'),
    'Consumer Defensive': ('konsumer-primer', 'Konsumer Primer'),
    'Consumer Cyclical': ('konsumer-non-primer', 'Konsumer Non-Primer'),
    'Energy': ('energi', 'Energi'),
    'Industrials': ('industri', 'Industri'),
    'Real Estate': ('properti', 'Properti & Real Estat'),
    'Communication Services': ('telekomunikasi', 'Telekomunikasi & Media'),
    'Utilities': ('utilitas', 'Utilitas'),
    'Healthcare': ('kesehatan', 'Kesehatan'),
    'Technology': ('teknologi', 'Teknologi'),
}
SCREENER_HUB_PATH = '/saham-dividen'


def sector_path(sector):
    """'/saham-dividen/sektor/keuangan' for 'Financial Services'; None for a sector without a page."""
    entry = SECTORS.get(sector)
    return f'{SCREENER_HUB_PATH}/sektor/{entry[0]}' if entry else None


def page_url(page):
    """Where links to a tool go: its crawlable page once there is one, else the app."""
    return page['static'] or page['app']


def site_links():
    """Header and footer links for the static pages' base template."""
    links = [{'label': p['label'], 'url': page_url(p), 'section': p.get('section')} for p in APP_PAGES]
    return {
        'nav': [link for link, p in zip(links, APP_PAGES) if p.get('nav')],
        'tools': links,
        'guides': [{'label': p['label'], 'url': p['static']} for p in GUIDE_PAGES],
    }


_env.globals['site'] = site_links()


def _urlset(locs):
    urls = '\n'.join(f'<url><loc>{escape(loc)}</loc></url>' for loc in locs)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f'{urls}\n'
        '</urlset>\n'
    )


def render_sitemap_index():
    sitemaps = '\n'.join(f'<sitemap><loc>{SITE_URL}/{name}</loc></sitemap>' for name in SITEMAPS)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f'{sitemaps}\n'
        '</sitemapindex>\n'
    )


def render_pages_sitemap(extra_paths=()):
    """The home page, one URL per tool (its crawlable page, or the app until that page exists), the guide pages,
    then ``extra_paths``.

    An app URL with a static page declares that page canonical, so listing it as well would only send
    crawlers to a page that points elsewhere. ``extra_paths`` are a tool's other pages, such as the screener lists.
    """
    tools = [SITE_URL + page_url(p) for p in APP_PAGES if p.get('sitemap', True)]
    guides = [SITE_URL + p['static'] for p in GUIDE_PAGES]
    return _urlset([SITE_URL] + tools + guides + [SITE_URL + path for path in extra_paths])


# Upstream failures (FMP 429s, CDN blips) are retried after this long, not after the full TTL.
_FAILURE_TTL_SECONDS = 5 * 60


class _Unavailable(Exception):
    """Raised by a cache loader to serve ``fallback`` while keeping it only briefly."""

    def __init__(self, fallback):
        super().__init__()
        self.fallback = fallback


class _TTLCache:
    """Tiny thread-safe TTL cache; route handlers run in a thread pool."""

    def __init__(self, ttl_seconds):
        self.ttl = ttl_seconds
        self._data = {}
        self._lock = threading.Lock()

    def get_or_set(self, key, loader):
        now = time.monotonic()
        with self._lock:
            hit = self._data.get(key)
            if hit and now < hit[0]:
                return hit[1]
        try:
            value, ttl = loader(), self.ttl
        except _Unavailable as unavailable:
            value, ttl = unavailable.fallback, min(self.ttl, _FAILURE_TTL_SECONDS)
        with self._lock:
            self._data[key] = (now + ttl, value)
        return value

    def peek(self, key, default=None):
        """The cached value, or ``default`` when it is missing or expired; never loads."""
        with self._lock:
            hit = self._data.get(key)
        return hit[1] if hit and time.monotonic() < hit[0] else default

    def put(self, key, value, ttl=None):
        with self._lock:
            self._data[key] = (time.monotonic() + (self.ttl if ttl is None else ttl), value)


_table_cache = _TTLCache(60 * 10)
_dividend_cache = _TTLCache(60 * 60 * 6)
_profile_cache = _TTLCache(60 * 60 * 24)


# ---------------------------------------------------------------------------
# Ticker helpers
# ---------------------------------------------------------------------------

def ticker_slug(symbol):
    """'BBCA.JK' -> 'bbca'."""
    return symbol.upper().removesuffix('.JK').lower()


def slug_to_symbol(slug):
    """'bbca' / 'BBCA.JK' -> 'BBCA.JK'."""
    return slug.upper().removesuffix('.JK') + '.JK'


def stock_page_url(symbol):
    return f'{SITE_URL}/stock_picker/{ticker_slug(symbol)}'


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _parse_score_table(raw):
    """Mirror the formats accepted by get_div_score_table in stock_picker.py."""
    updated = None
    if isinstance(raw, bytes) and raw.startswith(b'PAR1'):
        df = pd.read_parquet(io.BytesIO(raw))
    else:
        payload = json.loads(raw)
        if isinstance(payload, dict) and 'date' in payload:
            updated = payload['date']
            df = pd.DataFrame(json.loads(payload['content']))
        else:
            df = pd.DataFrame(payload)
    return df.set_index('symbol'), updated


def load_score_table():
    """Return (DataFrame indexed by symbol, last-updated string or None)."""
    def _load():
        r = redis.from_url(os.environ['REDIS_URL'], socket_connect_timeout=10, socket_timeout=30)
        raw = r.get(SCORE_TABLE_KEY)
        if raw is None:
            raise LookupError(f'Redis key {SCORE_TABLE_KEY!r} is empty')
        return _parse_score_table(raw)

    return _table_cache.get_or_set(SCORE_TABLE_KEY, _load)


def load_dividend_history(symbol):
    def _load():
        try:
            return hd.get_dividend_history_single_stock_dag(symbol)
        except Exception:
            logger.exception('dividend history failed for %s', symbol)
            raise _Unavailable(None)

    return _dividend_cache.get_or_set(symbol, _load)


def load_company_profile(symbol):
    """Company name/description are nice-to-have; never fail the page on them."""
    def _load():
        try:
            cp = hd.get_company_profile([symbol])
            return cp.loc[symbol].to_dict() if symbol in cp.index else {}
        except Exception:
            logger.exception('company profile failed for %s', symbol)
            raise _Unavailable({})

    return _profile_cache.get_or_set(symbol, _load)


# FMP's profile endpoint takes several symbols in one call; list pages need at most a few dozen.
_PROFILE_BATCH = 50


def load_company_names(symbols):
    """Company name per symbol ('' when unknown), for list pages.

    Profiles not cached yet come from one FMP call per batch and are cached for the stock pages too. A failed
    call leaves the names empty for a few minutes instead of failing the page.
    """
    missing = [s for s in dict.fromkeys(symbols) if _profile_cache.peek(s) is None]
    for start in range(0, len(missing), _PROFILE_BATCH):
        batch = missing[start:start + _PROFILE_BATCH]
        try:
            profiles = hd.get_company_profile(batch)
        except Exception:
            logger.exception('company profiles failed for %d symbols', len(batch))
            for symbol in batch:
                _profile_cache.put(symbol, {}, ttl=_FAILURE_TTL_SECONDS)
            continue
        profiles = profiles[~profiles.index.duplicated()]
        for symbol in batch:
            _profile_cache.put(symbol, profiles.loc[symbol].to_dict() if symbol in profiles.index else {})
    return {s: _text((_profile_cache.peek(s) or {}).get('companyName')) for s in symbols}


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(value) else value


def _text(value):
    return value.strip() if isinstance(value, str) else ''


def fmt_idr(value, decimals=0):
    value = _num(value)
    if value is None:
        return '-'
    text = f'{value:,.{decimals}f}'.replace(',', '_').replace('.', ',').replace('_', '.')
    return f'Rp{text}'


def fmt_dividend(value):
    """Per-share dividends: show cents only when there are any (Rp227,50 vs Rp250)."""
    value = _num(value)
    if value is None:
        return '-'
    value = round(value, 2)
    return fmt_idr(value, 2 if value % 1 else 0)


def is_dividend_payer(row):
    return (_num(row.get('numDividendYear')) or 0) > 0


def fmt_pct(value, decimals=2):
    value = _num(value)
    if value is None:
        return '-'
    return f'{value:.{decimals}f}'.replace('.', ',') + '%'


def fmt_market_cap(value):
    value = _num(value)
    if value is None:
        return '-'
    for threshold, unit in ((1e15, 'kuadriliun'), (1e12, 'triliun'), (1e9, 'miliar')):
        if value >= threshold:
            return f'Rp{value / threshold:.2f}'.replace('.', ',') + f' {unit}'
    return fmt_idr(value)


def dividend_growth_pct(row):
    """Average yearly dividend increase as a percent of the dividend; None for a stock that pays none now.

    ``avgFlatAnnualDivIncrease`` is rupiah per share per year. It is measured against ``scoreDiv``, the dividend
    DScore uses (one-off spikes smoothed), or ``lastDiv`` when that is missing.
    """
    increase = _num(row.get('avgFlatAnnualDivIncrease'))
    base = _num(row.get('scoreDiv'))
    if not base or base <= 0:
        base = _num(row.get('lastDiv'))
    if increase is None or not base or base <= 0:
        return None
    return increase / base * 100


def fmt_date(value):
    try:
        return pd.to_datetime(value).strftime('%d-%m-%Y')
    except (TypeError, ValueError):
        return '-'


# ---------------------------------------------------------------------------
# Page building
# ---------------------------------------------------------------------------

def _dividend_rows(div_df, limit=12):
    if div_df is None or div_df.empty:
        return [], []

    df = div_df.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).sort_values('date', ascending=False)

    recent = [
        {
            'ex_date': fmt_date(row['date']),
            'payment_date': fmt_date(row.get('payment_date')),
            'amount': fmt_dividend(row['adjDividend']),
            'type': str(row.get('dividend_type') or '-').capitalize(),
        }
        for _, row in df.head(limit).iterrows()
    ]

    year_col = 'fiscal_year' if 'fiscal_year' in df.columns else None
    years = df[year_col] if year_col else df['date'].dt.year
    annual = (
        df.assign(year=years)
        .groupby('year')['adjDividend']
        .agg(['sum', 'count'])
        .sort_index(ascending=False)
        .head(10)
    )
    yearly = [
        {'year': int(year), 'total': fmt_dividend(row['sum']), 'count': int(row['count']), 'value': float(row['sum'])}
        for year, row in annual.iterrows()
    ]
    return recent, yearly


def bar_chart(items, width=420, height=140):
    """Geometry for a small inline SVG bar chart, drawn by the ``_bars.html`` macro.

    ``items`` are dicts with ``label`` and ``value``, plus optional ``title`` (tooltip and screen-reader text),
    ``url`` (the bar links there) and ``current`` (drawn in the dark colour). Returns None with nothing to draw.
    """
    values = [max(_num(item.get('value')) or 0, 0) for item in items]
    if not items or not any(values):
        return None
    top_pad, axis = 14, 22
    plot_h = height - top_pad - axis
    slot = width / len(items)
    bar_w = min(slot * 0.68, 44)
    peak = max(values)
    bars = []
    for i, (item, value) in enumerate(zip(items, values)):
        h = max(round(plot_h * value / peak, 1), 2 if value else 0)
        x = round(i * slot + (slot - bar_w) / 2, 1)
        bars.append({
            'x': x,
            'y': round(top_pad + plot_h - h, 1),
            'w': round(bar_w, 1),
            'h': h,
            'cx': round(x + bar_w / 2, 1),
            'label': item['label'],
            'title': item.get('title') or f'{item["label"]}: {value:g}',
            'url': item.get('url'),
            'current': bool(item.get('current')),
        })
    return {'width': width, 'height': height, 'baseline': top_pad + plot_h, 'label_y': height - 6, 'bars': bars}


def _peers(table, symbol, sector, limit=8):
    if not sector or 'sector' not in table.columns:
        return []
    peers = table[(table['sector'] == sector) & (table.index != symbol)]
    peers = peers[peers.apply(is_dividend_payer, axis=1)]
    if 'mktCap' in peers.columns:
        peers = peers.sort_values('mktCap', ascending=False)
    return [
        {'ticker': ticker_slug(sym).upper(), 'url': f'/stock_picker/{ticker_slug(sym)}', 'yield': fmt_pct(row.get('yield'))}
        for sym, row in peers.head(limit).iterrows()
    ]


def _today():
    """Today's date; its own function so tests can pin it."""
    return pd.Timestamp.today().normalize()


def build_stock_context(symbol):
    """Return the template context for a stock, or None if the ticker is unknown."""
    table, updated = load_score_table()
    if symbol not in table.index:
        return None

    row = table.loc[symbol]
    profile = load_company_profile(symbol)
    recent, yearly = _dividend_rows(load_dividend_history(symbol))

    ticker = ticker_slug(symbol).upper()
    company = _text(profile.get('companyName')) or ticker
    sector = _text(row.get('sector')) or _text(profile.get('sector'))
    industry = _text(row.get('industry')) or _text(profile.get('industry'))
    dividend_yield = fmt_pct(row.get('yield'))
    last_div = fmt_dividend(row.get('lastDiv'))
    num_div_years = int(_num(row.get('numDividendYear')) or 0)

    if num_div_years and not _num(row.get('lastDiv')):
        summary = (
            f'{company} ({ticker}) tidak membagikan dividen untuk tahun fiskal terakhir, '
            f'namun tercatat pernah membagikan dividen selama {num_div_years} tahun.'
        )
    elif num_div_years:
        summary = (
            f'{company} ({ticker}) membagikan dividen {last_div} per saham untuk tahun fiskal terakhir, '
            f'setara dividend yield {dividend_yield} pada harga {fmt_idr(row.get("price"))}. '
            f'{ticker} tercatat membagikan dividen selama {num_div_years} tahun.'
        )
    else:
        summary = f'{company} ({ticker}) belum memiliki riwayat pembagian dividen yang tercatat.'

    stats = [
        ('Harga saham', fmt_idr(row.get('price'))),
        ('Dividend yield', dividend_yield),
        ('Dividen per saham (tahun fiskal terakhir)', last_div),
        ('Jumlah tahun membagi dividen', str(num_div_years) if num_div_years else '-'),
        ('Rata-rata kenaikan dividen per tahun', fmt_pct(dividend_growth_pct(row), 1)),
        ('Pertumbuhan pendapatan (median 5 tahun)', fmt_pct(row.get('revenueGrowth'), 1)),
        ('Pertumbuhan laba bersih (median 5 tahun)', fmt_pct(row.get('netIncomeGrowth'), 1)),
        ('Kapitalisasi pasar', fmt_market_cap(row.get('mktCap'))),
        ('Sektor', sector or '-'),
        ('Industri', industry or '-'),
        ('Saham syariah', 'Ya' if _num(row.get('is_syariah')) == 1 else 'Tidak'),
    ]

    canonical = stock_page_url(symbol)
    crumbs = [('Panen Dividen', '/'), ('Saham Dividen', SCREENER_HUB_PATH)]
    if sector_path(sector):
        crumbs.append((SECTORS[sector][1], sector_path(sector)))
    crumbs.append((ticker, f'/stock_picker/{ticker_slug(symbol)}'))
    latest = recent[0] if recent else None
    latest_ex = pd.to_datetime(latest['ex_date'], format='%d-%m-%Y', errors='coerce') if latest else pd.NaT
    today = _today()
    # Searchers type the year ("dividen bmri 2026"); only claim it when the latest dividend is that recent.
    recent_year = latest_ex.year if pd.notna(latest_ex) and latest_ex.year >= today.year - 1 else None
    history_span = f'{len(yearly)} tahun terakhir' if yearly else ''

    pays_now = bool(_num(row.get('lastDiv')))
    if pays_now and recent_year:
        title = f'Dividen {ticker} {recent_year}: {last_div} per Saham, Yield {dividend_yield} | Panen Dividen'
    elif pays_now:
        title = f'Dividen {ticker}: {last_div} per Saham, Yield {dividend_yield} | Panen Dividen'
    else:
        title = f'Dividen {ticker}: Riwayat & Profil Saham | Panen Dividen'

    # Answer the "berapa / kapan / N tahun terakhir" questions people search with, right in the snippet.
    if pays_now:
        meta_description = f'Berapa dividen {ticker}? {company} membagikan {last_div} per saham (yield {dividend_yield})'
        if latest:
            meta_description += f', ex-date terakhir {latest["ex_date"]}'
        meta_description += '. '
    else:
        meta_description = f'Profil dividen saham {ticker} ({company}). '
    meta_description += (
        f'Lihat riwayat dividen {history_span or "lengkap"}, jadwal ex-date & pembayaran, serta pertumbuhan laba.'
    )

    faq = []
    if pays_now:
        faq.append((
            f'Berapa dividen yield {ticker}?',
            f'Dividend yield {ticker} saat ini {dividend_yield}, dari dividen {last_div} per saham untuk tahun fiskal '
            f'terakhir dan harga saham {fmt_idr(row.get("price"))}.',
        ))
    if latest:
        upcoming = pd.notna(latest_ex) and latest_ex >= today
        when = 'Jadwal dividen terdekat' if upcoming else 'Dividen terakhir'
        answer = f'{when} {ticker} sebesar {latest["amount"]} per saham dengan ex-date {latest["ex_date"]}'
        if latest['payment_date'] != '-':
            answer += f' dan tanggal pembayaran {latest["payment_date"]}'
        faq.append((f'Kapan jadwal dividen {ticker}?', answer + '.'))
    if yearly:
        top = yearly[0]
        faq.append((
            f'Berapa total dividen {ticker} tahun {top["year"]}?',
            f'Total dividen {ticker} untuk tahun fiskal {top["year"]} adalah {top["total"]} per saham, '
            f'dibagikan {top["count"]} kali.',
        ))
    json_ld = {
        '@context': 'https://schema.org',
        '@graph': [
            {
                '@type': 'WebPage',
                'name': title,
                'url': canonical,
                'description': meta_description,
                'inLanguage': 'id-ID',
                **({'dateModified': updated} if updated else {}),
                'about': {'@type': 'Corporation', 'name': company, 'tickerSymbol': f'IDX:{ticker}'},
            },
            {
                '@type': 'BreadcrumbList',
                'itemListElement': [
                    {'@type': 'ListItem', 'position': i, 'name': name, 'item': SITE_URL + path.rstrip('/')}
                    for i, (name, path) in enumerate(crumbs, start=1)
                ],
            },
            *([{
                '@type': 'FAQPage',
                'mainEntity': [
                    {'@type': 'Question', 'name': q, 'acceptedAnswer': {'@type': 'Answer', 'text': a}}
                    for q, a in faq
                ],
            }] if faq else []),
        ],
    }

    return {
        'ticker': ticker,
        'company': company,
        'title': title,
        'meta_description': meta_description,
        'canonical': canonical,
        'summary': summary,
        'stats': stats,
        'recent_dividends': recent,
        'yearly_dividends': yearly,
        'history_chart': bar_chart([
            {'label': str(row['year']), 'value': row['value'],
             'title': f'{row["year"]}: {row["total"]} per saham ({row["count"]}x)'}
            for row in reversed(yearly)
        ]),
        'history_span': history_span,
        'initials': ticker[:2],
        'faq': faq,
        'description': _text(profile.get('description')),
        'sector': sector,
        'sector_url': sector_path(sector),
        'sector_name': SECTORS[sector][1] if sector in SECTORS else sector,
        'crumbs': crumbs,
        'peers': _peers(table, symbol, sector),
        'app_url': f'/stock_picker?stock={symbol}',
        'updated': updated,
        'json_ld': json.dumps(json_ld, ensure_ascii=False).replace('</', '<\\/'),
    }


def render_stock_page(symbol):
    context = build_stock_context(symbol)
    if context is None:
        return None
    return _env.get_template('stock_page.html').render(**context)


def render_not_found(slug):
    return _env.get_template('stock_not_found.html').render(ticker=slug.upper())


def render_stock_sitemap():
    table, updated = load_score_table()
    lastmod = ''
    if updated:
        try:
            lastmod = f'<lastmod>{pd.to_datetime(updated).strftime("%Y-%m-%d")}</lastmod>'
        except (TypeError, ValueError):
            pass

    # Non-payers still get a page, but aren't worth advertising to crawlers.
    table = table[table.apply(is_dividend_payer, axis=1)]
    if 'mktCap' in table.columns:
        table = table.sort_values('mktCap', ascending=False)
    urls = '\n'.join(
        f'<url><loc>{escape(stock_page_url(symbol))}</loc>{lastmod}</url>'
        for symbol in table.index
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f'{urls}\n'
        '</urlset>\n'
    )
