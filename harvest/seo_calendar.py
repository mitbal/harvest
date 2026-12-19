"""Crawlable dividend calendar pages for the Indonesian market (JKSE).

The interactive calendar (``/calendar``) is a Streamlit page, so search engines see an empty shell
for "kalender dividen" and "jadwal dividen" searches. These pages render the same Redis calendar
data as plain HTML:

- ``/kalender-dividen``                  this year's calendar plus the next ex-dates (the hub)
- ``/kalender-dividen/<tahun>``          one year, month by month (this year redirects to the hub)
- ``/kalender-dividen/<tahun>/<bulan>``  every ex-date in one month, e.g. ``/kalender-dividen/2026/desember``

A month lists the ex-dates on record (past, or announced and still ahead) and, for days still to
come, a guess from last year's ex-date for stocks that have not announced yet, marked "Perkiraan".
Nothing here imports Streamlit, so it is safe to call from Starlette route handlers.
"""
import os
import json
import logging
import calendar
from xml.sax.saxutils import escape

import redis
import numpy as np
import pandas as pd

from harvest import seo
from harvest.calendar_data import add_yield, decode_frame, market_holidays, project_to_next_year


logger = logging.getLogger(__name__)

EXCH = 'jkse'
HUB_PATH = '/kalender-dividen'
APP_PATH = '/calendar'

MONTHS = ['januari', 'februari', 'maret', 'april', 'mei', 'juni', 'juli', 'agustus', 'september', 'oktober',
          'november', 'desember']
MONTHS_SHORT = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']
DAYS = ['Sen', 'Sel', 'Rab', 'Kam', 'Jum', 'Sab', 'Min']

# The hub's "next ex-dates" table looks this far ahead
UPCOMING_DAYS = 45
# Older years still get pages, but the sitemap and the year links stop here
LINKED_PAST_YEARS = 3

STATUS_PAST, STATUS_SCHEDULED, STATUS_ESTIMATE = 'Sudah lewat', 'Terjadwal', 'Perkiraan'
STATUS_CLASS = {STATUS_PAST: 'past', STATUS_SCHEDULED: 'scheduled', STATUS_ESTIMATE: 'estimate'}

EX_DATE_ANSWER = (
    'Ex-date adalah hari bursa pertama saat saham diperdagangkan tanpa hak dividen. Agar berhak atas dividen, '
    'beli saham paling lambat pada cum date, yaitu satu hari bursa sebelum ex-date, dan jangan menjualnya '
    'sebelum ex-date. Dividen dibayarkan ke rekening efek pada tanggal pembayaran.'
)
ESTIMATE_ANSWER = (
    'Tanggal berstatus "Terjadwal" dan "Sudah lewat" berasal dari pengumuman emiten. Tanggal berstatus '
    '"Perkiraan" belum diumumkan: tanggal itu diproyeksikan dari ex-date tahun lalu ke hari bursa terdekat, '
    'dengan nilai dividen tahun lalu. Selalu cek keterbukaan informasi emiten sebelum membeli.'
)

_COLUMNS = ['symbol', 'date', 'adjDividend', 'price', 'yield']
_EMPTY = pd.DataFrame({c: pd.Series(dtype='datetime64[ns]' if c == 'date' else 'object') for c in _COLUMNS})
_cache = seo._TTLCache(60 * 30)


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------

def month_name(month):
    return MONTHS[month - 1].capitalize()


def year_path(year, hub_year=None):
    return HUB_PATH if year == hub_year else f'{HUB_PATH}/{year}'


def month_path(year, month):
    return f'{HUB_PATH}/{year}/{MONTHS[month - 1]}'


def parse_year(raw):
    """2026 from '2026'; None for anything but four ASCII digits in a sane range."""
    if not (isinstance(raw, str) and len(raw) == 4 and raw.isascii() and raw.isdigit()):
        return None
    year = int(raw)
    return year if 2000 <= year <= 2100 else None


def parse_month(raw):
    """(month, is_canonical): 'desember' -> (12, True), '12' or 'Desember' -> (12, False), junk -> (None, False)."""
    raw = raw if isinstance(raw, str) else ''
    if raw in MONTHS:
        return MONTHS.index(raw) + 1, True
    if raw.lower() in MONTHS:
        return MONTHS.index(raw.lower()) + 1, False
    if raw.isascii() and raw.isdigit() and 1 <= int(raw) <= 12:
        return int(raw), False
    return None, False


def app_canonical(query_params, today=None):
    """Canonical URL for the interactive JKSE calendar, from its query params; None for S&P500.

    The app's ``?year=`` is the source year and it shows the year after it, so ``?year=2025`` is 2026 here.
    """
    if str(query_params.get('list', 'jkse')).lower() == 'sp500':
        return None
    today = today or seo._today()
    year = parse_year(str(query_params.get('year', '')))
    if year is None:
        return seo.SITE_URL + HUB_PATH
    shown = year + 1
    month, _ = parse_month(str(query_params.get('month', '')))
    if str(query_params.get('view', '')).lower() == 'monthly' and month:
        return seo.SITE_URL + month_path(shown, month)
    return seo.SITE_URL + year_path(shown, hub_year=today.year)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _redis_get(key):
    r = redis.from_url(os.environ['REDIS_URL'], socket_connect_timeout=10, socket_timeout=30)
    return r.get(key)


def data_years():
    """Years with ex-dates in Redis, oldest first. Raises when the pipeline has not written them."""
    def _load():
        raw = _redis_get(f'div_cal_years_{EXCH}')
        if raw is None:
            raise LookupError(f'Redis key div_cal_years_{EXCH} is empty')
        return sorted(decode_frame(raw)['year'].astype(int).unique().tolist())

    return _cache.get_or_set('years', _load)


def _actual(year):
    """Ex-dates on record for a year, with yield; empty when that year has no data."""
    def _load():
        raw = _redis_get(f'div_cal_{EXCH}_{year}')
        if raw is None:
            raise seo._Unavailable(_EMPTY)
        df = decode_frame(raw)
        if df.empty:
            return _EMPTY
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        return add_yield(df.dropna(subset=['date']))[_COLUMNS]

    if year not in data_years():
        return _EMPTY
    return _cache.get_or_set(('actual', year), _load)


def _projected(year):
    """Last year's ex-dates moved to the same day this year (next trading day if closed), as the app does."""
    def _load():
        source = _actual(year - 1)
        if source.empty:
            raise seo._Unavailable(_EMPTY)
        df = source.copy()
        df['date'] = project_to_next_year(df['date'], market='ID').to_numpy()
        return df

    return _cache.get_or_set(('projected', year), _load)


def page_years(today=None):
    """Years that get a page: those with data, plus the year after the latest one up to next year."""
    today = today or seo._today()
    years = data_years()
    return sorted({y for y in years} | {y + 1 for y in years if y + 1 <= today.year + 1})


def events(year, month=None, today=None):
    """Ex-dates for a year (or one month), sorted by date, with a ``status`` column.

    Days still ahead also get last year's ex-date for stocks with nothing on record that month yet.
    """
    today = today or seo._today()
    actual = _actual(year)
    projected = _projected(year)
    if month:
        actual = actual[actual['date'].dt.month == month]
        projected = projected[projected['date'].dt.month == month]

    actual = actual.assign(status=np.where(actual['date'] >= today, STATUS_SCHEDULED, STATUS_PAST))
    projected = projected[projected['date'] >= today]
    on_record = set(zip(actual['symbol'], actual['date'].dt.month))
    keep = [(s, m) not in on_record for s, m in zip(projected['symbol'], projected['date'].dt.month)]
    projected = projected[np.array(keep, dtype=bool)].assign(status=STATUS_ESTIMATE)

    frames = [f for f in (actual, projected) if not f.empty]
    if not frames:
        return _EMPTY.assign(status=pd.Series(dtype='object'))
    return pd.concat(frames).sort_values(['date', 'symbol']).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt_day(value, with_year=True):
    """'Rab, 3 Des 2026'."""
    d = pd.Timestamp(value)
    text = f'{DAYS[d.weekday()]}, {d.day} {MONTHS_SHORT[d.month - 1]}'
    return f'{text} {d.year}' if with_year else text


def fmt_long_date(value):
    """'3 Desember 2026'."""
    d = pd.Timestamp(value)
    return f'{d.day} {month_name(d.month)} {d.year}'


def cum_dates(dates):
    """The trading day before each ex-date on IDX: the last day to buy and still get the dividend."""
    if len(dates) == 0:
        return []
    dates = pd.to_datetime(pd.Series(dates))
    years = sorted({y for d in dates for y in (d.year - 1, d.year)})
    closed = np.array(list(market_holidays('ID', years)), dtype='datetime64[D]')
    days = dates.to_numpy().astype('datetime64[D]')
    # roll='backward' first, so an ex-date that is itself a closed day still gets the trading day before it
    prev = np.busday_offset(np.busday_offset(days, 0, roll='backward', holidays=closed), -1, holidays=closed)
    return list(pd.to_datetime(prev))


def _event_rows(df, table, with_year=True):
    rows = []
    records = df.to_dict('records')
    for record, cum in zip(records, cum_dates(df['date'])):
        symbol = record['symbol']
        slug = seo.ticker_slug(symbol)
        in_table = symbol in table.index
        rows.append({
            'iso': record['date'].strftime('%Y-%m-%d'),
            'ex_date': fmt_day(record['date'], with_year),
            'cum_date': fmt_day(cum, with_year),
            'ticker': slug.upper(),
            'url': f'/stock_picker/{slug}' if in_table else None,
            'sector': seo._text(table.loc[symbol].get('sector')) if in_table else '',
            'amount': seo.fmt_dividend(record['adjDividend']),
            'yield': seo.fmt_pct(record['yield']),
            'status': record['status'],
            'status_class': STATUS_CLASS[record['status']],
        })
    return rows


def _top_yields(df, table, limit):
    """Highest-yield ex-dates, one per stock."""
    if df.empty:
        return []
    top = df.sort_values('yield', ascending=False).drop_duplicates('symbol').head(limit)
    return _event_rows(top, table)


def _ticker_list(symbols, limit=15):
    tickers = [seo.ticker_slug(s).upper() for s in symbols]
    text = ', '.join(tickers[:limit])
    if len(tickers) > limit:
        text += f' dan {len(tickers) - limit} saham lainnya'
    return text


def _month_cards(df, year):
    counts = df.groupby(df['date'].dt.month).size() if len(df) else pd.Series(dtype=int)
    peak = int(counts.max()) if len(counts) else 0
    cards = []
    for month in range(1, 13):
        mdf = df[df['date'].dt.month == month]
        top = mdf.sort_values('yield', ascending=False).drop_duplicates('symbol').head(3)
        cards.append({
            'name': month_name(month),
            'url': month_path(year, month),
            'count': len(mdf),
            'pct': round(100 * len(mdf) / peak) if peak else 0,
            'avg_yield': seo.fmt_pct(mdf['yield'].mean()) if len(mdf) else '-',
            'top': [seo.ticker_slug(s).upper() for s in top['symbol']],
            'estimate_only': bool(len(mdf)) and bool((mdf['status'] == STATUS_ESTIMATE).all()),
        })
    return cards


def _month_chart(df, year, current):
    """Bar chart of ex-dates per month for one year, the current month highlighted, each bar linking to its month."""
    counts = df.groupby(df['date'].dt.month).size() if len(df) else pd.Series(dtype=int)
    return seo.bar_chart([
        {'label': MONTHS_SHORT[m - 1], 'value': int(counts.get(m, 0)), 'url': month_path(year, m),
         'current': m == current, 'title': f'{month_name(m)} {year}: {int(counts.get(m, 0))} dividen'}
        for m in range(1, 13)
    ])


# Yield buckets of the month grid chips, as in the revamped calendar: under 3%, 3-6%, 6-9%, 9% and up
YIELD_TONES = [(3, 'e1'), (6, 'e2'), (9, 'e3')]
YIELD_LEGEND = [('e1', 'di bawah 3%'), ('e2', '3–6%'), ('e3', '6–9%'), ('e4', '9% ke atas')]
GRID_MAX_EVENTS = 3


def _yield_tone(value):
    value = seo._num(value) or 0
    return next((tone for limit, tone in YIELD_TONES if value < limit), 'e4')


def _month_weeks(df, table, year, month, today):
    """Monday-first weeks for the month grid: seven cells each, with that day's ex-dates by yield."""
    closed = market_holidays('ID', [year])
    by_day = {}
    for record in df.sort_values('yield', ascending=False).to_dict('records'):
        slug = seo.ticker_slug(record['symbol'])
        by_day.setdefault(record['date'].date(), []).append({
            'ticker': slug.upper(),
            'url': f'/stock_picker/{slug}' if record['symbol'] in table.index else None,
            'tone': _yield_tone(record['yield']),
            'estimate': record['status'] == STATUS_ESTIMATE,
            'title': (f'{slug.upper()}: dividen {seo.fmt_dividend(record["adjDividend"])}, '
                      f'yield {seo.fmt_pct(record["yield"])} ({record["status"]})'),
        })
    weeks = []
    for week in calendar.Calendar(firstweekday=0).monthdatescalendar(year, month):
        cells = []
        for day in week:
            if day.month != month:
                cells.append({'day': None})
                continue
            events_today = by_day.get(day, [])
            holiday = closed.get(day, '')
            cells.append({
                'day': day.day,
                'closed': day.weekday() >= 5 or bool(holiday),
                'holiday': holiday,
                'today': day == today.date(),
                'events': events_today[:GRID_MAX_EVENTS],
                'more': len(events_today) - GRID_MAX_EVENTS if len(events_today) > GRID_MAX_EVENTS else 0,
                'more_title': ', '.join(e['ticker'] for e in events_today[GRID_MAX_EVENTS:]),
            })
        weeks.append(cells)
    return weeks


def _json_ld(title, url, description, crumbs, faq, updated):
    graph = [
        {
            '@type': 'CollectionPage',
            'name': title,
            'url': url,
            'description': description,
            'inLanguage': 'id-ID',
            **({'dateModified': updated} if updated else {}),
        },
        {
            '@type': 'BreadcrumbList',
            'itemListElement': [
                {'@type': 'ListItem', 'position': i, 'name': name, 'item': seo.SITE_URL + path}
                for i, (name, path) in enumerate(crumbs, start=1)
            ],
        },
    ]
    if faq:
        graph.append({
            '@type': 'FAQPage',
            'mainEntity': [
                {'@type': 'Question', 'name': q, 'acceptedAnswer': {'@type': 'Answer', 'text': a}} for q, a in faq
            ],
        })
    return json.dumps({'@context': 'https://schema.org', '@graph': graph}, ensure_ascii=False).replace('</', '<\\/')


def _year_links(current, today):
    first = today.year - LINKED_PAST_YEARS
    return [
        {'year': y, 'url': year_path(y, hub_year=today.year), 'current': y == current,
         'estimate': y > today.year}
        for y in page_years(today) if y >= first
    ]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def build_year_context(year, today=None):
    """Context for the hub (``year`` = this year) or a year page; None when the year has no page."""
    today = today or seo._today()
    if year not in page_years(today):
        return None
    table, updated = seo.load_score_table()
    is_hub = year == today.year
    df = events(year, today=today)
    on_record = df[df['status'] != STATUS_ESTIMATE]
    estimate_year = year > today.year or (len(df) and (df['status'] == STATUS_ESTIMATE).all())

    path = year_path(year, hub_year=today.year)
    if is_hub:
        title = f'Kalender & Jadwal Dividen Saham {year} (BEI) | Panen Dividen'
        h1 = f'Kalender Dividen Saham Indonesia {year}'
    elif estimate_year:
        title = f'Perkiraan Jadwal Dividen Saham {year} (BEI) | Panen Dividen'
        h1 = f'Perkiraan Kalender Dividen Saham {year}'
    else:
        title = f'Kalender Dividen Saham {year}: Jadwal Ex-Date BEI | Panen Dividen'
        h1 = f'Kalender Dividen Saham Indonesia {year}'

    n_events, n_stocks = len(on_record), on_record['symbol'].nunique()
    per_month = df.groupby(df['date'].dt.month).size()
    busiest = [int(m) for m in per_month.sort_values(ascending=False).index[:2]]

    if estimate_year:
        summary = (
            f'Perkiraan jadwal ex-date dividen {df["symbol"].nunique()} saham Bursa Efek Indonesia pada {year}, '
            f'diproyeksikan dari jadwal {year - 1}. Tanggal akan berubah menjadi "Terjadwal" setelah emiten mengumumkannya.'
        )
    elif n_events:
        summary = (
            f'{n_stocks} saham Bursa Efek Indonesia tercatat membagikan dividen sebanyak {n_events} kali pada {year}. '
            'Lihat jadwal ex-date, cum date (batas beli) dan dividend yield setiap bulan.'
        )
    else:
        summary = f'Belum ada jadwal dividen saham yang tercatat untuk {year}.'
    if is_hub and year + 1 in page_years(today):
        summary += f' Jadwal yang belum diumumkan ditandai sebagai perkiraan dari ex-date tahun lalu.'

    upcoming = []
    if is_hub:
        horizon = today + pd.Timedelta(days=UPCOMING_DAYS)
        ahead = [events(y, today=today) for y in (year, year + 1) if y in page_years(today)]
        ahead = pd.concat([f for f in ahead if not f.empty] or [_EMPTY.assign(status=[])])
        ahead = ahead[(ahead['date'] >= today) & (ahead['date'] <= horizon)].sort_values(['date', 'symbol'])
        upcoming = _event_rows(ahead, table)

    meta_description = (
        f'Kalender dividen saham Indonesia {year}: jadwal ex-date, cum date, nilai dividen dan yield '
        f'{df["symbol"].nunique()} saham BEI, lengkap per bulan.'
    )
    if busiest:
        meta_description += f' Bulan tersibuk: {month_name(busiest[0])}.'

    faq = [('Apa itu ex-date dan cum date dividen?', EX_DATE_ANSWER)]
    if busiest:
        answer = (f'{month_name(busiest[0])} adalah bulan dengan pembagian dividen terbanyak pada {year}, '
                  f'yaitu {int(per_month[busiest[0]])} kali')
        if len(busiest) > 1:
            answer += f', disusul {month_name(busiest[1])} ({int(per_month[busiest[1]])} kali)'
        faq.append((f'Bulan apa paling banyak pembagian dividen di {year}?', answer + '.'))
    if n_events and not estimate_year:
        faq.append((
            f'Berapa saham yang membagikan dividen pada {year}?',
            f'Sebanyak {n_stocks} saham di Bursa Efek Indonesia tercatat membagikan dividen pada {year}, '
            f'dengan total {n_events} kali pembagian dividen.',
        ))
    top = _top_yields(df, table, 10)
    if top:
        best = top[0]
        faq.append((
            f'Saham apa dengan dividend yield tertinggi di {year}?',
            f'{best["ticker"]} dengan dividen {best["amount"]} per saham (yield {best["yield"]}) dan ex-date '
            f'{best["ex_date"]}. Yield dihitung dari harga saham terkini.',
        ))
    faq.append(('Apakah jadwal dividen di kalender ini pasti?', ESTIMATE_ANSWER))

    crumbs = [('Panen Dividen', '/'), ('Kalender Dividen', HUB_PATH)]
    if not is_hub:
        crumbs.append((str(year), path))
    canonical = seo.SITE_URL + path

    this_month = None
    if is_hub:
        this_month = {'name': month_name(today.month), 'url': month_path(year, today.month)}

    return {
        'title': title,
        'h1': h1,
        'meta_description': meta_description,
        'canonical': canonical,
        'crumbs': crumbs,
        'year': year,
        'is_hub': is_hub,
        'estimate_year': bool(estimate_year),
        'summary': summary,
        'stats': [
            ('Pembagian dividen', f'{len(df):,}'.replace(',', '.')),
            ('Saham pembagi dividen', f'{df["symbol"].nunique():,}'.replace(',', '.')),
            ('Rata-rata yield', seo.fmt_pct(df['yield'].mean()) if len(df) else '-'),
            ('Bulan tersibuk', month_name(busiest[0]) if busiest else '-'),
        ],
        'upcoming': upcoming,
        'upcoming_days': UPCOMING_DAYS,
        'this_month': this_month,
        'months': _month_cards(df, year),
        'month_chart': _month_chart(df, year, today.month if is_hub else None),
        'top_yields': top,
        'faq': faq,
        'year_links': _year_links(year, today),
        'app_url': f'{APP_PATH}?view=yearly&year={year - 1}',
        'updated': updated,
        'noindex': len(df) == 0,
        'json_ld': _json_ld(title, canonical, meta_description, crumbs, faq, updated),
    }


def build_month_context(year, month, today=None):
    """Context for one month's page; None when the year has no page."""
    today = today or seo._today()
    if year not in page_years(today):
        return None
    table, updated = seo.load_score_table()
    df = events(year, month, today=today)
    name = f'{month_name(month)} {year}'
    n = len(df)
    estimates = int((df['status'] == STATUS_ESTIMATE).sum())

    title = (f'Jadwal Dividen {name}: {n} Saham, Ex-Date & Yield | Panen Dividen' if n
             else f'Jadwal Dividen {name} | Panen Dividen')
    path = month_path(year, month)
    canonical = seo.SITE_URL + path
    top = _top_yields(df, table, 5)

    if n:
        summary = (f'Ada {n} jadwal ex-date dividen saham Bursa Efek Indonesia pada {name}, '
                   f'dengan rata-rata dividend yield {seo.fmt_pct(df["yield"].mean())}.')
        if top:
            summary += f' Yield tertinggi: {top[0]["ticker"]} ({top[0]["yield"]}).'
        if estimates:
            summary += (f' {estimates} di antaranya masih perkiraan dari ex-date {month_name(month)} {year - 1}, '
                        'karena emiten belum mengumumkannya.')
        meta_description = (
            f'Daftar saham yang membagikan dividen pada {name}: {_ticker_list(df["symbol"].unique(), 6)}. '
            'Lengkap dengan ex-date, cum date (batas beli), nilai dividen dan yield.'
        )
    else:
        summary = f'Belum ada jadwal ex-date dividen saham yang tercatat untuk {name}.'
        meta_description = f'Jadwal dividen saham Bursa Efek Indonesia pada {name}: ex-date, cum date dan yield.'

    faq = []
    if n:
        faq.append((
            f'Saham apa saja yang membagikan dividen pada {name}?',
            f'Saham dengan ex-date dividen pada {name}: {_ticker_list(df["symbol"].unique())}.',
        ))
    if top:
        faq.append((
            f'Dividen yield tertinggi {name}?',
            'Tiga yield tertinggi: ' + '; '.join(
                f'{row["ticker"]} {row["yield"]} (dividen {row["amount"]}, ex-date {row["ex_date"]})' for row in top[:3]
            ) + '.',
        ))
    first_ahead = df[df['date'] >= today].head(1)
    if not first_ahead.empty:
        row = _event_rows(first_ahead, table)[0]
        faq.append((
            f'Kapan batas beli saham agar dapat dividen {name}?',
            f'Beli paling lambat pada cum date, satu hari bursa sebelum ex-date. Contoh: ex-date {row["ticker"]} '
            f'jatuh pada {row["ex_date"]}, jadi batas belinya {row["cum_date"]}.',
        ))
    faq.append(('Apa itu ex-date dan cum date dividen?', EX_DATE_ANSWER))
    if estimates:
        faq.append(('Apakah jadwal dividen ini pasti?', ESTIMATE_ANSWER))

    years = page_years(today)
    prev_y, prev_m = (year, month - 1) if month > 1 else (year - 1, 12)
    next_y, next_m = (year, month + 1) if month < 12 else (year + 1, 1)
    prev_link = ({'name': f'{month_name(prev_m)} {prev_y}', 'url': month_path(prev_y, prev_m)}
                 if prev_y in years else None)
    next_link = ({'name': f'{month_name(next_m)} {next_y}', 'url': month_path(next_y, next_m)}
                 if next_y in years else None)

    year_url = year_path(year, hub_year=today.year)
    crumbs = [('Panen Dividen', '/'), ('Kalender Dividen', HUB_PATH)]
    if year_url != HUB_PATH:
        crumbs.append((str(year), year_url))
    crumbs.append((month_name(month), path))

    return {
        'title': title,
        'h1': f'Jadwal Dividen Saham {name}',
        'meta_description': meta_description,
        'canonical': canonical,
        'crumbs': crumbs,
        'year': year,
        'month_name': month_name(month),
        'name': name,
        'summary': summary,
        'rows': _event_rows(df, table, with_year=False),
        'weeks': _month_weeks(df, table, year, month, today),
        'yield_legend': YIELD_LEGEND,
        'month_chart': _month_chart(events(year, today=today), year, month),
        'stats': [
            ('Jumlah dividen', str(n)),
            ('Rata-rata yield', seo.fmt_pct(df['yield'].mean()) if n else '-'),
            ('Yield tertinggi', f'{top[0]["ticker"]} {top[0]["yield"]}' if top else '-'),
        ],
        'top_yields': top,
        'has_estimates': bool(estimates),
        'faq': faq,
        'prev_link': prev_link,
        'next_link': next_link,
        'year_url': year_url,
        'months': [{'name': MONTHS_SHORT[m - 1], 'url': month_path(year, m), 'current': m == month}
                   for m in range(1, 13)],
        'app_url': f'{APP_PATH}?view=monthly&year={year - 1}&month={month}',
        'updated': updated,
        'noindex': n == 0,
        'json_ld': _json_ld(title, canonical, meta_description, crumbs, faq, updated),
    }


def render_not_found():
    return seo._env.get_template('calendar_not_found.html').render()


def resolve(year_raw=None, month_raw=None, today=None):
    """(status, body) for a calendar URL: (200, html), (301, path) or (404, html)."""
    today = today or seo._today()
    if year_raw is None:
        context = build_year_context(today.year, today)
        return (200, seo._env.get_template('calendar_year.html').render(**context)) if context else (404, render_not_found())

    year = parse_year(year_raw)
    if year is None:
        return 404, render_not_found()

    if month_raw is None:
        if year == today.year:
            return 301, HUB_PATH
        context = build_year_context(year, today)
        if context is None:
            return 404, render_not_found()
        return 200, seo._env.get_template('calendar_year.html').render(**context)

    month, canonical = parse_month(month_raw)
    if month is None:
        return 404, render_not_found()
    if not canonical:
        return 301, month_path(year, month)
    context = build_month_context(year, month, today)
    if context is None:
        return 404, render_not_found()
    return 200, seo._env.get_template('calendar_month.html').render(**context)


def render_sitemap(today=None):
    """Hub, recent year pages and every month with ex-dates in them."""
    today = today or seo._today()
    urls = [HUB_PATH]
    for year in page_years(today):
        if year < today.year - LINKED_PAST_YEARS:
            continue
        df = events(year, today=today)
        if df.empty:
            continue
        if year != today.year:
            urls.append(year_path(year))
        months = sorted(df['date'].dt.month.unique().tolist())
        urls.extend(month_path(year, int(m)) for m in months)
    body = '\n'.join(f'<url><loc>{escape(seo.SITE_URL + path)}</loc></url>' for path in urls)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f'{body}\n'
        '</urlset>\n'
    )
