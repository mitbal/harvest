"""Crawlable dividend stock lists for the Indonesian market (JKSE), in front of the Ranking Screener.

The screener (``/stock_picker``) is a Streamlit page, so search engines see an empty shell for list
searches such as "saham dividen tertinggi" or "saham dividen syariah". These pages render the same
ranking as plain HTML:

- ``/saham-dividen``                    top 50 by Dividend Score, the same rank as the app (the hub)
- ``/saham-dividen/yield-tertinggi``    highest yields among stocks with 3 or more dividend years
- ``/saham-dividen/syariah``            Syariah stocks, ranked among themselves
- ``/saham-dividen/bumn``               state-owned companies and their subsidiaries, ranked among themselves
- ``/saham-dividen/konsisten``          10 or more dividend years, by dividend growth
- ``/saham-dividen/sektor/<sektor>``    one per sector, ranks from the full list

Syariah and BUMN rank within their own list, as the screener's Syariah and ownership filters do; every other
list keeps the full-list rank, so a stock shows the same rank here and in the app.
Nothing here imports Streamlit, so it is safe to call from Starlette route handlers.
"""
import json
import threading

import pandas as pd

from harvest import dscore, seo
from harvest.seo_calendar import month_name


HUB_PATH = seo.SCREENER_HUB_PATH
APP_PATH = '/stock_picker'

HUB_ROWS = 50
LIST_ROWS = 50
YIELD_ROWS = 30
# Dividend years a stock needs for the highest-yield list, so one-off payouts don't top it
YIELD_MIN_YEARS = 3
# Dividend years for the consistent payers list
CONSISTENT_MIN_YEARS = 10
CHART_ROWS = 10

# The lists besides the hub and the sector pages: slug -> chip label
LISTS = {
    'yield-tertinggi': 'Yield tertinggi',
    'syariah': 'Syariah',
    'bumn': 'BUMN',
    'konsisten': 'Konsisten 10+ tahun',
}
_SECTOR_BY_SLUG = {slug: (sector, name) for sector, (slug, name) in seo.SECTORS.items()}

METHOD = [
    'Dividen terakhir (dihaluskan bila ada lonjakan sekali bayar) diproyeksikan 5 tahun ke depan dengan '
    'pertumbuhan historisnya, dibatasi +5% dan −20% per tahun. Yield proyeksi dihitung paling tinggi 12%.',
    'Rekam jejak: makin banyak tahun membagikan dividen, makin penuh skornya.',
    'Pemotongan dividen dalam 10 tahun terakhir mengurangi skor.',
    'Keberlanjutan: dividen dibandingkan dengan laba normal (margin dibatasi 125% dari median historisnya). '
    'Payout di atas 80% laba mengurangi skor.',
    'Pertumbuhan organik: kenaikan laba hanya dihitung sejauh pendapatan ikut naik.',
    'Ukuran perusahaan: saham berkapitalisasi kecil (di bawah sekitar Rp3 triliun) didiskon.',
]

_lock = threading.Lock()
_ranked = {'raw': None, 'tables': None}


# ---------------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------------

def list_path(slug):
    return f'{HUB_PATH}/{slug}'


def sitemap_paths():
    """Every list and sector page; the hub is in sitemap_pages.xml already through seo.APP_PAGES."""
    return [list_path(slug) for slug in LISTS] + [seo.sector_path(sector) for sector in seo.SECTORS]


def list_year(today=None):
    """The year in titles: next year from December on, when searchers already type it."""
    today = today or seo._today()
    return today.year + 1 if today.month == 12 else today.year


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def ranked_tables():
    """({'full', 'syariah', 'bumn'} ranked tables, updated) from the score table, recomputed when it reloads."""
    raw, updated = seo.load_score_table()
    with _lock:
        if _ranked['raw'] is raw:
            return _ranked['tables'], updated
    midpoint = dscore.MC_PENALTY_MIDPOINT['IDR']
    syariah = raw[raw['is_syariah'] == True] if 'is_syariah' in raw.columns else raw.iloc[:0]  # noqa: E712
    tables = {
        'full': dscore.score_table(raw, midpoint),
        'syariah': dscore.score_table(syariah, midpoint),
        'bumn': dscore.score_table(dscore.filter_ownership(raw, 'bumn'), midpoint) if 'state_owned' in raw.columns
        else dscore.score_table(raw.iloc[:0], midpoint),
    }
    with _lock:
        _ranked.update(raw=raw, tables=tables)
    return tables, updated


def _payers(df):
    return df[df['yield'] > 0]


def _dividend_growth(df):
    """Average yearly dividend increase in percent of the dividend, per stock (seo.dividend_growth_pct)."""
    return pd.to_numeric(df.apply(seo.dividend_growth_pct, axis=1), errors='coerce')


def _price_date(df):
    if 'price_date' not in df.columns:
        return None
    dates = pd.to_datetime(df['price_date'], errors='coerce').dropna()
    return dates.max() if len(dates) else None


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _score(value):
    return f'{seo._num(value) or 0:.2f}'.replace('.', ',')


def _rows(df, names, extra=None):
    rows = []
    for position, (symbol, row) in enumerate(df.iterrows(), start=1):
        slug = seo.ticker_slug(symbol)
        rows.append({
            'position': position,
            'rank': int(row['Rank']),
            'ticker': slug.upper(),
            'url': f'/stock_picker/{slug}',
            'company': names.get(symbol, ''),
            'sector': seo.SECTORS.get(row.get('sector'), ('', seo._text(row.get('sector'))))[1],
            'price': seo.fmt_idr(row.get('price')),
            'yield': seo.fmt_pct(row.get('yield')),
            'yield_value': seo._num(row.get('yield')) or 0,
            'last_div': seo.fmt_dividend(row.get('lastDiv')),
            'years': int(seo._num(row.get('numDividendYear')) or 0),
            'dscore': _score(row.get('DScore')),
            'return_1y': seo.fmt_pct(row.get('total_return_1y'), 1),
            'extra': extra(symbol) if extra else None,
        })
    return rows


def _tickers(rows, limit=5, with_yield=True):
    picked = rows[:limit]
    return ', '.join(f'{r["ticker"]} ({r["yield"]})' if with_yield else r['ticker'] for r in picked)


def _json_ld(title, url, description, crumbs, rows, faq, updated):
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
                {'@type': 'ListItem', 'position': i, 'name': name, 'item': seo.SITE_URL + path.rstrip('/')}
                for i, (name, path) in enumerate(crumbs, start=1)
            ],
        },
    ]
    if rows:
        graph.append({
            '@type': 'ItemList',
            'name': title,
            'numberOfItems': len(rows),
            'itemListElement': [
                {'@type': 'ListItem', 'position': r['position'],
                 'name': f'{r["ticker"]} – {r["company"]}' if r['company'] else r['ticker'],
                 'url': seo.SITE_URL + r['url']}
                for r in rows
            ],
        })
    if faq:
        graph.append({
            '@type': 'FAQPage',
            'mainEntity': [
                {'@type': 'Question', 'name': q, 'acceptedAnswer': {'@type': 'Answer', 'text': a}} for q, a in faq
            ],
        })
    return json.dumps({'@context': 'https://schema.org', '@graph': graph}, ensure_ascii=False).replace('</', '<\\/')


# ---------------------------------------------------------------------------
# Lists
# ---------------------------------------------------------------------------

def _spec(slug, sector, tables, year):
    """What one page shows: its rows (pool of payers, then the rows shown) and its copy.

    ``slug`` is None for the hub, a key of ``LISTS``, or 'sektor' with ``sector`` set to a sector slug.

    ``pool`` is every payer the list covers, for the summary numbers; ``shown`` is the table, in page order.
    """
    full = tables['full']
    if slug is None:
        pool = _payers(full)
        return {
            'pool': pool, 'shown': pool.head(HUB_ROWS),
            'title': f'Daftar Saham Dividen Terbaik {year}: Ranking {min(len(pool), HUB_ROWS)} Teratas',
            'h1': f'Daftar Saham Dividen Terbaik {year}',
            'what': 'saham Bursa Efek Indonesia membagikan dividen',
            'rank_note': 'Diurutkan menurut Dividend Score, sama dengan ranking di screener.',
            'app_url': APP_PATH,
        }
    if slug == 'yield-tertinggi':
        pool = _payers(full[full['numDividendYear'] >= YIELD_MIN_YEARS])
        shown = pool.sort_values('yield', ascending=False).head(YIELD_ROWS)
        return {
            'pool': pool, 'shown': shown, 'numbered': True,
            'title': f'{len(shown)} Saham Dividend Yield Tertinggi {year}',
            'h1': f'Saham Dividend Yield Tertinggi {year}',
            'what': f'saham dengan riwayat dividen {YIELD_MIN_YEARS} tahun atau lebih masih membagikan dividen',
            'rank_note': (f'Diurutkan menurut dividend yield, hanya saham yang membagikan dividen minimal '
                          f'{YIELD_MIN_YEARS} tahun agar dividen sekali bayar tidak memuncaki daftar. Kolom Rank '
                          'adalah ranking Dividend Score dari seluruh daftar.'),
            'app_url': APP_PATH,
        }
    if slug == 'syariah':
        pool = _payers(tables['syariah'])
        return {
            'pool': pool, 'shown': pool.head(LIST_ROWS),
            'title': f'Saham Dividen Syariah Terbaik {year}: Ranking {min(len(pool), LIST_ROWS)} Teratas',
            'h1': f'Saham Dividen Syariah Terbaik {year}',
            'what': 'saham syariah membagikan dividen',
            'rank_note': 'Ranking Dividend Score dihitung ulang di antara saham syariah saja, sama dengan filter '
                         'Syariah di screener.',
            'app_url': f'{APP_PATH}?syariah=1',
        }
    if slug == 'bumn':
        pool = _payers(tables['bumn'])
        return {
            'pool': pool, 'shown': pool.head(LIST_ROWS),
            'title': f'Saham BUMN Pembagi Dividen {year}: {len(pool)} Saham, Yield & Ranking',
            'h1': f'Saham BUMN Pembagi Dividen {year}',
            'what': 'saham BUMN dan anak usaha BUMN membagikan dividen',
            'rank_note': 'Ranking Dividend Score dihitung ulang di antara saham BUMN dan anak usaha BUMN saja, sama '
                         'dengan filter kepemilikan di screener.',
            'app_url': f'{APP_PATH}?ownership=bumn',
        }
    if slug == 'konsisten':
        pool = _payers(full[full['numDividendYear'] >= CONSISTENT_MIN_YEARS])
        growth = _dividend_growth(pool)
        shown = pool.assign(_growth=growth).sort_values('_growth', ascending=False, na_position='last').head(LIST_ROWS)
        return {
            'pool': pool, 'shown': shown, 'numbered': True,
            'growth': growth,
            'title': f'Saham Dividen Konsisten {year}: Rutin Bagi Dividen {CONSISTENT_MIN_YEARS}+ Tahun',
            'h1': f'Saham yang Rutin Bagi Dividen {CONSISTENT_MIN_YEARS} Tahun atau Lebih',
            'what': f'saham membagikan dividen selama {CONSISTENT_MIN_YEARS} tahun atau lebih',
            'rank_note': (f'Saham yang membagikan dividen pada {CONSISTENT_MIN_YEARS} tahun atau lebih, diurutkan '
                          'menurut rata-rata kenaikan dividen per tahun. Kolom Rank adalah ranking Dividend Score '
                          'dari seluruh daftar.'),
            'extra_header': 'Kenaikan dividen per tahun',
            'app_url': APP_PATH,
        }
    sector_key, sector_name = _SECTOR_BY_SLUG[sector]
    pool = _payers(full[full['sector'] == sector_key])
    return {
        'pool': pool, 'shown': pool.head(LIST_ROWS),
        'title': f'Saham Dividen Sektor {sector_name} {year}: Ranking & Yield',
        'h1': f'Saham Dividen Sektor {sector_name} {year}',
        'what': f'saham sektor {sector_name} membagikan dividen',
        'rank_note': 'Diurutkan menurut Dividend Score. Rank adalah ranking dari seluruh daftar, sama dengan filter '
                     'sektor di screener.',
        'sector_name': sector_name,
        'app_url': APP_PATH,
    }


def _faq(slug, spec, rows, by_yield, median_yield, mean_yield, year):
    n = len(spec['pool'])
    if not rows:
        return []
    top_yield = by_yield[0]
    if slug is None:
        return [
            (f'Apa saham dividen terbaik {year}?',
             f'Lima teratas menurut Dividend Score Panen Dividen: {_tickers(rows)}. Angka dalam kurung adalah '
             'dividend yield saat ini.'),
            ('Berapa rata-rata dividend yield saham di Bursa Efek Indonesia?',
             f'Dari {n} saham pembagi dividen, median dividend yield-nya {median_yield} dan rata-ratanya '
             f'{mean_yield}. Rata-rata lebih tinggi karena terdorong beberapa saham ber-yield sangat tinggi.'),
            ('Bagaimana cara memilih saham dividen?',
             'Jangan hanya melihat yield. Periksa berapa lama perusahaan rutin membagikan dividen, apakah dividennya '
             'pernah dipotong, apakah laba cukup untuk membayarnya, dan apakah pendapatan ikut tumbuh. Dividend Score '
             'menggabungkan semua faktor itu menjadi satu angka.'),
        ]
    if slug == 'yield-tertinggi':
        return [
            ('Saham apa dengan dividend yield tertinggi?',
             f'Tiga yield tertinggi saat ini: {_tickers(rows, 3)}, di antara saham yang membagikan dividen minimal '
             f'{YIELD_MIN_YEARS} tahun.'),
            ('Apakah saham dengan yield tertinggi pasti bagus?',
             'Belum tentu. Yield bisa tinggi karena dividen sekali bayar yang tidak berulang, atau karena harga saham '
             'turun tajam. Bandingkan dengan ranking Dividend Score di kolom Rank, yang ikut menilai rekam jejak, '
             'pemotongan dividen dan kecukupan laba.'),
            ('Berapa dividend yield yang tergolong tinggi?',
             f'Median dividend yield saham pembagi dividen di BEI saat ini {median_yield}. Yield di atas dua kali '
             'angka itu tergolong tinggi, dan layak dicek apakah dividennya berkelanjutan.'),
        ]
    if slug == 'syariah':
        return [
            ('Saham syariah apa yang dividennya paling besar?',
             f'Dividend yield tertinggi di antara saham syariah: {_tickers(by_yield, 3)}.'),
            ('Berapa saham syariah yang membagikan dividen?',
             f'{n} saham syariah tercatat membagikan dividen, dengan median dividend yield {median_yield}.'),
            ('Saham syariah apa dengan ranking dividen terbaik?',
             f'Lima teratas menurut Dividend Score di antara saham syariah: {_tickers(rows)}.'),
        ]
    if slug == 'bumn':
        return [
            ('Saham BUMN apa yang dividennya paling besar?',
             f'Dividend yield tertinggi di antara saham BUMN dan anak usaha BUMN: {_tickers(by_yield, 3)}.'),
            ('Berapa yield rata-rata saham BUMN?',
             f'Rata-rata dividend yield {n} saham BUMN dan anak usaha BUMN yang membagikan dividen adalah '
             f'{mean_yield}, dengan median {median_yield}.'),
            ('Saham apa saja yang termasuk daftar ini?',
             'Perusahaan yang dimiliki negara (BUMN) dan anak usaha BUMN yang sahamnya tercatat di Bursa Efek '
             'Indonesia dan membagikan dividen.'),
        ]
    if slug == 'konsisten':
        longest = sorted(rows, key=lambda r: r['years'], reverse=True)[:3]
        return [
            (f'Saham apa yang rutin membagikan dividen {CONSISTENT_MIN_YEARS} tahun atau lebih?',
             f'{n} saham tercatat membagikan dividen selama {CONSISTENT_MIN_YEARS} tahun atau lebih. Yang paling lama: '
             + ', '.join(f'{r["ticker"]} ({r["years"]} tahun)' for r in longest) + '.'),
            ('Saham dividen mana yang dividennya naik paling cepat?',
             'Rata-rata kenaikan dividen per tahun tertinggi: '
             + ', '.join(f'{r["ticker"]} ({r["extra"]})' for r in rows[:3]) + '.'),
            ('Kenapa konsistensi dividen penting?',
             'Perusahaan yang membagikan dividen bertahun-tahun, melewati beberapa siklus ekonomi, cenderung punya '
             'arus kas yang stabil. Rekam jejak panjang juga ikut menaikkan Dividend Score.'),
        ]
    name = spec['sector_name']
    return [
        (f'Apa saham dividen terbaik di sektor {name}?',
         f'Lima teratas menurut Dividend Score: {_tickers(rows)}.'),
        (f'Berapa rata-rata dividend yield sektor {name}?',
         f'Dari {n} saham sektor {name} yang membagikan dividen, median dividend yield-nya {median_yield} dan '
         f'rata-ratanya {mean_yield}.'),
        (f'Saham sektor {name} apa dengan dividend yield tertinggi?',
         f'{top_yield["ticker"]} dengan yield {top_yield["yield"]} (dividen {top_yield["last_div"]} per saham).'),
    ]


def _siblings(slug, sector):
    links = [{'label': 'Ranking teratas', 'url': HUB_PATH, 'current': slug is None}]
    links += [{'label': label, 'url': list_path(s), 'current': slug == s} for s, label in LISTS.items()]
    sectors = [{'label': name, 'url': seo.sector_path(key), 'current': sector == s}
               for key, (s, name) in seo.SECTORS.items()]
    return links, sectors


def build_context(slug=None, sector=None, today=None):
    """Context for the hub (no slug), a list or a sector page (``slug='sektor'``)."""
    today = today or seo._today()
    year = list_year(today)
    tables, updated = ranked_tables()
    spec = _spec(slug, sector, tables, year)
    pool, shown = spec['pool'], spec['shown']
    names = seo.load_company_names(list(shown.index))
    growth = spec.get('growth')
    extra = (lambda s: seo.fmt_pct(growth.get(s), 1)) if growth is not None else None
    rows = _rows(shown, names, extra)
    by_yield = sorted(rows, key=lambda r: r['yield_value'], reverse=True)

    n = len(pool)
    median_yield = seo.fmt_pct(pool['yield'].median()) if n else '-'
    mean_yield = seo.fmt_pct(pool['yield'].mean()) if n else '-'
    top_pool = pool.sort_values('yield', ascending=False).head(1)
    top_text = (f'{seo.ticker_slug(top_pool.index[0]).upper()} {seo.fmt_pct(top_pool["yield"].iloc[0])}'
                if n else '-')
    price_date = _price_date(pool)
    as_of = f' per {price_date.day} {month_name(price_date.month)} {price_date.year}' if price_date is not None else ''

    if n:
        summary = (f'{n} {spec["what"]}{as_of}; median dividend yield {median_yield}, tertinggi {top_text}. '
                   + spec['rank_note'])
        meta_description = (f'{spec["h1"]}: {_tickers(rows, 5, with_yield=False)} dan lainnya. {n} saham, median '
                            f'yield {median_yield}, lengkap dengan harga, dividen terakhir dan Dividend Score.')
    else:
        summary = 'Belum ada saham pembagi dividen di daftar ini.'
        meta_description = f'{spec["h1"]}: ranking, dividend yield dan dividen terakhir saham BEI.'

    title = f'{spec["title"]} | Panen Dividen'
    if slug is None:
        path = HUB_PATH
    elif slug == 'sektor':
        path = seo.sector_path(_SECTOR_BY_SLUG[sector][0])
    else:
        path = list_path(slug)
    canonical = seo.SITE_URL + path
    crumbs = [('Panen Dividen', '/'), ('Saham Dividen', HUB_PATH)]
    if slug == 'sektor':
        crumbs.append((spec['sector_name'], path))
    elif slug is not None:
        crumbs.append((LISTS[slug], path))

    faq = _faq(slug, spec, rows, by_yield, median_yield, mean_yield, year)
    lists, sectors = _siblings(slug, sector)
    chart_rows = rows[:CHART_ROWS]
    return {
        'title': title,
        'h1': spec['h1'],
        'meta_description': meta_description,
        'canonical': canonical,
        'crumbs': crumbs,
        'summary': summary,
        'stats': [
            ('Saham pembagi dividen', str(n)),
            ('Median dividend yield', median_yield),
            ('Yield tertinggi', top_text),
            ('Rata-rata dividend yield', mean_yield),
        ],
        'rows': rows,
        'numbered': bool(spec.get('numbered')),
        'extra_header': spec.get('extra_header'),
        'chart': seo.bar_chart([
            {'label': r['ticker'], 'value': r['yield_value'], 'url': r['url'],
             'title': f'{r["ticker"]}: yield {r["yield"]}'}
            for r in chart_rows
        ]),
        'chart_label': f'Dividend yield {len(chart_rows)} saham teratas di daftar ini',
        'rank_note': spec['rank_note'],
        'method': METHOD,
        'faq': faq,
        'lists': lists,
        'sectors': sectors,
        'app_url': spec['app_url'],
        'as_of': as_of.strip(),
        'updated': updated,
        'noindex': not rows,
        'json_ld': _json_ld(title, canonical, meta_description, crumbs, rows, faq, updated),
    }


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def render_not_found():
    return seo._env.get_template('screener_not_found.html').render()


def _render(context):
    return seo._env.get_template('screener_list.html').render(**context)


def resolve(list_raw=None, sector_raw=None, today=None):
    """(status, body) for a list URL: (200, html), (301, path) or (404, html)."""
    if list_raw is None:
        return 200, _render(build_context(today=today))
    slug = list_raw.lower() if isinstance(list_raw, str) else ''
    if slug == 'sektor':
        if sector_raw is None:
            return 301, HUB_PATH
        sector = sector_raw.lower() if isinstance(sector_raw, str) else ''
        if sector not in _SECTOR_BY_SLUG:
            return 404, render_not_found()
        if list_raw != slug or sector_raw != sector:
            return 301, f'{HUB_PATH}/sektor/{sector}'
        return 200, _render(build_context('sektor', sector, today=today))
    if sector_raw is not None or slug not in LISTS:
        return 404, render_not_found()
    if list_raw != slug:
        return 301, list_path(slug)
    return 200, _render(build_context(slug, today=today))


def app_canonical(params):
    """Canonical page for the bare screener (no ``stock=``): the hub, or the Syariah or BUMN list it is filtered to.

    None for the S&P 500 list and for filter combinations no static page shows.
    """
    if str(params.get('market', 'ID')).upper() not in ('ID', 'JKSE', 'IDX'):
        return None
    syariah = str(params.get('syariah', '')) == '1'
    ownership = str(params.get('ownership', '')).lower()
    if syariah and ownership:
        return None
    if syariah:
        return seo.SITE_URL + list_path('syariah')
    if ownership == 'bumn':
        return seo.SITE_URL + list_path('bumn')
    if ownership:
        return None
    return seo.SITE_URL + HUB_PATH
