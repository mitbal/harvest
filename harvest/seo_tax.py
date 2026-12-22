"""Crawlable dividend tax atlas: ``/pajak-dividen``.

Corporate and dividend tax rates for about 190 countries, as a map, rankings and a plain HTML table. The rates
live in ``data/dividend_tax.json`` and are updated by hand about once a year (sources are listed on the page):

- ``corp``     corporate income tax rate, local taxes included
- ``res``      top net dividend tax rate for an individual resident
- ``for``      withholding tax for a non-resident individual, before treaty relief
- ``regions``  the region views the country belongs to; every country is in the world view

A rate is null when the sources give no single figure. Nothing here imports Streamlit or calls Redis, so it is
safe to call from Starlette route handlers.
"""
import json
from functools import lru_cache
from pathlib import Path
from statistics import median

from harvest import seo


PATH = seo.TAX_PATH
DATA_FILE = Path(__file__).resolve().parent.parent / 'data' / 'dividend_tax.json'
# The year the rates apply to; change it together with the data
DATA_YEAR = 2026
HOME_ISO = 'IDN'

SOURCES = [
    ('Tax Foundation: tarif pajak korporasi dunia', 'https://github.com/TaxFoundation/worldwide-corporate-tax-rates'),
    ('Tax Foundation: International Tax Competitiveness Index (tarif dividen OECD)',
     'https://github.com/TaxFoundation/international-tax-competitiveness-index'),
    ('Tax Foundation: tarif pajak dividen di Eropa', 'https://taxfoundation.org/data/all/eu/dividend-tax-rates-europe/'),
    ('PwC: tarif withholding tax', 'https://taxsummaries.pwc.com/quick-charts/withholding-tax-wht-rates'),
    ('PwC: tarif pajak korporasi', 'https://taxsummaries.pwc.com/quick-charts/corporate-income-tax-cit-rates'),
]


@lru_cache(maxsize=1)
def load_countries():
    """Every country in the atlas, sorted by its Indonesian name."""
    return json.loads(DATA_FILE.read_text(encoding='utf-8'))


def combined(country, investor):
    """Percent of company profit lost to tax by the time it reaches the shareholder ('res' or 'for')."""
    corp, dividend = country['corp'], country[investor]
    if corp is None or dividend is None:
        return None
    return corp + (100 - corp) * dividend / 100


def _pct(value):
    """'29,8%', '10%', or '–' for a missing rate."""
    if value is None:
        return '–'
    return f'{round(value, 1):g}'.replace('.', ',') + '%'


def _rows(countries):
    return [
        {
            'name': c['name'],
            'note': c['note'],
            'home': c['iso'] == HOME_ISO,
            'corp': _pct(c['corp']),
            'res': _pct(c['res']),
            'for': _pct(c['for']),
            'comb_res': _pct(combined(c, 'res')),
            'comb_for': _pct(combined(c, 'for')),
        }
        for c in countries
    ]


def _faq(countries, home, usa):
    untaxed = [c['name'] for c in countries if c['res'] == 0]
    ranked = sorted((c for c in countries if combined(c, 'res') is not None),
                    key=lambda c: combined(c, 'res'), reverse=True)
    top = ', '.join(f'{c["name"]} ({_pct(combined(c, "res"))})' for c in ranked[:3])
    return [
        (f'Berapa pajak dividen saham di Indonesia tahun {DATA_YEAR}?',
         f'Investor perorangan dalam negeri membayar {_pct(home["res"])}, atau 0% bila dividennya diinvestasikan '
         f'kembali di Indonesia. Investor asing dikenai {_pct(home["for"])} sebelum keringanan perjanjian pajak.'),
        ('Berapa total pajak atas laba yang dibagikan sebagai dividen di Indonesia?',
         f'Laba perusahaan dipajaki {_pct(home["corp"])} lebih dulu, lalu sisanya dipajaki {_pct(home["res"])} saat '
         f'dibagikan ke investor lokal. Totalnya {_pct(combined(home, "res"))} dari laba perusahaan.'),
        ('Negara mana yang tidak memajaki dividen investor lokal?',
         f'{len(untaxed)} negara dan wilayah di atlas ini bertarif 0% untuk investor perorangan lokal: '
         + ', '.join(untaxed) + '. Laba perusahaannya umumnya tetap kena pajak korporasi.'),
        ('Negara mana dengan pajak atas laba yang dibagikan paling tinggi?',
         f'Untuk investor lokal dengan tarif tertinggi: {top}. Angka ini gabungan pajak korporasi dan pajak dividen.'),
        ('Berapa pajak dividen saham Amerika Serikat untuk investor asing?',
         f'Tarif standarnya {_pct(usa["for"])}, dan biasanya turun menjadi 15% lewat perjanjian pajak dengan mengisi '
         'formulir W-8BEN.'),
    ]


def _json_ld(title, description, canonical, crumbs, faq):
    graph = [
        {'@type': 'WebPage', 'name': title, 'url': canonical, 'description': description, 'inLanguage': 'id-ID'},
        {
            '@type': 'BreadcrumbList',
            'itemListElement': [
                {'@type': 'ListItem', 'position': i, 'name': name, 'item': seo.SITE_URL + path.rstrip('/')}
                for i, (name, path) in enumerate(crumbs, start=1)
            ],
        },
        {
            '@type': 'FAQPage',
            'mainEntity': [
                {'@type': 'Question', 'name': q, 'acceptedAnswer': {'@type': 'Answer', 'text': a}} for q, a in faq
            ],
        },
    ]
    return _script_json({'@context': 'https://schema.org', '@graph': graph})


def _script_json(value):
    """JSON that is safe inside a <script> element."""
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')


def build_context():
    countries = load_countries()
    by_iso = {c['iso']: c for c in countries}
    home = by_iso[HOME_ISO]
    local = [v for v in (combined(c, 'res') for c in countries) if v is not None]
    foreign = [v for v in (combined(c, 'for') for c in countries) if v is not None]

    title = f'Pajak Dividen {DATA_YEAR}: Tarif Indonesia & {len(countries)} Negara | Panen Dividen'
    description = (
        f'Pajak dividen di Indonesia {_pct(home["res"])} untuk investor lokal dan {_pct(home["for"])} untuk investor '
        f'asing. Bandingkan dengan {len(countries)} negara lewat peta, ranking dan tabel tarif {DATA_YEAR}.'
    )
    canonical = seo.SITE_URL + PATH
    crumbs = [('Panen Dividen', '/'), ('Pajak Dividen', PATH)]
    faq = _faq(countries, home, by_iso['USA'])
    return {
        'title': title,
        'meta_description': description,
        'canonical': canonical,
        'crumbs': crumbs,
        'year': DATA_YEAR,
        'count': len(countries),
        'summary': (
            f'Laba perusahaan dipajaki dua kali: sebagai pajak korporasi, lalu sebagai pajak dividen saat dibagikan. '
            f'Di Indonesia keduanya memakan {_pct(combined(home, "res"))} laba untuk investor lokal, sedangkan median '
            f'{len(local)} negara {_pct(median(local))}. Negara OECD yang makmur mengambil paling banyak; negara Teluk '
            f'dan Asia Tenggara paling sedikit.'
        ),
        'stats': [
            ('Pajak dividen Indonesia, investor lokal', _pct(home['res'])),
            ('Pajak gabungan Indonesia, investor lokal', _pct(combined(home, 'res'))),
            (f'Median gabungan, investor lokal ({len(local)} negara)', _pct(median(local))),
            (f'Median gabungan, investor asing ({len(foreign)} negara)', _pct(median(foreign))),
        ],
        'rows': _rows(countries),
        'data_json': _script_json(countries),
        'faq': faq,
        'sources': SOURCES,
        'json_ld': _json_ld(title, description, canonical, crumbs, faq),
    }


@lru_cache(maxsize=1)
def render_page():
    """The page only changes with a deploy, so it is rendered once per process."""
    return seo._env.get_template('dividend_tax.html').render(**build_context())
