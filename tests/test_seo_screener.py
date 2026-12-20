"""
tests/test_seo_screener.py
Crawlable dividend stock lists (harvest/seo_screener.py) and their routes in server.py.

Redis and the company profile download are patched, so this runs offline.
"""
from unittest.mock import patch

import pandas as pd
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from harvest import dscore, seo, seo_screener
import server


def _stock(**overrides):
    """One score table row with every column DScore reads, as a healthy large-cap payer."""
    row = {
        'price': 5000.0, 'mktCap': 2e14, 'yield': 5.0, 'lastDiv': 250.0, 'scoreDiv': 250.0,
        'avgFlatAnnualDivIncrease': 10.0, 'numDividendYear': 15, 'positiveYear': 12, 'numOfYear': 15,
        'maximumCutPct': 0.0, 'max10CutPct': 0.0, 'cum10CutPct': 0.0,
        'peRatio': 12.0, 'psRatio': 2.0, 'revenueGrowth': 8.0, 'netIncomeGrowth': 8.0,
        'medianProfitMargin': 25.0, 'recentProfitMargin': 25.0, 'earningTTM': 2e13, 'revenueTTM': 8e13,
        'revenueGrowthTTM': 5.0, 'netIncomeGrowthTTM': 5.0,
        'return_7d': 0.01, 'return_1m': 0.02, 'return_1y': 0.1, 'return_10y': 1.0,
        'total_return_1y': 0.15, 'total_return_10y': 2.0,
        'sector': 'Financial Services', 'industry': 'Banks', 'is_syariah': False, 'state_owned': 'Swasta',
        'price_date': '2026-12-18',
    }
    row.update(overrides)
    return row


ROWS = {
    # Highest yield in the table and BUMN, but not Syariah: tops the full list
    'BBRI.JK': _stock(**{'yield': 9.0, 'lastDiv': 450.0, 'scoreDiv': 450.0, 'state_owned': 'BUMN'}),
    # Second overall, best Syariah stock
    'TLKM.JK': _stock(**{'yield': 7.0, 'lastDiv': 350.0, 'scoreDiv': 350.0, 'sector': 'Communication Services',
                         'is_syariah': True, 'state_owned': 'BUMN'}),
    'BBCA.JK': _stock(),
    # Syariah subsidiary of a BUMN, lower score
    'PTBA.JK': _stock(**{'yield': 4.0, 'lastDiv': 200.0, 'scoreDiv': 200.0, 'sector': 'Energy',
                         'is_syariah': True, 'state_owned': 'Anak BUMN', 'numDividendYear': 8, 'numOfYear': 8,
                         'positiveYear': 6}),
    # Very high yield but only 2 dividend years: kept out of the highest-yield list
    'NEWB.JK': _stock(**{'yield': 14.0, 'lastDiv': 700.0, 'scoreDiv': 700.0, 'numDividendYear': 2,
                         'numOfYear': 2, 'positiveYear': 1, 'mktCap': 5e12}),
    # Consistent payer whose dividend grows fastest in percent, though the smallest in rupiah
    'GROW.JK': _stock(**{'price': 500.0, 'yield': 4.0, 'lastDiv': 20.0, 'scoreDiv': 20.0,
                         'avgFlatAnnualDivIncrease': 3.0, 'numDividendYear': 12, 'numOfYear': 12,
                         'positiveYear': 11, 'sector': 'Consumer Defensive'}),
    # Never paid: on no list
    'ZERO.JK': _stock(**{'yield': 0.0, 'lastDiv': 0.0, 'scoreDiv': 0.0, 'numDividendYear': 0, 'positiveYear': 0}),
}
TABLE = pd.DataFrame.from_dict(ROWS, orient='index').rename_axis('symbol')
NAMES = {'BBRI.JK': 'PT Bank Rakyat Indonesia (Persero) Tbk', 'TLKM.JK': 'PT Telkom Indonesia (Persero) Tbk'}

TODAY = pd.Timestamp('2026-12-20')

# Kept before fake_data patches it, so the batching and cache can be tested.
_load_company_names = seo.load_company_names


@pytest.fixture(autouse=True)
def fake_data():
    with patch.object(seo, 'load_score_table', return_value=(TABLE, None)), \
         patch.object(seo, 'load_company_names', side_effect=lambda symbols: {s: NAMES.get(s, '') for s in symbols}), \
         patch.object(seo, '_today', return_value=TODAY):
        yield


@pytest.fixture
def client():
    async def streamlit_stub(request):
        return PlainTextResponse('streamlit shell')

    app = Starlette(
        routes=[
            Route('/sitemap_pages.xml', server.sitemap_pages_xml),
            Route('/saham-dividen', server.screener_page),
            Route('/saham-dividen/sektor/{sector}', server.screener_page),
            Route('/saham-dividen/{list}', server.screener_page),
            Route('/stock_picker', streamlit_stub),
        ],
        middleware=[Middleware(server.AppCanonicalMiddleware)],
    )
    return TestClient(app)


def _tickers(context):
    return [row['ticker'] for row in context['rows']]


def _ranks(context):
    return {row['ticker']: row['rank'] for row in context['rows']}


class TestRanking:

    def test_hub_uses_the_screener_rank_and_skips_non_payers(self):
        context = seo_screener.build_context()
        app_order = [seo.ticker_slug(s).upper() for s in dscore.score_table(TABLE, dscore.MC_PENALTY_MIDPOINT['IDR'])
                     .query('`yield` > 0').index]
        assert _tickers(context) == app_order
        assert [row['rank'] for row in context['rows']] == list(range(1, len(app_order) + 1))
        assert 'ZERO' not in _tickers(context)

    def test_syariah_list_reranks_within_itself(self):
        full = _ranks(seo_screener.build_context())
        syariah = _ranks(seo_screener.build_context('syariah'))
        assert set(syariah) == {'TLKM', 'PTBA'}
        assert syariah['TLKM'] == 1 and full['TLKM'] > 1

    def test_bumn_list_includes_subsidiaries_and_reranks(self):
        context = seo_screener.build_context('bumn')
        assert set(_tickers(context)) == {'BBRI', 'TLKM', 'PTBA'}
        assert sorted(row['rank'] for row in context['rows']) == [1, 2, 3]

    def test_sector_page_keeps_the_full_list_rank(self):
        full = _ranks(seo_screener.build_context())
        energy = _ranks(seo_screener.build_context('sektor', 'energi'))
        assert energy == {'PTBA': full['PTBA']}

    def test_highest_yield_list_needs_three_dividend_years(self):
        context = seo_screener.build_context('yield-tertinggi')
        assert 'NEWB' not in _tickers(context)
        yields = [row['yield_value'] for row in context['rows']]
        assert yields == sorted(yields, reverse=True)
        assert context['numbered']

    def test_consistent_list_sorts_by_dividend_growth_in_percent(self):
        context = seo_screener.build_context('konsisten')
        assert 'PTBA' not in _tickers(context)  # 8 dividend years
        # GROW raises its dividend by Rp3 a year on Rp20 (15%); the banks by Rp10 on Rp250 or more
        assert _tickers(context)[0] == 'GROW'
        assert context['rows'][0]['extra'] == '15,0%'


class TestPage:

    def test_hub_page_content(self, client):
        response = client.get('/saham-dividen')
        assert response.status_code == 200
        html = response.text
        assert '<title>Daftar Saham Dividen Terbaik 2027: Ranking 6 Teratas | Panen Dividen</title>' in html
        assert '<link rel="canonical" href="https://panendividen.com/saham-dividen">' in html
        assert 'href="/stock_picker/bbri"' in html
        assert 'PT Bank Rakyat Indonesia (Persero) Tbk' in html
        assert 'per 18 Desember 2026' in html
        assert '"@type": "ItemList"' in html
        assert '"@type": "FAQPage"' in html
        assert 'Cara kami menghitung ranking' in html
        assert "sendBeacon('/visit/page'" in html
        assert 'noindex' not in html

    def test_list_pages_link_each_other_and_the_sectors(self, client):
        html = client.get('/saham-dividen/syariah').text
        assert '<span class="current">Syariah</span>' in html
        assert 'href="/saham-dividen/bumn"' in html
        assert 'href="/saham-dividen/sektor/keuangan"' in html
        assert 'href="/stock_picker?syariah=1"' in html

    def test_bumn_page_sends_to_the_full_screener(self, client):
        html = client.get('/saham-dividen/bumn').text
        assert 'href="/stock_picker"' in html
        assert 'ownership=bumn' not in html

    def test_missing_company_names_still_render(self, client):
        with patch.object(seo, 'load_company_names', return_value={}):
            response = client.get('/saham-dividen')
        assert response.status_code == 200

    def test_empty_sector_is_not_indexed(self, client):
        html = client.get('/saham-dividen/sektor/kesehatan').text
        assert '<meta name="robots" content="noindex">' in html

    def test_title_year_follows_today(self):
        assert seo_screener.list_year(pd.Timestamp('2026-12-01')) == 2027
        assert seo_screener.list_year(pd.Timestamp('2027-03-10')) == 2027


class TestRouting:

    @pytest.mark.parametrize('path, location', [
        ('/saham-dividen/Syariah', '/saham-dividen/syariah'),
        ('/saham-dividen/sektor/Energi', '/saham-dividen/sektor/energi'),
        ('/saham-dividen/sektor', '/saham-dividen'),
    ])
    def test_redirects_to_the_canonical_path(self, client, path, location):
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 301
        assert response.headers['location'] == location

    def test_redirect_keeps_the_query_string(self, client):
        response = client.get('/saham-dividen/BUMN?utm_source=ig', follow_redirects=False)
        assert response.headers['location'] == '/saham-dividen/bumn?utm_source=ig'

    @pytest.mark.parametrize('path', ['/saham-dividen/terbaik', '/saham-dividen/sektor/perbankan'])
    def test_unknown_list_is_404(self, client, path):
        response = client.get(path)
        assert response.status_code == 404
        assert 'noindex' in response.text
        assert 'sendBeacon' not in response.text

    def test_data_failure_returns_503(self, client):
        with patch.object(seo, 'load_score_table', side_effect=ConnectionError):
            response = client.get('/saham-dividen')
        assert response.status_code == 503
        assert response.headers['retry-after'] == '300'

    def test_pages_sitemap_lists_every_list_and_sector(self, client):
        xml = client.get('/sitemap_pages.xml').text
        for path in seo_screener.sitemap_paths():
            assert f'<loc>https://panendividen.com{path}</loc>' in xml
        assert len([p for p in seo_screener.sitemap_paths() if '/sektor/' in p]) == len(seo.SECTORS)


class TestAppCanonical:

    @pytest.mark.parametrize('query, canonical', [
        ('', '/saham-dividen'),
        ('?market=ID', '/saham-dividen'),
        ('?syariah=1', '/saham-dividen/syariah'),
    ])
    def test_screener_points_at_its_list(self, client, query, canonical):
        link = client.get(f'/stock_picker{query}').headers['link']
        assert link == f'<https://panendividen.com{canonical}>; rel="canonical"'

    @pytest.mark.parametrize('query', ['?market=US', '?ownership=swasta', '?ownership=bumn', '?syariah=1&ownership=swasta'])
    def test_views_without_a_list_get_no_header(self, client, query):
        assert 'link' not in client.get(f'/stock_picker{query}').headers


class TestCompanyNames:

    def test_missing_names_load_in_one_call_and_stay_cached(self):
        cache = seo._TTLCache(60 * 60)
        profiles = pd.DataFrame({'companyName': ['Bank A', 'Bank B']}, index=pd.Index(['A.JK', 'B.JK'], name='symbol'))
        with patch.object(seo, '_profile_cache', cache), \
             patch.object(seo.hd, 'get_company_profile', return_value=profiles) as get:
            names = _load_company_names(['A.JK', 'B.JK', 'C.JK'])
            again = _load_company_names(['A.JK', 'C.JK'])
        assert names == {'A.JK': 'Bank A', 'B.JK': 'Bank B', 'C.JK': ''}
        assert again == {'A.JK': 'Bank A', 'C.JK': ''}
        assert get.call_count == 1

    def test_failed_call_leaves_names_empty(self):
        with patch.object(seo, '_profile_cache', seo._TTLCache(60 * 60)), \
             patch.object(seo.hd, 'get_company_profile', side_effect=RuntimeError('429')):
            assert _load_company_names(['A.JK']) == {'A.JK': ''}

