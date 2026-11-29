"""
tests/test_seo_calendar.py
Server-rendered dividend calendar pages (harvest/seo_calendar.py) and their routes in server.py.

Redis is patched with small calendar frames, so this runs offline.
"""
import json
from unittest.mock import patch

import pandas as pd
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from harvest import seo, seo_calendar as sc
import server


TODAY = pd.Timestamp('2026-11-29')

TABLE = pd.DataFrame(
    {'sector': ['Financial Services', 'Communication Services', 'Energy']},
    index=pd.Index(['BBCA.JK', 'TLKM.JK', 'PTBA.JK'], name='symbol'),
)

FRAMES = {
    'div_cal_years_jkse': pd.DataFrame({'year': [2025, 2026]}),
    'div_cal_jkse_2025': pd.DataFrame({
        'date': ['2025-03-21', '2025-12-03', '2025-12-10'],
        'symbol': ['BBCA.JK', 'TLKM.JK', 'PTBA.JK'],
        'adjDividend': [250.0, 55.0, 400.0],
        'price': [6325, 2660, 2500],
    }),
    'div_cal_jkse_2026': pd.DataFrame({
        # TLKM has announced December; PTBA has not, so its December 2026 is a guess from 2025
        'date': ['2026-03-30', '2026-12-04', '2026-11-20'],
        'symbol': ['BBCA.JK', 'TLKM.JK', 'XXXX.JK'],
        'adjDividend': [281.0, 60.0, 10.0],
        'price': [6325, 2660, 100],
    }),
}


@pytest.fixture(autouse=True)
def fake_data():
    sc._cache = seo._TTLCache(60)
    with patch.object(sc, '_redis_get', side_effect=lambda key: FRAMES[key].to_json(orient='records') if key in FRAMES else None), \
         patch.object(seo, 'load_score_table', return_value=(TABLE, '2026-11-28')), \
         patch.object(seo, '_today', return_value=TODAY):
        yield


@pytest.fixture
def client():
    async def streamlit_stub(request):
        return PlainTextResponse('streamlit shell')

    app = Starlette(
        routes=[
            Route('/robots.txt', server.robots_txt),
            Route('/sitemap_calendar.xml', server.sitemap_calendar_xml),
            Route('/kalender-dividen', server.calendar_page),
            Route('/kalender-dividen/{year}', server.calendar_page),
            Route('/kalender-dividen/{year}/{month}', server.calendar_page),
            Route('/calendar', streamlit_stub),
        ],
        middleware=[Middleware(server.CalendarCanonicalMiddleware)],
    )
    return TestClient(app)


class TestHelpers:

    @pytest.mark.parametrize('raw, expected', [
        ('desember', (12, True)), ('Desember', (12, False)), ('12', (12, False)), ('13', (None, False)), ('dec', (None, False)),
    ])
    def test_parse_month(self, raw, expected):
        assert sc.parse_month(raw) == expected

    @pytest.mark.parametrize('raw', ['26', '20266', '٢٠٢٦', 'abcd', '1999'])
    def test_parse_year_rejects_junk(self, raw):
        assert sc.parse_year(raw) is None

    def test_cum_date_is_the_trading_day_before(self):
        # Monday 2026-12-07 -> Friday 2026-12-04
        assert sc.cum_dates([pd.Timestamp('2026-12-07')]) == [pd.Timestamp('2026-12-04')]

    def test_indonesian_dates(self):
        assert sc.fmt_day(pd.Timestamp('2026-12-04')) == 'Jum, 4 Des 2026'

    @pytest.mark.parametrize('params, expected', [
        ({}, '/kalender-dividen'),
        ({'year': '2025'}, '/kalender-dividen'),
        ({'view': 'yearly', 'year': '2024'}, '/kalender-dividen/2025'),
        ({'view': 'monthly', 'year': '2025', 'month': '6'}, '/kalender-dividen/2026/juni'),
    ])
    def test_app_canonical(self, params, expected):
        assert sc.app_canonical(params) == seo.SITE_URL + expected

    def test_sp500_app_has_no_canonical(self):
        assert sc.app_canonical({'list': 'sp500'}) is None


class TestEvents:

    def test_announced_dates_win_over_guesses(self):
        dec = sc.events(2026, 12)
        statuses = dict(zip(dec['symbol'], dec['status']))
        assert statuses == {'TLKM.JK': sc.STATUS_SCHEDULED, 'PTBA.JK': sc.STATUS_ESTIMATE}

    def test_past_guesses_are_dropped(self):
        # BBCA's projected 2026-03 date is in the past and it has an actual one anyway; nothing extra appears
        march = sc.events(2026, 3)
        assert march['symbol'].tolist() == ['BBCA.JK']
        assert march['status'].tolist() == [sc.STATUS_PAST]

    def test_next_year_is_projected(self):
        assert 2027 in sc.page_years()
        assert set(sc.events(2027)['status']) == {sc.STATUS_ESTIMATE}


class TestPages:

    def test_hub_has_seo_metadata_upcoming_and_faq(self, client):
        res = client.get('/kalender-dividen')
        assert res.status_code == 200
        html = res.text
        assert '<title>Kalender &amp; Jadwal Dividen Saham 2026 (BEI) | Panen Dividen</title>' in html
        assert '<link rel="canonical" href="https://panendividen.com/kalender-dividen">' in html
        assert 'Jadwal Dividen Terdekat' in html
        assert 'href="/kalender-dividen/2026/desember"' in html
        assert 'href="/stock_picker/tlkm"' in html
        ld = json.loads(html.split('application/ld+json">')[1].split('</script>')[0])
        types = {item['@type'] for item in ld['@graph']}
        assert {'CollectionPage', 'BreadcrumbList', 'FAQPage'} <= types

    def test_month_page_lists_ex_and_cum_dates(self, client):
        res = client.get('/kalender-dividen/2026/desember')
        assert res.status_code == 200
        assert 'Jadwal Dividen Desember 2026: 2 Saham' in res.text
        assert 'Jum, 4 Des' in res.text  # TLKM ex-date
        assert 'Kam, 3 Des' in res.text  # its cum date
        assert 'Perkiraan' in res.text
        assert 'noindex' not in res.text

    def test_empty_month_is_noindex(self, client):
        res = client.get('/kalender-dividen/2026/januari')
        assert res.status_code == 200
        assert '<meta name="robots" content="noindex">' in res.text

    @pytest.mark.parametrize('path, location', [
        ('/kalender-dividen/2026', '/kalender-dividen'),
        ('/kalender-dividen/2026/12', '/kalender-dividen/2026/desember'),
        ('/kalender-dividen/2026/Desember?utm_source=ig', '/kalender-dividen/2026/desember?utm_source=ig'),
    ])
    def test_redirects_to_canonical(self, client, path, location):
        res = client.get(path, follow_redirects=False)
        assert res.status_code == 301
        assert res.headers['location'] == location

    @pytest.mark.parametrize('path', ['/kalender-dividen/2019', '/kalender-dividen/abcd', '/kalender-dividen/2026/dec'])
    def test_unknown_period_is_404_noindex(self, client, path):
        res = client.get(path)
        assert res.status_code == 404
        assert 'noindex' in res.text

    def test_past_year_page(self, client):
        res = client.get('/kalender-dividen/2025')
        assert res.status_code == 200
        assert 'Kalender Dividen Saham 2025' in res.text

    def test_redis_failure_returns_503(self, client):
        with patch.object(sc, '_redis_get', side_effect=ConnectionError):
            assert client.get('/kalender-dividen').status_code == 503

    def test_sitemap_lists_hub_years_and_months_with_dividends(self, client):
        res = client.get('/sitemap_calendar.xml')
        assert res.status_code == 200
        assert '<loc>https://panendividen.com/kalender-dividen</loc>' in res.text
        assert '/kalender-dividen/2026/desember</loc>' in res.text
        assert '/kalender-dividen/2027</loc>' in res.text
        assert '/kalender-dividen/2026</loc>' not in res.text  # the hub stands in for this year
        assert '/kalender-dividen/2026/januari</loc>' not in res.text

    def test_robots_lists_calendar_sitemap(self, client):
        assert 'sitemap_calendar.xml' in client.get('/robots.txt').text

    def test_interactive_calendar_gets_canonical_link(self, client):
        res = client.get('/calendar?view=monthly&year=2025&month=12')
        assert res.headers['link'] == '<https://panendividen.com/kalender-dividen/2026/desember>; rel="canonical"'

    def test_sp500_calendar_has_no_canonical_link(self, client):
        assert 'link' not in client.get('/calendar?list=sp500').headers
