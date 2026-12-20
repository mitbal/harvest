"""
tests/test_seo.py
Server-rendered stock pages (harvest/seo.py) and their routes in server.py.

Redis and the dividend/profile downloads are patched, so this runs offline.
"""
from datetime import date
from unittest.mock import patch

import pandas as pd
import pytest
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from harvest import seo
import server


TABLE = pd.DataFrame(
    {
        'price': [6325, 2660, 150, 500],
        'lastDiv': [336.0, 222.08, 0.0, 0.0],
        'yield': [5.31, 8.35, 0.0, 0.0],
        'sector': ['Financial Services', 'Communication Services', 'Financial Services', 'Financial Services'],
        'industry': ['Banks - Regional', 'Telecom Services', 'Banks - Regional', 'Banks - Regional'],
        'mktCap': [7.7e14, 2.6e14, 1e12, 2e12],
        'numDividendYear': [22.0, 22.0, 2.0, 0.0],
        'avgFlatAnnualDivIncrease': [13.2, 5.0, 0.0, 0.0],
        'revenueGrowth': [7.5, 3.0, 1.0, 1.0],
        'netIncomeGrowth': [11.9, 2.0, 1.0, 1.0],
        'is_syariah': [False, True, float('nan'), False],
    },
    index=pd.Index(['BBCA.JK', 'TLKM.JK', 'PURI.JK', 'DPUM.JK'], name='symbol'),
)

DIVIDENDS = pd.DataFrame({
    'date': ['2026-03-30', '2025-12-03', '2025-03-21', '2024-11-21'],
    'adjDividend': [281.0, 55.0, 250.0, 50.0],
    'payment_date': ['2026-04-08', '2025-12-22', '2025-04-11', '2024-12-11'],
    'fiscal_year': [2025, 2025, 2024, 2024],
    'dividend_type': ['final', 'interim', 'final', 'interim'],
})


# Kept before fake_data patches it, so the cache behaviour can be tested.
_load_company_profile = seo.load_company_profile

@pytest.fixture(autouse=True)
def fake_data():
    with patch.object(seo, 'load_score_table', return_value=(TABLE, None)), \
         patch.object(seo, 'load_dividend_history', return_value=DIVIDENDS), \
         patch.object(seo, 'load_company_profile', return_value={'companyName': 'PT Bank Central Asia Tbk', 'description': 'A bank.'}):
        yield


@pytest.fixture
def client():
    async def streamlit_stub(request):
        return PlainTextResponse('streamlit shell')

    app = Starlette(
        routes=[
            Route('/robots.txt', server.robots_txt),
            Route('/sitemap.xml', server.sitemap_xml),
            Route('/sitemap_pages.xml', server.sitemap_pages_xml),
            Route('/sitemap_stocks.xml', server.sitemap_stocks_xml),
            Route('/stock_picker/{ticker}', server.stock_page),
            Route('/stock_picker', streamlit_stub),
            Route('/simulator', streamlit_stub),
            Route('/visit/page', server.visit_beacon, methods=['POST']),
            Route('/visit/stock_page', server.visit_beacon, methods=['POST']),
        ],
        middleware=[Middleware(server.AppCanonicalMiddleware)],
    )
    return TestClient(app)


class TestHelpers:

    @pytest.mark.parametrize('raw, expected', [('bbca', 'BBCA.JK'), ('BBCA.JK', 'BBCA.JK'), ('bbca.jk', 'BBCA.JK')])
    def test_slug_to_symbol(self, raw, expected):
        assert seo.slug_to_symbol(raw) == expected

    def test_ticker_slug(self):
        assert seo.ticker_slug('BBCA.JK') == 'bbca'

    def test_formatting_uses_indonesian_separators(self):
        assert seo.fmt_idr(6325) == 'Rp6.325'
        assert seo.fmt_dividend(227.5) == 'Rp227,50'
        assert seo.fmt_dividend(110.99999999) == 'Rp111'
        assert seo.fmt_pct(5.3122) == '5,31%'
        assert seo.fmt_market_cap(7.7e14) == 'Rp770,00 triliun'
        assert seo.fmt_idr(float('nan')) == '-'


class TestStockPage:

    def test_title_names_the_year_only_while_the_latest_dividend_is_recent(self):
        with patch.object(seo, '_today', return_value=pd.Timestamp('2026-11-29')):
            assert seo.build_stock_context('BBCA.JK')['title'].startswith('Dividen BBCA 2026: Rp336 per Saham')
        with patch.object(seo, '_today', return_value=pd.Timestamp('2029-01-05')):
            assert seo.build_stock_context('BBCA.JK')['title'].startswith('Dividen BBCA: Rp336 per Saham')

    def test_faq_answers_yield_schedule_and_yearly_total(self):
        with patch.object(seo, '_today', return_value=pd.Timestamp('2026-11-29')):
            context = seo.build_stock_context('BBCA.JK')
            html = seo.render_stock_page('BBCA.JK')
        questions = [q for q, _ in context['faq']]
        assert questions == ['Berapa dividen yield BBCA?', 'Kapan jadwal dividen BBCA?', 'Berapa total dividen BBCA tahun 2025?']
        assert 'Dividen terakhir BBCA sebesar Rp281 per saham dengan ex-date 30-03-2026' in context['faq'][1][1]
        assert context['meta_description'].startswith('Berapa dividen BBCA?')
        assert '"@type": "FAQPage"' in html
        assert 'Riwayat Dividen BBCA 2 tahun terakhir' in html
        assert 'href="/kalender-dividen"' in html

    def test_page_has_unique_seo_metadata_and_content(self):
        html = seo.render_stock_page('BBCA.JK')
        assert 'Dividen BBCA' in html.split('<title>')[1].split('</title>')[0]
        assert 'Rp336 per Saham, Yield 5,31% | Panen Dividen</title>' in html
        assert '<link rel="canonical" href="https://panendividen.com/stock_picker/bbca">' in html
        assert 'Rp336 per saham' in html
        assert '<td>2025</td><td class="num">Rp336</td>' in html
        assert 'href="/stock_picker?stock=BBCA.JK"' in html
        assert '"@type": "BreadcrumbList"' in html

    def test_peers_link_to_other_dividend_payers_in_sector(self):
        context = seo.build_stock_context('BBCA.JK')
        assert [p['ticker'] for p in context['peers']] == ['PURI']

    def test_lapsed_payer_summary(self):
        context = seo.build_stock_context('PURI.JK')
        assert 'tidak membagikan dividen untuk tahun fiskal terakhir' in context['summary']
        assert 'Yield' not in context['title']
        assert ('Saham syariah', 'Tidak') in context['stats']

    def test_unknown_ticker_returns_none(self):
        assert seo.render_stock_page('ZZZZ.JK') is None

    def test_sitemap_lists_only_dividend_payers(self):
        xml = seo.render_stock_sitemap()
        assert '<loc>https://panendividen.com/stock_picker/bbca</loc>' in xml
        assert 'puri' in xml
        assert 'dpum' not in xml


class TestRoutes:

    def test_stock_page_ok(self, client):
        response = client.get('/stock_picker/bbca')
        assert response.status_code == 200
        assert 'Dividen Saham BBCA' in response.text

    @pytest.mark.parametrize('path', ['/stock_picker/BBCA', '/stock_picker/bbca.jk'])
    def test_non_canonical_ticker_redirects(self, client, path):
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 301
        assert response.headers['location'] == '/stock_picker/bbca'

    def test_redirect_keeps_utm_parameters(self, client):
        response = client.get('/stock_picker/BBCA?utm_source=instagram&utm_campaign=sept', follow_redirects=False)
        assert response.headers['location'] == '/stock_picker/bbca?utm_source=instagram&utm_campaign=sept'

    @pytest.mark.parametrize('path', ['/stock_picker/zzzz', '/stock_picker/%3Cb%3E'])
    def test_unknown_ticker_is_404_noindex(self, client, path):
        response = client.get(path)
        assert response.status_code == 404
        assert 'noindex' in response.text
        assert '<b>' not in response.text

    def test_data_failure_returns_503(self, client):
        with patch.object(seo, 'render_stock_page', side_effect=ConnectionError):
            response = client.get('/stock_picker/bbca')
        assert response.status_code == 503

    def test_robots_lists_stock_sitemap(self, client):
        assert 'sitemap_stocks.xml' in client.get('/robots.txt').text

    def test_interactive_url_gets_canonical_link_header(self, client):
        response = client.get('/stock_picker?stock=BBCA.JK')
        assert response.text == 'streamlit shell'
        assert response.headers['link'] == '<https://panendividen.com/stock_picker/bbca>; rel="canonical"'

    def test_app_link_with_market_id_gets_canonical_link_header(self, client):
        # The screener and calendar build their own links with market=ID
        response = client.get('/stock_picker?market=ID&stock=BBCA.JK')
        assert response.headers['link'] == '<https://panendividen.com/stock_picker/bbca>; rel="canonical"'

    @pytest.mark.parametrize('query', ['?stock=AAPL&market=US', '?stock=D05.SI'])
    def test_no_canonical_header_without_idx_stock(self, client, query):
        assert 'link' not in client.get(f'/stock_picker{query}').headers

    def test_bare_screener_points_at_the_list_page(self, client):
        assert client.get('/stock_picker').headers['link'] == '<https://panendividen.com/saham-dividen>; rel="canonical"'

    def test_dividend_growth_is_a_percent_of_the_dividend(self):
        # avgFlatAnnualDivIncrease is rupiah: Rp13,2 a year on a Rp336 dividend is 3,9%, not 13,2%
        stats = dict(seo.build_stock_context('BBCA.JK')['stats'])
        assert stats['Rata-rata kenaikan dividen per tahun'] == '3,9%'
        assert dict(seo.build_stock_context('PURI.JK')['stats'])['Rata-rata kenaikan dividen per tahun'] == '-'

    def test_dividend_growth_prefers_the_scored_dividend(self):
        row = {'avgFlatAnnualDivIncrease': 10.0, 'scoreDiv': 200.0, 'lastDiv': 500.0}
        assert seo.dividend_growth_pct(row) == 5.0
        assert seo.dividend_growth_pct({**row, 'scoreDiv': float('nan')}) == 2.0

    def test_breadcrumb_goes_through_the_lists_and_the_sector(self):
        context = seo.build_stock_context('BBCA.JK')
        assert context['crumbs'] == [
            ('Panen Dividen', '/'), ('Saham Dividen', '/saham-dividen'),
            ('Keuangan & Perbankan', '/saham-dividen/sektor/keuangan'), ('BBCA', '/stock_picker/bbca'),
        ]
        html = seo.render_stock_page('BBCA.JK')
        assert '<a href="/saham-dividen/sektor/keuangan">Keuangan &amp; Perbankan</a>' in html
        assert '"item": "https://panendividen.com/saham-dividen/sektor/keuangan"' in context['json_ld']


class TestVisitLog:

    # Chrome 153 was stable here; current_chrome_major estimates 155.
    TODAY = date(2026, 10, 31)

    @pytest.mark.parametrize('ua', [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/153.0.0.0 Safari/537.36',
        'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Mobile Safari/537.36',
        'Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.6 Mobile/15E148 Safari/604.1',
        # Browsers and WebViews that ship an older Chromium on purpose.
        'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/28.0 Chrome/130.0.0.0 Mobile Safari/537.36',
        'Mozilla/5.0 (Linux; Android 10; K; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/130.0.0.0 Mobile Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0',
    ])
    def test_browser_is_not_a_bot(self, ua):
        assert not server.is_probable_bot(ua, today=self.TODAY)

    @pytest.mark.parametrize('ua', [
        'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Mobile Safari/537.36',
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    ])
    def test_stale_chrome_is_a_bot(self, ua):
        assert server.is_probable_bot(ua, today=self.TODAY)

    @pytest.mark.parametrize('ua', [
        '',
        'Mozilla/5.0 (compatible; Googlebot/2.0; +http://www.google.com/bot.html)',
        'Mozilla/5.0 (compatible; AhrefsBot/7.0; +http://ahrefs.com/robot/)',
        'Mozilla/5.0 (Linux; Android 5.0) AppleWebKit/537.36 (KHTML, like Gecko) Mobile Safari/537.36 (compatible; Bytespider; spider-feedback@bytedance.com)',
        'facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)',
        'WhatsApp/2.23.20.0',
        'Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)',
        'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/120.0.0.0 Safari/537.36',
        'python-requests/2.32.3',
        'curl/8.7.1',
    ])
    def test_crawlers_and_scripts_are_bots(self, ua):
        assert server.is_probable_bot(ua, today=self.TODAY)

    BROWSER = {'user-agent': f'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/{server.current_chrome_major() - 2}.0.0.0 Mobile Safari/537.36'}

    def test_serving_the_page_does_not_log(self, client):
        with patch.object(server.visit_logger, 'info') as log:
            response = client.get('/stock_picker/bbca', headers=self.BROWSER)
        assert response.status_code == 200
        assert "sendBeacon('/visit/page'" in response.text
        log.assert_not_called()

    def test_beacon_from_browser_is_logged(self, client):
        with patch.object(server.visit_logger, 'info') as log:
            response = client.post('/visit/stock_page', content='/stock_picker/bbca?utm_source=ig&utm_campaign=sept', headers=self.BROWSER)
        assert response.status_code == 204
        log.assert_called_once_with(
            f"VISIT | page=stock_page/BBCA.JK | utm_source=ig | utm_campaign=sept | ua={self.BROWSER['user-agent']}")

    def test_beacon_from_bot_is_not_logged(self, client):
        with patch.object(server.visit_logger, 'info') as log:
            response = client.post('/visit/stock_page', content='/stock_picker/bbca', headers={'user-agent': 'Googlebot/2.1'})
        assert response.status_code == 204
        log.assert_not_called()

    @pytest.mark.parametrize('body', ['', '/', '/porto', '/stock_picker/', '/stock_picker/bb%0Aca', '/stock_picker/' + 'a' * 50])
    def test_beacon_ignores_other_paths(self, client, body):
        with patch.object(server.visit_logger, 'info') as log:
            client.post('/visit/stock_page', content=body, headers=self.BROWSER)
        log.assert_not_called()

    def test_beacon_query_cannot_inject_log_lines(self, client):
        with patch.object(server.visit_logger, 'info') as log:
            client.post('/visit/stock_page', content='/stock_picker/bbca?x=1%0AVISIT | page=fake', headers=self.BROWSER)
        assert '\n' not in log.call_args.args[0]

    def test_robots_keeps_crawlers_off_the_beacon(self, client):
        assert 'Disallow: /visit/' in client.get('/robots.txt').text

    def test_old_beacon_path_still_logs(self, client):
        # Stock pages cached before the beacon moved keep posting to /visit/stock_page
        with patch.object(server.visit_logger, 'info') as log:
            client.post('/visit/stock_page', content='/stock_picker/bbca', headers=self.BROWSER)
        log.assert_called_once_with(f"VISIT | page=stock_page/BBCA.JK | ua={self.BROWSER['user-agent']}")

    def test_calendar_page_view_is_logged_with_its_path(self, client):
        with patch.object(server.visit_logger, 'info') as log:
            client.post('/visit/page', content='/kalender-dividen/2026/desember?utm_source=reddit', headers=self.BROWSER)
        log.assert_called_once_with(
            f"VISIT | page=static/kalender-dividen/2026/desember | utm_source=reddit | ua={self.BROWSER['user-agent']}")

    @pytest.mark.parametrize('path, page', [
        ('/stock_picker/bbca', 'stock_page/BBCA.JK'),
        ('/stock_picker/BBCA', 'stock_page/BBCA.JK'),
        ('/kalender-dividen', 'static/kalender-dividen'),
        ('/kalender-dividen/2027', 'static/kalender-dividen/2027'),
        ('/kalender-dividen/2026/desember', 'static/kalender-dividen/2026/desember'),
        ('/kalender-dividen/2026/<script>', None),
        ('/kalender-dividen/26', None),
        ('/kalender-dividen/', None),
        ('/saham-dividen', 'static/saham-dividen'),
        ('/saham-dividen/syariah', 'static/saham-dividen/syariah'),
        ('/saham-dividen/sektor/konsumer-non-primer', 'static/saham-dividen/sektor/konsumer-non-primer'),
        ('/saham-dividen/<b>', None),
        ('/simulator', None),
    ])
    def test_beacon_page(self, path, page):
        assert server.beacon_page(path) == page

    def test_not_found_page_sends_no_beacon(self, client):
        assert 'sendBeacon' not in client.get('/stock_picker/zzzz').text


class TestSiteStructure:

    def test_sitemap_index_lists_every_child_sitemap(self, client):
        xml = client.get('/sitemap.xml').text
        assert '<sitemapindex' in xml
        for name in ('sitemap_pages.xml', 'sitemap_stocks.xml', 'sitemap_calendar.xml'):
            assert f'<loc>https://panendividen.com/{name}</loc>' in xml

    def test_pages_sitemap_lists_home_and_tools_without_a_static_page(self, client):
        xml = client.get('/sitemap_pages.xml').text
        assert '<loc>https://panendividen.com</loc>' in xml
        assert '<loc>https://panendividen.com/simulator</loc>' in xml
        assert '<loc>https://panendividen.com/saham-dividen</loc>' in xml
        assert '<loc>https://panendividen.com/saham-dividen/syariah</loc>' in xml
        assert '<loc>https://panendividen.com/saham-dividen/sektor/keuangan</loc>' in xml
        assert '/stock_picker</loc>' not in xml
        # The calendar's app URL points at /kalender-dividen, which sitemap_calendar.xml already lists
        assert '/calendar</loc>' not in xml
        assert '/kalender-dividen</loc>' not in xml

    def test_tool_with_a_static_page_is_listed_by_it(self):
        pages = [{'app': '/simulator', 'static': '/simulasi-dividen', 'label': 'Simulasi Dividen'}]
        with patch.object(seo, 'APP_PAGES', pages):
            xml = seo.render_pages_sitemap()
        assert '<loc>https://panendividen.com/simulasi-dividen</loc>' in xml
        assert '/simulator</loc>' not in xml

    def test_robots_lists_the_pages_sitemap(self, client):
        assert 'Sitemap: https://panendividen.com/sitemap_pages.xml' in client.get('/robots.txt').text

    def test_site_links_go_to_static_pages_when_they_exist(self):
        links = seo.site_links()
        assert [link['label'] for link in links['nav']] == ['Screener Saham Dividen', 'Kalender Dividen']
        urls = {link['label']: link['url'] for link in links['tools']}
        assert urls['Kalender Dividen'] == '/kalender-dividen'
        assert urls['Simulasi Dividen'] == '/simulator'
        assert len(links['tools']) == len(seo.APP_PAGES)

    def test_footer_links_every_tool(self, client):
        html = client.get('/stock_picker/bbca').text
        footer = html.split('<footer>')[1]
        for page in seo.APP_PAGES:
            assert f'href="{seo.page_url(page)}"' in footer

    def test_header_marks_the_current_section(self, client):
        header = client.get('/stock_picker/bbca').text.split('<header class="masthead">')[1].split('</header>')[0]
        assert '<a href="/saham-dividen" aria-current="page">Screener Saham Dividen</a>' in header
        assert '<a href="/kalender-dividen">Kalender Dividen</a>' in header

    def test_app_without_a_rule_gets_no_canonical_header(self, client):
        assert 'link' not in client.get('/simulator').headers

    def test_middleware_follows_its_rules(self):
        async def stub(request):
            return PlainTextResponse('shell')

        rules = {'/simulator': lambda params: f'https://panendividen.com/simulasi-dividen?sim={params.get("sim", "")}'}
        app = Starlette(routes=[Route('/simulator', stub)], middleware=[Middleware(server.AppCanonicalMiddleware, rules=rules)])
        response = TestClient(app).get('/simulator?sim=stock')
        assert response.headers['link'] == '<https://panendividen.com/simulasi-dividen?sim=stock>; rel="canonical"'


class TestCacheFailures:

    def test_failed_profile_is_retried_after_failure_ttl(self):
        cache = seo._TTLCache(60 * 60 * 24)
        profile = pd.DataFrame({'companyName': ['PT Bank Central Asia Tbk']},
                               index=pd.Index(['BBCA.JK'], name='symbol'))
        clock = [1000.0]

        with patch.object(seo, '_profile_cache', cache), \
             patch.object(seo.time, 'monotonic', side_effect=lambda: clock[0]), \
             patch.object(seo.hd, 'get_company_profile',
                          side_effect=[RuntimeError('429 Too Many Requests'), profile]) as get:
            assert _load_company_profile('BBCA.JK') == {}
            clock[0] += 60
            assert _load_company_profile('BBCA.JK') == {}  # failure still cached briefly
            clock[0] += seo._FAILURE_TTL_SECONDS
            assert _load_company_profile('BBCA.JK') == {'companyName': 'PT Bank Central Asia Tbk'}

        assert get.call_count == 2

    def test_successful_value_keeps_full_ttl(self):
        cache = seo._TTLCache(100)
        clock = [0.0]
        loader_calls = []

        def loader():
            loader_calls.append(1)
            return 'value'

        with patch.object(seo.time, 'monotonic', side_effect=lambda: clock[0]):
            cache.get_or_set('k', loader)
            clock[0] = 99
            cache.get_or_set('k', loader)
            clock[0] = 101
            cache.get_or_set('k', loader)

        assert len(loader_calls) == 2
