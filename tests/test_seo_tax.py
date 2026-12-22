"""The dividend tax atlas (harvest/seo_tax.py), its data file and its route in server.py."""
import json
import re

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from harvest import seo, seo_tax
import server


@pytest.fixture
def client():
    return TestClient(Starlette(routes=[
        Route('/sitemap_pages.xml', server.sitemap_pages_xml),
        Route('/pajak-dividen', server.tax_page),
    ]))


class TestData:

    def test_countries_are_unique_and_complete(self):
        countries = seo_tax.load_countries()
        assert len({c['iso'] for c in countries}) == len({c['name'] for c in countries}) == len(countries)
        for country in countries:
            assert country['regions'], country['name']
            for key in ('corp', 'res', 'for'):
                assert country[key] is None or 0 <= country[key] <= 100, (country['name'], key)

    def test_combined_tax_applies_dividend_tax_to_what_is_left(self):
        country = {'corp': 22.0, 'res': 10, 'for': None}
        assert seo_tax.combined(country, 'res') == pytest.approx(29.8)
        assert seo_tax.combined(country, 'for') is None

    @pytest.mark.parametrize('value, text', [(29.8, '29,8%'), (10.0, '10%'), (0, '0%'), (None, '–')])
    def test_percent_format(self, value, text):
        assert seo_tax._pct(value) == text


class TestPage:

    def test_page_has_the_rates_in_its_html(self, client):
        response = client.get('/pajak-dividen')
        assert response.status_code == 200
        html = response.text
        assert '<link rel="canonical" href="https://panendividen.com/pajak-dividen">' in html
        table = html.split('<tbody>')[1].split('</tbody>')[0]
        assert table.count('<tr') == len(seo_tax.load_countries())
        home = table.split('<tr class="home">')[1].split('</tr>')[0]
        assert re.findall(r'<td class="num[^"]*">([^<]*)</td>', home) == ['22%', '10%', '20%', '29,8%', '37,6%']

    def test_embedded_json_parses(self, client):
        html = client.get('/pajak-dividen').text
        data = html.split('<script type="application/json" id="tax-data">')[1].split('</script>')[0]
        assert json.loads(data) == seo_tax.load_countries()
        ld = json.loads(html.split('<script type="application/ld+json">')[1].split('</script>')[0])
        assert [item['@type'] for item in ld['@graph']] == ['WebPage', 'BreadcrumbList', 'FAQPage']

    def test_page_is_in_the_sitemap_and_footer(self, client):
        assert '<loc>https://panendividen.com/pajak-dividen</loc>' in client.get('/sitemap_pages.xml').text
        footer = client.get('/pajak-dividen').text.split('<footer>')[1]
        assert '<a href="/pajak-dividen">Atlas Pajak Dividen</a>' in footer
        assert {'label': 'Atlas Pajak Dividen', 'url': '/pajak-dividen'} in seo.site_links()['guides']
