"""ASGI entry point: Streamlit app plus crawlable SEO routes on the same port.

Run with ``streamlit run server.py`` (Streamlit detects the ``st.App``).
"""
import re
import logging
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit

import streamlit as st
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from harvest import seo, seo_calendar, seo_screener, share, webhooks
from harvest.utils import setup_logging


logger = logging.getLogger('seo')
visit_logger = setup_logging('tracking')
STATIC_DIR = Path(__file__).resolve().parent / 'static'

# Pages the edge/browser may cache briefly; data only changes daily.
_CACHE_HEADERS = {'Cache-Control': 'public, max-age=600'}

# Crawlers, link-preview fetchers, AI agents and scripted clients; these pages draw far more of them than people.
_BOT_UA = re.compile(
    r'bot|crawl|spider|slurp|scrap|fetch|preview|headless|lighthouse|inspectiontool|externalhit|externalagent'
    r'|whatsapp|chatgpt|anthropic|python|curl|wget|httpx|go-http|okhttp|java/|axios|node|libwww|uptime|monitor',
    re.IGNORECASE,
)


# A plain Chrome UA, with nothing between "Gecko)" and "Chrome/" or after "Safari/", so Samsung Internet, Edge, Opera
# and in-app WebViews, whose Chromium can lag by design, don't match.
_PLAIN_CHROME_UA = re.compile(r'\(KHTML, like Gecko\) Chrome/(\d+)\.[\d.]+ (?:Mobile )?Safari/537\.36$')

# Chrome auto-updates every four weeks, so one this many versions behind is almost always a scraper pinned to an old build.
_STALE_CHROME_VERSIONS = 8


def current_chrome_major(today=None):
    """Estimate of the stable Chrome major version: 140 shipped on 2025-09-02, then one release every four weeks."""
    return 140 + ((today or date.today()) - date(2025, 9, 2)).days // 28


def is_probable_bot(user_agent, today=None):
    """Whether a request looks automated; an empty user agent counts, since browsers always send one."""
    if not user_agent or _BOT_UA.search(user_agent):
        return True
    chrome = _PLAIN_CHROME_UA.search(user_agent)
    return bool(chrome) and int(chrome.group(1)) < current_chrome_major(today) - _STALE_CHROME_VERSIONS


async def robots_txt(request):
    return FileResponse(STATIC_DIR / 'robots.txt', media_type='text/plain', headers=_CACHE_HEADERS)


# Search engines fetch the site icon from the domain itself; Streamlit's own /favicon.png is its default logo.
_ICON_FILES = {
    '/favicon.ico': ('favicon.ico', 'image/x-icon'),
    '/favicon-48.png': ('favicon-48.png', 'image/png'),
    '/favicon-512.png': ('favicon-512.png', 'image/png'),
    '/apple-touch-icon.png': ('apple-touch-icon.png', 'image/png'),
}


async def site_icon(request):
    name, media_type = _ICON_FILES[request.url.path]
    return FileResponse(STATIC_DIR / name, media_type=media_type, headers={'Cache-Control': 'public, max-age=86400'})


async def sitemap_xml(request):
    """The sitemap index: one child sitemap per kind of page (seo.SITEMAPS)."""
    return Response(seo.render_sitemap_index(), media_type='application/xml', headers=_CACHE_HEADERS)


async def sitemap_pages_xml(request):
    body = seo.render_pages_sitemap(extra_paths=seo_screener.sitemap_paths())
    return Response(body, media_type='application/xml', headers=_CACHE_HEADERS)


async def sitemap_stocks_xml(request):
    try:
        body = await run_in_threadpool(seo.render_stock_sitemap)
    except Exception:
        logger.exception('failed to build stock sitemap')
        return Response(status_code=503, headers={'Retry-After': '300'})
    return Response(body, media_type='application/xml', headers=_CACHE_HEADERS)


async def stock_page(request):
    slug = request.path_params['ticker']
    if not slug.replace('.', '').isalnum() or not slug.isascii():
        return HTMLResponse(seo.render_not_found(slug), status_code=404)
    symbol = seo.slug_to_symbol(slug)
    canonical_slug = seo.ticker_slug(symbol)
    if slug != canonical_slug:
        # Keep the query string so UTM parameters survive the redirect.
        query = f'?{request.url.query}' if request.url.query else ''
        return RedirectResponse(f'/stock_picker/{canonical_slug}{query}', status_code=301)

    try:
        html = await run_in_threadpool(seo.render_stock_page, symbol)
    except Exception:
        logger.exception('failed to render stock page for %s', symbol)
        # 503 tells crawlers to retry later instead of dropping the URL.
        return HTMLResponse('Layanan sedang sibuk, coba lagi nanti.', status_code=503, headers={'Retry-After': '300'})

    if html is None:
        return HTMLResponse(seo.render_not_found(slug), status_code=404)

    # The VISIT log comes from the page's beacon (visit_beacon), so HTML-only scrapers never reach it.
    return HTMLResponse(html, headers=_CACHE_HEADERS)


async def sitemap_calendar_xml(request):
    try:
        body = await run_in_threadpool(seo_calendar.render_sitemap)
    except Exception:
        logger.exception('failed to build calendar sitemap')
        return Response(status_code=503, headers={'Retry-After': '300'})
    return Response(body, media_type='application/xml', headers=_CACHE_HEADERS)


async def calendar_page(request):
    """/kalender-dividen, /kalender-dividen/<tahun> and /kalender-dividen/<tahun>/<bulan>."""
    year, month = request.path_params.get('year'), request.path_params.get('month')
    try:
        status, body = await run_in_threadpool(seo_calendar.resolve, year, month)
    except Exception:
        logger.exception('failed to render calendar page %s', request.url.path)
        return HTMLResponse('Layanan sedang sibuk, coba lagi nanti.', status_code=503, headers={'Retry-After': '300'})
    if status == 301:
        query = f'?{request.url.query}' if request.url.query else ''
        return RedirectResponse(f'{body}{query}', status_code=301)
    return HTMLResponse(body, status_code=status, headers=_CACHE_HEADERS if status == 200 else None)


async def screener_page(request):
    """/saham-dividen, /saham-dividen/<daftar> and /saham-dividen/sektor/<sektor>."""
    list_raw = request.path_params.get('list')
    sector_raw = request.path_params.get('sector')
    if sector_raw is not None:
        list_raw = 'sektor'
    try:
        status, body = await run_in_threadpool(seo_screener.resolve, list_raw, sector_raw)
    except Exception:
        logger.exception('failed to render screener list %s', request.url.path)
        return HTMLResponse('Layanan sedang sibuk, coba lagi nanti.', status_code=503, headers={'Retry-After': '300'})
    if status == 301:
        query = f'?{request.url.query}' if request.url.query else ''
        return RedirectResponse(f'{body}{query}', status_code=301)
    return HTMLResponse(body, status_code=status, headers=_CACHE_HEADERS if status == 200 else None)


# Static pages whose views the beacon logs: path pattern -> the ``page=`` value of the VISIT log line.
# Stock pages keep the ``stock_page/BBCA.JK`` shape that older logs use; other pages log their own path.
# Each new static page adds its pattern here.
_BEACON_PAGES = [
    (re.compile(r'/stock_picker/([A-Za-z0-9]{1,12})'), lambda m: f'stock_page/{seo.slug_to_symbol(m.group(1))}'),
    (re.compile(r'/kalender-dividen(?:/\d{4}(?:/[a-z]{3,9})?)?'), lambda m: f'static{m.group(0)}'),
    (re.compile(r'/saham-dividen(?:/[a-z-]{3,20}(?:/[a-z-]{3,25})?)?'), lambda m: f'static{m.group(0)}'),
]


def beacon_page(path):
    """The ``page=`` value for a static page path, or None when the path isn't a page we log."""
    for pattern, page in _BEACON_PAGES:
        match = pattern.fullmatch(path)
        if match:
            return page(match)
    return None


async def visit_beacon(request):
    """Log a static page view, posted by the page's script once it runs in a browser.

    The body is the page's own path and query, e.g. ``/stock_picker/bbca?utm_source=ig``.
    Anyone can post here, so the input is checked against ``_BEACON_PAGES`` and re-encoded before it
    reaches the log.
    """
    user_agent = request.headers.get('user-agent', '')
    body = (await request.body())[:1024].decode('utf-8', 'replace')
    url = urlsplit(body)
    page = beacon_page(url.path)
    if page is None or is_probable_bot(user_agent):
        return Response(status_code=204)

    # Same shape as main.py's VISIT log; no session here, so log the user agent to tell crawlers apart.
    log_msg = f'VISIT | page={page}'
    query = urlencode(parse_qsl(url.query))
    if query:
        log_msg += f' | {query.replace("&", " | ")}'
    log_msg += f' | ua={user_agent}'
    visit_logger.info(log_msg)
    return Response(status_code=204)


async def calendar_share_png(request):
    """The Full Year calendar image for a share id, e.g. /share/calendar/jkse-2025.png."""
    share_id = request.path_params['share_id']
    if share.parse_share_id(share_id) is None:
        return Response('Not found', status_code=404, media_type='text/plain')
    try:
        png = await run_in_threadpool(share.calendar_share_png, share_id)
    except Exception:
        logger.exception('failed to render calendar share image %s', share_id)
        return Response(status_code=503, headers={'Retry-After': '300'})
    if png is None:
        return Response('Not found', status_code=404, media_type='text/plain')
    return Response(png, media_type='image/png', headers=_CACHE_HEADERS)


async def calendar_share_page(request):
    """Link-preview page for a shared calendar: Open Graph tags for unfurlers, a redirect for people."""
    calendar_share = share.parse_share_id(request.path_params['share_id'])
    if calendar_share is None:
        return HTMLResponse('Not found', status_code=404)

    # Unfurlers fetch the image next, so render it now: a year with no data gets a 404 instead of a
    # preview with a broken image, and the image is cached by the time they ask. People are sent on
    # to the live calendar right away, so they don't wait for the render.
    if is_probable_bot(request.headers.get('user-agent', '')):
        try:
            png = await run_in_threadpool(share.calendar_share_png, calendar_share.share_id)
        except Exception:
            logger.exception('failed to render calendar share image %s', calendar_share.share_id)
            return HTMLResponse('Layanan sedang sibuk, coba lagi nanti.', status_code=503, headers={'Retry-After': '300'})
        if png is None:
            return HTMLResponse('Not found', status_code=404)

    return HTMLResponse(share.render_share_page(calendar_share), headers=_CACHE_HEADERS)


# The .png route comes first: {share_id} alone would also match 'jkse-2025.png'
SHARE_ROUTES = [
    Route('/share/calendar/{share_id}.png', calendar_share_png),
    Route('/share/calendar/{share_id}', calendar_share_page),
]


def _stock_canonical(params):
    """``/stock_picker?stock=BBCA.JK`` -> ``/stock_picker/bbca``; the bare screener -> its list page.

    The interactive URL serves the same generic HTML shell for every stock, so without this Google may
    index it as a thin duplicate. Non-IDX stocks get no header. Without ``stock=``, the screener points at
    ``/saham-dividen`` (or the Syariah or BUMN list it is filtered to), per seo_screener.app_canonical.
    """
    stock = params.get('stock', '').strip()
    market = params.get('market', 'JKSE').upper()
    if not stock:
        return seo_screener.app_canonical(params)
    if market in ('JKSE', 'IDX', 'ID') and ('.' not in stock or stock.upper().endswith('.JK')):
        return seo.stock_page_url(seo.slug_to_symbol(stock))
    return None


# App path -> function of its query params (first value of each) returning the crawlable page that stands in
# for it, or None to send no header. Each static page in docs/seo-static-pages-plan.md adds a rule here and
# sets ``static`` on its row of seo.APP_PAGES.
CANONICAL_RULES = {
    '/stock_picker': _stock_canonical,
    # The interactive JKSE calendar (``/calendar?view=monthly&year=2025&month=6``) -> ``/kalender-dividen/...``
    seo_calendar.APP_PATH: seo_calendar.app_canonical,
}


class AppCanonicalMiddleware:
    """Add a ``Link: rel="canonical"`` header to Streamlit pages that have a crawlable stand-in.

    The Streamlit shell has no content for crawlers, so its search signals go to the static page instead.
    Rules come from ``CANONICAL_RULES``.
    """

    def __init__(self, app, rules=None):
        self.app = app
        self.rules = CANONICAL_RULES if rules is None else rules

    async def __call__(self, scope, receive, send):
        rule = self.rules.get(scope['path'].rstrip('/')) if scope['type'] == 'http' else None
        if rule is None:
            return await self.app(scope, receive, send)

        params = {k: v[0] for k, v in parse_qs(scope.get('query_string', b'').decode('latin-1')).items()}
        canonical = rule(params)
        if canonical is None:
            return await self.app(scope, receive, send)
        link = f'<{canonical}>; rel="canonical"'.encode()

        async def send_with_link(message):
            if message['type'] == 'http.response.start':
                message['headers'] = [*message.get('headers', []), (b'link', link)]
            await send(message)

        return await self.app(scope, receive, send_with_link)


app = st.App(
    'main.py',
    routes=[
        Route('/robots.txt', robots_txt),
        *(Route(path, site_icon) for path in _ICON_FILES),
        Route('/sitemap.xml', sitemap_xml),
        Route('/sitemap_pages.xml', sitemap_pages_xml),
        Route('/sitemap_stocks.xml', sitemap_stocks_xml),
        # Old static sitemap URL, possibly already submitted to Search Console.
        Route('/sitemap_full.xml', sitemap_stocks_xml),
        Route('/stock_picker/{ticker}', stock_page),
        Route('/sitemap_calendar.xml', sitemap_calendar_xml),
        Route('/kalender-dividen', calendar_page),
        Route('/kalender-dividen/{year}', calendar_page),
        Route('/kalender-dividen/{year}/{month}', calendar_page),
        Route('/saham-dividen', screener_page),
        Route('/saham-dividen/sektor/{sector}', screener_page),
        Route('/saham-dividen/{list}', screener_page),
        Route('/visit/page', visit_beacon, methods=['POST']),
        # Stock pages cached before the beacon moved to /visit/page still post here.
        Route('/visit/stock_page', visit_beacon, methods=['POST']),
        *SHARE_ROUTES,
        Route('/webhooks/bmc', webhooks.bmc_webhook, methods=['POST']),
        Route('/webhooks/trakteer', webhooks.trakteer_webhook, methods=['POST']),
        Route('/webhooks/telegram', webhooks.telegram_webhook, methods=['POST']),
    ],
    middleware=[Middleware(AppCanonicalMiddleware)],
)
