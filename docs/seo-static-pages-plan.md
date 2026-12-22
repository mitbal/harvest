# Static SEO pages for every tool

Status: phases 1 and 2 built (19–20 Dec 2026), see the progress log. Written 19 Dec 2026.

## Why

Every Streamlit route (`/simulator`, `/market_watch`, `/stock_comparison`, `/best_timing`, …) serves
the same HTML shell. `prep_index_html.py` gives that shell a single title, description and
`og:` tags, so Google sees one empty page with one title at a dozen URLs. The only routes with
their own crawlable content are the two we built in 2026:

| Route | Module | What it targets |
|---|---|---|
| `/stock_picker/<ticker>` | `harvest/seo.py` | "dividen bbri 2026", "kapan dividen bbca" |
| `/kalender-dividen[/<tahun>[/<bulan>]]` | `harvest/seo_calendar.py` | "kalender dividen", "jadwal dividen maret" |

Google organic was 831 sessions in 2026 at 65% engagement, up from 339 (`docs/posting-strategy-2027.md`),
and most of the gain came from those two. This plan gives every other tool the same treatment.

## Rules every new page follows

These are the rules the stock and calendar pages already follow. Keep them.

1. **Real data in the HTML, not a landing page.** Each page answers its search on its own: a
   table, numbers, a dated summary sentence. A page that only says "open the app" is thin
   content and won't rank.
2. **Indonesian copy, keyword URL.** Slugs in Indonesian (`/saham-dividen`, `/simulasi-dividen`),
   like `/kalender-dividen`. Titles lead with the search phrase and the year where it applies.
3. **One CTA to the interactive tool**, with the state carried over in query params
   (`/stock_comparison?stocks=BBRI.JK,BBCA.JK`).
4. **The Streamlit route points at the static page** with a `Link: rel="canonical"` header, from a
   rule in `server.CANONICAL_RULES` (read by `AppCanonicalMiddleware`).
5. **No Streamlit import.** Each module reads the same Redis frames the app reads, caches with
   `seo._TTLCache`, and is called through `run_in_threadpool`. `resolve()` returns
   `(status, body)` like `seo_calendar.resolve`: 200, 301 to the canonical slug, 404, and 503
   with `Retry-After` when Redis fails.
6. **Cheap to render.** The web service is capped at 1.25 GB. No price downloads and no
   backtests in the request path. Only precomputed Redis tables, the dividend history loader
   that stock pages already use, or pipeline output.
7. **Supporter content stays locked.** The static page never shows anything the app hides
   behind `require_premium`: today's Value Play candidates, Swing or Dividend Play setups,
   open trades. Settled results and the free BBRI example are fine. They are public in the app
   too.
8. **Structured data:** `BreadcrumbList` everywhere, `FAQPage` where there are real questions,
   `ItemList` on list pages, `WebApplication` on calculator and tool pages.
9. **Not investment advice.** The footer line in `templates/base.html` stays on every page.
   Comparison and strategy pages state facts ("yield BBRI lebih tinggi") and give no verdicts
   ("BBRI lebih baik").

## The pages

Ordered by priority. Search demand and how cheap the data is decide the order (see "Order of work").

### 1. Screener → `/saham-dividen` (list pages)

App: `/stock_picker` (Ranking Screener). Data: `div_score_jkse`, already loaded by
`seo.load_score_table()`. No new pipeline work.

The stock pages cover single-stock searches. What's missing is the list searches, which are
some of the biggest in this niche: "saham dividen tertinggi 2027", "saham dividen syariah",
"saham BUMN dividen besar", "saham dividen sektor perbankan".

| URL | Title (pattern) | Rows |
|---|---|---|
| `/saham-dividen` | Daftar Saham Dividen Terbaik 2027: Ranking 50 Teratas \| Panen Dividen | Top 50 by DScore (same rank as the app) |
| `/saham-dividen/yield-tertinggi` | 30 Saham Dividend Yield Tertinggi 2027 | Top 30 by yield among stocks with ≥3 dividend years, so one-off payouts don't top the list |
| `/saham-dividen/syariah` | Saham Dividen Syariah Terbaik 2027 | `is_syariah == True`, **reranked** within the list |
| `/saham-dividen/bumn` | Saham BUMN Pembagi Dividen 2027 | `state_owned in ('BUMN', 'Anak BUMN')`, **reranked** within the list |
| `/saham-dividen/konsisten` | Saham yang Rutin Bagi Dividen 10 Tahun Berturut-turut | `numDividendYear >= 10`, sorted by `avgFlatAnnualDivIncrease` |
| `/saham-dividen/sektor/<sektor>` | Saham Dividen Sektor Perbankan & Keuangan 2027 | One per FMP sector, full-list rank kept |

Reranking follows the app (memory: Syariah and BUMN rerank, other filters keep the full-list rank).
Keep it the same here, so a stock shows the same rank on the static page and in the app.

Sector slugs map the 11 FMP sectors to Indonesian. Keep the mapping in one dict, for example
`Financial Services → keuangan`, `Basic Materials → bahan-baku`, `Consumer Defensive → konsumer-primer`,
`Consumer Cyclical → konsumer-non-primer`, `Energy → energi`, `Industrials → industri`,
`Real Estate → properti`, `Communication Services → telekomunikasi`, `Utilities → utilitas`,
`Healthcare → kesehatan`, `Technology → teknologi`.

Each page has:
- an H1 and a summary sentence with today's numbers ("42 saham syariah membagikan dividen;
  rata-rata yield 4,8%; tertinggi ADRO 12,1%")
- the table: rank, ticker linking to `/stock_picker/<ticker>`, company, price, yield, last
  dividend, dividend years, DScore, 1-year total return
- a "Cara kami menghitung ranking" panel, which reuses the screener's DScore explanation (the
  "New Dividend Ranking Formula" post had the best click-through on Reddit)
- FAQ with real numbers: "Saham syariah apa yang dividennya paling besar?", "Berapa yield
  rata-rata saham BUMN?"
- links to the sibling lists and to the calendar hub
- CTA: `/stock_picker?syariah=1` and `?ownership=bumn`. The screener reads neither param today
  (the Syariah and Ownership controls aren't bound to the URL), so add them in this phase. Done: the
  Ownership control gained a "BUMN (+Anak)" option, and both controls read and write these params

Also:
- change the stock page breadcrumb "Ranking Screener" from `/stock_picker` to `/saham-dividen`,
  and add its sector page as the middle crumb
- add the canonical header `/stock_picker` (no `stock=`) → `/saham-dividen`

Module: `harvest/seo_screener.py`. Template: `screener_list.html`, one template for all variants.

### 2. Comparison → `/bandingkan/<a>-vs-<b>`

App: `/stock_comparison?stocks=…`. Data: `div_score_jkse`, plus `seo.load_dividend_history`
for the two stocks.

Targets "bbri vs bbca", "bbri atau bmri dividen", "tlkm vs isat". People search for pairs and
nobody serves them with data.

- **Canonical order:** alphabetical, so `/bandingkan/bbri-vs-bbca` 301s to
  `/bandingkan/bbca-vs-bbri`. Any valid pair renders. The sitemap lists only a curated set.
- **Which pairs go in the sitemap:** the top 8 dividend payers by market cap in each sector,
  all pairs within the sector (28 a sector, about 300 in all), plus a hand-kept list of
  cross-sector pairs people already ask about (BBRI-TLKM, ASII-UNTR). Pairs outside the
  sitemap still render, but get `noindex` unless both stocks pay dividends.
- **Content:**
  - a side-by-side stats table (the stock page's stat rows, in two columns)
  - a dividends-per-year table for the last 10 years, with both columns
  - three or four generated fact lines: higher yield, longer streak, faster dividend growth,
    bigger market cap
  - links to both stock pages
- **Hub** `/bandingkan`: popular pairs grouped by sector.
- On each stock page, add "Bandingkan dengan" links to its top 4 sector peers' pair pages.

Module: `harvest/seo_comparison.py`.

**Bound the cache first.** `_TTLCache` never evicts, and comparison pages will reach more
stocks' dividend histories than stock pages do. Give it a max size (LRU) before shipping this
page.

### 3. Simulator → `/simulasi-dividen`

App: `/simulator?sim=fixed|stock|portfolio`. Data: none for the calculator. `total_return_10y`
and `return_10y` from `div_score_jkse` for the stock tables.

Targets "kalkulator dividen", "simulasi investasi saham 10 tahun", "bunga majemuk saham",
"jika investasi 10 juta di bbca 10 tahun lalu".

- **`/simulasi-dividen`** (the hub):
  - a small vanilla JS compounding calculator in the page (initial amount, monthly top-up,
    yield, years, reinvest on or off), with no library. It works before Streamlit boots and
    Google indexes it as a tool.
  - a server-rendered table under it so the page has text: Rp100 juta at 4%, 6%, 8% and 10%
    yield after 5, 10, 20 and 30 years, with and without reinvestment.
  - FAQ: "Berapa modal untuk dapat dividen Rp5 juta per bulan?" (computed from the median
    yield of the top 50), "Apa itu reinvestasi dividen?"
- **`/simulasi-dividen/hasil-10-tahun`**: "Hasil Investasi Rp10 Juta di Saham Dividen 10 Tahun
  Lalu". A table of the top 50 payers sorted by `total_return_10y`: value today of Rp10 juta,
  price-only versus with dividends.
- **On stock pages**, not as new URLs: a "Jika investasi Rp10 juta 10 tahun lalu" stat and FAQ
  entry, with a CTA to `/simulator?sim=stock&stock=BBRI.JK`. A separate page per stock would
  compete with the stock page for the same search.

Module: `harvest/seo_simulator.py`. The JS lives inline in `simulator_hub.html`.

### 4. Dividend Play → `/strategi-dividen`

App: `/dividend_play` (supporter). Data: the published shortlist-wide setup and the track
record outcomes (both already in Redis or Supabase for the track record page), plus the free
BBRI evidence.

Targets "strategi cum date", "beli sebelum cum date jual setelah", "dividend hunting", "kapan
jual saham setelah dapat dividen". These searches peak in March and April, when the banks'
ex-dates land.

- **`/strategi-dividen`**:
  - an explainer of the run-up into the cum date and the ex-date drop, in plain Indonesian
  - the BBRI worked example from the free evidence: past ex-dates, buy and sell days, average
    result
  - published setup statistics in aggregate (how many windows, average holdout return after
    costs, hit rate), with no stock names for upcoming windows
  - settled track record results for Dividend Play
  - CTA to the app and to the supporter page
- Link it from every calendar month page ("Strategi beli sebelum cum date →"). The calendar
  pages bring the traffic for these searches.

Module: `harvest/seo_strategy.py`. It also serves pages 6 and 7.

### 5. Track record → `/rekam-jejak`

App: the trading hub (`/my_trades`, and the track record view, whose settled results are open
to everyone). Data: `harvest.track_record`, the same loader the page uses.

There's little search demand for this page. It matters for trust: Reddit and Stockbit readers
who check whether the signals work, and Google's E-E-A-T signals for a finance site.

- **`/rekam-jejak`**: one section per tool (Dividend Play, Swing, Value Play) with closed
  trades, win rate, average return after costs, and a growth chart drawn as inline SVG. Every
  closed trade appears in a table, losers included, which is the page's selling point.
- Open trades: count only, with "khusus supporter" for the details, the same rule as the app.
- Canonical for `/my_trades` without a session → `/rekam-jejak`. Check how the hub behaves for
  logged-out visitors first, so the canonical doesn't point a logged-in tool page somewhere else.

### 6. Value Play → `/saham-undervalued`

App: `/backtester` (supporter). Data: published backtest summary numbers, settled Value Play
trades, the free BBRI evidence.

Targets "saham dividen undervalued", "saham murah dividen tinggi", "cara mencari saham
undervalued".

The page explains the method (valuation discount versus the stock's own median P/E and P/B or
P/S, the margin and 200-day filters, the growth checks), shows the BBRI example and the
settled trades, and states how many stocks pass today, without naming them. CTA to supporter
signup.

There is one option that adds real data without leaking anything: a public table of how far
each top-50 dividend stock trades from its own 5-year median P/E. That is valuation context,
not the Value Play signal. **[Decide]** whether this is too close to the paid list.

### 7. Swing Play → `/swing-trading-saham`

App: `/day_trading` (supporter). Data: as for Value Play.

Targets "strategi swing trading saham", "swing trading saham indonesia". This is a competitive
search with many blogs. Make it a method page with real numbers: the walk-forward results,
the BBRI example, settled trades. Lowest priority of the trading three, since dividend
searchers are this site's audience.

### 8. Dividend Timing → `/waktu-beli-saham-dividen`

App: `/best_timing`. Data: **blocked on `docs/best-timing-precompute-plan.md`**, which stores
per-stock monthly seasonality and dividend events in Redis. Today the numbers exist only after
a visitor runs the cold calculation.

Targets "kapan waktu terbaik beli saham dividen", "berapa lama harga pulih setelah ex date",
"bulan terbaik beli saham bbri".

- **`/waktu-beli-saham-dividen`**: market-wide median days before ex-date to buy, the share of
  ex-date drops recovered within 30, 90 and 365 days, the best and worst months, and a table
  by sector.
- **On stock pages**, not as new URLs: "Waktu beli terbaik sebelum ex-date: median 14 hari
  bursa" and "Harga pulih setelah ex-date: median 23 hari", with matching FAQ entries.
- **Sector rows** go on the `/saham-dividen/sektor/<sektor>` pages, not on new URLs.

### 9. Heatmap → `/pergerakan-saham`

App: `/market_watch`. Data: `div_score_jkse` (`return_7d`, `return_1m`, `return_1y`, `changes`).

"saham naik hari ini" is dominated by IDX, Stockbit and news sites, and heatmaps and daily
recaps drew about 0 clicks on Reddit. Keep this to one page refreshed daily, with no per-date
archive, which would create thousands of thin pages.

- **`/pergerakan-saham`**: sector performance table (1D, 1W, 1M, 1Y), top 10 gainers and losers
  among dividend payers, and dividend stocks with the biggest one-month drop (yield now higher).
  The last list ties the page back to the site's niche.
- Skip the indices and FX views. "kurs rupiah hari ini" can't be won.

### 10. Portfolio → `/aplikasi-portofolio-saham`

App: `/porto_overview`. The data is private per user, so there is nothing public to show.

Targets "aplikasi portofolio saham gratis", "cara mencatat dividen saham".

This one is a product page: what the tracker does, the existing screenshots
(`static/home/portfolio_table.webp`), how to enter positions, and an FAQ. Add one real-data
element: an example portfolio of the top-10 DScore stocks, Rp10 juta each, with its yield and
projected yearly dividend computed from today's table. Lowest priority. Write it when a quiet
week comes.

### Not in scope

- **Home (`/`)**: Streamlit owns the root. Serving different HTML to bots there would be
  cloaking. Better meta in `prep_index_html.py` and links to every hub in the home page's
  footer are enough. With the new pages, Google gets better entry points than the home page
  anyway.
- **S&P 500 versions**: the audience and search language are Indonesian. Revisit after the
  JKSE pages show traffic.

## Shared work (do first)

Done 19 Dec 2026, see the progress log. Adding a page now takes these steps:

- set `static` on its row of `seo.APP_PAGES` (and `nav: True` for a hub), which updates the header,
  footer and `sitemap_pages.xml`
- add its rule to `server.CANONICAL_RULES`
- add its path pattern to `server._BEACON_PAGES`
- give a new kind of page with many URLs its own child sitemap in `seo.SITEMAPS`

1. **`templates/base.html`**: a header nav to the hubs (Saham Dividen, Kalender, Bandingkan,
   Simulasi, Strategi), and a footer with links to every hub and sibling list. Internal links
   are how Google finds and weighs the new pages.
2. **A single canonical middleware.** Replace `StockCanonicalMiddleware` and
   `CalendarCanonicalMiddleware` with one `AppCanonicalMiddleware` driven by a table of
   `app path → function(query params) → canonical URL or None`. Each new page adds one row.
3. **Sitemap index.** Turn `/sitemap.xml` into a `<sitemapindex>` pointing at
   `sitemap_stocks.xml`, `sitemap_calendar.xml`, and a new `sitemap_pages.xml` (hubs, lists,
   sectors, curated comparison pairs). Drop the Streamlit app URLs from it once each has a
   static page, since they declare another URL as canonical. Resubmit in Search Console.
4. **Visit beacon for every static page.** `visit_beacon` accepts only `/stock_picker/<slug>`.
   Generalize it to a whitelist of static prefixes and log `page=static/<path>`, so GA and the
   VISIT logs both cover the new pages.
5. **Reuse the restyled base.** `templates/base.html` already carries the revamped app look
   (Manrope, cards, metric tiles, `.tk` ticker badges, chips, tables), and bar charts come from
   `seo.bar_chart()` with the `_bars.html` macro. Add a line chart to the same helper when the
   growth curves need one. Inline SVG adds no JS and no image requests, and Google reads the
   numbers from the table next to it.
6. **Tests**, in the style of `tests/test_seo.py` and `tests/test_seo_calendar.py`: slug
   canonicalisation and 301s, 404 on junk, 503 on Redis failure, the rerank rule, no supporter
   fields in trading pages (assert on rendered HTML), and the sitemap contents.

## Order of work

Indexing takes weeks, and dividend searches peak in March and April 2027 (banks' AGMs and
ex-dates). Pages for dividend searches should be live by the end of January.

| Phase | Pages | Effort | Why now |
|---|---|---|---|
| 1 | Shared work | S | Everything else plugs into it |
| 2 | `/saham-dividen` and its lists | M | Biggest search demand, data already loaded |
| 3 | `/strategi-dividen` + links from calendar months | M | March–April cum-date searches |
| 4 | `/simulasi-dividen` + stock-page section | M | Evergreen searches, no data work |
| 5 | `/bandingkan` pairs | M | About 300 pages from one template; needs the cache bound |
| 6 | `/rekam-jejak` | S | Trust; reuses the track record loader |
| 7 | `/waktu-beli-saham-dividen` | M | After the precompute plan ships |
| 8 | `/saham-undervalued`, `/swing-trading-saham` | S each | Method pages, smaller audience |
| 9 | `/pergerakan-saham`, `/aplikasi-portofolio-saham` | S each | Low search value |

## How to measure

- Search Console, per URL prefix (`/saham-dividen`, `/bandingkan`, …): impressions, clicks,
  average position. Check 4 and 8 weeks after each phase ships.
- GA landing pages for organic sessions, and the share of static-page visits that click the
  CTA into the app (add a `cta_click` GA event to the CTA link).
- Target for 2027: organic sessions from 831 to 3,000 or more, at the same engagement rate.

## Open questions

- **[Decide]** Value Play: is the public "discount to own median P/E" table too close to the
  paid candidate list?
- **[Decide]** Comparison pairs: are 8 stocks per sector right, or should we start with 5
  (10 pairs per sector, about 110 in all) and grow once they're indexed?
- **[Decide]** `/my_trades` shows a login prompt to logged-out visitors and the journal to
  logged-in ones, at the same URL. Pointing its canonical at `/rekam-jejak` is defensible
  (Google only ever sees the logged-out shell), but Google may ignore a canonical between pages
  this different. The alternative is no canonical, plus a link from the hub to `/rekam-jejak`.

## Progress log

- **19 Dec 2026, shared work (phase 1).**
  - `seo.APP_PAGES` lists every tool with its static page (`None` until built). The base
    template's header nav and the footer's "Alat Panen Dividen" list come from it, through the
    Jinja global `site`.
  - `server.AppCanonicalMiddleware` replaces the stock and calendar middlewares. Its rules are
    in `server.CANONICAL_RULES`.
  - `/sitemap.xml` is now a sitemap index of `sitemap_pages.xml`, `sitemap_stocks.xml` and
    `sitemap_calendar.xml`. The new `sitemap_pages.xml` lists the home page and each tool by its
    static page, or by its app URL until that page exists. `static/sitemap.xml` is deleted, and
    robots.txt lists the new sitemap.
  - The visit beacon moved to `base.html` and posts to `/visit/page`, so calendar pages are
    counted too (`page=static/kalender-dividen/...`). Stock pages keep the `stock_page/BBCA.JK`
    shape. Not-found pages send no beacon. `/visit/stock_page` stays for pages cached before the
    move.
  - The inline SVG chart helper (`seo.bar_chart`, `_bars.html`) was already done with the
    restyle.
  - Tests are in `tests/test_seo.py` (`TestSiteStructure`, new `TestVisitLog` cases), and the
    calendar fixture now uses the merged middleware. Not run yet.
  - Left open: resubmit `/sitemap.xml` in Search Console after deploy.
- **20 Dec 2026, screener lists (phase 2).**
  - The DScore formula moved from `apps/screener/stock_picker.py` to `harvest/dscore.py`
    (`score_table`, `filter_ownership`), so the static lists and the screener rank with the same code.
    The screener's cached wrapper now calls it.
  - `harvest/seo_screener.py` and `templates/screener_list.html` serve `/saham-dividen`, the four lists
    and the 11 sector pages. Routes, the `/stock_picker` canonical rule (bare → hub, `?syariah=1` and
    `?ownership=bumn` → their lists) and the beacon pattern are in `server.py`. `sitemap_pages.xml`
    lists every list and sector page, and `/stock_picker` left it.
  - Company names come from one batched FMP profile call per page (`seo.load_company_names`), cached
    with the stock pages' profiles. A failed call shows the tickers alone.
  - Titles say next year from December on (`seo_screener.list_year`), so they read 2027 now.
  - Changes from the design:
    - **Konsisten:** `avgFlatAnnualDivIncrease` is rupiah per year, not a percent, so the list sorts
      by it divided by the scored dividend. The title says "10 tahun atau lebih", because
      `numDividendYear` counts paying years, not consecutive ones.
    - **Summary and FAQ:** they give the median yield beside the mean, because a few very high
      yields pull the mean up.
  - Stock pages: the breadcrumb goes Panen Dividen › Saham Dividen › sector › ticker, and the sector
    peers link to their sector page.
    Their "Rata-rata kenaikan dividen per tahun" stat showed the rupiah increase as a percent (BBCA read
    13,2% for Rp13 a year on Rp336). It now uses `seo.dividend_growth_pct`, the same number as the
    Konsisten list. `_calendar_crumbs.html` was renamed `_crumbs.html`.
  - `/stock_picker?market=ID&stock=…` now gets the stock page canonical too. The screener and the
    calendar build their links with `market=ID`, and the rule accepted only `JKSE` and `IDX`.
  - Tests: `tests/test_seo_screener.py`, plus updates in `tests/test_seo.py` and
    `tests/apps/test_stock_picker.py`. Not run yet.
- **22 Dec 2026, dividend tax atlas (not in the original plan).**
  - `/pajak-dividen` ports the "Dividend tax atlas" artifact to the static page style, in Indonesian:
    `harvest/seo_tax.py`, `templates/dividend_tax.html`, and the rates in `data/dividend_tax.json`
    (updated by hand about once a year, together with `seo_tax.DATA_YEAR`).
  - It has no Streamlit tool behind it, so it is in the new `seo.GUIDE_PAGES`, which feeds the footer and
    `sitemap_pages.xml`. It is not in the header nav.
  - The map loads D3, TopoJSON and the country shapes from public CDNs, pinned by hash. The rankings and
    the table work without them.
  - Tests: `tests/test_seo_tax.py`. Not run yet.
