import uuid
import logging

import streamlit as st

from harvest import analytics
from harvest.premium import has_access
from harvest.utils import setup_logging


st.set_page_config(
    layout='wide',
    page_title='Panen Dividen',
    page_icon='static/favicon-512.png',
)


# Suppress noisy asyncio/tornado logs from Railway/Docker disconnections
logging.getLogger('asyncio').setLevel(logging.CRITICAL)
logging.getLogger('tornado.access').setLevel(logging.CRITICAL)
logging.getLogger('tornado.application').setLevel(logging.CRITICAL)
logging.getLogger('tornado.general').setLevel(logging.CRITICAL)
# Suppress bot-scanner noise (e.g. requests for system/js/core.js)
logging.getLogger('streamlit.web.server.media_file_handler').setLevel(logging.CRITICAL)
# Suppress benign "Session with id ... is already connected! Reconnecting" warnings on client reconnects
logging.getLogger('streamlit.runtime.websocket_session_manager').setLevel(logging.ERROR)


page_home = st.Page('home.py', title='Home', icon=':material/home:')
page_screener = st.Page('apps/screener/stock_picker.py', title='Screener', icon=':material/filter_list:')
page_calendar = st.Page('apps/calendar/calendar.py', title='Calendar', icon=':material/calendar_month:')
page_porto = st.Page('apps/porto/porto_overview.py', title='Portfolio', icon=':material/account_balance_wallet:')
page_simulator = st.Page('apps/simulator/simulator.py', title='Simulator', icon=':material/calculate:')

page_market_watch = st.Page('apps/screener/market_watch.py', title='Heatmap', icon=':material/grid_view:')
page_comparison = st.Page('apps/screener/stock_comparison.py', title='Comparison', icon=':material/balance:')
page_best_timing = st.Page('apps/calendar/best_timing.py', title='Timing', icon=':material/track_changes:',
                           url_path='best_timing')

# page_market_animation = st.Page('apps/screener/market_watch_animation.py', title='Market Animation', icon='📽️')
# page_history = st.Page('apps/history/history_overview.py', title='Historical Breakdown', icon='🧭')
# page_assistant = st.Page('apps/assistant/assistant.py', title='Financial Assistant', icon='🧑‍🏫')
# page_article = st.Page('apps/article/article.py', title='Analysis Article', icon='📰')
# Supporter-only trading pages show a lock instead of their icon to everyone else.

_lock = (lambda icon: icon) if has_access() else (lambda icon: ':material/lock:')
page_my_trades = st.Page('apps/trading/my_trades.py', title='My Trades', icon=':material/menu_book:')
page_backtester = st.Page('apps/trading/backtester.py', title='Value Play', icon=_lock(':material/trending_up:'))
page_swing_trading = st.Page('apps/trading/swing_trading.py', title='Swing Play', icon=_lock(':material/bolt:'),
                             url_path='day_trading')
page_dividend_play = st.Page('apps/trading/dividend_play.py', title='Dividend Play', icon=_lock(':material/phishing:'))

# Links that leave the app sit at the bottom of the menu and open in a new tab.
# Blog clicks are attributed on the blog side via UTM params; donation clicks are
# tracked by the GA listener in prep_index_html.py, which watches every link.
page_blog = st.Page('https://blog.panendividen.com?utm_source=pd_web&utm_medium=sidebar',
                    title='Blog', icon=':material/auto_stories:')
page_reddit = st.Page('https://reddit.com/r/panendividen', title='Reddit', icon=':material/forum:')
page_trakteer = st.Page('https://trakteer.id/mitbal', title='Trakteer', icon=':material/favorite:')
page_bmc = st.Page('https://buymeacoffee.com/mitbal', title='Buy me a coffee', icon=':material/coffee:')
# The trading hub: open to everyone, the journal inside it is for supporters.
# page_track_record = st.Page('apps/trading/track_record.py', title='Track Record', icon='🧾')


pages = st.navigation(
    {
        # An empty header puts Home at the top without a section label.
        '': [page_home],
        'Dividend': [page_screener,
                 page_calendar,
                 page_best_timing,
                #  page_market_watch,
                #  page_market_animation,
                #  page_comparison,
                 page_porto,
                 page_simulator,
                 ],
        'Market':
            [
                page_market_watch,
                page_comparison,
            ],
        'Trading': [
                page_my_trades,
                page_backtester,
                page_swing_trading,
                page_dividend_play,
                # page_track_record,
        ],
        'Community': [
                page_blog,
                page_reddit,
                page_trakteer,
                page_bmc,
        ],
    },
    # Pages with their own sidebar controls would otherwise fold the menu behind "View more".
    expanded=True,
)

# Redirect to portfolio only right after a fresh OAuth login.
# We detect this by checking the HTTP Referer header: after completing
# OAuth, the browser referrer will be from the OAuth provider domain
# (e.g. accounts.google.com). Direct opens / bookmarks have no referrer.
if st.user.is_logged_in and 'has_redirected_after_login' not in st.session_state:
    st.session_state['has_redirected_after_login'] = True
    # GA key event when the Google token was issued moments ago; queued now, sent by the next flush
    if analytics.is_fresh_login(st.user.get('iat')):
        analytics.track('login', method='google')
    if pages.title == 'Home':
        try:
            referrer = st.context.headers.get('Referer', '')
        except Exception:
            referrer = ''
        # Known OAuth / identity provider domains
        _OAUTH_DOMAINS = [
            'accounts.google.com',
            'github.com',
            'login.microsoftonline.com',
            'auth0.com',
            'okta.com',
        ]
        is_fresh_oauth_login = any(domain in referrer for domain in _OAUTH_DOMAINS)
        if is_fresh_oauth_login:
            st.switch_page(page_porto)


# --- URL Parameter Tracking ---
# Runs on every page navigation; URL params captured once per session
if 'tracked_url_params' not in st.session_state:
    st.session_state['tracked_url_params'] = set()

if 'visitor_id' not in st.session_state:
    st.session_state['visitor_id'] = str(uuid.uuid4())

# Capture any new url parameters present in this request
for param, value in st.query_params.items():
    if param not in st.session_state:
        st.session_state[param] = value
        st.session_state['tracked_url_params'].add(param)

if 'visited_pages' not in st.session_state:
    st.session_state['visited_pages'] = set()

if pages.title not in st.session_state['visited_pages']:
    _logger = setup_logging('tracking')
    
    # Build a string of all tracked URL parameters
    logged_params = [f"{p}={st.session_state[p]}" for p in st.session_state['tracked_url_params']]
    params_str = " | ".join(logged_params)
    
    log_msg = f"VISIT | visitor={st.session_state['visitor_id']} | page={pages.title}"
    if params_str:
        log_msg += f" | {params_str}"
        
    _logger.info(log_msg)
    st.session_state['visited_pages'].add(pages.title)
# --- End URL Parameter Tracking ---


st.html("""
<style>
    /* Apply primary color to all page titles (st.title → h1) */
    h1 {
        color: #064E3B !important;
    }

    /* GA event runner: no layout */
    [class*="st-key-hv-ga-"] { display: none !important; }

    /* ---- Sidebar menu: light panel, small caps section labels, mint pill on the open page ----
       Sized so all sixteen links fit on a 768px-tall laptop screen without scrolling the sidebar:
       a shorter header above the menu, 32px rows and tighter section gaps. */
    [data-testid="stSidebarHeader"] { height: 2.75rem !important; margin-bottom: 0 !important; }
    [data-testid="stSidebarNavItems"] { padding-top: 0.25rem; }
    [data-testid="stNavSectionHeader"] {
        margin-top: 0.7rem !important;
        margin-bottom: 0.15rem !important;
        font-size: 0.75rem !important;
        font-weight: 800 !important;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #5C6D66 !important;
    }
    [data-testid="stNavSectionHeader"] * { font-weight: 800 !important; color: #5C6D66 !important; }
    [data-testid="stSidebarNavLink"] {
        min-height: 2rem;
        margin-top: 0 !important;
        margin-bottom: 0 !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
        border-radius: 12px !important;
        gap: 0.85rem !important;
    }
    [data-testid="stSidebarNavLink"] span {
        font-size: 1.05rem !important;
        line-height: 2rem !important;
        font-weight: 500 !important;
        color: #10251D !important;
    }
    [data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { color: #3C5148 !important; font-size: 1.3rem !important; }
    [data-testid="stSidebarNavLink"]:hover { background-color: #F1F5F3 !important; }
    [data-testid="stSidebarNavLink"][aria-current="page"] { background-color: #E3F1EB !important; }
    [data-testid="stSidebarNavLink"][aria-current="page"] span,
    [data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] {
        color: #064E3B !important;
        font-weight: 700 !important;
    }
    /* Supporter tools in amber, like the wheat accent on the home page */
    [data-testid="stSidebarNavLink"][href*="/backtester"] span,
    [data-testid="stSidebarNavLink"][href*="/day_trading"] span,
    [data-testid="stSidebarNavLink"][href*="/dividend_play"] span,
    [data-testid="stSidebarNavLink"][href*="/backtester"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarNavLink"][href*="/day_trading"] [data-testid="stIconMaterial"],
    [data-testid="stSidebarNavLink"][href*="/dividend_play"] [data-testid="stIconMaterial"] {
        color: #8A4207 !important;
    }
    /* Segmented controls: a soft track with the chosen option as a raised white button, like
       the market switch in the table mockup. Streamlit 1.61 draws them as react-aria toggle
       buttons, marked with data-variant and data-selected / data-hovered / data-focus-visible. */
    [data-testid="stButtonGroup"] div:has(> button[data-variant="segmented_control"]) {
        background-color: #E2E9E5;
        border-radius: 11px;
        padding: 3px;
        gap: 2px;
    }
    button[data-variant="segmented_control"] {
        border: 0 !important;
        border-radius: 8px !important;
        margin: 0 !important;
        min-height: 2rem;
        background-color: transparent !important;
        color: #3C5148 !important;
        font-weight: 700 !important;
        box-shadow: none !important;
    }
    button[data-variant="segmented_control"] * { color: inherit !important; font-weight: inherit !important; }
    button[data-variant="segmented_control"][data-hovered]:not([data-selected]):not([data-disabled]) {
        background-color: rgba(255, 255, 255, 0.55) !important;
        color: #10251D !important;
    }
    button[data-variant="segmented_control"][data-selected]:not([data-disabled]) {
        background-color: #FFFFFF !important;
        color: #073F2E !important;
        box-shadow: 0 1px 2px rgba(16, 37, 29, 0.12) !important;
    }
    button[data-variant="segmented_control"][data-focus-visible] {
        outline: 2px solid #073F2E !important;
        outline-offset: 1px;
    }
    button[data-variant="segmented_control"][data-disabled] { opacity: 0.5; }

    /* Pills keep their chip shape: mint when chosen, like the sidebar's open page */
    button[data-variant="pills"][data-selected]:not([data-disabled]) {
        background-color: #E3F1EB !important;
        border-color: #9FD3BA !important;
        color: #064E3B !important;
    }
    button[data-variant="pills"][data-selected] * { color: inherit !important; font-weight: 700 !important; }
    button[data-variant="pills"][data-hovered]:not([data-selected]):not([data-disabled]) {
        border-color: #073F2E !important;
        color: #073F2E !important;
    }

    /* Screener: the bordered box holding the controls and the table becomes one white card.
       Streamlit marks a container's border with a generated class only, so the box is found as
       the innermost block around the table, whose wrapper carries its key as a class. */
    [data-testid="stVerticalBlock"]:has([class*="st-key-screener_table_"]):not(:has([data-testid="stVerticalBlock"] [class*="st-key-screener_table_"])) {
        background-color: #FFFFFF;
        border-color: #DBE3DF !important;
        border-radius: 16px !important;
    }

    /* Stock detail: the summary header, the research section and each score card are white cards */
    .st-key-stock-header,
    .st-key-research-body,
    [class*="st-key-score-card-"] {
        background-color: #FFFFFF;
        border: 1px solid #DBE3DF;
        border-radius: 16px;
        padding: 18px 20px;
    }
    @media (max-width: 640px) {
        .st-key-stock-header,
        .st-key-research-body,
        [class*="st-key-score-card-"] { padding: 14px; }
    }

    /* Number tiles everywhere: outlined white tiles (pages scope their own variants, e.g. the
       screener's research card), small uppercase labels like the table headers, heavy values */
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DBE3DF;
        border-radius: 14px;
        padding: 12px 16px;
    }
    [data-testid="stMetricLabel"] p {
        font-size: 11.5px !important;
        font-weight: 800 !important;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #5C6D66 !important;
    }
    [data-testid="stMetricValue"] {
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #10251D;
    }
    [data-testid="stMetricDelta"] { font-weight: 700; }

    /* Every page's cards look like the screener's: white, a thin border, 16px corners.
       page_ui.card() keys them pdx-card-*; pages that do not call page_ui.inject_styles() get it here. */
    [class*="st-key-pdx-card-"] {
        background-color: #FFFFFF;
        border: 1px solid #DBE3DF;
        border-radius: 16px;
        padding: 18px 20px;
        min-width: 0;
    }
    @media (max-width: 640px) { [class*="st-key-pdx-card-"] { padding: 14px; } }

    /* Expanders are white cards too, so the tables and charts inside them sit on white */
    [data-testid="stExpander"] details {
        background-color: #FFFFFF;
        border-color: #DBE3DF !important;
        border-radius: 16px !important;
    }
    [data-testid="stExpander"] summary { border-radius: 16px; }
    [data-testid="stExpander"] summary p { font-weight: 700; color: #10251D; }

    /* Links that open a new tab get an arrow */
    [data-testid="stSidebarNavLink"][target="_blank"]::after {
        content: "↗";
        margin-left: auto;
        color: #5C6D66;
        font-size: 0.95rem;
    }
</style>
""")

# GA events queued in callbacks or before an st.rerun(), then the ones this page queued
analytics.flush()
pages.run()
analytics.flush()

with open('footer.html', 'r') as f:
    footer = f.read()
st.markdown(footer, unsafe_allow_html=True)
