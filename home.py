import html
import json
from pathlib import Path
from urllib.parse import quote

import streamlit as st

from harvest.page_ui import FONT_IMPORT
from harvest.premium import BENEFITS, BMC_URL, TIERS, TRAKTEER_URL, WHY, current_email, is_premium


# Served by Streamlit static serving (static/home/), so the browser can cache them and the clips load only when
# their tab is open on screen. The two SVG illustrations and the wordmark come from the v2 redesign; the page clips
# (clip_*.mp4 with a WebP poster each) are recorded from the real pages by scripts/record_home_clips.js, which also
# writes their lengths to clips.json.
STATIC_HOME = 'app/static/home'
# Read from the app's working directory, the repository root, like the app's other data files
CLIPS_MANIFEST = Path('static/home/clips.json')


if 'porto_file' not in st.session_state:
    st.session_state['porto_file'] = 'EMPTY'
if 'history_file' not in st.session_state:
    st.session_state['history_file'] = 'EMPTY'


wordmark = f'{STATIC_HOME}/logo-wordmark.svg'
rice_fields = f'{STATIC_HOME}/rice-fields.svg'
golden_harvest = f'{STATIC_HOME}/golden-harvest.svg'


def esc(value) -> str:
    return html.escape('' if value is None else str(value), quote=True)


# Lucide icons (ISC licence), the set the v2 redesign uses, drawn inline so they take the text colour.
_ICON_PATHS = {
    'sprout': ['M14 9.536V7a4 4 0 0 1 4-4h1.5a.5.5 0 0 1 .5.5V5a4 4 0 0 1-4 4 4 4 0 0 0-4 4c0 2 1 3 1 5a5 5 0 0 1-1 3',
               'M4 9a5 5 0 0 1 8 4 5 5 0 0 1-8-4', 'M5 21h14'],
    'wheat': ['M2 22 16 8', 'M3.47 12.53 5 11l1.53 1.53a3.5 3.5 0 0 1 0 4.94L5 19l-1.53-1.53a3.5 3.5 0 0 1 0-4.94',
              'M7.47 8.53 9 7l1.53 1.53a3.5 3.5 0 0 1 0 4.94L9 15l-1.53-1.53a3.5 3.5 0 0 1 0-4.94',
              'M11.47 4.53 13 3l1.53 1.53a3.5 3.5 0 0 1 0 4.94L13 11l-1.53-1.53a3.5 3.5 0 0 1 0-4.94',
              'M20 2h2v2a4 4 0 0 1-4 4h-2V6a4 4 0 0 1 4-4',
              'M11.47 17.47 13 19l-1.53 1.53a3.5 3.5 0 0 1-4.94 0L5 19l1.53-1.53a3.5 3.5 0 0 1 4.94 0',
              'M15.47 13.47 17 15l-1.53 1.53a3.5 3.5 0 0 1-4.94 0L9 15l1.53-1.53a3.5 3.5 0 0 1 4.94 0',
              'M19.47 9.47 21 11l-1.53 1.53a3.5 3.5 0 0 1-4.94 0L13 11l1.53-1.53a3.5 3.5 0 0 1 4.94 0'],
    'chart': ['M12 16v5', 'M16 14.639V21', 'M20 10.656V21',
              'm22 3-8.646 8.646a.5.5 0 0 1-.708 0L9.354 8.354a.5.5 0 0 0-.707 0L2 15', 'M4 18.463V21', 'M8 14.656V21'],
    'arrow-right': ['M5 12h14', 'm12 5 7 7-7 7'],
    'arrow-down': ['M12 5v14', 'm19 12-7 7-7-7'],
    'arrow-up': ['m5 12 7-7 7 7', 'M12 19V5'],
    'arrow-up-right': ['M7 7h10v10', 'M7 17 17 7'],
    'check': ['M20 6 9 17l-5-5'],
    'x': ['M18 6 6 18', 'm6 6 12 12'],
}


# st.html's sanitizer removes inline <svg>, so each icon is a span masked by its SVG (a data URL in the
# stylesheet) and filled with the text colour.
def _icon_mask(name: str) -> str:
    paths = ''.join(f'<path d="{d}"/>' for d in _ICON_PATHS[name])
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" '
           f'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{paths}</svg>')
    return f'url("data:image/svg+xml,{quote(svg)}")'


ICON_STYLES = (
    '.pd-svg { display: inline-block; vertical-align: -0.15em; background-color: currentColor; '
    '-webkit-mask: var(--pd-ico) center / contain no-repeat; mask: var(--pd-ico) center / contain no-repeat; }\n'
    + ''.join(f'.pd-ico-{name} {{ --pd-ico: {_icon_mask(name)}; }}\n' for name in _ICON_PATHS)
)


def icon(name: str, label: str | None = None) -> str:
    a11y = f'role="img" aria-label="{esc(label)}"' if label else 'aria-hidden="true"'
    return f'<span class="pd-svg pd-ico-{name}" {a11y}></span>'


def _clip_lengths() -> dict:
    try:
        return {name: float(info['duration']) for name, info in json.loads(CLIPS_MANIFEST.read_text()).items()}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


CLIP_SECONDS = _clip_lengths()
DEFAULT_CLIP_SECONDS = 8.0


def clip(name: str, label: str, caption: str = '', sources=None, poster: str = '') -> str:
    """A muted page clip that loops while its tab is open on screen (see the script below), with a pause button.

    The poster is the clip's first frame, and stays as a still for visitors who ask for reduced motion.
    """
    sources = sources or [(f'{STATIC_HOME}/clip_{name}.mp4', 'video/mp4')]
    poster = poster or f'{STATIC_HOME}/clip_{name}.webp'
    source_tags = ''.join(f'<source src="{src}" type="{kind}">' for src, kind in sources)
    figcaption = f'<figcaption>{esc(caption)}</figcaption>' if caption else ''
    return (
        f'<figure class="pd-clip"><div class="pd-clip-frame">'
        f'<video muted loop playsinline preload="none" poster="{poster}" aria-label="{esc(label)}">{source_tags}</video>'
        f'<button class="pd-clip-toggle" type="button" hidden>Pause</button></div>{figcaption}</figure>'
    )


SUPPORTER_VIEW = 'Supporter view. Free visitors see the top pick.'

# (tab, title, (lead, points), page, clip name, preview markup). The points fill the card's text column
# beside the clip, which is much taller than one paragraph.
FEATURES = {
    'research': [
        ('Screener', 'Find consistent dividend payers.',
         ('Rank stocks by a Balanced, Income, Growth or Potential score.',
          ['Narrow the list with Syariah and ownership filters',
           'Open any stock for its dividends, financials and valuation',
           'Check its intrinsic value and buy timing']),
         'stock_picker', 'screener',
         clip('screener', 'The Screener ranking table, scrolled and hovered row by row')),
        ('Calendar', 'Plan around dividend dates.',
         ('See a full year of ex-dates at a glance, for JKSE or the S&P 500.',
          ['Zoom into a single month',
           'List each month\'s payers by yield',
           'Share the Full Year view as an image']),
         'calendar', 'calendar',
         clip('calendar', 'The Dividend Calendar switching between the full year, a single month and the month tables')),
        ('Portfolio', 'How close are you to your income goal?',
         ('See your dividend income and progress toward your target in one place.',
          ['Annual dividend income and yield on cost',
           'Your holdings by sector',
           'Saved to your account when you log in']),
         'porto_overview', 'portfolio',
         clip('portfolio', 'A sample portfolio loaded into Portfolio Analytics, then scrolled through its charts')),
        ('Simulator', 'See what reinvesting could change.',
         ('Project how your dividend income could grow, year by year.',
          ['Start from a fixed yield, a single stock or a whole portfolio',
           'Compare with and without reinvesting the dividends']),
         'simulator', 'simulator',
         clip('simulator', 'The Compounding Simulator growing a fixed-yield projection year by year')),
    ],
    'market': [
        ('Heatmap', 'See which sectors are moving.',
         ('Scan returns by sector, industry and market cap.',
          ['JKSE and the S&P 500',
           'World indices',
           'Currencies against the rupiah']),
         'market_watch', 'heatmap',
         clip('heatmap', 'The Market Heatmap, hovering over sectors and stocks')),
        ('Comparison', 'Look past the headline yield.',
         ('Compare up to five stocks over the same period.',
          ['Income, quality, growth and total return side by side',
           'Start from a preset group such as the big banks']),
         'stock_comparison', 'comparison',
         clip('comparison', 'Stock Comparison loading a preset group, then its scatter and history views')),
        ('Timing', 'Study the days around an ex-date.',
         ('Compare historical price patterns before and after dividends. A pattern is not a guaranteed entry '
          'point.',
          ['Seasonality across the year',
           'The days around each ex-date',
           'How long the price took to recover']),
         'best_timing', 'timing',
         clip('timing', 'Dividend Timing charts of seasonality and the days around the ex-date')),
    ],
    'trade': [
        ('Dividend Play', 'Check the entry window.',
         ('Buy a dividend payer on a dip ahead of its ex-date, then sell into the run-up.',
          ['Every past ex-date counts as one trade',
           'Free access includes the top entry window',
           'Free access also has the full evidence for BBRI']),
         'dividend_play', 'dividend_play',
         # The original walkthrough: Today's entry window cards, then one stock's evidence. It is not made by the
         # clip recorder, so its length (9.6s) was added to clips.json by hand.
         clip('dividend_play', 'Dividend Play walkthrough: the entry window cards for tonight, then the backtest '
              'evidence for one stock',
              'Supporter view. Free visitors see the top window and the evidence for BBRI.',
              sources=[(f'{STATIC_HOME}/dividend_play_demo.webm', 'video/webm'),
                       (f'{STATIC_HOME}/dividend_play_demo.mp4', 'video/mp4')],
              poster=f'{STATIC_HOME}/dividend_play_demo.webp')),
        ('Swing Play', 'Review next-session setups.',
         ('Short swings on liquid IDX stocks, confirmed at the close and bought in the next session.',
          ['Everyone sees the top plan',
           'Supporters see every plan and the evidence for any stock',
           'Supporters also get the research Lab']),
         'day_trading', 'swing',
         clip('swing', 'Swing Play\'s plans for the next session, scrolled', SUPPORTER_VIEW)),
        ('Value Play', 'Find growth at a discount.',
         ('Profitable IDX businesses whose P/E and P/S sit below their own history.',
          ['Revenue and earnings still growing',
           'Supporters see every candidate',
           'Supporters can test the screen in the Lab']),
         'backtester', 'value',
         clip('value', 'Value Play\'s growth-at-a-discount candidates, scrolled', SUPPORTER_VIEW)),
        ('My Trades', 'Keep track of the trades you take.',
         ('Tonight\'s signals from every tool and the dates coming up, in one place.',
          ['Supporters log the trades they take',
           'Track sell-by dates',
           'Get Telegram reminders']),
         'my_trades', 'mytrades',
         clip('mytrades', 'My Trades: tonight\'s signals from every tool and the dates coming up, scrolled',
              SUPPORTER_VIEW)),
    ],
}


def feature_box(group: str, auto: bool = False) -> str:
    """Tabs over one card per tool, each with its page clip. ``auto`` moves to the next tab on its own (see the
    script below): a bar under the open tab fills over the length of its clip, and a tab the visitor picks starts
    the wait over from there."""
    tabs, panels = [], []
    for i, (tab, title, (lead, points), page, clip_name, preview) in enumerate(FEATURES[group]):
        on = i == 0
        cls = ' class="is-on"' if on else ''
        progress = ''
        if auto:
            seconds = CLIP_SECONDS.get(clip_name, DEFAULT_CLIP_SECONDS)
            progress = f'<i class="pd-tab-progress" aria-hidden="true" style="--pd-tab-s:{seconds:.1f}s"></i>'
        tabs.append(f'<button type="button" data-tab="{i}" aria-pressed="{str(on).lower()}"{cls}>'
                    f'{esc(tab)}{progress}</button>')
        panels.append(
            f'<div class="pd-feature" data-panel="{i}"{"" if on else " hidden"}>'
            f'<div class="pd-feature-copy"><h3>{esc(title)}</h3><p>{esc(lead)}</p>'
            f'<ul class="pd-points">{"".join(f"<li>{esc(point)}</li>" for point in points)}</ul>'
            f'<a class="pd-link" href="./{page}" target="_self">Open {esc(tab)} {icon("arrow-right")}</a></div>'
            f'<div class="pd-mock">{preview}</div></div>'
        )
    # The bar waits until the open tab's clip is actually playing (the script clears is-buffering)
    auto_attr = ' data-auto="on"' if auto else ''
    buffering = ' is-buffering' if auto else ''
    return (f'<div class="pd-switchbox{buffering}" data-group="{group}"{auto_attr}><div class="pd-switch" role="group" '
            f'aria-label="Choose a tool">{"".join(tabs)}</div>{"".join(panels)}</div>')


def rupiah(amount: float) -> str:
    return 'Rp' + f'{round(amount):,}'.replace(',', '.')


# Free vs supporter, as the paywall on the trading pages describes it: the free tools by group, then what
# supporting adds
MATRIX = [
    ('Dividend & market tools', True, True),
    ('Dividend, Swing & Value Play', 'Top pick', 'Every pick'),
    ('Evidence & backtests', 'BBRI only', 'Any stock'),
    ('Research Lab', False, True),
    ('My Trades', 'Signals & dates', '+ journal & alerts'),
    ('No ads', True, True),
]


def _cell(value) -> str:
    if value is True:
        return icon('check', 'Included')
    if value is False:
        return '<span aria-label="Not included">—</span>'
    return esc(value)


matrix_rows = ''.join(f'<tr><th scope="row">{esc(name)}</th><td>{_cell(free)}</td><td>{_cell(paid)}</td></tr>'
                      for name, free, paid in MATRIX)

STEPS = (
    '<li>Log in with Google on any trading page.</li>'
    '<li>Donate the amount on Trakteer or Buy Me a Coffee with that same email.</li>'
    '<li>Access unlocks within minutes, on every device you log in from.</li>'
)


# Supporter prices come from harvest.donations (via harvest.premium), so the homepage says the same thing as the
# paywall on the trading pages.
def _plans() -> tuple[str, str]:
    monthly = TIERS[0]['min_idr']
    cards, dialogs = [], []
    for i, tier in enumerate(TIERS):
        months = max(1, round(tier['days'] / 30.5))
        saving = 1 - tier['min_idr'] / months / monthly
        best = tier is TIERS[-1] and saving > 0.005
        ribbon = ''
        if best:
            ribbon = f'<span class="pd-ribbon">Best value · {saving:.0%} off</span>'
        elif saving > 0.005:
            ribbon = f'<span class="pd-ribbon">Save {saving:.0%}</span>'
        name, price = tier['name'], rupiah(tier['min_idr'])
        button = 'pd-btn-primary' if best else 'pd-btn-outline'
        cards.append(
            f'<div class="pd-plan{" pd-plan-best" if best else ""}"><h3>{esc(name)}</h3><strong>{price}</strong>'
            f'<p>{esc(tier["duration"])} · {rupiah(tier["min_idr"] / months)}/month</p>'
            f'<div class="pd-ribbon-slot">{ribbon}</div>'
            f'<button type="button" class="pd-btn {button}" data-dialog-open="pd-plan-{i}">'
            f'Choose {esc(name.lower())} {icon("arrow-right")}</button></div>'
        )
        dialogs.append(
            f'<dialog class="pd-dialog" id="pd-plan-{i}" aria-labelledby="pd-plan-{i}-title">'
            f'<div class="pd-dialog-hd"><h3 id="pd-plan-{i}-title">{esc(name)} · {price}</h3>'
            f'<button type="button" class="pd-dialog-x" data-dialog-close aria-label="Close">{icon("x")}</button></div>'
            f'<p>{esc(tier["duration"])} of supporter access. One payment, no automatic renewal.</p>'
            f'<ol>{STEPS}</ol>'
            f'<a class="pd-btn pd-btn-primary" href="{TRAKTEER_URL}" target="_blank" rel="noreferrer">'
            f'Support on Trakteer {icon("arrow-up-right")}</a>'
            f'<a class="pd-btn pd-btn-outline" href="{BMC_URL}" target="_blank" rel="noreferrer">'
            f'Buy Me a Coffee {icon("arrow-up-right")}</a>'
            f'</dialog>'
        )
    return ''.join(cards), ''.join(dialogs)


FAQ = [
    ('Can I use Panen Dividen for free?',
     'Yes. The dividend and market tools are free, with no ads, and every trading tool shows its top signal.'),
    ('What does supporter access include?', ' '.join(f'{b}.' for b in BENEFITS)),
    ('How do I activate access?',
     'Log in with Google on any trading page, then donate on Trakteer or Buy Me a Coffee with that same email. '
     'Access unlocks within minutes.'),
    ('Will my plan renew automatically?', 'No. Each donation covers one fixed period.'),
    ('Can I use multiple devices?', 'Yes. Log in with the same Google account on each device.'),
    ('How are setups tested?',
     'Each tool backtests its rules on IDX history, holds out the latest trades, and only publishes setups that pass. '
     'Dividend Play counts every past ex-date as one trade, and Swing Play tests its setups on the stocks that were '
     'tradable at the time.'),
    ('Are returns guaranteed?',
     'No. Backtests describe the past. Future returns can differ, and trades can lose money. '
     'Panen Dividen is not investment advice.'),
]
faq_items = ''.join(f'<details><summary>{esc(q)}</summary><p>{esc(a)}</p></details>' for q, a in FAQ)


supporter = is_premium(current_email())
plan_cards, plan_dialogs = _plans()

if supporter:
    hero_support = ''
    dark_action = (f'<a class="pd-btn pd-btn-gold" href="./my_trades" target="_self">Open My Trades '
                   f'{icon("arrow-right")}</a>')
    dark_over, dark_title = 'Supporter access active', 'Thank you for keeping Panen Dividen running.'
    dark_text = ('Every signal, the evidence for any stock, the research Lab and your trade journal are open to you. '
                 'Tonight\'s picks are waiting in My Trades.')
    plans_section = ''
else:
    hero_support = f'<a class="pd-supportlink" href="#pd-plans">{icon("wheat")} Become a supporter</a>'
    dark_action = f'<a class="pd-btn pd-btn-gold" href="#pd-plans">See plans {icon("arrow-down")}</a>'
    dark_over, dark_title = 'Panen Dividen supporter', 'Go beyond the top signal.'
    dark_text = ('See every setup, check the historical evidence for any stock and keep a journal of the trades '
                 'you take. ' + WHY)
    plans_section = f'''
        <section class="pd-block" id="pd-plans" aria-labelledby="pd-plans-title">
            <div class="pd-over">{icon('wheat')} Supporter plans</div>
            <h2 id="pd-plans-title">Choose how long you'd like access.</h2>
            <div class="pd-plans">{plan_cards}</div>
            <div class="pd-notes">One-time payment · No automatic renewal · Access across devices with the same Google account</div>
            {plan_dialogs}
        </section>
    '''


# Laid out after the v2 redesign (PanenDividen-redesign-v2): a mint hero over the rice-fields illustration,
# tabbed research sections, a dark supporter block over the golden-harvest one, then access, plans and FAQ.
# Manrope stays, like every other page of the app. A plain string, so the CSS needs no doubled braces.
STYLES = FONT_IMPORT + '''
:root {
    --pd-ink: #192f2a; --pd-g: #00543f; --pd-g-hover: #10674e; --pd-m: #61746e; --pd-line: #e1e9e5;
    --pd-mint: #e1f4e9; --pd-deep: #073f32; --pd-gold: #f8d98b;
}
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding-top: 3.5rem; }
/* Narrower side gutters than Streamlit's 5rem: next to the sidebar they took about a third of a laptop screen.
   Phones keep Streamlit's own 1rem. */
@media (min-width: 768px) {
    [data-testid="stMainBlockContainer"] { padding-left: 3rem; padding-right: 3rem; }
}
/* The home page has its own footer below */
.footer { display: none !important; }

.pd-home, .pd-home *, .pd-home *::before, .pd-home *::after { box-sizing: border-box; }
.pd-home {
    container-type: inline-size; color: var(--pd-ink); font-family: 'Manrope', system-ui, sans-serif;
    font-size: 14px; line-height: 1.6; font-variant-numeric: tabular-nums;
}
.pd-home h1, .pd-home h2, .pd-home h3, .pd-home h4, .pd-home p, .pd-home ol, .pd-home figure { margin: 0; padding: 0; }
.pd-home p { color: #566c64; }
.pd-home a { color: inherit; text-decoration: none !important; }
.pd-home [id] { scroll-margin-top: 4.5rem; }
.pd-home button { font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer; }
.pd-home :is(a, button, summary, input):focus-visible { outline: 3px solid #86cda9; outline-offset: 2px; }
.pd-svg { width: 18px; height: 18px; flex: none; }

/* Small uppercase label above a heading */
.pd-over {
    display: flex; align-items: center; gap: 8px; color: #267458; font-size: 10px; font-weight: 800;
    letter-spacing: 1.4px; text-transform: uppercase;
}
.pd-over .pd-svg { width: 16px; height: 16px; }

.pd-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 10px; height: 44px; padding: 0 19px;
    border: 1px solid transparent; border-radius: 9px; font-size: 13px; font-weight: 700; width: fit-content;
    transition: background-color 150ms ease, color 150ms ease;
}
.pd-btn .pd-svg { width: 16px; height: 16px; }
.pd-home .pd-btn-primary { background: var(--pd-g); border-color: var(--pd-g); color: #fff !important; }
.pd-home .pd-btn-primary:hover { background: var(--pd-g-hover); }
.pd-home .pd-btn-outline { background: #fff; border-color: #d8e3dd; color: var(--pd-ink) !important; }
.pd-home .pd-btn-outline:hover { background: #f2f8f4; color: #128055 !important; }
.pd-home .pd-btn-gold { background: var(--pd-gold); color: #183e2d !important; font-weight: 800; }
.pd-home .pd-btn-gold:hover { background: #fff0be; }

.pd-link {
    display: inline-flex; align-items: center; gap: 6px; min-height: 44px; color: var(--pd-g) !important;
    font-size: 13px; font-weight: 700; width: fit-content;
}
.pd-link .pd-svg { width: 14px; height: 14px; transition: transform 160ms ease; }
.pd-link:hover .pd-svg { transform: translateX(3px); }

/* ---- Wordmark above the hero ---- */
.pd-top { display: flex; align-items: center; margin-bottom: 18px; }
.pd-top img { display: block; width: 178px; height: auto; }

/* ---- Hero ---- */
.pd-hero {
    position: relative; isolation: isolate; overflow: hidden; padding: 36px 4%; border-radius: 18px;
    background: var(--pd-mint);
}
.pd-hero-art { position: absolute; right: 0; bottom: 0; z-index: -1; width: 60%; height: 100%; }
.pd-hero h1 {
    margin: 14px 0 !important; color: #063e32 !important; font-size: clamp(32px, 3.9cqw, 52px); font-weight: 800;
    letter-spacing: -.045em; line-height: 1.12;
}
.pd-hero h1 span { color: #237956; }
.pd-hero p { max-width: 48%; margin: 7px 0 20px !important; line-height: 1.65; }
.pd-hero-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.pd-home .pd-supportlink {
    display: inline-flex; align-items: center; gap: 8px; height: 44px; padding: 0 14px; border-radius: 9px;
    background: #fff3d5; color: #755319 !important; font-size: 12.5px; font-weight: 700;
}
.pd-home .pd-supportlink:hover { background: #ffeab8; }
.pd-supportlink .pd-svg { width: 16px; height: 16px; }

/* ---- Sections ---- */
.pd-block { padding-top: 44px; }
.pd-home h2 {
    margin: 10px 0 16px !important; color: var(--pd-ink) !important; font-size: clamp(25px, 3.1cqw, 38px);
    font-weight: 800; letter-spacing: -.045em; line-height: 1.18; text-wrap: balance;
}
.pd-home h3 { color: var(--pd-ink); font-size: 21px; font-weight: 800; letter-spacing: -.03em; line-height: 1.3; }

.pd-switch {
    display: flex; gap: 24px; overflow-x: auto; margin-bottom: 18px; border-bottom: 1px solid var(--pd-line);
}
.pd-switch button {
    min-height: 45px; padding: 0 0 12px !important; border-bottom: 3px solid transparent !important;
    color: var(--pd-m) !important; font-size: 13.5px; font-weight: 700; white-space: nowrap;
}
.pd-switch button:hover { color: #128055 !important; }
.pd-switch button.is-on { color: var(--pd-g) !important; border-bottom-color: var(--pd-g) !important; }

.pd-feature {
    display: grid; grid-template-columns: .86fr 1.14fr; align-items: start; gap: 5%; padding: 30px;
    background: #fff; border: 1px solid var(--pd-line); border-radius: 16px;
}
.pd-feature[hidden] { display: none; }
.pd-feature h3 { margin-bottom: 10px !important; }
.pd-feature-copy { padding-top: 8px; }
.pd-feature p { margin: 6px 0 14px !important; }
.pd-home .pd-points { display: grid; gap: 8px; margin: 0 0 14px !important; padding: 0 !important; list-style: none; }
.pd-points li {
    position: relative; margin: 0 !important; padding-left: 22px; color: #3c5148; font-size: 13.5px; line-height: 1.5;
}
.pd-points li::before {
    content: ''; position: absolute; left: 2px; top: .5em; width: 8px; height: 8px; border-radius: 50%;
    background: #bfe3cf; box-shadow: inset 0 0 0 2px #2b8a62;
}
.pd-dark .pd-points li { color: #e2efe9; }
.pd-dark .pd-points li::before { background: #2c6a55; box-shadow: inset 0 0 0 2px var(--pd-gold); }
.pd-mock {
    min-width: 0; padding: 14px; border: 1px solid #dae9df; border-radius: 12px; background: #f4f9f5; font-size: 13px;
}

/* Page clips: the real page, filmed at 1280x800, so every card keeps the same 16:10 frame and switching tabs
   does not move the page */
.pd-clip-frame {
    position: relative; overflow: hidden; border: 1px solid #dae9df; border-radius: 9px; background: #eff1ef;
}
.pd-clip video { display: block; width: 100%; height: auto; aspect-ratio: 16 / 10; object-fit: cover; }
.pd-clip-toggle {
    position: absolute; right: .6rem; bottom: .6rem; padding: .3rem .7rem !important; border-radius: 99px;
    background: rgba(5, 45, 34, .78) !important; color: #fff !important; font-size: 11.5px; font-weight: 700;
    opacity: 0; transition: opacity 160ms ease;
}
.pd-clip-frame:hover .pd-clip-toggle, .pd-clip-toggle:focus-visible, .pd-clip-toggle.is-paused { opacity: 1; }
.pd-clip figcaption { margin-top: 9px; color: #62766e; font-size: 11px; }

/* Auto-rotating tabs: a bar fills under the open tab over the length of its clip, and when it is full the script
   opens the next one. It waits while the clip is still loading, while the cards are off screen, while the card
   itself is hovered (not the tab row, so a clicked tab carries on) and while something inside has keyboard focus.
   Clicking a tab opens it with a fresh bar. */
.pd-switch button { position: relative; }
.pd-tab-progress {
    position: absolute; left: 0; right: 0; bottom: -3px; height: 3px; background: var(--pd-g);
    transform: scaleX(0); transform-origin: left center; pointer-events: none;
}
.pd-switchbox[data-auto="on"] .pd-switch button.is-on { border-bottom-color: #cfe3d8 !important; }
.pd-switchbox[data-auto="on"] .is-on .pd-tab-progress {
    animation: pd-tab-progress var(--pd-tab-s, 8s) linear forwards;
}
.pd-switchbox[data-auto="on"]:not(.is-visible) .pd-tab-progress,
.pd-switchbox[data-auto="on"].is-buffering .pd-tab-progress,
.pd-switchbox[data-auto="on"]:has(.pd-feature:hover, :focus-visible) .pd-tab-progress { animation-play-state: paused; }
@keyframes pd-tab-progress { to { transform: scaleX(1); } }

/* A card fades in when its tab opens */
.pd-feature.is-entering { animation: pd-card-in 420ms cubic-bezier(.22, 1, .36, 1) both; }
@keyframes pd-card-in { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }

/* No rotation and no motion for visitors who ask for less: without the bar's animation nothing advances, and the
   clips keep their poster (the script does not play them) */
@media (prefers-reduced-motion: reduce) {
    .pd-tab-progress { display: none; }
    .pd-switchbox[data-auto="on"] .pd-switch button.is-on { border-bottom-color: var(--pd-g) !important; }
    .pd-feature.is-entering { animation: none; }
}

/* ---- Dark supporter block ---- */
.pd-dark { margin-top: 44px; overflow: hidden; border-radius: 18px; background: var(--pd-deep); color: #fff; }
.pd-dhead { position: relative; isolation: isolate; padding: 40px 4% 30px; }
.pd-dhead-art { position: absolute; right: 0; bottom: 0; z-index: -1; width: 49%; height: 100%; }
.pd-dark .pd-over, .pd-dark .pd-link { color: var(--pd-gold) !important; }
.pd-dark h2 { max-width: 63%; margin-bottom: 16px !important; color: #fff !important; }
.pd-dark h3 { color: #fff; }
.pd-dhead p { max-width: 54%; margin: 6px 0 18px !important; color: #d4e9df; }
.pd-darktools { padding: 26px 4% 32px; border-top: 1px solid #386454; }
.pd-dark .pd-switch { border-color: #416c5c; }
.pd-dark .pd-switch button { color: #c6ded4 !important; }
.pd-dark .pd-switch button.is-on { color: var(--pd-gold) !important; border-bottom-color: var(--pd-gold) !important; }
/* The rotating bar in gold over a faint track, as the open tab's underline is gold here */
.pd-dark .pd-tab-progress { background: var(--pd-gold); }
.pd-dark .pd-switchbox[data-auto="on"] .pd-switch button.is-on { border-bottom-color: #41705e !important; }
@media (prefers-reduced-motion: reduce) {
    .pd-dark .pd-switchbox[data-auto="on"] .pd-switch button.is-on { border-bottom-color: var(--pd-gold) !important; }
}
.pd-dark .pd-feature { padding: 0; background: none; border: 0; }
.pd-dark .pd-feature p { color: #c6ded4; }
.pd-dark .pd-mock { background: #154f3e; border-color: #41705e; color: #f9fbf8; }
.pd-dark .pd-clip-frame { border-color: #41705e; }
.pd-dark .pd-clip figcaption { color: var(--pd-gold); }

/* ---- Access ---- */
.pd-twocol { display: grid; grid-template-columns: 1fr 1.5fr; gap: 5%; align-items: start; }
.pd-twocol p { margin: 6px 0 18px !important; }
.pd-panel { overflow: hidden; min-width: 0; background: #fff; border: 1px solid var(--pd-line); border-radius: 15px; }
.pd-compare table { width: 100%; border-collapse: collapse; font-size: 13px; }
.pd-compare th, .pd-compare td {
    height: 48px; padding: 6px 14px; border: 0; border-top: 1px solid #ebf0ed; text-align: center; font-weight: 600;
    line-height: 1.35;
}
.pd-compare thead th { height: 40px; border-top: 0; background: #f8faf9; color: var(--pd-m); font-size: 11px; }
.pd-compare :is(th, td):first-child { width: 40%; padding-left: 22px; text-align: left; }
.pd-compare tbody th[scope="row"] { color: #10251d; font-weight: 700; }
.pd-compare td { width: 30%; color: #3c5148; }
.pd-compare tr > :last-child { background: #e5f5e9; color: var(--pd-g); font-weight: 750; }
.pd-compare .pd-svg { color: #187450; vertical-align: middle; }

/* ---- Plans ---- */
.pd-plans { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; }
.pd-plan {
    display: flex; flex-direction: column; padding: 24px; background: #fff; border: 1px solid var(--pd-line);
    border-radius: 14px;
}
.pd-plan-best { background: #e3f4e9; border-color: #31815d; }
.pd-plan h3 { margin-bottom: 8px !important; font-size: 17px; }
.pd-plan strong { font-size: clamp(22px, 2.5cqw, 32px); font-weight: 800; letter-spacing: -1.1px; line-height: 1.25; }
.pd-plan p { margin: 6px 0 12px !important; font-size: 13px; }
.pd-ribbon-slot { min-height: 36px; }
.pd-ribbon {
    padding: 4px 8px; border-radius: 5px; background: #ffe4a5; color: #624112; font-size: 10px; font-weight: 800;
}
.pd-plan .pd-btn { width: 100%; margin-top: auto; padding: 0 6px; }
.pd-notes { margin-top: 18px; color: #526b60; font-size: 13px; }

.pd-dialog {
    width: min(410px, 94vw); padding: 24px; border: 1px solid var(--pd-line); border-radius: 18px;
    color: var(--pd-ink); font-family: 'Manrope', system-ui, sans-serif; font-size: 14px; line-height: 1.6;
}
.pd-dialog::backdrop { background: rgba(12, 40, 30, .4); }
.pd-dialog[open] { display: flex; flex-direction: column; gap: 10px; }
.pd-dialog-hd { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.pd-dialog h3 { font-size: 18px; }
.pd-dialog p { margin: 0 !important; font-size: 13px; }
.pd-dialog ol { margin: 0 0 6px !important; padding-left: 20px !important; font-size: 13px; line-height: 1.7; }
.pd-dialog ol li { margin: 0; }
.pd-dialog .pd-btn { width: 100%; }
.pd-dialog-x { display: grid; place-items: center; width: 36px; height: 36px; border-radius: 9px; color: var(--pd-m); }
.pd-dialog-x:hover { background: #f2f8f4; }

/* ---- FAQ ---- */
.pd-questions details { border-top: 1px solid #d7e2db; }
.pd-questions summary {
    display: flex; justify-content: space-between; gap: 14px; padding: 16px 0; cursor: pointer;
    font-weight: 700; list-style: none;
}
.pd-questions summary::-webkit-details-marker { display: none; }
.pd-questions summary::after { content: '+'; color: var(--pd-g); }
.pd-questions details[open] summary::after { content: '−'; }
.pd-questions details p { margin: 0 0 16px !important; }

/* ---- Footer ---- */
.pd-end { margin-top: 44px; padding-top: 26px; border-top: 1px solid #d5e4db; }
.pd-end-row { display: flex; flex-wrap: wrap; align-items: center; gap: 18px; font-size: 12px; }
.pd-end-row img { width: 148px; margin-right: auto; }
.pd-end-row a { display: inline-flex; align-items: center; gap: 6px; font-weight: 650; }
.pd-end-row a:hover { color: #128055; }
.pd-end-row .pd-svg { width: 14px; height: 14px; }
.pd-end p { margin-top: 20px !important; font-size: 12px; }

@container (max-width: 1150px) {
    .pd-twocol { grid-template-columns: 1fr 1.9fr; gap: 4%; }
    .pd-plan { padding: 17px; }
    .pd-feature { padding: 24px; }
    .pd-switch { gap: 16px; }
    .pd-hero p { max-width: 56%; }
}
@container (max-width: 760px) {
    .pd-twocol { grid-template-columns: 1fr; gap: 10px; }
    .pd-feature, .pd-plans { grid-template-columns: 1fr; gap: 18px; }
    .pd-feature-copy { padding-top: 0; }
    .pd-block { padding-top: 36px; }
    .pd-feature { padding: 18px; }
    .pd-mock { padding: 10px; }
    .pd-switch { font-size: 12px; }
    .pd-dark { margin-top: 36px; }
    .pd-dhead { padding: 24px 18px 125px; }
    .pd-dhead-art { width: 100%; height: 159px; }
    .pd-dark h2, .pd-dhead p { max-width: 100%; }
    .pd-darktools { padding: 18px; }
    .pd-home h2 { margin-bottom: 16px !important; }
    .pd-compare :is(th, td) { padding: 6px 8px; font-size: 11px; }
    .pd-compare :is(th, td):first-child { padding-left: 12px; }
    .pd-plan { padding: 20px; }
    .pd-end-row img { width: 132px; margin-right: 45%; }
    .pd-notes { line-height: 2; }
}
@container (max-width: 700px) {
    .pd-hero { padding: 24px 20px 32cqw; }
    .pd-hero-art { width: 100%; height: 57cqw; max-height: 395px; }
    .pd-hero p { max-width: 100%; font-size: 13px; }
    .pd-hero h1 { font-size: 32px; }
    .pd-hero .pd-over { font-size: 9px; }
    .pd-top { margin-bottom: 14px; }
    .pd-top img { width: 136px; }
}
'''

st.html(
    f'''
    <style>{STYLES}{ICON_STYLES}</style>

    <main class="pd-home" id="pd-top">
        <header class="pd-top">
            <img src="{wordmark}" alt="Panen Dividen" decoding="async">
        </header>

        <section class="pd-hero" aria-labelledby="pd-hero-title">
            <img class="pd-hero-art" src="{rice_fields}" alt="" aria-hidden="true" decoding="async" fetchpriority="high">
            <div class="pd-over">{icon('sprout')} Dividend investing · IDX and S&amp;P 500</div>
            <h1 id="pd-hero-title">Clear data.<br><span>Calmer decisions.</span></h1>
            <p>
                Compare dividend yields, check payout dates and build a shortlist of Indonesian stocks.
                Then track your income goal and test trading signals, free and with no ads.
            </p>
            <div class="pd-hero-actions">
                <a class="pd-btn pd-btn-primary" href="./stock_picker" target="_self">Open screener {icon('arrow-right')}</a>
                {hero_support}
            </div>
        </section>

        <section class="pd-block" aria-labelledby="pd-research-title">
            <div class="pd-over">{icon('sprout')} Dividend research</div>
            <h2 id="pd-research-title">From your first stock to your income goal.</h2>
            {feature_box('research', auto=True)}
        </section>

        <section class="pd-block" aria-labelledby="pd-market-title">
            <div class="pd-over">{icon('chart')} Market research</div>
            <h2 id="pd-market-title">See how a stock compares.</h2>
            {feature_box('market', auto=True)}
        </section>

        <section class="pd-dark" id="pd-premium" aria-labelledby="pd-premium-title">
            <div class="pd-dhead">
                <img class="pd-dhead-art" src="{golden_harvest}" alt="" aria-hidden="true" loading="lazy" decoding="async">
                <div class="pd-over">{icon('wheat')} {esc(dark_over)}</div>
                <h2 id="pd-premium-title">{esc(dark_title)}</h2>
                <p>{esc(dark_text)}</p>
                {dark_action}
            </div>
            <div class="pd-darktools">{feature_box('trade', auto=True)}</div>
        </section>

        <section class="pd-block pd-twocol" aria-labelledby="pd-access-title">
            <div>
                <div class="pd-over">Access</div>
                <h2 id="pd-access-title">What changes when you support us?</h2>
                <p>
                    Dividend research and market tools stay free and ad-free. Supporters help cover data and
                    server costs and get the full trading toolkit.
                </p>
            </div>
            <div class="pd-panel pd-compare">
                <table>
                    <thead><tr><th>Features</th><th>Free</th><th>Supporter</th></tr></thead>
                    <tbody>{matrix_rows}</tbody>
                </table>
            </div>
        </section>

        {plans_section}

        <section class="pd-block pd-twocol" aria-labelledby="pd-faq-title">
            <div>
                <div class="pd-over">FAQ</div>
                <h2 id="pd-faq-title">Before you join</h2>
            </div>
            <div class="pd-questions">{faq_items}</div>
        </section>

        <footer class="pd-end">
            <div class="pd-end-row">
                <img src="{wordmark}" alt="Panen Dividen" loading="lazy">
                <a href="https://www.reddit.com/r/panendividen" target="_blank" rel="noreferrer">Community</a>
                <a href="https://github.com/mitbal/harvest/issues" target="_blank" rel="noreferrer">Feedback</a>
                <a href="https://blog.panendividen.com?utm_source=pd_web&amp;utm_medium=home_footer" target="_blank" rel="noreferrer">Blog</a>
                <a href="{'#pd-premium' if supporter else '#pd-plans'}">Support</a>
                <a href="#pd-top">Back to top {icon('arrow-up')}</a>
            </div>
            <p>
                Data may be delayed or contain errors. Verify with official sources. Panen Dividen is not
                investment advice, and historical results do not guarantee future returns.
            </p>
        </footer>
    </main>
    '''
)

# One set of listeners for the whole session, bound on the document (reruns replace the page's DOM).
# - Plain <a href="./page"> links force a full reload, which starts a new Streamlit session (losing
#   session_state and minting a new visitor_id). In-app links go through the matching sidebar nav link so
#   Streamlit navigates client-side, falling back to the normal reload when there is none.
# - st.html's sanitizer drops target attributes, so external links are opened in a new tab here.
# - In-page links (#pd-...) scroll without touching the URL.
# - The tool tabs, their page clips and the plan dialogs.
st.html(
    '''
    <script>
    if (!window.__pdHomeNavBound) {
        window.__pdHomeNavBound = true;
        const slugOf = (href) => new URL(href, window.location.href).pathname.split('/').filter(Boolean).pop() || '';

        const openTab = (box, index) => {
            box.querySelectorAll('.pd-switch button').forEach((b) => {
                const on = b.dataset.tab === index;
                b.classList.toggle('is-on', on);
                b.setAttribute('aria-pressed', on ? 'true' : 'false');
                const bar = b.querySelector('.pd-tab-progress');
                if (on && bar) {
                    bar.style.animation = 'none';
                    void bar.offsetWidth;   // start the bar over
                    bar.style.animation = '';
                }
            });
            box.querySelectorAll('.pd-feature').forEach((panel) => {
                const on = panel.dataset.panel === index;
                panel.hidden = !on;
                panel.classList.remove('is-entering');
                if (!on) return;
                void panel.offsetWidth;   // restart the entrance animation
                panel.classList.add('is-entering');
                // The clip starts from the top, and the bar waits until it is playing (see 'playing' below)
                const video = panel.querySelector('video');
                if (video) {
                    try { video.currentTime = 0; } catch (e) { /* not loaded yet */ }
                    if (box.dataset.auto) box.classList.add('is-buffering');
                }
            });
        };

        // A clip started playing, or could not load: let its tab's bar run
        const release = (event) => {
            const box = event.target.closest && event.target.closest('.pd-home .pd-switchbox');
            if (box) box.classList.remove('is-buffering');
        };
        document.addEventListener('playing', release, true);
        document.addEventListener('error', release, true);

        // The bar under the open tab is full: open the next tab, back to the first after the last
        document.addEventListener('animationend', (event) => {
            if (event.animationName !== 'pd-tab-progress') return;
            const box = event.target.closest('.pd-switchbox[data-auto="on"]');
            if (!box) return;
            const tabs = Array.from(box.querySelectorAll('.pd-switch button[data-tab]'));
            const current = tabs.findIndex((b) => b.classList.contains('is-on'));
            openTab(box, tabs[(current + 1) % tabs.length].dataset.tab);
        });

        document.addEventListener('click', (event) => {
            if (event.defaultPrevented || event.button !== 0) return;
            if (!event.target.closest('.pd-home')) return;

            const tab = event.target.closest('.pd-switch button[data-tab]');
            if (tab) {
                // A picked tab opens with a fresh bar, and the rotation carries on from there
                openTab(tab.closest('.pd-switchbox'), tab.dataset.tab);
                return;
            }

            const opener = event.target.closest('[data-dialog-open]');
            if (opener) {
                const dialog = document.getElementById(opener.dataset.dialogOpen);
                if (dialog && dialog.showModal) dialog.showModal();
                return;
            }
            if (event.target.closest('[data-dialog-close]')) {
                event.target.closest('dialog').close();
                return;
            }
            // A click on the backdrop lands on the dialog element itself
            if (event.target.tagName === 'DIALOG') {
                event.target.close();
                return;
            }

            const link = event.target.closest('a[href]');
            if (!link || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            const href = link.getAttribute('href');
            if (href.startsWith('#')) {
                const target = document.getElementById(href.slice(1));
                if (target) {
                    event.preventDefault();
                    target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
                return;
            }
            if (/^https?:/.test(href)) {
                event.preventDefault();
                window.open(href, '_blank', 'noopener');
                return;
            }
            if (!href.startsWith('./')) return;
            const slug = slugOf(href);
            const navLink = Array.from(document.querySelectorAll('[data-testid="stSidebarNavLink"]'))
                .find((a) => slugOf(a.getAttribute('href')) === slug);
            if (!navLink) return;
            event.preventDefault();
            navLink.click();
        });

    }

    // Rotating tabs only run while their cards are on screen, so a visitor scrolling down starts at the first.
    // Bound per element since reruns replace the DOM.
    (function bindRotation(tries) {
        const boxes = document.querySelectorAll('.pd-home .pd-switchbox[data-auto]');
        if (!boxes.length) {
            if (tries < 30) setTimeout(() => bindRotation(tries + 1), 100);
            return;
        }
        boxes.forEach((box) => {
            if (box.dataset.bound) return;
            box.dataset.bound = '1';
            if (!('IntersectionObserver' in window)) {
                box.classList.add('is-visible');
                return;
            }
            new IntersectionObserver((entries) => {
                box.classList.toggle('is-visible', entries[0].isIntersecting);
            }, { threshold: 0.5 }).observe(box);
        });
    })(0);

    // Page clips: each plays only while on screen (a clip in a closed tab counts as off screen), never on its own
    // for reduced motion (the poster stays, and Play starts it), and has a pause button. Pausing a clip also holds
    // its tab's bar. Bound per element since reruns replace the DOM.
    (function bindClips(tries) {
        const videos = document.querySelectorAll('.pd-home .pd-clip video');
        if (!videos.length) {
            if (tries < 30) setTimeout(() => bindClips(tries + 1), 100);
            return;
        }
        const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
        videos.forEach((video) => {
            if (video.dataset.bound) return;
            video.dataset.bound = '1';
            video.muted = true;
            const toggle = video.parentElement.querySelector('.pd-clip-toggle');
            const box = video.closest('.pd-switchbox');
            let userPaused = reduced.matches;
            let onScreen = false;
            const label = () => {
                if (!toggle) return;
                toggle.hidden = false;
                toggle.textContent = video.paused ? 'Play' : 'Pause';
                toggle.classList.toggle('is-paused', video.paused && onScreen);
                toggle.setAttribute('aria-label', (video.paused ? 'Play ' : 'Pause ') + video.getAttribute('aria-label'));
            };
            const sync = () => {
                if (onScreen && !userPaused) {
                    video.play().then(label).catch(() => {
                        // Autoplay refused: show the poster and let the bar run anyway
                        if (box) box.classList.remove('is-buffering');
                        label();
                    });
                } else if (!video.paused) {
                    video.pause();
                }
                label();
            };
            video.addEventListener('play', label);
            video.addEventListener('pause', label);
            if (toggle) {
                toggle.addEventListener('click', () => {
                    userPaused = !video.paused;
                    if (userPaused && box && box.dataset.auto) box.classList.add('is-buffering');
                    if (!userPaused) onScreen = true;
                    sync();
                });
            }
            reduced.addEventListener('change', () => { userPaused = reduced.matches; sync(); });
            if ('IntersectionObserver' in window) {
                new IntersectionObserver((entries) => {
                    onScreen = entries[0].isIntersecting;
                    sync();
                }, { threshold: 0.4 }).observe(video);
            } else {
                onScreen = true;
                sync();
            }
        });
    })(0);
    </script>
    ''',
    unsafe_allow_javascript=True,
)
