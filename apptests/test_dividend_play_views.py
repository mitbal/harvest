"""Today, Evidence and Lab views of the Dividend Play page, per access tier.

The page runs for real against an in-memory trading store, synthetic prices
and a synthetic dividend history; nothing touches the network.
"""
import html
import json
import pickle
import re
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import harvest.data as hd
import harvest.premium as premium
import harvest.prices as hprices
import harvest.trading_store as store
from harvest.screener_table import payload_frame
from tests.fake_supabase import FakeSupabase


REPO = Path(__file__).resolve().parents[1]
PAGE = str(REPO / "apps" / "trading" / "dividend_play.py")
AS_OF = pd.Timestamp.today().normalize()
ANNOUNCED_EX = AS_OF + pd.Timedelta(days=12)
SYMBOLS = ["BBRI.JK", "TLKM.JK", "ASII.JK", "UNVR.JK"]
SETUP = {
    "entry_start_days": 90, "entry_end_days": 30, "entry_rule": "dip", "dip_ma_days": 20,
    "dip_pct": 0.0, "exit_rule": "after", "hold_after_days": 10,
    "take_profit_pct": 0.0, "stop_loss_pct": 0.0,
}


def _signal(symbol, status, avg_return, **detail):
    in_window = status in ("actionable", "waiting")
    window_start = AS_OF - pd.Timedelta(days=10) if in_window else AS_OF + pd.Timedelta(days=12)
    window_end = AS_OF + pd.Timedelta(days=20) if in_window else AS_OF + pd.Timedelta(days=72)
    return {
        "symbol": symbol, "status": status,
        "entry_price": 4012.0 if status == "actionable" else None,
        "exit_by": AS_OF + pd.Timedelta(days=70), "key_date": AS_OF + pd.Timedelta(days=60),
        "key_date_estimated": symbol != "BBRI.JK", "setup_scope": "global",
        "detail": {
            "company": f"PT {symbol[:4]} Tbk", "yield": 6.2, "next_dividend": 150.0,
            "setup": "Buy 90-30d before ex, dip 0% < MA20; sell 10d after ex",
            "window_start": window_start.date().isoformat(), "window_end": window_end.date().isoformat(),
            "days_to_window": 12,
            "window": {"day": 8, "of": 43, "sessions_left": 35},
            "dip": {"rule": True, "ma_days": 20, "pct": 0.0, "active": True, "vs_ma_pct": -2.5},
            "holdout": {"level": "global", "trades": 40, "wins": 30, "win_rate": 75.0, "avg_return": avg_return},
            "history": {"trades": 20, "win_rate": 70.0, "avg_return": 3.4, "avg_days": 60.0},
            **detail,
        },
    }


def _signals(*extra):
    return [
        _signal("BBRI.JK", "actionable", 5.0),
        _signal("TLKM.JK", "actionable", 3.0),
        _signal("ASII.JK", "opening_soon", 2.0),
        *extra,
    ]


def _waiting(symbol, vs_ma_pct, trigger_price=None):
    dip = {"rule": True, "ma_days": 20, "pct": 0.0, "active": False, "vs_ma_pct": vs_ma_pct}
    if trigger_price is not None:
        dip["trigger_price"] = trigger_price
    return _signal(symbol, "waiting", 1.0, dip=dip)


@pytest.fixture
def client():
    fake = FakeSupabase()
    run_id = store.start_run(fake, "dividend_play", "scan", AS_OF)
    store.finish_run(fake, run_id, "ok", {})
    store.write_setups(fake, "dividend_play", [
        {"scope": "global", "params": SETUP, "holdout": {"level": "global", "trades": 40, "win_rate": 75.0, "avg_trade": 4.1}},
    ])
    store.write_signals(fake, "dividend_play", AS_OF, _signals())
    dividends = {
        symbol: pd.DataFrame({
            "date": [f"{year}-06-15" for year in range(2015, AS_OF.year)],
            "adjDividend": 100.0,
        })
        for symbol in SYMBOLS
    }
    # TLKM has declared its next dividend.
    dividends["TLKM.JK"] = pd.concat([dividends["TLKM.JK"], pd.DataFrame({
        "date": [ANNOUNCED_EX.date().isoformat()], "adjDividend": [80.0],
    })], ignore_index=True)
    fake.auth = MagicMock()
    fake.client = types.SimpleNamespace(storage=types.SimpleNamespace(
        from_=lambda bucket: types.SimpleNamespace(download=lambda path: pickle.dumps(dividends)),
    ))
    return fake


def _fake_prices(exchange, symbols=None, start=None, end=None, columns=("close",)):
    dates = pd.bdate_range("2014-01-01", AS_OF)
    wave = 1000 + 100 * np.sin(np.arange(len(dates)) / 40)
    return pd.concat(
        [pd.DataFrame({"symbol": symbol, "date": dates, "close": wave}) for symbol in (symbols or SYMBOLS)],
        ignore_index=True,
    )


@pytest.fixture
def run_page(monkeypatch, client):
    """Run the page for a tier; patches stay active until the test ends so clicks can rerun it."""
    import streamlit as st

    monkeypatch.chdir(REPO)
    monkeypatch.delenv("REDIS_URL", raising=False)
    active = []

    def run(tier="premium", view=None, stock=None, connection=None):
        for item in active:
            item.stop()
        active.clear()
        st.cache_data.clear()
        st.cache_resource.clear()
        # "open": the gate is off and nobody is logged in.
        if tier in ("premium", "open"):
            monkeypatch.delenv("PREMIUM_ENFORCED", raising=False)
        else:
            monkeypatch.setenv("PREMIUM_ENFORCED", "true")
        email = {"premium": "fan@example.com", "free": "free@example.com", "logged_out": None, "open": None}[tier]
        active.extend([
            patch.object(premium, "current_email", return_value=email),
            patch.object(premium, "is_premium", side_effect=lambda e: e == "fan@example.com"),
            patch.object(premium, "get_connection", return_value=connection or client),
            patch("streamlit.connection", return_value=client),
            patch.object(hprices, "load_prices", side_effect=_fake_prices),
            patch.object(hd, "get_daily_stock_price", side_effect=RuntimeError("no network")),
        ])
        for item in active:
            item.start()
        app = AppTest.from_file(PAGE, default_timeout=120)
        if view:
            app.query_params["view"] = view
        if stock:
            app.query_params["stock"] = stock
        return app.run()

    yield run
    for item in active:
        item.stop()


def _hero(app) -> str:
    return next(e.proto.body for e in app.get("html") if "hv-hero" in e.proto.body)


def _texts(app) -> str:
    parts = [e.value for e in app.markdown] + [e.value for e in app.caption] + [e.value for e in app.subheader]
    parts += [e.value for e in app.title] + [e.value for e in app.info] + [e.value for e in app.warning]
    # The trading cards are st.html; compare their visible text with tags and spacing collapsed.
    parts += [" ".join(html.unescape(re.sub(r"<style.*?</style>|<span class=\"icon\".*?</span>|<[^>]+>", " ", e.proto.body, flags=re.S)).split())
              for e in app.get("html")]
    return "\n".join(str(p) for p in parts)


def _metric(app, label):
    return next(m.value for m in app.metric if m.label == label)


def _tables(app):
    """Every table on the page (harvest.screener_table components) as DataFrames, in page order."""
    payloads = (json.loads(element.proto.json) for element in app.get("bidi_component"))
    return [payload_frame(data) for data in payloads if isinstance(data, dict) and "rows" in data]


def _dataframe(app, column):
    """The first table on the page with ``column``, or None."""
    return next((df for df in _tables(app) if column in df.columns), None)


def _evidence_buttons(app):
    return [b for b in app.button if b.label == "See evidence"]


# ── Today ───────────────────────────────────────────────────────────────── #

def test_today_premium_shows_every_card_and_the_coming_up_list(run_page):
    app = run_page("premium")

    assert not app.exception
    assert "<h1>Dividend Play</h1>" in _hero(app)
    assert _metric(app, "Entry windows open") == "2"
    assert [m.label for m in app.metric] == ["Entry windows open", "Your positions"]
    assert len(_evidence_buttons(app)) == 2
    text = _texts(app)
    assert "BBRI PT BBRI Tbk" in text and "TLKM PT TLKM Tbk" in text
    assert "Yield 6.2% Next dividend Rp 150" in text
    assert "Entry at or below Rp 4,010" in text  # rounded down to the IDX tick
    assert "Dip rule active, 2.5% below its 20-day average" in text
    assert "holdout 30 of 40 won on all shortlist stocks, +5.0% average after costs" in text
    assert "Not financial advice." in text
    table = _dataframe(app, "Status")
    assert table["Stock"].tolist() == ["ASII"]
    assert table["Status"].tolist() == ["Opening soon"]
    assert table["Window"].iloc[0].startswith("opens ~")  # estimated ex-date
    assert "Unlock full access" not in [b.label for b in app.button]


@pytest.mark.parametrize("tier", ["free", "logged_out"])
def test_today_free_shows_one_card_and_counts_only(run_page, tier):
    app = run_page(tier)

    assert not app.exception
    buttons = _evidence_buttons(app)
    assert len(buttons) == 1 and buttons[0].key == "evidence_BBRI.JK"  # best holdout first
    text = _texts(app)
    assert "Also open: ••••" in text and "Also open: TLKM" not in text  # hidden names stay off the page
    # Coming up counts the stocks without naming them.
    assert "1 opening in the next 45 days" in text and "ASII" not in text
    assert _dataframe(app, "Status") is None
    assert "Unlock full access" in [b.label for b in app.button]
    if tier == "logged_out":
        assert _metric(app, "Your positions") == "–"


def test_today_hides_coming_up_when_nothing_is_coming(run_page, client):
    store.write_signals(client, "dividend_play", AS_OF, _signals()[:2])
    app = run_page("premium")

    assert not app.exception
    assert "Coming up" not in _texts(app)
    assert _dataframe(app, "Status") is None


def test_today_premium_lists_stocks_waiting_for_a_dip_before_opening_windows(run_page, client):
    # UNVR is closer to its trigger than TBIG; an older row without the trigger price still renders.
    store.write_signals(client, "dividend_play", AS_OF, _signals(
        _waiting("TBIG.JK", 4.0), _waiting("UNVR.JK", 1.2, 3950.0),
    ))
    app = run_page("premium")

    assert not app.exception
    table = _dataframe(app, "Status")
    assert table["Stock"].tolist() == ["UNVR", "TBIG", "ASII"]
    assert table["Status"].tolist() == [
        "In window · 1.2% above MA20", "In window · 4.0% above MA20", "Opening soon",
    ]
    assert table["Buy at or below"].iloc[0] == 3950.0 and table["Buy at or below"].iloc[1:].isna().all()
    assert table["Window"].iloc[0].startswith("closes ~")  # estimated ex-date
    assert _metric(app, "Entry windows open") == "2"


def test_today_free_counts_stocks_waiting_for_a_dip(run_page, client):
    store.write_signals(client, "dividend_play", AS_OF, _signals(_waiting("UNVR.JK", 1.2, 3950.0)))
    app = run_page("free")

    assert not app.exception
    text = _texts(app)
    assert "1 in window, 1 opening in the next 45 days" in text
    assert "UNVR" not in text and "1.2% above MA20" not in text
    assert _dataframe(app, "Status") is None


def test_today_premium_judges_announced_dividends(run_page):
    app = run_page("premium")

    assert not app.exception
    assert "Announced dividends" in _texts(app)
    table = _dataframe(app, "Verdict")
    assert table["Stock"].tolist() == ["TLKM"]
    assert list(table.columns) == ["Stock", "Buy by", "Yield", "Verdict", "Best exit", "Won", "Avg return"]
    row = table.iloc[0]
    assert row["Yield"] > 0
    assert row["Verdict"] in {"Enter", "Mixed", "Skip"}
    assert row["Best exit"] in {"Sell on cum date", "Hold through ex-date"}
    assert row["Won"].endswith(f"of {AS_OF.year - 2015}")
    # The past trades open in a dialog only once a row is picked.
    assert _dataframe(app, "hold_return") is None
    assert "Select a row to see its past trades." in _texts(app)


@pytest.mark.parametrize("tier", ["free", "logged_out"])
def test_today_free_lists_announced_dividends_without_the_verdict(run_page, tier):
    app = run_page(tier)

    table = _dataframe(app, "Yield")
    assert table["Stock"].tolist() == ["TLKM"]
    assert "Verdict" not in table.columns
    assert _dataframe(app, "hold_return") is None
    assert "Supporters see the verdict, best exit and past record" in _texts(app)


def test_today_marks_estimated_cum_dates(run_page):
    app = run_page("premium")

    text = _texts(app)
    assert "Cum date ~" in text  # TLKM is estimated
    assert text.count("Cum date ~") == 1
    assert text.count("Cum date estimated") == 1 and text.count("Cum date announced") == 1


def test_today_without_store_shows_a_warning(run_page):
    broken = MagicMock()
    broken.table.side_effect = RuntimeError("store down")
    app = run_page("premium", connection=broken)

    assert not app.exception
    assert "Signals are unavailable right now." in _texts(app)


def test_see_evidence_opens_that_stock(run_page):
    app = run_page("premium")
    button = next(b for b in _evidence_buttons(app) if b.key == "evidence_TLKM.JK")

    app = button.click().run()

    assert not app.exception
    assert app.segmented_control(key="view").value == "Evidence"
    assert app.selectbox(key="stock").value == "TLKM.JK"
    assert "Performance Outline" in _texts(app)


def test_unlock_prompt_opens_the_paywall(run_page):
    app = run_page("free")

    app = next(b for b in app.button if b.label == "Unlock full access").click().run()

    assert not app.exception
    # The paywall opens in a dialog on the same view.
    assert app.segmented_control(key="view").value == "Today"
    assert "Supporters cover the data and servers" in _texts(app)
    assert "Dividend Stock Shortlist" not in _texts(app)


# ── Evidence ────────────────────────────────────────────────────────────── #

def test_evidence_premium_runs_the_backtest_for_any_stock(run_page):
    app = run_page("premium", view="Evidence", stock="TLKM.JK")

    assert not app.exception
    assert app.selectbox(key="stock").value == "TLKM.JK"
    text = _texts(app)
    assert "Performance Outline" in text
    assert "Shortlist-wide setup. Holdout 30 of 40 trades won" in text
    assert "Supporter access" not in text


def test_stock_link_opens_evidence(run_page):
    app = run_page("premium", stock="BBRI.JK")

    assert app.segmented_control(key="view").value == "Evidence"
    assert "Performance Outline" in _texts(app)


@pytest.mark.parametrize("tier", ["free", "logged_out"])
def test_evidence_free_allows_only_the_sample_stock(run_page, tier):
    sample = run_page(tier, view="Evidence")
    assert not sample.exception
    assert sample.selectbox(key="stock").value == "BBRI.JK"
    assert "Performance Outline" in _texts(sample)

    other = run_page(tier, view="Evidence", stock="TLKM.JK")
    assert not other.exception
    text = _texts(other)
    assert "Supporter access" in text
    assert "Performance Outline" not in text


# ── Lab ─────────────────────────────────────────────────────────────────── #

def test_lab_premium_shows_the_research_tools(run_page):
    app = run_page("premium", view="Lab")

    assert not app.exception
    text = _texts(app)
    assert "Results here do not change the published signals" in text
    assert "Dividend Stock Shortlist" in text


@pytest.mark.parametrize("tier", ["free", "logged_out"])
def test_lab_is_gated(run_page, tier):
    app = run_page(tier, view="Lab")

    assert not app.exception
    text = _texts(app)
    assert "Supporter access" in text
    assert "Dividend Stock Shortlist" not in text
    labels = [b.label for b in app.button]
    assert ("Log in with Google" in labels) == (tier == "logged_out")
