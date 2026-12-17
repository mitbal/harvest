import datetime
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import harvest.dividend_play as dp
import harvest.trading_store as store
from pipeline import trading_data, trading_optimize, trading_scan
from tests.fake_supabase import FakeSupabase


AS_OF = pd.Timestamp("2026-10-05")  # a Monday
FIXED_SETUP = {**dp.BASELINE_SETUP, "entry_rule": dp.ENTRY_FIXED}
DIP_SETUP = {**dp.BASELINE_SETUP, "dip_ma_days": 20, "dip_pct": 0.0}
HOLDOUT = {"level": "global", "trades": 40, "win_rate": 75.0, "avg_trade": 4.2}


def _prices(closes, end=AS_OF):
    dates = pd.bdate_range(end=end, periods=len(closes))
    return pd.DataFrame({"date": dates, "close": np.asarray(closes, dtype=float)})


def _divs(*dates, amount=100.0):
    return pd.DataFrame({"date": pd.to_datetime(list(dates)), "dividend": amount})


def _signal(prices, divs, setup, **kwargs):
    return trading_scan.dividend_play_signal(
        "TEST.JK", prices, divs, setup, "global", HOLDOUT,
        {"companyName": "PT Test Tbk", "yield": 6.5}, AS_OF, **kwargs,
    )


# ── Dates ───────────────────────────────────────────────────────────────── #

def test_cum_date_is_the_trading_day_before_ex():
    assert trading_scan.cum_date("2026-11-04") == datetime.date(2026, 11, 3)
    # Monday ex-date: the cum date is the Friday before.
    assert trading_scan.cum_date("2026-11-09") == datetime.date(2026, 11, 6)
    # Ex-date after Christmas: skips the weekend, 25 Dec and the 24 Dec cuti bersama.
    assert trading_scan.cum_date("2026-12-28") == datetime.date(2026, 12, 23)


def test_planned_exit_follows_the_exit_rule():
    assert trading_scan.planned_exit(dp.BASELINE_SETUP, "2026-11-04") == datetime.date(2026, 11, 3)
    after = {**dp.BASELINE_SETUP, "exit_rule": dp.EXIT_AFTER, "hold_after_days": 5}
    # 4 Nov + 5 days is a Monday; a weekend target rolls to the next session.
    assert trading_scan.planned_exit(after, "2026-11-04") == datetime.date(2026, 11, 9)
    assert trading_scan.planned_exit({**after, "hold_after_days": 3}, "2026-11-04") == datetime.date(2026, 11, 9)


def test_window_progress_counts_sessions():
    progress = trading_scan.window_progress(pd.Timestamp("2026-09-28"), pd.Timestamp("2026-10-09"), AS_OF)

    assert progress == {"day": 6, "of": 10, "sessions_left": 4}


# ── Signals ─────────────────────────────────────────────────────────────── #

def test_fixed_entry_inside_window_is_actionable():
    # Last year's ex-date rolls forward to 4 Dec 2026: the 90-30 day window is 5 Sep - 4 Nov.
    signal = _signal(_prices(np.linspace(900, 1000, 120)), _divs("2025-12-04"), FIXED_SETUP)

    assert signal["status"] == "actionable"
    assert signal["entry_price"] == pytest.approx(1000.0)
    assert signal["stop_price"] is None and signal["target_price"] is None
    assert signal["key_date"] == datetime.date(2026, 12, 3)
    assert signal["exit_by"] == datetime.date(2026, 12, 3)
    assert signal["key_date_estimated"] is True
    detail = signal["detail"]
    assert detail["expected_ex_date"] == "2026-12-04"
    assert detail["based_on"] == "2025-12-04"
    assert detail["window"]["of"] == 43
    assert detail["window"]["day"] + detail["window"]["sessions_left"] == 43
    assert detail["holdout"] == {"level": "global", "trades": 40, "wins": 30, "win_rate": 75.0, "avg_return": 4.2}
    assert detail["next_yield"] == pytest.approx(10.0)
    assert detail["company"] == "PT Test Tbk"


def test_dip_rule_inside_window_above_the_average_is_waiting():
    closes = np.linspace(900, 1000, 120)
    setup = {**DIP_SETUP, "dip_pct": 2.0, "take_profit_pct": 10.0, "stop_loss_pct": 5.0}

    signal = _signal(_prices(closes), _divs("2025-12-04"), setup)

    assert signal["status"] == "waiting"
    assert signal["entry_price"] is None
    assert signal["stop_price"] is None and signal["target_price"] is None
    detail = signal["detail"]
    assert detail["window"]["of"] == 43
    assert detail["window"]["day"] + detail["window"]["sessions_left"] == 43
    assert detail["window_end"] == "2026-11-04"
    dip = detail["dip"]
    assert dip["active"] is False
    assert dip["vs_ma_pct"] > 0
    assert dip["trigger_price"] == pytest.approx(closes[-20:].mean() * 0.98)


def test_active_dip_is_actionable_at_the_dip_level_with_exits():
    closes = np.r_[np.full(100, 1000.0), np.linspace(1000, 900, 20)]
    setup = {**DIP_SETUP, "take_profit_pct": 10.0, "stop_loss_pct": 5.0}

    signal = _signal(_prices(closes), _divs("2025-12-04"), setup)

    sma = closes[-20:].mean()
    assert signal["status"] == "actionable"
    assert signal["entry_price"] == pytest.approx(sma)
    assert signal["target_price"] == pytest.approx(sma * 1.10)
    assert signal["stop_price"] == pytest.approx(sma * 0.95)
    assert signal["detail"]["dip"]["active"] is True
    assert signal["detail"]["dip"]["trigger_price"] == pytest.approx(sma)
    assert "window" in signal["detail"]


def test_window_opening_soon_and_later():
    prices = _prices(np.linspace(900, 1000, 120))
    # Ex-date 4 Feb 2027: the window opens 6 Nov 2026, 32 days away.
    soon = _signal(prices, _divs("2026-02-04"), FIXED_SETUP)

    assert soon["status"] == "opening_soon"
    assert soon["entry_price"] is None
    assert soon["detail"]["days_to_window"] == 32
    assert "window" not in soon["detail"]
    assert _signal(prices, _divs("2026-02-04"), FIXED_SETUP, opening_within=30) is None
    assert _signal(prices, _divs("2026-06-04"), FIXED_SETUP) is None


def test_announced_ex_date_beats_last_years_estimate():
    # Last year's 4 Dec dividend is already announced for 30 Nov this year.
    divs = _divs("2025-12-04", "2026-11-30")

    signal = _signal(_prices(np.linspace(900, 1000, 120)), divs, FIXED_SETUP)

    assert signal["key_date_estimated"] is False
    assert signal["detail"]["expected_ex_date"] == "2026-11-30"
    assert signal["key_date"] == datetime.date(2026, 11, 27)


def test_stopped_dividend_schedule_is_no_signal():
    # The last dividend was in 2020: rolling it forward would invent an ex-date.
    assert _signal(_prices(np.linspace(900, 1000, 120)), _divs("2020-12-04"), FIXED_SETUP) is None


# ── Scan job ────────────────────────────────────────────────────────────── #

def _universe(symbols):
    return pd.DataFrame({
        "stock": symbols, "companyName": [f"PT {s} Tbk" for s in symbols],
        "yield": 6.0, "numDividendYear": 10, "mktCap": 5e12, "price": 1000.0, "volAvg": 5e6,
    })


def _loaders(universe, events, histories):
    return (
        patch.object(trading_data, "load_universe", return_value=universe),
        patch.object(trading_data, "load_dividend_events", return_value=events),
        patch.object(trading_data, "load_price_histories", return_value=histories),
    )


def test_scan_publishes_signals_with_stock_setups_first():
    client = FakeSupabase()
    store.write_setups(client, "dividend_play", [
        {"scope": "global", "params": FIXED_SETUP, "holdout": HOLDOUT},
        {"scope": "OWN.JK", "params": {**FIXED_SETUP, "entry_start_days": 55}, "holdout": {**HOLDOUT, "level": "stock"}},
    ])
    rising = _prices(np.linspace(900, 1000, 120))
    stale = _prices(np.linspace(900, 1000, 120), end=AS_OF - pd.Timedelta(days=30))
    events = {s: _divs("2025-12-04") for s in ("GLOBAL.JK", "OWN.JK", "STALE.JK")}
    events["SOON.JK"] = _divs("2026-02-04")
    histories = {"GLOBAL.JK": rising, "OWN.JK": rising, "STALE.JK": stale, "SOON.JK": rising}
    universe = _universe(["GLOBAL.JK", "OWN.JK", "STALE.JK", "SOON.JK", "NODATA.JK"])
    events["NODATA.JK"] = _divs("2025-12-04")

    a, b, c = _loaders(universe, events, histories)
    with a, b, c:
        stats = trading_scan.dividend_play(client)

    signals = store.read_signals(client, "dividend_play").set_index("symbol")
    assert signals.loc["GLOBAL.JK", "status"] == "actionable"
    assert signals.loc["GLOBAL.JK", "setup_scope"] == "global"
    # OWN.JK's own 55-30 day window opens on 10 Oct; its setup beats the global one.
    assert signals.loc["OWN.JK", "status"] == "opening_soon"
    assert signals.loc["OWN.JK", "setup_scope"] == "OWN.JK"
    assert signals.loc["SOON.JK", "status"] == "opening_soon"
    assert "STALE.JK" not in signals.index
    assert stats["as_of"] == "2026-10-05"
    assert stats["actionable"] == 1 and stats["waiting"] == 0 and stats["opening_soon"] == 2
    assert stats["stale_prices"] == 1 and stats["no_data"] == 1
    run = store.latest_run(client, "dividend_play", "scan")
    assert run["as_of"] == "2026-10-05" and run["stats"]["actionable"] == 1


def test_scan_without_setups_publishes_nothing():
    client = FakeSupabase()
    a, b, c = _loaders(_universe(["A.JK"]), {"A.JK": _divs("2025-12-04")},
                       {"A.JK": _prices(np.linspace(900, 1000, 120))})
    with a, b, c:
        stats = trading_scan.dividend_play(client)

    assert stats["no_setup"] == 1
    assert store.read_signals(client, "dividend_play").empty
    assert store.latest_run(client, "dividend_play", "scan")["status"] == "ok"


def test_scan_failure_is_recorded():
    client = FakeSupabase()
    store.write_setups(client, "dividend_play", [{"scope": "global", "params": FIXED_SETUP, "holdout": HOLDOUT}])
    a, b, c = _loaders(_universe(["A.JK"]), {"A.JK": _divs("2025-12-04")},
                       {"A.JK": _prices(np.linspace(900, 1000, 120))})
    with a, b, c, patch.object(trading_scan, "dividend_play_signal", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            trading_scan.dividend_play(client)

    run = store.latest_run(client, "dividend_play", "scan", status="failed")
    assert "boom" in run["stats"]["error"]


# ── Optimize job ────────────────────────────────────────────────────────── #

def _run_up_history(seed):
    """Prices that fall after each half-yearly ex-date and climb into the next one."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", AS_OF)
    ex_dates = pd.to_datetime([f"{year}-{month}-15" for year in range(2015, 2026) for month in ("06", "12")])
    days_to_ex = np.array([
        (ex_dates[ex_dates >= d].min() - d).days if (ex_dates >= d).any() else 365 for d in dates
    ])
    trend = 1000 * (1 + 0.15 * (1 - np.clip(days_to_ex, 0, 120) / 120))
    close = trend * (1 + rng.normal(0, 0.003, len(dates)))
    return pd.DataFrame({"date": dates, "close": close}), _divs(*ex_dates, amount=30.0)


def test_optimize_publishes_global_and_stock_setups():
    client = FakeSupabase()
    symbols = [f"S{i:02d}.JK" for i in range(25)]
    data = {s: _run_up_history(i) for i, s in enumerate(symbols)}
    a, b, c = _loaders(_universe(symbols), {s: d[1] for s, d in data.items()}, {s: d[0] for s, d in data.items()})
    bars = {s: d[0].set_index("date").assign(volume=5_000_000) for s, d in data.items()}
    jkse = pd.DataFrame({"close": 7000.0}, index=pd.bdate_range("2014-01-01", AS_OF))
    with a, b, c, patch.object(trading_data, "load_ohlcv_histories", return_value=bars) as load_bars, \
            patch.object(trading_data, "load_jkse_index", return_value=jkse):
        stats = trading_optimize.dividend_play(client, as_of=AS_OF, preset="Quick")

    setups = store.read_setups(client, "dividend_play")
    assert stats["stocks_tested"] == 25
    assert stats["global_setup"] is not None
    assert setups["global"]["holdout"]["level"] == "global"
    assert setups["global"]["holdout"]["avg_trade"] > 0
    assert set(setups["global"]["params"]) == set(dp.SETUP_FIELDS)
    stock_scopes = set(setups) - {"global"}
    assert stats["stock_setups"] == len(stock_scopes) > 0
    assert all(setups[s]["holdout"]["level"] == "stock" for s in stock_scopes)
    run = store.latest_run(client, "dividend_play", "optimize")
    quick_grid = dp.build_setup_grid(**dp.SEARCH_PRESETS["Quick"])
    published_grid = [setup for setup in quick_grid if setup["entry_rule"] != dp.ENTRY_AVERAGE]
    assert len(published_grid) < len(quick_grid)
    assert run["stats"]["setups_searched"] == len(published_grid)
    assert all(setup["params"]["entry_rule"] != dp.ENTRY_AVERAGE for setup in setups.values())
    assert setups["global"]["run_id"] == run["id"]
    portfolio = run["stats"]["portfolio"]
    assert portfolio["stats"]["start"] >= run["stats"]["holdout_from"]
    assert portfolio["stats"]["trades_taken"] > 0
    assert portfolio["settings"]["max_positions"] == 5
    assert portfolio["stats"]["benchmark"]["total_return"] == 0.0
    assert portfolio["curve"][0]["account"] == pytest.approx(100.0, abs=5.0)
    assert set(load_bars.call_args.args[0]) <= set(symbols)


def test_optimize_never_searches_averaging_setups():
    client = FakeSupabase()
    symbols = [f"S{i:02d}.JK" for i in range(25)]
    data = {s: _run_up_history(i) for i, s in enumerate(symbols)}
    a, b, c = _loaders(_universe(symbols), {s: d[1] for s, d in data.items()}, {s: d[0] for s, d in data.items()})
    searched = []
    evaluate = dp.evaluate_stock_setups

    def record(symbol, play, setups, split, costs):
        searched.extend(setups)
        return evaluate(symbol, play, setups, split, costs)

    with a, b, c, patch.object(trading_optimize.dp, "evaluate_stock_setups", side_effect=record), \
            patch.object(trading_data, "load_ohlcv_histories", side_effect=OSError("skip portfolio")):
        trading_optimize.dividend_play(client, as_of=AS_OF, preset="Quick")

    assert searched
    assert all(setup["entry_rule"] != dp.ENTRY_AVERAGE for setup in searched)


def test_portfolio_failure_does_not_fail_the_optimize_run():
    client = FakeSupabase()
    symbols = [f"S{i:02d}.JK" for i in range(25)]
    data = {s: _run_up_history(i) for i, s in enumerate(symbols)}
    a, b, c = _loaders(_universe(symbols), {s: d[1] for s, d in data.items()}, {s: d[0] for s, d in data.items()})
    with a, b, c, patch.object(trading_data, "load_ohlcv_histories", side_effect=OSError("R2 down")):
        stats = trading_optimize.dividend_play(client, as_of=AS_OF, preset="Quick")

    assert "R2 down" in stats["portfolio"]["error"]
    assert "global" in store.read_setups(client, "dividend_play")


def test_optimize_failure_keeps_published_setups():
    client = FakeSupabase()
    store.write_setups(client, "dividend_play", [{"scope": "global", "params": FIXED_SETUP, "holdout": HOLDOUT}])
    a, b, c = _loaders(_universe([]), {}, {})
    with a, b, c:
        with pytest.raises(RuntimeError, match="shortlist is empty"):
            trading_optimize.dividend_play(client, as_of=AS_OF)

    assert "global" in store.read_setups(client, "dividend_play")
    assert store.latest_run(client, "dividend_play", "optimize", status="failed") is not None


def test_stock_holdout_stats_match_pooled_formula():
    returns = np.array([5.0, -2.0, 3.0, 4.0])
    row = pd.Series({
        "Validation Trades": 4, "Validation Win Rate": 75.0, "Validation Avg Trade": returns.mean(),
        "Validation Gains": 12.0, "Validation Losses": 2.0, "Validation Sum": returns.sum(),
        "Validation Sum Sq": (returns ** 2).sum(), "Avg Days": 40.0, "Return / Month": 1.9,
        "Train Avg Trade": 2.0, "Stock Setup Score": 80.0,
    })

    holdout = trading_optimize.dividend_play_stock_holdout(row)

    assert holdout["profit_factor"] == pytest.approx(6.0)
    assert holdout["t_stat"] == pytest.approx(returns.mean() / (returns.std(ddof=1) / 2))


# ── Command line ────────────────────────────────────────────────────────── #

@pytest.mark.parametrize("module", [trading_scan, trading_optimize])
def test_cli_requires_a_known_tool(module):
    assert module.build_parser().parse_args(["--tool", "dividend_play"]).tool == "dividend_play"
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(["--tool", "crypto"])


@pytest.mark.parametrize("module", [trading_scan, trading_optimize])
def test_cli_fails_without_environment(module):
    with patch.dict("os.environ", {}, clear=True):
        assert module.main(["--tool", "dividend_play"]) == 1


def test_cli_passes_as_of():
    with patch.object(trading_data, "validate_environment"), patch.object(
        trading_data, "get_supabase_client", return_value="client"
    ), patch.dict(trading_scan.TOOLS, {"dividend_play": lambda client, as_of: {"as_of": as_of}}) :
        assert trading_scan.main(["--tool", "dividend_play", "--as-of", "2026-10-02"]) == 0



# ── Swing jobs ──────────────────────────────────────────────────────────── #

import harvest.swing as sw


SWING_SETUP = {"strategy_type": sw.STRATEGY_REGIME_RSI, "param_a": 14.0, "param_b": 30.0, "param_c": 50.0,
               "param_d": 45.0, "max_hold": 5, "profit_target": 5.0, "stop_loss": 2.0}


def _swing_bars(closes, end=AS_OF):
    dates = pd.bdate_range(end=end, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({"open": closes, "high": closes * 1.01, "low": closes * 0.99, "close": closes}, index=dates)


def test_swing_signal_fires_with_card_prices():
    bars = _swing_bars(np.r_[np.full(100, 1000.0), np.linspace(1000, 800, 20)])  # steady fall: RSI very low
    regime = pd.Series("bear", index=bars.index)

    signal = trading_scan.swing_signal(
        "TEST.JK", bars, regime, SWING_SETUP, "global", {"level": "global", "trades": 50, "win_rate": 60.0, "avg_trade": 0.8},
        {"companyName": "PT Test Tbk"}, AS_OF, bars["close"], pd.Series(dtype=float),
    )

    assert signal["status"] == "actionable"
    assert signal["entry_price"] == 800.0
    assert signal["stop_price"] == 780.0 and signal["target_price"] == 840.0  # Rp 5 ticks between Rp 500 and 2,000
    assert signal["key_date"] == datetime.date(2026, 10, 6)  # entry at the next session's open
    assert signal["exit_by"] == datetime.date(2026, 10, 13)  # five sessions after the entry day
    detail = signal["detail"]
    assert detail["price_limits"] == {"floor": 680.0, "ceiling": 1000.0}
    assert detail["holdout"]["wins"] == 30


def test_swing_signal_needs_todays_bar_and_a_setup():
    falling = _swing_bars(np.linspace(1000, 800, 120), end=AS_OF - pd.Timedelta(days=3))
    flat = _swing_bars(np.full(120, 1000.0) + np.sin(np.arange(120)))
    for bars in (falling, flat):
        assert trading_scan.swing_signal(
            "TEST.JK", bars, pd.Series(dtype=str), SWING_SETUP, "global", {}, {}, AS_OF,
            bars["close"], pd.Series(dtype=float),
        ) is None


def _patch_swing_inputs(shortlist, histories, regime=None, breadth=None, eligibility=None):
    """Patch the optimizer's backtest inputs; no eligibility means no point-in-time mask."""
    index = next(iter(histories.values()))["close"]
    return patch.object(trading_optimize, "swing_backtest_inputs", return_value=(
        shortlist, histories, eligibility if eligibility is not None else {},
        regime if regime is not None else pd.Series("bear", index=index.index),
        breadth if breadth is not None else pd.Series(dtype=float), index,
    ))


def _cycles(seed, years=8):
    """A price that dips to RSI lows and rebounds, giving Regime RSI a real edge."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=AS_OF, periods=252 * years)
    phase = np.arange(len(dates)) % 30
    close = 1000 * np.where(phase < 10, 1 - phase * 0.012, 0.88 + (phase - 10) * 0.009) * (1 + rng.normal(0, 0.002, len(dates)))
    return pd.DataFrame({"open": close, "high": close * 1.004, "low": close * 0.996, "close": close}, index=dates)


def test_swing_optimize_publishes_a_walk_forward_winner():
    client = FakeSupabase()
    symbols = [f"S{i}.JK" for i in range(6)]
    histories = {s: _cycles(i) for i, s in enumerate(symbols)}
    with _patch_swing_inputs(pd.DataFrame({"stock": symbols}), histories), \
            patch.object(sw, "preset_combos", return_value=[
                (sw.STRATEGY_REGIME_RSI, 14, 30, 50, 45, 5, 5.0, 2.0),
                (sw.STRATEGY_REGIME_RSI, 7, 30, 50, 45, 5, 5.0, 2.0),
            ]):
        stats = trading_optimize.swing(client, as_of=AS_OF)

    setups = store.read_setups(client, "swing")
    assert stats["walk_forward"]["trades"] >= sw.MIN_WALK_FORWARD_TRADES
    assert stats["global_setup"] is not None
    assert setups["global"]["holdout"]["method"] == "walk_forward"
    assert len(setups["global"]["holdout"]["folds"]) == 6
    assert set(setups["global"]["params"]) == set(sw.SETUP_KEYS)
    portfolio = store.latest_run(client, "swing", "optimize")["stats"]["portfolio"]
    assert portfolio["stats"]["trades_offered"] == stats["walk_forward"]["trades"]
    assert portfolio["stats"]["trades_taken"] > 0
    assert stats["universe"] == "point_in_time"


def test_swing_optimize_counts_no_setups_on_days_off_the_shortlist():
    client = FakeSupabase()
    store.write_setups(client, "swing", [{"scope": "global", "params": SWING_SETUP, "holdout": {}}])
    symbols = [f"S{i}.JK" for i in range(6)]
    histories = {s: _cycles(i) for i, s in enumerate(symbols)}
    never = {s: pd.Series(False, index=frame.index) for s, frame in histories.items()}
    with _patch_swing_inputs(pd.DataFrame({"stock": symbols}), histories, eligibility=never), \
            patch.object(sw, "preset_combos", return_value=[
                (sw.STRATEGY_REGIME_RSI, 14, 30, 50, 45, 5, 5.0, 2.0),
                (sw.STRATEGY_REGIME_RSI, 7, 30, 50, 45, 5, 5.0, 2.0),
            ]):
        # The same stocks publish a winner without the mask (test above); with it, no setup counts.
        with pytest.raises(RuntimeError, match="No swing backtests"):
            trading_optimize.swing(client, as_of=AS_OF)

    assert store.read_setups(client, "swing")["global"]["params"] == SWING_SETUP  # nothing new published
    assert store.latest_run(client, "swing", "optimize")["status"] == "failed"


def test_swing_optimize_publishes_nothing_without_an_edge():
    client = FakeSupabase()
    store.write_setups(client, "swing", [{"scope": "global", "params": SWING_SETUP, "holdout": {}}])
    rng = np.random.default_rng(7)
    symbols = [f"S{i}.JK" for i in range(4)]
    histories = {}
    for s in symbols:
        close = 1000 * np.cumprod(1 + rng.normal(0, 0.015, 252 * 8))
        histories[s] = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99, "close": close},
                                    index=pd.bdate_range(end=AS_OF, periods=len(close)))
    with _patch_swing_inputs(pd.DataFrame({"stock": symbols}), histories):
        stats = trading_optimize.swing(client, as_of=AS_OF)

    assert stats["global_setup"] is None and stats["stock_setups"] == 0
    assert store.read_setups(client, "swing") == {}  # last week's setup is withdrawn
    assert store.latest_run(client, "swing", "optimize")["status"] == "ok"


def test_swing_scan_publishes_from_stored_setups():
    client = FakeSupabase()
    store.write_setups(client, "swing", [{"scope": "global", "params": SWING_SETUP,
                                          "holdout": {"level": "global", "trades": 50, "win_rate": 60.0}}])
    falling = _swing_bars(np.r_[np.full(100, 1000.0), np.linspace(1000, 800, 20)])
    flat = _swing_bars(np.full(120, 1000.0) + np.sin(np.arange(120)))
    with patch.object(trading_optimize, "swing_inputs", return_value=(
        pd.DataFrame({"stock": ["FALL.JK", "FLAT.JK"], "companyName": ["PT Fall", "PT Flat"]}),
        {"FALL.JK": falling, "FLAT.JK": flat}, pd.Series("bear", index=falling.index),
        pd.Series(dtype=float), falling["close"],
    )):
        stats = trading_scan.swing(client)

    signals = store.read_signals(client, "swing")
    assert signals["symbol"].tolist() == ["FALL.JK"]
    assert stats["actionable"] == 1 and stats["as_of"] == AS_OF.date().isoformat()


PANIC_SETUP = {"strategy_type": sw.STRATEGY_PANIC_DIP, "param_a": 1.0, "param_b": 4.0, "param_c": 1.0,
               "param_d": 14.0, "max_hold": 2, "profit_target": 0.0, "stop_loss": 3.0}


def _panic_bars(end=AS_OF):
    """A liquid stock in a normal up-and-down range that falls 6% on the last session (RSI(14) 29)."""
    calm = 1000 + 30 * np.sin(np.arange(59) / 2)
    bars = _swing_bars(np.r_[calm, calm[-1] * 0.94], end=end)
    return bars.assign(volume=1e8)


def test_swing_signal_for_a_limit_entry_plan():
    bars = _panic_bars()
    regime = pd.Series("bear", index=bars.index)
    holdout = {"level": "global", "trades": 269, "win_rate": 60.0, "avg_trade": 1.6,
               "by_regime": {"bear": {"trades": 93, "avg_trade": 0.7}}}

    signal = trading_scan.swing_signal(
        "TEST.JK", bars, regime, PANIC_SETUP, "global", holdout, {"companyName": "PT Test Tbk"}, AS_OF,
        bars["close"], pd.Series(dtype=float), market={"regime": "bear", "share_down_3pct": 25.0, "flush": True},
    )

    detail = signal["detail"]
    atr = sw.average_true_range_pct(bars, 14).iloc[-1]
    assert signal["status"] == "actionable"
    close = bars["close"].iloc[-1]
    assert signal["entry_price"] == sw.round_to_tick(close * (1 - atr / 100), "down")  # one ATR below the close
    assert detail["entry"] == "limit" and detail["exit"] == "open" and detail["close"] == close
    assert detail["stop_pct"] == pytest.approx(3 * atr) and detail["target_pct"] == 0.0
    assert signal["stop_price"] == sw.round_to_tick(signal["entry_price"] * (1 - 3 * atr / 100), "down")
    assert signal["target_price"] is None
    assert signal["key_date"] == datetime.date(2026, 10, 6)   # the limit is good for the next session only
    assert signal["exit_by"] == datetime.date(2026, 10, 8)    # sold at the open two sessions after the entry day
    assert detail["holdout"]["regime"] == {"trades": 93, "avg_trade": 0.7}
    assert detail["market"]["flush"]


def test_swing_signal_skips_a_limit_below_the_auto_reject_floor():
    bars = _panic_bars()
    wild = bars.assign(high=bars["close"] * 1.12, low=bars["close"] * 0.88)  # ATR near 24% of the price

    assert trading_scan.swing_signal(
        "TEST.JK", wild, pd.Series("bear", index=wild.index), PANIC_SETUP, "global", {}, {}, AS_OF,
        wild["close"], pd.Series(dtype=float),
    ) is None


def test_rank_plans_keeps_the_best_few_and_the_watch_list():
    def plan(symbol, scope, avg, value, status="actionable"):
        return {"symbol": symbol, "status": status, "setup_scope": scope,
                "detail": {"holdout": {"avg_return": avg}, "avg_value_traded": value}}
    signals = [plan("A", "global:2", 3.0, 1e9), plan("B", "global", 1.0, 1e9), plan("C", "global", 1.0, 5e9),
               plan("D", "D", 0.5, 1e9), plan("E", "global", 2.0, 1e9), plan("W", "global", 1.0, 1e9, "opening_soon")]

    kept, cut = trading_scan.rank_plans(signals, {"global": 0, "global:2": 1}, limit=3)

    # Stock overrides first, then playbook order, expected trade and liquidity.
    assert [s["symbol"] for s in kept] == ["D", "E", "C", "W"]
    assert [s["detail"].get("rank") for s in kept] == [1, 2, 3, None]
    assert cut == 2


def test_swing_watch_entry_carries_the_close_that_fires_it():
    bars = _swing_bars(np.r_[np.full(60, 1000.0), 970.0])  # down 3%: most of the 4% the setup needs
    regime = pd.Series("bear", index=bars.index)

    signal = trading_scan.swing_signal(
        "TEST.JK", bars, regime, PANIC_SETUP, "global", {}, {}, AS_OF, bars["close"], pd.Series(dtype=float),
    )

    trigger = signal["detail"]["trigger"]
    atr = sw.average_true_range_pct(bars, 14).iloc[-1]
    assert signal["status"] == "opening_soon" and signal["entry_price"] is None
    assert trigger["close"] == 930.0  # 970 less 4% is 931.2, on the Rp 5 grid
    assert trigger["change_pct"] == pytest.approx((930 / 970 - 1) * 100)
    assert trigger["limit"] == sw.round_to_tick(930 * (1 - atr / 100), "down")


def test_swing_watch_skips_a_trigger_below_the_auto_reject_floor():
    deep = {**PANIC_SETUP, "param_a": 3.0, "param_b": 30.0}
    bars = _swing_bars(np.r_[np.full(60, 1000.0), 760.0, 750.0, 740.0])  # down 26% in 3 sessions, needs 30%
    regime = pd.Series("bear", index=bars.index)

    # The big fall rolls out of the window: firing next session needs 530 (760 less 30%), below the floor at 630.
    assert trading_scan.swing_signal(
        "TEST.JK", bars, regime, deep, "global", {}, {}, AS_OF, bars["close"], pd.Series(dtype=float),
    ) is None


def test_rank_watch_puts_the_closest_first_and_caps_the_list():
    def watch(symbol, change):
        trigger = {"close": 100.0, "change_pct": change} if change is not None else None
        return {"symbol": symbol, "status": "opening_soon", "detail": {"trigger": trigger}}
    entries = [watch("FAR", -4.0), watch("OLD", None), watch("NEAR", -0.5), watch("MID", -2.0)]

    kept, cut = trading_scan.rank_watch(entries, limit=3)

    assert [s["symbol"] for s in kept] == ["NEAR", "MID", "FAR"]
    assert cut == 1


def test_swing_scan_draws_plans_from_the_whole_playbook():
    client = FakeSupabase()
    store.write_setups(client, "swing", [
        {"scope": "global", "params": {**SWING_SETUP, "param_b": 20.0},  # RSI 29 doesn't fire this one
         "holdout": {"level": "global", "trades": 50, "avg_trade": 0.9}},
        {"scope": "global:2", "params": PANIC_SETUP, "holdout": {"level": "global", "trades": 269, "avg_trade": 1.6}},
    ])
    panic = _panic_bars()
    flat = _swing_bars(np.full(120, 1000.0) + np.sin(np.arange(120))).assign(volume=1e8)
    with patch.object(trading_optimize, "swing_inputs", return_value=(
        pd.DataFrame({"stock": ["DIP.JK", "FLAT.JK"], "companyName": ["PT Dip", "PT Flat"]}),
        {"DIP.JK": panic, "FLAT.JK": flat}, pd.Series("bear", index=panic.index),
        pd.Series(dtype=float), panic["close"],
    )):
        stats = trading_scan.swing(client)

    signals = store.read_signals(client, "swing")
    assert signals["symbol"].tolist() == ["DIP.JK"]
    assert signals.iloc[0]["setup_scope"] == "global:2"  # Regime RSI didn't fire; the second setup did
    assert signals.iloc[0]["detail"]["rank"] == 1
    assert stats["playbook"] == [sw.STRATEGY_REGIME_RSI, sw.STRATEGY_PANIC_DIP]
    assert stats["market"]["share_down_3pct"] == 50.0


def test_swing_optimize_publishes_every_family_that_passes():
    client = FakeSupabase()
    symbols = [f"S{i}.JK" for i in range(6)]
    histories = {s: _cycles(i) for i, s in enumerate(symbols)}
    families = [
        {"strategy_type": sw.STRATEGY_PANIC_DIP, "final_combo": 1, "folds": [],
         "record": {"trades": 80, "win_rate": 60.0, "avg_trade": 1.5, "profit_factor": 1.8, "t_stat": 3.5},
         "trades": pd.DataFrame({"symbol": "S0.JK", "combo": 1, "entry_date": [AS_OF - pd.Timedelta(days=30)],
                                 "exit_date": [AS_OF - pd.Timedelta(days=27)], "entry_price": [900.0],
                                 "return_pct": [1.5]})},
        {"strategy_type": sw.STRATEGY_REGIME_RSI, "final_combo": 0, "folds": [],
         "record": {"trades": 60, "win_rate": 55.0, "avg_trade": 0.9, "profit_factor": 1.4, "t_stat": 2.6},
         "trades": pd.DataFrame(columns=["symbol", "combo", "entry_date", "exit_date", "entry_price", "return_pct"])},
    ]
    combos = [(sw.STRATEGY_REGIME_RSI, 14, 30, 50, 45, 5, 5.0, 2.0), (sw.STRATEGY_PANIC_DIP, 1, 4, 1.0, 14, 2, 0.0, 0.0)]
    with _patch_swing_inputs(pd.DataFrame({"stock": symbols}), histories), \
            patch.object(sw, "preset_combos", return_value=combos), \
            patch.object(sw, "walk_forward_playbook", return_value=families):
        stats = trading_optimize.swing(client, as_of=AS_OF)

    setups = store.read_setups(client, "swing")
    assert setups["global"]["params"]["strategy_type"] == sw.STRATEGY_PANIC_DIP
    assert setups["global:2"]["params"]["strategy_type"] == sw.STRATEGY_REGIME_RSI
    assert setups["global"]["holdout"]["by_regime"]["bear"]["trades"] == 1
    assert [entry["scope"] for entry in stats["playbook"]] == ["global", "global:2"]
    # Every family searched is recorded, published or not.
    assert [entry["strategy_type"] for entry in stats["families"]] == [sw.STRATEGY_REGIME_RSI, sw.STRATEGY_PANIC_DIP]
    assert {"passed", "failed_gates", "trades", "t_stat", "final_setup", "folds"} <= set(stats["families"][0])


# ── Long Term ───────────────────────────────────────────────────────────── #

import requests  # noqa: E402

import harvest.position as pos  # noqa: E402
from tests.test_position import make_financials, make_prices, make_statements  # noqa: E402


def _lt_profiles(symbols, industry="Conglomerates"):
    return pd.DataFrame(
        {"price": 100.0, "mktCap": 100.0 * 100, "companyName": [f"PT {s} Tbk" for s in symbols],
         "sector": "Industrials", "industry": industry},
        index=pd.Index(symbols, name="symbol"),
    )


# The fixtures' statements fit 100 shares at Rp 100 (P/E about 14), a Rp 10,000 company.
TINY_FLOOR = 1e-8


def _lt_inputs(fundamentals, histories, universe):
    def fetch(symbol):
        value = fundamentals[symbol]
        if isinstance(value, Exception):
            raise value
        return value

    return (
        patch.object(trading_data, "load_long_term_universe", return_value=universe),
        patch.object(trading_data, "load_price_histories", return_value=histories),
        patch.object(trading_data, "load_long_term_fundamentals", side_effect=fetch),
    )


def _lt_prices(**kwargs):
    frame = make_prices(end="2026-10-05", price=100.0, **kwargs)
    return frame.assign(date=pd.to_datetime(frame["date"])).sort_values("date").reset_index(drop=True)


def _growing():
    return make_financials(), pos.prepare_statements(*make_statements(ocf=200.0))


def test_long_term_scan_publishes_ranked_candidates_with_coverage(monkeypatch):
    monkeypatch.setattr(trading_scan, "LONG_TERM_DEFAULTS", {**trading_scan.LONG_TERM_DEFAULTS, "min_market_cap": TINY_FLOOR})
    client = FakeSupabase()
    symbols = ["GOOD.JK", "SHRINK.JK", "THIN.JK", "DOWN.JK", "NOPRICE.JK"]
    universe = _lt_profiles(symbols)
    fundamentals = {
        "GOOD.JK": _growing(),
        "SHRINK.JK": (make_financials(growth=-0.10), pos.prepare_statements(*make_statements(ocf=200.0))),
        "THIN.JK": (make_financials(quarters=6), pos.prepare_statements(*make_statements())),
        "DOWN.JK": requests.HTTPError("403 Forbidden"),
    }
    histories = {s: _lt_prices() for s in symbols if s != "NOPRICE.JK"}

    a, b, c = _lt_inputs(fundamentals, histories, universe)
    with a, b, c:
        stats = trading_scan.long_term(client)

    signals = store.read_signals(client, "long_term")
    assert signals["symbol"].tolist() == ["GOOD.JK"]
    good = signals.iloc[0]
    assert good["status"] == "candidate"
    assert good["as_of"] == datetime.date(2026, 10, 5)
    assert good["entry_price"] == pytest.approx(100.0)
    assert good["target_price"] > good["entry_price"]
    assert good["key_date"] == datetime.date(2026, 6, 30)
    assert good["detail"]["rank"] == 1 and good["detail"]["basis"] == "P/S"
    assert good["detail"]["quality"]["complete"] is True
    assert stats["requested"] == 5 and stats["analyzed"] == 2 and stats["candidates"] == 1
    assert stats["skipped"] == 2
    assert stats["skipped_by_reason"] == {"fewer than 8 quarterly statements": 1, "no prices": 1}
    assert stats["failed"] == 1 and "HTTPError" in stats["failed_symbols"]["DOWN.JK"]
    assert stats["failed_rules"]["Revenue TTM falling"] == 1
    assert store.latest_run(client, "long_term", "scan")["stats"]["analyzed"] == 2


def test_long_term_scan_uses_the_published_screen(monkeypatch):
    client = FakeSupabase()
    store.write_setups(client, "long_term", [{
        "scope": "global", "params": {**pos.DEFAULT_FILTERS, "min_market_cap": TINY_FLOOR, "max_pe": 5.0},
        "holdout": {"years": 8, "cagr": 12.0},
    }])
    a, b, c = _lt_inputs({"GOOD.JK": _growing()}, {"GOOD.JK": _lt_prices()}, _lt_profiles(["GOOD.JK"]))
    with a, b, c:
        stats = trading_scan.long_term(client)

    assert stats["candidates"] == 0 and stats["failed_rules"] == {"P/E > 5": 1}
    assert stats["published_screen"] is True


def test_long_term_scan_checks_tracked_positions_outside_the_screen(monkeypatch):
    monkeypatch.setattr(trading_scan, "LONG_TERM_DEFAULTS", {**trading_scan.LONG_TERM_DEFAULTS, "min_market_cap": TINY_FLOOR})
    client = FakeSupabase()
    store.create_position(client, "fan@example.com", {
        "tool": "long_term", "symbol": "SMALL.JK", "entry_date": "2026-01-05", "entry_price": 900,
        "lots": 5, "exit_rule": {},
    })
    universe = pd.concat([_lt_profiles(["GOOD.JK"]), _lt_profiles(["SMALL.JK"]).assign(mktCap=5e3)])
    received = {}

    def fake_alerts(client, as_of, rows, positions):
        received.update(rows=set(rows), positions=positions["symbol"].tolist())
        return {"exit": 0}

    a, b, c = _lt_inputs({"GOOD.JK": _growing(), "SMALL.JK": _growing()},
                         {"GOOD.JK": _lt_prices(), "SMALL.JK": _lt_prices()}, universe)
    with a, b, c, patch.object(trading_scan.alerts, "send_long_term_exit_alerts", side_effect=fake_alerts):
        stats = trading_scan.long_term(client)

    assert received == {"rows": {"GOOD.JK", "SMALL.JK"}, "positions": ["SMALL.JK"]}
    assert store.read_signals(client, "long_term")["symbol"].tolist() == ["GOOD.JK"]
    assert stats["positions_checked"] == 1 and stats["requested"] == 2


def test_long_term_scan_failure_is_recorded(monkeypatch):
    monkeypatch.setattr(trading_scan, "LONG_TERM_DEFAULTS", {**trading_scan.LONG_TERM_DEFAULTS, "min_market_cap": TINY_FLOOR})
    client = FakeSupabase()
    a, b, c = _lt_inputs({"GOOD.JK": _growing()}, {"GOOD.JK": _lt_prices()}, _lt_profiles(["GOOD.JK"]))
    with a, b, c, patch.object(trading_scan.pos, "score_results", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            trading_scan.long_term(client)

    assert "boom" in store.latest_run(client, "long_term", "scan", status="failed")["stats"]["error"]


def test_with_retries_backs_off_on_rate_limits(monkeypatch):
    monkeypatch.setattr(trading_data.time, "sleep", lambda seconds: None)
    response = requests.Response()
    response.status_code = 429
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise requests.HTTPError(response=response)
        return "ok"

    assert trading_data.with_retries(flaky) == "ok" and len(calls) == 3

    forbidden = requests.Response()
    forbidden.status_code = 403
    calls.clear()

    def denied():
        calls.append(1)
        raise requests.HTTPError(response=forbidden)

    with pytest.raises(requests.HTTPError):
        trading_data.with_retries(denied)
    assert len(calls) == 1


def test_long_term_optimize_publishes_the_screen_with_its_backtest(monkeypatch):
    monkeypatch.setattr(pos, "PUBLISHED_SCREEN", {**pos.PUBLISHED_SCREEN, "min_market_cap": TINY_FLOOR})
    monkeypatch.setattr(trading_optimize, "LONG_TERM_BASE_MIN_CAP", TINY_FLOOR)
    monkeypatch.setattr(pos, "BACKTEST_START_YEAR", 2025)
    client = FakeSupabase()
    universe = _lt_profiles(["GOOD.JK", "DOWN.JK"])
    prices = _lt_prices()
    index = pd.DataFrame({"close": 1000.0}, index=pd.DatetimeIndex(prices["date"]))
    fundamentals = {"GOOD.JK": _growing(), "DOWN.JK": requests.HTTPError("403 Forbidden")}

    a, b, c = _lt_inputs(fundamentals, {"GOOD.JK": prices, "DOWN.JK": prices}, universe)
    with a, b, c, patch.object(trading_data, "load_jkse_index", return_value=index):
        stats = trading_optimize.long_term(client, as_of="2026-10-05")

    published = store.read_setups(client, "long_term")["global"]
    assert published["params"]["max_companies"] == 200
    record = published["holdout"]
    assert record["method"] == "yearly_rebalance" and record["years"] == 1
    assert [year["start"] for year in record["per_year"]] == ["2025-04-01", "2026-04-01"]
    assert record["per_year"][0]["holdings"] == {"GOOD.JK": pytest.approx(-0.4)}
    assert record["benchmark_cagr"] == pytest.approx(0.0)
    assert stats["with_statements"] == 1 and "HTTPError" in stats["failed_symbols"]["DOWN.JK"]
    assert store.latest_run(client, "long_term", "optimize")["stats"]["years"] == 1
