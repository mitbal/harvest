import numpy as np
import pandas as pd

import harvest.dividend_play as dp


def _prices(start='2022-01-01', end='2024-12-31', ex_dates=(), low=90.0, high=110.0):
    """Daily prices that bottom 90 days before each ex-date and peak just before it."""
    dates = pd.bdate_range(start, end)
    close = pd.Series(100.0, index=dates)
    for ex in pd.to_datetime(list(ex_dates)):
        days = (ex - dates).days
        runup = (days > 0) & (days <= 90)
        close[runup] = high - (high - low) * days[runup] / 90
        close[(days <= 0) & (days > -30)] = high - 5
    return pd.DataFrame({'date': dates, 'close': close.values})


def test_cum_exit_captures_runup_without_dividend():
    ex_dates = ['2023-06-15', '2024-06-14']
    prices = _prices(ex_dates=ex_dates)
    divs = pd.DataFrame({'date': ex_dates, 'adjDividend': [5.0, 5.0]})

    trades = dp.backtest_dividend_play(
        prices, divs, entry_start_days=90, entry_end_days=60,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_CUM,
    )

    assert len(trades) == 2
    assert (trades['exit_date'] < trades['ex_date']).all()
    assert not trades['collected_dividend'].any()
    assert (trades['dividend_return'] == 0).all()
    assert (trades['total_return'] > 15).all()


def test_after_exit_collects_dividend():
    ex_dates = ['2023-06-15']
    prices = _prices(ex_dates=ex_dates)
    divs = pd.DataFrame({'date': ex_dates, 'dividend': [5.0]})

    trades = dp.backtest_dividend_play(
        prices, divs, entry_start_days=90, entry_end_days=60,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_AFTER, hold_after_days=5,
    )

    trade = trades.iloc[0]
    assert trade['collected_dividend']
    assert trade['exit_date'] >= pd.Timestamp('2023-06-20')
    assert np.isclose(trade['dividend_return'], 5.0 / trade['entry_price'] * 100)
    assert np.isclose(trade['total_return'], trade['price_return'] + trade['dividend_return'])


def test_take_profit_exits_early():
    ex_dates = ['2023-06-15']
    prices = _prices(ex_dates=ex_dates)
    divs = pd.DataFrame({'date': ex_dates, 'dividend': [5.0]})

    trades = dp.backtest_dividend_play(
        prices, divs, entry_start_days=90, entry_end_days=60,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_CUM, take_profit_pct=5.0,
    )

    trade = trades.iloc[0]
    assert trade['exit_reason'] == 'Take profit'
    assert 5.0 <= trade['total_return'] < 7.0


def test_dip_rule_falls_back_to_window_end():
    dates = pd.bdate_range('2023-01-01', '2023-08-31')
    prices = pd.DataFrame({'date': dates, 'close': np.linspace(100, 150, len(dates))})
    divs = pd.DataFrame({'date': ['2023-07-14'], 'dividend': [2.0]})

    trades = dp.backtest_dividend_play(
        prices, divs, entry_start_days=90, entry_end_days=30,
        entry_rule=dp.ENTRY_DIP, dip_ma_days=20, dip_pct=1.0,
    )

    trade = trades.iloc[0]
    assert not trade['dip_triggered']
    assert trade['entry_date'] <= pd.Timestamp('2023-06-14')
    assert trade['entry_date'] >= pd.Timestamp('2023-06-10')


def _averaging_window(dates, ex_date, start_days=90, end_days=30):
    ex = pd.Timestamp(ex_date)
    return (dates >= ex - pd.Timedelta(days=start_days)) & (dates <= ex - pd.Timedelta(days=end_days))


def test_average_entry_costs_the_harmonic_mean_of_the_window():
    dates = pd.bdate_range('2023-01-02', '2023-08-31')
    close = np.linspace(100, 150, len(dates))
    prices = pd.DataFrame({'date': dates, 'close': close})
    divs = pd.DataFrame({'date': ['2023-07-14'], 'dividend': [2.0]})

    trade = dp.backtest_dividend_play(
        prices, divs, entry_start_days=90, entry_end_days=30,
        entry_rule=dp.ENTRY_AVERAGE, exit_rule=dp.EXIT_CUM,
    ).iloc[0]

    in_window = _averaging_window(dates, '2023-07-14')
    window = close[in_window]
    assert np.isclose(trade['entry_price'], len(window) / np.sum(1 / window))
    assert window[0] < trade['entry_price'] < window[-1]
    assert trade['entry_date'] == dates[in_window][0]
    assert not trade['dip_triggered']
    assert trade['exit_date'] == pd.Timestamp('2023-07-13')
    invested_days = (trade['exit_date'] - dates[in_window]).days
    assert trade['days_held'] == int(round(invested_days.to_numpy().mean()))


def test_average_entry_checks_take_profit_only_after_the_window():
    dates = pd.bdate_range('2023-01-02', '2023-08-31')
    in_window = _averaging_window(dates, '2023-07-14')
    close = np.full(len(dates), 100.0)
    close[in_window] = np.linspace(100, 130, in_window.sum())
    average = in_window.sum() / np.sum(1 / close[in_window])
    after = np.flatnonzero(in_window)[-1] + 1
    close[after:after + 5] = average * 1.02
    close[after + 5:] = average * 1.15
    prices = pd.DataFrame({'date': dates, 'close': close})
    divs = pd.DataFrame({'date': ['2023-07-14'], 'dividend': [2.0]})
    kwargs = dict(entry_start_days=90, entry_end_days=30, exit_rule=dp.EXIT_CUM, take_profit_pct=10.0)

    fixed = dp.backtest_dividend_play(prices, divs, entry_rule=dp.ENTRY_FIXED, **kwargs).iloc[0]
    trade = dp.backtest_dividend_play(prices, divs, entry_rule=dp.ENTRY_AVERAGE, **kwargs).iloc[0]

    # A single buy at the window start hits the target inside the window; averaging cannot.
    assert fixed['exit_date'] <= dates[in_window][-1]
    assert trade['exit_reason'] == 'Take profit'
    assert trade['exit_date'] == dates[after + 5]
    assert np.isclose(trade['total_return'], 15.0)
    assert trade['max_drawdown'] == 0.0


def test_events_without_enough_history_are_skipped():
    prices = _prices(start='2023-05-01', ex_dates=['2023-06-15'])
    divs = pd.DataFrame({'date': ['2023-06-15'], 'dividend': [5.0]})

    trades = dp.backtest_dividend_play(prices, divs, entry_start_days=90, entry_end_days=30)

    assert trades.empty


def _flat_prices(start, end, price=100.0):
    dates = pd.bdate_range(start, end)
    return pd.DataFrame({'date': dates, 'close': price})


def test_overlapping_windows_hold_one_position_at_a_time():
    # Quarterly payer: each window opens while the previous trade is still held to its ex-date.
    ex_dates = ['2023-03-15', '2023-06-15', '2023-09-15', '2023-12-15']
    divs = pd.DataFrame({'date': ex_dates, 'dividend': [2.0] * 4})

    trades = dp.backtest_dividend_play(
        _flat_prices('2022-01-01', '2024-03-31'), divs, entry_start_days=120, entry_end_days=100,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_AFTER, hold_after_days=5,
    )

    # June and December windows close before the previous trade is sold, so they are skipped.
    assert list(trades['ex_date']) == list(pd.to_datetime(['2023-03-15', '2023-09-15']))
    assert (trades['entry_date'].iloc[1:].to_numpy() > trades['exit_date'].iloc[:-1].to_numpy()).all()


def test_overlapping_window_starts_after_the_previous_exit():
    ex_dates = ['2023-03-15', '2023-06-15']
    divs = pd.DataFrame({'date': ex_dates, 'dividend': [2.0, 2.0]})

    trades = dp.backtest_dividend_play(
        _flat_prices('2022-01-01', '2023-12-31'), divs, entry_start_days=120, entry_end_days=30,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_AFTER, hold_after_days=5,
    )

    assert len(trades) == 2
    first_exit = trades['exit_date'].iloc[0]
    assert trades['entry_date'].iloc[1] > first_exit
    assert trades['entry_date'].iloc[1] < pd.Timestamp('2023-03-31')


def test_trade_receives_an_earlier_interim_it_holds_through():
    # No history for the March window, so the June trade alone holds through the March interim.
    divs = pd.DataFrame({'date': ['2023-03-15', '2023-06-15'], 'dividend': [3.0, 5.0]})

    trades = dp.backtest_dividend_play(
        _flat_prices('2022-12-01', '2023-12-31'), divs, entry_start_days=180, entry_end_days=30,
        entry_rule=dp.ENTRY_FIXED, exit_rule=dp.EXIT_CUM,
    )

    trade = trades.iloc[0]
    assert len(trades) == 1
    assert trade['ex_date'] == pd.Timestamp('2023-06-15')
    assert trade['dividend'] == 5.0
    assert trade['collected_dividend']
    assert np.isclose(trade['dividend_return'], 3.0)


def test_estimate_next_ex_dates_rolls_last_year_forward():
    divs = dp.prepare_dividends(pd.DataFrame({
        'date': ['2023-04-10', '2024-04-12', '2024-11-20'],
        'dividend': [10.0, 12.0, 4.0],
    }))

    upcoming = dp.estimate_next_ex_dates(divs, as_of='2025-01-15')

    assert upcoming['expected_date'].tolist() == [pd.Timestamp('2025-04-12'), pd.Timestamp('2025-11-20')]
    assert upcoming['dividend'].tolist() == [12.0, 4.0]


def test_entry_status_phases():
    prices = pd.DataFrame({'date': pd.bdate_range('2025-01-01', periods=60), 'close': 100.0})
    kwargs = dict(entry_start_days=90, entry_end_days=30, dip_ma_days=20, dip_pct=0.0)

    assert dp.entry_status(prices, '2025-06-30', as_of='2025-03-01', **kwargs)['status'] == 'Waiting'
    assert dp.entry_status(prices, '2025-06-30', as_of='2025-05-01', **kwargs)['status'] == 'Buy zone - dip active'
    assert dp.entry_status(prices, '2025-06-30', as_of='2025-06-15', **kwargs)['status'] == 'Run-up phase'


def test_summarize_trades():
    trades = pd.DataFrame({
        'entry_date': pd.to_datetime(['2023-01-01', '2024-01-01']),
        'exit_date': pd.to_datetime(['2023-03-01', '2024-03-01']),
        'total_return': [10.0, -5.0],
        'days_held': [59, 60],
        'max_drawdown': [-2.0, -6.0],
    })

    stats = dp.summarize_trades(trades)

    assert stats['trades'] == 2
    assert stats['win_rate'] == 50.0
    assert np.isclose(stats['compounded'], 4.5)


def test_costs_and_dividend_tax_reduce_returns():
    ex_dates = ['2023-06-15']
    prices = _prices(ex_dates=ex_dates)
    divs = pd.DataFrame({'date': ex_dates, 'dividend': [5.0]})
    kwargs = dict(entry_start_days=90, entry_end_days=60, entry_rule=dp.ENTRY_FIXED,
                  exit_rule=dp.EXIT_AFTER, hold_after_days=5)

    gross = dp.backtest_dividend_play(prices, divs, **kwargs).iloc[0]
    net = dp.backtest_dividend_play(prices, divs, buy_fee_pct=0.15, sell_fee_pct=0.25,
                                    dividend_tax_pct=10, **kwargs).iloc[0]

    assert net['price_return'] < gross['price_return']
    assert np.isclose(net['dividend_return'], 4.5 / (gross['entry_price'] * 1.0015) * 100)


def _search_fixture():
    ex_dates = ['2019-06-14', '2020-06-15', '2021-06-15', '2022-06-15', '2023-06-15', '2024-06-14']
    data = dp.PlayData(
        _prices(start='2018-06-01', ex_dates=ex_dates),
        pd.DataFrame({'date': ex_dates, 'dividend': [3.0] * len(ex_dates)}),
    )
    setups = dp.build_setup_grid(
        windows=[(90, 60), (30, 10)],
        entries=[(dp.ENTRY_FIXED, 20, 0.0)],
        exits=[(dp.EXIT_CUM, 0)],
        exit_limits=[(0.0, 0.0)],
    )
    return data, setups


def test_evaluate_stock_setups_splits_by_ex_date():
    data, setups = _search_fixture()

    rows = dp.evaluate_stock_setups('AAAA.JK', data, setups, '2022-01-01', {
        'buy_fee_pct': 0.0, 'sell_fee_pct': 0.0, 'dividend_tax_pct': 0.0,
    })

    assert len(setups) == 2
    assert [row['Setup ID'] for row in rows] == [0, 1]
    assert rows[0]['Train Trades'] == 3
    assert rows[0]['Validation Trades'] == 3
    # Buying at the 90-day low captures more of the run-up than buying 30 days out.
    assert rows[0]['Validation Avg Trade'] > rows[1]['Validation Avg Trade'] > 0


def test_summarize_and_best_stock_setups_rank_the_stronger_window_first():
    data, setups = _search_fixture()
    costs = {'buy_fee_pct': 0.0, 'sell_fee_pct': 0.0, 'dividend_tax_pct': 0.0}
    results = pd.DataFrame(
        dp.evaluate_stock_setups('AAAA.JK', data, setups, '2022-01-01', costs)
        + dp.evaluate_stock_setups('BBBB.JK', data, setups, '2022-01-01', costs)
    )

    summary = dp.summarize_setups(results, setups, min_profit_factor=1.2, min_t_stat=0.0)
    best = dp.best_stock_setups(results, setups, min_validation_trades=3, min_win_rate=60)

    assert summary.iloc[0]['Setup ID'] == 0
    assert summary.iloc[0]['Passes Gates']
    assert summary.iloc[0]['Setup'].startswith('Buy 90-60d before ex')
    assert set(best['Symbol']) == {'AAAA.JK', 'BBBB.JK'}
    assert (best['entry_start_days'] == 90).all()


def test_format_setup_describes_averaging_in():
    setup = {**dp.BASELINE_SETUP, 'entry_rule': dp.ENTRY_AVERAGE}

    assert dp.format_setup(setup) == 'Buy 90-30d before ex, average in; sell before ex'


def test_every_search_preset_tests_averaging_in():
    for preset in dp.SEARCH_PRESETS.values():
        grid = dp.build_setup_grid(**preset)
        assert any(setup['entry_rule'] == dp.ENTRY_AVERAGE for setup in grid)
        assert any(setup['entry_rule'] == dp.ENTRY_FIXED for setup in grid)


# ── Shortlist, selection and scanning helpers ──────────────────────────── #

def _universe():
    return pd.DataFrame({
        'stock': ['HIGH.JK', 'LONG.JK', 'BBRI.JK', 'SMALL.JK', 'THIN.JK', 'NODIV.JK'],
        'yield': [9.0, 3.0, 5.0, 8.0, 8.0, 8.0],
        'numDividendYear': [4, 20, 10, 10, 10, 10],
        'mktCap': [2e12, 2e12, 500e12, 0.1e12, 2e12, 2e12],
        'price': [1000.0] * 6,
        'volAvg': [5e6, 5e6, 5e6, 5e6, 1e3, 5e6],
    })


def test_build_shortlist_filters_ranks_and_pins_blue_chips():
    symbols = {'HIGH.JK', 'LONG.JK', 'BBRI.JK', 'SMALL.JK', 'THIN.JK'}

    shortlist, eligible = dp.build_shortlist(_universe(), symbols)

    # SMALL fails market cap, THIN fails liquidity, NODIV has no dividend history.
    assert eligible == 3
    assert shortlist['stock'].tolist() == ['BBRI.JK', 'HIGH.JK', 'LONG.JK']
    unpinned, _ = dp.build_shortlist(_universe(), symbols, pin_blue_chips=False, yield_weight=100)
    assert unpinned['stock'].tolist() == ['HIGH.JK', 'BBRI.JK', 'LONG.JK']


def test_holdout_split_and_costs():
    assert dp.holdout_split_date('2015-01-01', '2025-01-01', 30) == pd.Timestamp('2015-01-01') + (
        pd.Timestamp('2025-01-01') - pd.Timestamp('2015-01-01')) * 0.7
    assert dp.trade_costs() == {'buy_fee_pct': 0.15, 'sell_fee_pct': 0.25, 'dividend_tax_pct': 10.0}


def test_qualify_setups_scales_evidence_with_the_shortlist():
    results = pd.DataFrame({'Symbol': [f'S{i}' for i in range(50)]})
    setup_df = pd.DataFrame({
        'Stocks Validated': [10, 9, 10], 'Validation Trades': [50, 50, 49], 'Passes Gates': [True, True, True],
    })

    qualified, min_stocks, min_trades = dp.qualify_setups(setup_df, results)

    assert (min_stocks, min_trades) == (10, 50)
    assert qualified.index.tolist() == [0]


def test_next_play_event_prefers_announced_and_skips_closed_windows():
    divs = pd.DataFrame({'date': pd.to_datetime(['2025-12-04', '2026-06-10', '2026-11-30']), 'dividend': 50.0})

    event = dp.next_play_event(divs, dp.BASELINE_SETUP, '2026-10-05')

    assert event['expected_date'] == pd.Timestamp('2026-11-30')
    assert event['announced']
    # By 1 Nov the 30 Nov window has closed (it ends 30 days before); next is June's estimate.
    later = dp.next_play_event(divs, dp.BASELINE_SETUP, '2026-11-01')
    assert later['expected_date'] == pd.Timestamp('2027-06-10')
    assert not later['announced']


def test_next_play_event_ignores_stopped_schedules():
    divs = pd.DataFrame({'date': pd.to_datetime(['2023-06-10']), 'dividend': 50.0})

    assert dp.next_play_event(divs, dp.BASELINE_SETUP, '2026-10-05') is None
    assert dp.next_play_event(pd.DataFrame(columns=['date', 'dividend']), dp.BASELINE_SETUP, '2026-10-05') is None


def test_scan_signal_maps_entry_status():
    def status(name, days_to_window=0):
        return {'status': name, 'days_to_window': days_to_window}

    assert dp.scan_signal(status('In entry window'), dp.ENTRY_FIXED, 45) == dp.SIGNAL_BUY
    assert dp.scan_signal(status('In entry window'), dp.ENTRY_DIP, 45) == dp.SIGNAL_WAIT
    assert dp.scan_signal(status('Buy zone - dip active'), dp.ENTRY_DIP, 45) == dp.SIGNAL_BUY
    assert dp.scan_signal(status('Waiting', 30), dp.ENTRY_DIP, 45) == dp.SIGNAL_SOON
    assert dp.scan_signal(status('Waiting', 60), dp.ENTRY_DIP, 45) == dp.SIGNAL_LATER
    assert dp.scan_signal(status('In entry window'), dp.ENTRY_AVERAGE, 45) == dp.SIGNAL_BUY
    assert dp.scan_signal(status('Waiting', 60), dp.ENTRY_AVERAGE, 45) == dp.SIGNAL_LATER


# ── Announced dividends ─────────────────────────────────────────────────── #

def _runup_prices(ex_dates, start='2018-01-01', end='2024-12-31', drop=8.0):
    """Flat at 100, rising 1 a session over the 5 sessions to each ex-date, then dropping ``drop``."""
    dates = pd.bdate_range(start, end)
    close = pd.Series(100.0, index=dates)
    for ex in pd.to_datetime(list(ex_dates)):
        ex_idx = dates.searchsorted(ex)
        for k in range(1, 6):
            close.iloc[ex_idx - k] = 100 + (5 - k + 1)
        close.iloc[ex_idx] = 105 - drop
    return pd.DataFrame({'date': dates, 'close': close.values})


def test_announced_dividends_lists_only_declared_future_ex_dates():
    events = {
        'AAAA.JK': dp.prepare_dividends(pd.DataFrame({'date': ['2024-06-14', '2024-11-20'], 'dividend': [5, 6]})),
        'BBBB.JK': dp.prepare_dividends(pd.DataFrame({'date': ['2024-11-12', '2025-03-01'], 'dividend': [7, 8]})),
    }

    upcoming = dp.announced_dividends(events, '2024-11-07', horizon_days=60)

    assert upcoming['symbol'].tolist() == ['BBBB.JK', 'AAAA.JK']
    assert upcoming['dividend'].tolist() == [7.0, 6.0]


def test_short_play_trades_replays_both_exits_from_the_same_session_count():
    ex_dates = ['2021-06-15', '2022-06-15', '2023-06-15', '2024-06-14']
    prices = _runup_prices(ex_dates)
    divs = pd.DataFrame({'date': ex_dates, 'dividend': 5.0})

    trades = dp.short_play_trades(prices, divs, sessions_to_ex=5, as_of='2024-11-07')

    assert len(trades) == 4
    first = trades.iloc[0]
    assert first['entry_price'] == 101 and first['cum_price'] == 105 and first['ex_price'] == 97
    assert np.isclose(first['runup_return'], (105 / 101 - 1) * 100)
    assert np.isclose(first['hold_return'], (97 / 101 - 1) * 100 + 5 / 101 * 100)
    assert np.isclose(first['ex_drop'], (97 / 105 - 1) * 100)


def test_short_play_trades_has_no_runup_when_bought_on_the_cum_date():
    ex_dates = ['2023-06-15']
    trades = dp.short_play_trades(_runup_prices(ex_dates), pd.DataFrame({'date': ex_dates, 'dividend': 5.0}),
                                  sessions_to_ex=1, as_of='2024-11-07')

    assert np.isnan(trades.iloc[0]['runup_return'])
    assert np.isfinite(trades.iloc[0]['hold_return'])


def test_short_play_trades_ignores_the_announced_date_and_older_than_start():
    ex_dates = ['2014-06-16', '2023-06-15', '2024-11-20']
    prices = _runup_prices(ex_dates, start='2014-01-01')
    trades = dp.short_play_trades(prices, pd.DataFrame({'date': ex_dates, 'dividend': 5.0}),
                                  sessions_to_ex=3, as_of='2024-11-07')

    assert trades['ex_date'].tolist() == [pd.Timestamp('2023-06-15')]


def test_short_play_verdict_picks_the_better_exit():
    ex_dates = ['2020-06-15', '2021-06-15', '2022-06-15', '2023-06-15', '2024-06-14']
    divs = pd.DataFrame({'date': ex_dates, 'dividend': 5.0})

    # The ex-date drop (8) is larger than the dividend (5), so selling on the cum date wins.
    trades = dp.short_play_trades(_runup_prices(ex_dates), divs, 5, '2024-11-07')
    verdict = dp.short_play_verdict(trades)
    assert verdict['verdict'] == dp.VERDICT_ENTER
    assert verdict['best_exit'] == dp.SHORT_EXIT_CUM
    assert verdict['exits'][dp.SHORT_EXIT_CUM]['wins'] == 5

    # A tiny drop makes holding through the ex-date the better trade.
    trades = dp.short_play_trades(_runup_prices(ex_dates, drop=1.0), divs, 5, '2024-11-07')
    assert dp.short_play_verdict(trades)['best_exit'] == dp.SHORT_EXIT_HOLD


def test_short_play_verdict_skips_losers_and_needs_enough_trades():
    ex_dates = ['2020-06-15', '2021-06-15', '2022-06-15', '2023-06-15']
    dates = pd.bdate_range('2019-01-01', '2024-12-31')
    falling = pd.DataFrame({'date': dates, 'close': np.linspace(200, 100, len(dates))})
    divs = pd.DataFrame({'date': ex_dates, 'dividend': 0.01})

    trades = dp.short_play_trades(falling, divs, 5, '2024-11-07', buy_fee_pct=0.15, sell_fee_pct=0.25)
    assert dp.short_play_verdict(trades)['verdict'] == dp.VERDICT_SKIP
    assert dp.short_play_verdict(trades.head(2))['verdict'] == dp.VERDICT_FEW
    assert dp.short_play_verdict(trades.iloc[0:0])['verdict'] == dp.VERDICT_FEW
