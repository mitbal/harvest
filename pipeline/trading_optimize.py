"""Weekly job: search each trading tool's setups and publish the ones that pass the gates.

    python -m pipeline.trading_optimize --tool dividend_play

Results go to ``trading_setups`` (one global setup plus per-stock overrides)
with a ``trading_runs`` row recording what was searched.
"""
import argparse
import concurrent.futures
import datetime
import json
import logging
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd

import harvest.dividend_play as dp
import harvest.portfolio_sim as ps
import harvest.position as pos
import harvest.swing as sw
import harvest.track_record as tr
import harvest.trading_store as store
from pipeline import trading_data


logger = logging.getLogger(__name__)

DIVIDEND_PLAY_PRESET = "Balanced"


def _number(value) -> Optional[float]:
    value = float(value)
    return value if np.isfinite(value) else None


def _profit_factor(gains: float, losses: float) -> Optional[float]:
    if losses > 0:
        return gains / losses
    return None if gains <= 0 else float("inf")


def _t_stat(total: float, sum_sq: float, trades: int) -> Optional[float]:
    if trades < 2:
        return None
    mean = total / trades
    variance = (sum_sq - trades * mean ** 2) / (trades - 1)
    if variance <= 0:
        return None
    return float(mean / np.sqrt(variance / trades))


def dividend_play_global_holdout(row) -> dict:
    """Pooled holdout record of the recommended setup across the shortlist."""
    return {
        "level": "global",
        "trades": int(row["Validation Trades"]),
        "win_rate": _number(row["Validation Win Rate"]),
        "avg_trade": _number(row["Validation Avg Trade"]),
        "profit_factor": _number(row["Validation Profit Factor"]),
        "t_stat": _number(row["Validation t-stat"]),
        "avg_days": _number(row["Avg Days"]),
        "return_per_month": _number(row["Return / Month"]),
        "stocks_validated": int(row["Stocks Validated"]),
        "positive_stocks_pct": _number(row["Positive Stocks %"]),
        "setup_score": _number(row["Setup Score"]),
    }


def dividend_play_stock_holdout(row) -> dict:
    """Holdout record of one stock's own best setup."""
    trades = int(row["Validation Trades"])
    return {
        "level": "stock",
        "trades": trades,
        "win_rate": _number(row["Validation Win Rate"]),
        "avg_trade": _number(row["Validation Avg Trade"]),
        "profit_factor": _profit_factor(float(row["Validation Gains"]), float(row["Validation Losses"])),
        "t_stat": _t_stat(float(row["Validation Sum"]), float(row["Validation Sum Sq"]), trades),
        "avg_days": _number(row["Avg Days"]),
        "return_per_month": _number(row["Return / Month"]),
        "train_avg_trade": _number(row["Train Avg Trade"]),
        "stock_setup_score": _number(row["Stock Setup Score"]),
    }


def load_benchmark() -> Optional[pd.Series]:
    """JKSE closes by date, or None when FMP is unavailable (the simulation runs without it)."""
    try:
        return trading_data.load_jkse_index()["close"]
    except Exception:
        logger.exception("JKSE index unavailable; portfolio simulation runs without the benchmark")
        return None


def dividend_play_portfolio(setup: dict, histories: dict, events: dict, start, split, as_of) -> dict:
    """The global setup's holdout trades on every shortlist stock, taken as one account.

    Per-stock setups are left out: they were picked on these same holdout trades, so they
    would flatter the account.
    """
    trades = []
    for symbol, prices in histories.items():
        result = dp.backtest_dividend_play(dp.play_data(prices, events.get(symbol), start, as_of),
                                           **setup, **dp.trade_costs())
        held = result[result["entry_date"] >= split]
        trades.extend(
            {"symbol": symbol, "entry_date": entry, "exit_date": exit_date, "entry_price": price, "return_pct": value}
            for entry, exit_date, price, value in zip(
                held["entry_date"], held["exit_date"], held["entry_price"], held["total_return"],
            )
        )
    trades = pd.DataFrame(trades, columns=ps.TRADE_COLUMNS)
    bars = trading_data.load_ohlcv_histories(
        sorted(trades["symbol"].unique()), split - pd.Timedelta(days=2 * ps.LIQUIDITY_DAYS + 10),
    ) if not trades.empty else {}
    return ps.simulate_portfolio(trades, bars, benchmark=load_benchmark(), start=split, end=as_of)


def _portfolio_or_error(simulate, *args) -> Optional[dict]:
    """Run a portfolio simulation; a failure is recorded in the run stats without failing the run."""
    try:
        return simulate(*args)
    except Exception as exc:
        logger.exception("Portfolio simulation failed")
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def dividend_play(client, as_of=None, preset: str = DIVIDEND_PLAY_PRESET) -> dict:
    """Search Dividend Play setups on the default shortlist and publish those that pass.

    Uses the page's defaults: shortlist filters, history from 2015, the latest
    30% of ex-dates held out, default costs and the same holdout gates. The
    global setup is published only when one qualifies; per-stock setups when a
    stock's own best setup passes the stock gates.
    """
    as_of = pd.Timestamp(as_of or datetime.date.today()).normalize()
    run_id = store.start_run(client, "dividend_play", "optimize", as_of)
    started = time.monotonic()
    try:
        events = trading_data.load_dividend_events(client)
        universe = trading_data.load_universe()
        shortlist, eligible = dp.build_shortlist(universe, events)
        symbols = shortlist["stock"].tolist()
        if not symbols:
            raise RuntimeError("The Dividend Play shortlist is empty")

        start = pd.Timestamp(dp.DEFAULT_START)
        histories = trading_data.load_price_histories(
            symbols, start - pd.Timedelta(days=dp.PRICE_WARMUP_DAYS),
        )
        setups = dp.build_setup_grid(**dp.SEARCH_PRESETS[preset])
        split = dp.holdout_split_date(start, as_of, dp.DEFAULT_VALIDATION_PCT)
        costs = dp.trade_costs()

        results = []
        for symbol in symbols:
            if symbol not in histories:
                continue
            data = dp.play_data(histories[symbol], events.get(symbol), start, as_of)
            results.extend(dp.evaluate_stock_setups(symbol, data, setups, split, costs))
        if not results:
            raise RuntimeError("No Dividend Play backtests were produced")
        results = pd.DataFrame(results)

        setup_df = dp.summarize_setups(results, setups, dp.MIN_PROFIT_FACTOR, dp.MIN_T_STAT)
        qualified, min_stocks, min_trades = dp.qualify_setups(setup_df, results)
        best_stock = dp.best_stock_setups(
            results, setups, dp.MIN_STOCK_VALIDATION_TRADES, dp.MIN_STOCK_VALIDATION_WIN_RATE,
        )

        published = []
        if not qualified.empty:
            top = qualified.iloc[0]
            published.append({
                "scope": "global",
                "params": dp.setup_from_row(top),
                "holdout": dividend_play_global_holdout(top),
            })
        for _, row in best_stock.iterrows():
            published.append({
                "scope": row["Symbol"],
                "params": dp.setup_from_row(row),
                "holdout": dividend_play_stock_holdout(row),
            })
        store.write_setups(client, "dividend_play", published, run_id)
        portfolio = _portfolio_or_error(
            dividend_play_portfolio, published[0]["params"], histories, events, start, split, as_of,
        ) if not qualified.empty else None

        stats = {
            "preset": preset,
            "start": start.date().isoformat(),
            "holdout_from": split.date().isoformat(),
            "costs": costs,
            "eligible_stocks": int(eligible),
            "shortlist": len(symbols),
            "stocks_with_prices": len(histories),
            "stocks_tested": int(results["Symbol"].nunique()),
            "setups_searched": len(setups),
            "setups_passing_gates": int(setup_df["Passes Gates"].sum()),
            "required_validated_stocks": min_stocks,
            "required_holdout_trades": min_trades,
            "global_setup": None if qualified.empty else dp.format_setup(published[0]["params"]),
            "stock_setups": int(len(best_stock)),
            "portfolio": portfolio,
            "duration_seconds": round(time.monotonic() - started, 1),
        }
        store.finish_run(client, run_id, "ok", stats)
        return stats
    except Exception as exc:
        store.finish_run(client, run_id, "failed", {"error": f"{type(exc).__name__}: {exc}"[:500]})
        raise


SWING_PRESET = "Balanced"
SWING_HISTORY_YEARS = 7      # 3 years of training before a 3-year walk-forward, plus warm-up
SWING_HOLDOUT_YEARS = 3
# Shared with the track record, so live outcomes pay the same costs as the backtest.
SWING_COSTS = tr.SWING_COSTS
INDICATOR_WARMUP_DAYS = 400


def regime_stats(trades: pd.DataFrame, regime: pd.Series) -> dict:
    """Walk-forward trade statistics split by the market regime at entry ('bull' / 'bear')."""
    if trades.empty:
        return {}
    labels = (regime.reindex(pd.to_datetime(trades["entry_date"]), method="ffill").fillna("bear").to_numpy()
              if not regime.empty else np.full(len(trades), "bear"))
    return {
        str(label): {key: _number(value) if isinstance(value, float) else value
                     for key, value in sw.trade_stats(group["return_pct"]).items()}
        for label, group in trades.groupby(labels)
    }


def _swing_raw_inputs(client, as_of: pd.Timestamp, history_start: pd.Timestamp):
    """Dividend events, universe, unadjusted OHLCV cut at ``as_of``, today's shortlist and the JKSE index.

    The shortlist leaves out gorengan: HSC stocks and those ``sw.pumped_stocks``
    flags on these bars (the history covers its two-year window).
    """
    events = trading_data.load_dividend_events(client)
    universe = trading_data.load_universe()
    histories = trading_data.load_ohlcv_histories(
        universe["stock"].tolist(), history_start - pd.Timedelta(days=INDICATOR_WARMUP_DAYS),
    )
    histories = {symbol: frame[frame.index <= as_of] for symbol, frame in histories.items()}
    closes = pd.concat(
        [frame["close"].rename("close").to_frame().assign(symbol=symbol).reset_index()
         for symbol, frame in histories.items()],
        ignore_index=True,
    ) if histories else pd.DataFrame(columns=["symbol", "date", "close"])
    shortlist = sw.build_shortlist(universe, sw.price_volatility(closes), pumped=sw.pumped_stocks(closes))
    index = trading_data.load_jkse_index()
    index = index[index.index <= as_of]
    return events, universe, histories, shortlist, index


def swing_inputs(client, as_of: pd.Timestamp, history_start: pd.Timestamp):
    """Shortlist, dividend-adjusted OHLCV per stock, JKSE regime, breadth and the index close."""
    events, _, histories, shortlist, index = _swing_raw_inputs(client, as_of, history_start)
    adjusted = {
        symbol: sw.dividend_adjust_ohlc(histories[symbol], events.get(symbol))
        for symbol in shortlist["stock"] if symbol in histories
    }
    regime = sw.compute_regime_series(index)
    breadth = sw.build_market_breadth({symbol: frame["close"] for symbol, frame in adjusted.items()})
    return shortlist, adjusted, regime, breadth, index["close"]


def swing_members(eligibility: dict, symbols) -> Optional[pd.DataFrame]:
    """Point-in-time shortlist membership (dates by symbols), or None without eligibility."""
    columns = {symbol: eligibility[symbol] for symbol in symbols if symbol in eligibility}
    if not columns:
        return None
    return pd.concat(columns, axis=1, sort=False).sort_index().astype(object).fillna(False).astype(bool)


def swing_backtest_inputs(client, as_of: pd.Timestamp, history_start: pd.Timestamp):
    """Inputs for a backtest on a point-in-time universe instead of today's shortlist.

    Returns today's shortlist, dividend-adjusted OHLCV for every stock that met
    the shortlist rules on some day since ``history_start``, each universe
    stock's eligibility by date (``sw.point_in_time_eligibility`` on unadjusted
    bars), the JKSE regime, breadth over that day's eligible stocks and the
    index close.
    """
    events, universe, histories, shortlist, index = _swing_raw_inputs(client, as_of, history_start)
    market_caps = (universe.drop_duplicates("stock", keep="last").set_index("stock")["mktCap"]
                   if "mktCap" in universe.columns else pd.Series(dtype=float))
    eligibility = {
        symbol: sw.point_in_time_eligibility(frame, market_caps.get(symbol, np.nan), symbol=symbol)
        for symbol, frame in histories.items()
    }
    adjusted = {
        symbol: sw.dividend_adjust_ohlc(histories[symbol], events.get(symbol))
        for symbol, eligible in eligibility.items()
        if eligible[eligible.index >= history_start].any()
    }
    regime = sw.compute_regime_series(index)
    breadth = sw.build_market_breadth(
        {symbol: frame["close"] for symbol, frame in adjusted.items()},
        members=swing_members(eligibility, adjusted),
    )
    return shortlist, adjusted, eligibility, regime, breadth, index["close"]


def swing(client, as_of=None, preset: str = SWING_PRESET) -> dict:
    """Search swing setups on the default shortlist and publish those that pass walk-forward.

    Each strategy family is walked forward on its own and every family whose
    record passes the gates is published as a shortlist-wide setup (the
    playbook, best first; see ``sw.walk_forward_playbook``), so the scan has
    several setups to draw daily plans from. Per-stock overrides must beat the
    best setup on their own holdout with a t-stat corrected for the number of
    combinations tried, and are searched only for stocks on today's shortlist.

    The universe is point in time: a setup counts only on a day the stock met
    the shortlist rules (``sw.point_in_time_eligibility``), so stocks that later
    left the list are included and recent arrivals are not backtested over years
    they would not have been on it. Gorengan are out: today's HSC list on every
    date, and a pumped stock for two years after its pump. Companies delisted
    since are still missing, as the universe is today's listed companies.
    """
    as_of = pd.Timestamp(as_of or datetime.date.today()).normalize()
    run_id = store.start_run(client, "swing", "optimize", as_of)
    started = time.monotonic()
    try:
        history_start = as_of - pd.DateOffset(years=SWING_HISTORY_YEARS)
        split = as_of - pd.DateOffset(years=SWING_HOLDOUT_YEARS)
        shortlist, histories, eligibility, regime, breadth, benchmark = swing_backtest_inputs(
            client, as_of, history_start,
        )
        if not histories:
            raise RuntimeError("The swing shortlist has no price history")
        combos = sw.preset_combos(preset)
        momentum = sw.build_momentum_percentiles(
            {symbol: frame["close"] for symbol, frame in histories.items()},
            {int(c[1]) for c in combos if c[0] == sw.STRATEGY_CROSS_MOMENTUM},
            members=swing_members(eligibility, histories),
        )

        results, trades, statuses = [], [], {}
        for symbol, frame in histories.items():
            rows, status = sw.evaluate_stock_strategies(
                symbol, frame, regime, combos, split,
                SWING_COSTS["buy_fee"], SWING_COSTS["sell_fee"], SWING_COSTS["sell_tax"],
                benchmark, {lookback: ranks[symbol] for lookback, ranks in momentum.items() if symbol in ranks},
                breadth=breadth, slippage_ticks=SWING_COSTS["slippage_ticks"], trades_out=trades,
                eligible=eligibility.get(symbol),
            )
            results.extend(rows)
            statuses[status] = statuses.get(status, 0) + 1
        if not results:
            raise RuntimeError("No swing backtests were produced")
        results = pd.DataFrame(results)
        trades = pd.DataFrame(trades)

        # Across every family: the honest record of the search, published or not.
        forward = sw.walk_forward(trades, split, as_of)
        record = forward["record"]
        # Every family's record, published or not, so a run can be reviewed later.
        scored = sw.walk_forward_families(trades, combos, split, as_of)
        families = sw.walk_forward_playbook(trades, combos, split, as_of, scored=scored)
        published, stock_setups = [], {}
        for rank, family in enumerate(families):
            published.append({
                "scope": sw.playbook_scope(rank),
                "params": sw.combo_setup(combos[family["final_combo"]]),
                "holdout": {"level": "global", "method": "walk_forward", **family["record"],
                            "by_regime": regime_stats(family["trades"], regime), "folds": family["folds"]},
            })
        if published:
            # The scan only plans today's shortlist, so overrides for other stocks would never be used.
            stock_setups = sw.select_stock_strategies(
                results[results["Symbol"].isin(shortlist["stock"])], published[0]["params"],
                min_t_stat=sw.required_t_stat(len(combos)),
            )
            for symbol, chosen in stock_setups.items():
                published.append({
                    "scope": symbol,
                    "params": {key: chosen[key] for key in sw.SETUP_KEYS},
                    "holdout": {
                        "level": "stock", "method": "holdout",
                        "trades": chosen["validation_trades"],
                        "win_rate": chosen["validation_win_rate"],
                        "avg_trade": chosen["validation_avg_trade"],
                        "t_stat": chosen["validation_t_stat"],
                        "return_uplift": chosen["return_uplift"],
                    },
                })
        store.write_setups(client, "swing", published, run_id)
        # The published playbook's walk-forward trades taken as one account; without a
        # playbook, the search-wide walk-forward's trades: the honest record of the search.
        offered = (pd.concat([family["trades"] for family in families], ignore_index=True)
                   if families else forward["trades"])
        portfolio = _portfolio_or_error(
            lambda: ps.simulate_portfolio(offered, histories, benchmark=benchmark, start=split, end=as_of),
        ) if not offered.empty else None

        stats = {
            "preset": preset,
            "history_start": history_start.date().isoformat(),
            "holdout_from": split.date().isoformat(),
            "universe": "point_in_time",
            "shortlist": len(shortlist),
            "stocks_eligible_today": sum(
                1 for eligible in eligibility.values() if len(eligible) and bool(eligible.iloc[-1])
            ),
            "stocks_with_prices": len(histories),
            "statuses": statuses,
            "combinations": len(combos),
            "walk_forward": record,
            "walk_forward_choices": [fold["combo"] for fold in forward["folds"]],
            "global_setup": (sw.format_strategy_params(*[published[0]["params"][k] for k in SETUP_PARAM_KEYS])
                             if published else None),
            "playbook": [
                {"scope": setup["scope"], "strategy_type": setup["params"]["strategy_type"],
                 **{key: setup["holdout"][key] for key in ("trades", "win_rate", "avg_trade", "profit_factor", "t_stat")}}
                for setup in published if sw.is_global_scope(setup["scope"])
            ],
            "required_family_t_stat": round(sw.required_t_stat(len({c[0] for c in combos})), 2),
            "families": [sw.family_summary(family, combos) for family in scored],
            "stock_setups": len(stock_setups),
            "required_stock_t_stat": round(sw.required_t_stat(len(combos)), 2),
            # Sessions the published playbook bought on in the walk-forward: how often plans appear.
            "playbook_entry_days": (int(pd.to_datetime(offered["entry_date"]).dt.normalize().nunique())
                                    if families else 0),
            "portfolio": portfolio,
            "duration_seconds": round(time.monotonic() - started, 1),
        }
        store.finish_run(client, run_id, "ok", stats)
        return stats
    except Exception as exc:
        store.finish_run(client, run_id, "failed", {"error": f"{type(exc).__name__}: {exc}"[:500]})
        raise


SETUP_PARAM_KEYS = ("strategy_type", "param_a", "param_b", "param_c", "param_d")
# ── Long Term ───────────────────────────────────────────────────────────── #
# Nothing is searched: the job backtests the published screen and stores its
# yearly record with it, so the page can show how the screen would have done.

# Companies this size today make up the base set; each year the backtest
# re-selects by that year's market cap, so today's size doesn't pick the winners.
LONG_TERM_BASE_MIN_CAP = 0.5
LONG_TERM_BASE_MAX = 400
LONG_TERM_PRICE_START = "2010-01-01"


def long_term_inputs(
    profiles: pd.DataFrame, histories: dict[str, pd.DataFrame], dividends: Optional[dict] = None,
) -> tuple[dict, dict]:
    """Backtest inputs per symbol, plus the symbols whose statements could not be fetched.

    ``dividends`` (ex-dates and amounts by symbol) lets the backtest count total returns.
    """
    def fetch(symbol: str) -> dict:
        financials, statements = trading_data.load_long_term_fundamentals(symbol)
        return {"financials": financials, "statements": statements}

    inputs, failed = {}, {}
    symbols = [s for s in profiles.index if s in histories]
    with concurrent.futures.ThreadPoolExecutor(max_workers=pos.SCAN_WORKERS) as executor:
        futures = {executor.submit(fetch, symbol): symbol for symbol in symbols}
        for future in concurrent.futures.as_completed(futures):
            symbol = futures[future]
            try:
                fundamentals = future.result()
            except Exception as exc:
                failed[symbol] = f"{type(exc).__name__}: {exc}"[:200]
                continue
            inputs[symbol] = {
                "prices": histories[symbol],
                "dividends": (dividends or {}).get(symbol),
                "profile": profiles.loc[symbol, ["companyName", "sector", "industry"]].to_dict(),
                **fundamentals,
            }
    return inputs, failed


def long_term_record(result: dict) -> dict:
    """The backtest as stored with the published screen: summary plus one entry per year."""
    years = [
        {
            "start": row["start"].isoformat(),
            "end": row["end"].isoformat(),
            "complete": bool(row["complete"]),
            "analyzed": int(row["analyzed"]),
            "passed": int(row["passed"]),
            "holdings": row["holdings"],
            "portfolio": row["portfolio"],
            "universe": None if pd.isna(row["universe"]) else row["universe"],
            "benchmark": row["benchmark"],
        }
        for _, row in result["years"].iterrows()
    ]
    return {
        "method": "yearly_rebalance",
        "rebalance": "first session in April",
        "costs_pct": pos.BACKTEST_ROUND_TRIP_COST,
        "reporting_lag_days": {"interim": pos.INTERIM_LAG_DAYS, "annual": pos.ANNUAL_LAG_DAYS},
        **result["summary"],
        "per_year": years,
    }


def long_term(client, as_of=None) -> dict:
    """Backtest the published Long Term screen and publish it with its record."""
    started = time.monotonic()
    as_of = pd.Timestamp(as_of or datetime.date.today()).normalize()
    run_id = store.start_run(client, "long_term", "optimize", as_of)
    try:
        screen = dict(pos.PUBLISHED_SCREEN)
        universe = trading_data.load_long_term_universe()
        base = pos.select_universe(universe, LONG_TERM_BASE_MIN_CAP, LONG_TERM_BASE_MAX)
        histories = trading_data.load_price_histories(base.index.tolist(), LONG_TERM_PRICE_START)
        histories = {symbol: frame[frame["date"] <= as_of] for symbol, frame in histories.items()}
        inputs, failed = long_term_inputs(base, histories, trading_data.load_dividend_events(client))
        benchmark = trading_data.load_jkse_index()["close"]
        result = pos.backtest_screen(
            inputs, benchmark[benchmark.index <= as_of], screen, start_year=pos.BACKTEST_START_YEAR,
        )
        record = long_term_record(result)
        store.write_setups(client, "long_term", [{"scope": "global", "params": screen, "holdout": record}], run_id)
        stats = {
            "as_of": as_of.date().isoformat(),
            "base": len(base),
            "with_prices": len(histories),
            "with_statements": len(inputs),
            "failed": len(failed),
            "failed_symbols": dict(sorted(failed.items())[:20]),
            **{key: value for key, value in record.items() if key != "per_year"},
            "duration_seconds": round(time.monotonic() - started, 1),
        }
        store.finish_run(client, run_id, "ok", stats)
        return stats
    except Exception as exc:
        store.finish_run(client, run_id, "failed", {"error": f"{type(exc).__name__}: {exc}"[:500]})
        raise


TOOLS = {"dividend_play": dividend_play, "swing": swing, "long_term": long_term}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Search and publish trading setups")
    parser.add_argument("--tool", choices=sorted(TOOLS), required=True)
    parser.add_argument("--as-of", help="Date to optimize as of (YYYY-MM-DD), default today")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        trading_data.validate_environment()
        stats = TOOLS[args.tool](trading_data.get_supabase_client(), as_of=args.as_of)
        logger.info("Optimize summary for %s: %s", args.tool, json.dumps(stats, sort_keys=True, default=str))
        return 0
    except Exception:
        logger.exception("Optimize job failed for %s", args.tool)
        return 1


if __name__ == "__main__":
    from pipeline.log_setup import configure_logging

    configure_logging()
    sys.exit(main())
