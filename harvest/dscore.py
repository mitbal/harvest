"""The screener's Dividend Score (DScore) and ranking, without Streamlit.

The Ranking Screener page (``apps/screener/stock_picker.py``) and the static list pages
(``harvest/seo_screener.py``) both rank with ``score_table``, so a stock has the same rank in both.
"""
import numpy as np
import pandas as pd

import harvest.data as hd


PROJECTION_HORIZON_YRS = 5   # Number of forecast years for dividend extrapolation
NORMAL_MARGIN_BUFFER = 1.25
SUSTAINABLE_PAYOUT_RATIO = 0.80
# Market cap at which the small-cap discount in DScore is 50%, in the table's currency.
# IDR 3T is roughly USD 200M, so both markets discount the same economic size.
MC_PENALTY_MIDPOINT = {'IDR': 3_000_000_000_000, 'USD': 200_000_000}
# Share of the score a stock keeps after cutting its whole dividend, in Growth
SOFT_CUT_FLOOR = 0.25
# Share of the score a stock keeps after cutting its whole dividend, in Income
INCOME_CUT_FLOOR = 0.75
# Income's yield cap in percent: higher than the 12% used elsewhere because Income leads with yield
INCOME_MAX_YIELD = 15
# Paying years before a stock counts in full, in Income and Potential
INCOME_SEASONING_YRS = 3
GROWTH_MAX_DIV_GROWTH = 0.15
GROWTH_MIN_DIV_YEARS = 5
GROWTH_MIN_YIELD = 1.0

# state_owned tags of state-owned companies and their listed subsidiaries
STATE_OWNED_TAGS = ['BUMN', 'Anak BUMN']


def filter_ownership(df, ownership):
    """'bumn' keeps state-owned companies and their subsidiaries, 'swasta' drops them, anything else keeps all.

    Tables without the state_owned column (S&P 500, old caches) are returned as they are.
    """
    if ownership not in ('bumn', 'swasta') or 'state_owned' not in df.columns:
        return df
    owned = df['state_owned'].isin(STATE_OWNED_TAGS)
    return df[owned] if ownership == 'bumn' else df[~owned]


def score_table(df, mc_midpoint, rank_by='Balanced'):
    """Add DScore and Rank (1 = best) to a score table, sorted by rank; return columns become percent values.

    Filter the table before calling this to rank within the filtered list, as the Syariah and
    ownership filters do.
    """
    df = df.copy()

    df['marginTTM'] = df['earningTTM'] / df['revenueTTM'] * 100
    df['mc_penalty'] = 1 / (1 + np.exp(-2 * (df['mktCap'] / mc_midpoint - 1)))

    df['maximumCutPct'] = df['maximumCutPct'].apply(lambda x: min(x, 0) * -1)
    df['max10CutPct']   = df['max10CutPct'].apply(lambda x: min(x, 0) * -1)
    # Score on every 10y cut compounded. Tables without cum10CutPct fall back to the worst cut.
    if 'cum10CutPct' in df.columns:
        df['cum10CutPct'] = df['cum10CutPct'].fillna(df['max10CutPct'] * -1).apply(lambda x: min(x, 0) * -1)
        score_cut_pct = df['cum10CutPct']
    else:
        score_cut_pct = df['max10CutPct']

    return_cols = ['return_7d', 'return_1m', 'return_1y', 'return_10y', 'total_return_1y', 'total_return_10y']
    for col in return_cols:
        if col in df.columns:
            df[col] = df[col] * 100

    # ------------------------------------------------------------------
    # Dividend Score: risk-adjusted projected forward yield
    # ------------------------------------------------------------------
    is_payer = df['yield'] > 0

    # Score the smoothed dividend so a one-off spike paid as an ordinary dividend (e.g.
    # disposal proceeds) doesn't count in full. Tables without scoreDiv fall back to lastDiv.
    score_div = df['scoreDiv'].fillna(df['lastDiv']) if 'scoreDiv' in df.columns else df['lastDiv']
    score_yield = df['yield'] * (score_div / df['lastDiv'].replace(0, np.nan)).fillna(1.0)

    # 1. Projected forward yield: fractional dividend growth capped at +5%/yr and
    #    floored at -20%/yr, so dividend cutters degrade gracefully instead of
    #    having the whole score clip to 0.
    # Capped at 1: dividend history can predate the listed IPO date (spin-offs, relistings),
    #    which would otherwise push the growth boost past its cap.
    reliability = (df['positiveYear'] / df['numOfYear'].replace(0, np.nan)).fillna(1.0).clip(upper=1.0)
    growth_rate = (df['avgFlatAnnualDivIncrease'] / score_div.replace(0, np.nan)).clip(
        hd.DIV_PROJECTION_MIN_GROWTH, hd.DIV_PROJECTION_MAX_GROWTH).fillna(0)
    proj_div    = score_div * (1 + growth_rate * PROJECTION_HORIZON_YRS * reliability)
    fwd_yield   = (proj_div / df['price'].replace(0, np.nan) * 100).clip(lower=0)

    # 2. Single maturity factor (replaces the previous double-counted pair that
    #    discounted a 5-year payer's yield by ~90%)
    maturity = 1 - np.exp(-df['numDividendYear'] / 10)

    # 3. Normalize earnings when the current net margin materially exceeds its
    #    historical median. This prevents disposal gains and other one-off income from
    #    making a proceeds-funded dividend appear sustainably covered. The 3-year median
    #    is used when lower, so a company whose margins have shrunk isn't judged against
    #    its old peak. Tables without recentProfitMargin use the 10-year median alone.
    reported_earnings = pd.to_numeric(df['earningTTM'], errors='coerce')
    revenue_ttm = pd.to_numeric(df['revenueTTM'], errors='coerce')
    historical_margin = pd.to_numeric(df['medianProfitMargin'], errors='coerce') / 100
    normal_margin = historical_margin
    if 'recentProfitMargin' in df.columns:
        recent_margin = pd.to_numeric(df['recentProfitMargin'], errors='coerce') / 100
        normal_margin = np.fmin(historical_margin, recent_margin)
    margin_supported_earnings = revenue_ttm * normal_margin.clip(lower=0) * NORMAL_MARGIN_BUFFER
    can_normalize = (reported_earnings > 0) & (revenue_ttm > 0) & (historical_margin > 0)
    organic_earnings = reported_earnings.where(
        ~can_normalize,
        np.minimum(reported_earnings, margin_supported_earnings),
    )

    dividend_cash = (
        pd.to_numeric(score_yield, errors='coerce')
        / 100
        * pd.to_numeric(df['mktCap'], errors='coerce')
    )
    organic_payout = dividend_cash / organic_earnings.where(organic_earnings > 0)
    sustain = (1 / np.maximum(1, organic_payout / SUSTAINABLE_PAYOUT_RATIO)).fillna(0)

    # 4. A profit increase is treated as organic only to the extent that revenue
    #    confirms it. This removes the score boost from income spikes without sales
    #    growth while preserving downside from either declining measure.
    organic_growth = np.minimum(
        pd.to_numeric(df['revenueGrowthTTM'], errors='coerce'),
        pd.to_numeric(df['netIncomeGrowthTTM'], errors='coerce'),
    )
    growth_adj = (1 + organic_growth.clip(-100, 25) / 100).fillna(1.0)

    # 5. Yield capped at 12% so distressed high-yielders can't dominate on yield alone.
    balanced_score = (
        np.minimum(fwd_yield, 12)
        * maturity
        * (100 - score_cut_pct) / 100
        * df['mc_penalty']
        * growth_adj
        * sustain
        * is_payer  # gate: zero-yield stocks always score 0, below any payer
    )

    # Income and Growth reuse the factors above with a different lead: Income leads with the
    # yield, Growth with dividend growth. Past cuts are a haircut rather than a gate: one
    # skipped year in ten zeroes the Balanced score, which would hide most of the
    # high-yielders that Income exists to surface.
    seasoning = (df['numDividendYear'] / INCOME_SEASONING_YRS).clip(upper=1)
    if rank_by == 'Potential':
        # Judge the latest dividend against earnings instead of history: no cut penalty and
        # no spike smoothing, but only the part that normalized earnings cover counts, so a
        # dividend funded by a one-off gain or a peak-cycle margin is still marked down.
        latest_yield = pd.to_numeric(df['yield'], errors='coerce')
        latest_payout = latest_yield / 100 * pd.to_numeric(df['mktCap'], errors='coerce') / organic_earnings.where(
            organic_earnings > 0)
        covered_yield = latest_yield * (1 / np.maximum(1, latest_payout / SUSTAINABLE_PAYOUT_RATIO)).fillna(0)
        df['DScore'] = (
            np.minimum(covered_yield, 12) * growth_adj * np.sqrt(df['mc_penalty']) * seasoning * is_payer
        )
    elif rank_by == 'Income':
        # Company size is not discounted: Income is the highest covered paycheck regardless of
        # company size. Size and a clean record are what Balanced rewards.
        income_yield = np.minimum(pd.to_numeric(score_yield, errors='coerce'), INCOME_MAX_YIELD)
        income_cut_haircut = INCOME_CUT_FLOOR + (1 - INCOME_CUT_FLOOR) * (100 - score_cut_pct) / 100
        df['DScore'] = income_yield * sustain * income_cut_haircut * seasoning * is_payer
    elif rank_by == 'Growth':
        raise_share = (df['positiveYear'] / df['numDividendYear'].replace(0, np.nan)).clip(0, 1).fillna(0)
        div_growth = (df['avgFlatAnnualDivIncrease'] / score_div.replace(0, np.nan)).clip(
            upper=GROWTH_MAX_DIV_GROWTH).fillna(0)
        # The score leads with dividend growth alone; on high-yield markets adding the yield
        # made the list a copy of Balanced. The yield only gates: the floor keeps token payers
        # from ranking on growth alone.
        cut_haircut = SOFT_CUT_FLOOR + (1 - SOFT_CUT_FLOOR) * (100 - score_cut_pct) / 100
        eligible = (
            (div_growth > 0)
            & (df['numDividendYear'] >= GROWTH_MIN_DIV_YEARS)
            & (df['yield'] >= GROWTH_MIN_YIELD)
        )
        df['DScore'] = (
            100 * div_growth * raise_share
            * sustain
            * growth_adj
            * np.sqrt(cut_haircut * df['mc_penalty'])
            * eligible
        )
    else:
        df['DScore'] = balanced_score

    df['DScore'] = df['DScore'].clip(lower=0)  # safety net: score should never be negative

    # Lexicographic ranking: dividend payers (yield > 0) always rank above non-payers,
    # even when a payer's DScore is clipped to 0 (e.g. past dividend cuts) and would
    # otherwise tie arbitrarily with zero-yield stocks. A negligible epsilon keeps the
    # displayed score strictly positive for payers so score order matches rank order.
    df['_is_payer'] = df['yield'] > 0
    df['DScore'] = df['DScore'] + df['_is_payer'] * 1e-6
    df = df.fillna(0).sort_values(['_is_payer', 'DScore'], ascending=False)
    df = df.drop(columns='_is_payer')
    df.insert(0, 'Rank', range(1, len(df) + 1))
    return df
