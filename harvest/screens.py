"""Screener filters: one registry drives the filter bar, the URL and the quick-screen presets.

Each filter is a ``FilterSpec``. The screener page draws a chip for every active filter, the
"Add filter" picker lists the rest, and the URL carries one query param per filter, so adding a
filter is one entry in ``FILTERS``.

Active filters are a plain dict, ``{filter key: value}``. Two stages apply them:

- ``universe`` filters (Syariah, ownership) run before ranking, so Rank is recomputed within the
  stocks they keep: they define the investable set.
- ``view`` filters run after ranking and only hide rows, so Rank stays relative to the full list.

URL params are relative to ``DEFAULT_FILTERS``: a filter at its default value has no param, a
changed value is written as its value, and a default filter the user removed is written as
``off``. That keeps links such as ``/stock_picker?syariah=1`` (from the static list pages) opening
on the default view plus the Syariah filter.
"""
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from harvest.dscore import STATE_OWNED_TAGS

MARKETS = ('JKSE', 'S&P500')
OFF = 'off'


@dataclass(frozen=True)
class FilterSpec:
    key: str                      # also the URL param name
    label: str                    # shown in the "Add filter" picker and the chip editor
    group: str                    # picker grouping
    kind: str                     # 'min', 'max', 'multi', 'choice' or 'flag'
    stage: str                    # 'universe' (before ranking) or 'view' (after ranking)
    columns: tuple                # the filter is offered only when the table has all of these
    test: Callable[[pd.DataFrame, Any], pd.Series]
    chip: Callable[[Any], str]
    default: Any = None           # value when added from the picker; a {market: value} dict is allowed
    markets: tuple = MARKETS
    unit: str = ''
    step: float | int | None = None
    min_value: float | int | None = None
    max_value: float | int | None = None
    choices: dict = field(default_factory=dict)   # 'choice' filters: value -> label
    help: str = ''

    def available(self, market, columns):
        return market in self.markets and all(c in columns for c in self.columns)

    def default_for(self, market):
        return _for_market(self.default, market)

    def encode(self, value):
        if self.kind in ('min', 'max'):
            return f'{value:g}'
        if self.kind == 'multi':
            return '|'.join(sorted(value))
        if self.kind == 'flag':
            return '1'
        return str(value)

    def decode(self, raw):
        """The value a query param stands for, or None when it is not valid for this filter."""
        raw = str(raw).strip()
        if self.kind in ('min', 'max'):
            try:
                value = float(raw)
            except ValueError:
                return None
            if value != value:  # NaN
                return None
            if self.min_value is not None and value < self.min_value:
                return None
            if self.max_value is not None and value > self.max_value:
                return None
            return int(value) if isinstance(self.step, int) else value
        if self.kind == 'multi':
            values = sorted({part.strip() for part in raw.split('|') if part.strip()})
            return values or None
        if self.kind == 'choice':
            return raw if raw in self.choices else None
        if self.kind == 'flag':
            return True if raw == '1' else None
        return None


def _for_market(value, market):
    return value.get(market) if isinstance(value, dict) else value


def _fmt(value):
    return f'{value:g}' if isinstance(value, float) else str(value)


def _sector_chip(values):
    if not values:
        return 'Sector: any'
    if len(values) <= 2:
        return 'Sector: ' + ', '.join(values)
    return f'Sector: {values[0]} +{len(values) - 1}'


def _all_rows(df):
    return pd.Series(True, index=df.index)


FILTERS = [
    FilterSpec(
        key='syariah', label='Syariah only', group='Classification', kind='flag', stage='universe',
        columns=('is_syariah',), markets=('JKSE',), default=True,
        test=lambda df, v: df['is_syariah'].eq(True),
        chip=lambda v: 'Syariah only',
        help='Stocks on the Syariah list. Rank is recomputed among Syariah stocks.',
    ),
    FilterSpec(
        key='ownership', label='No BUMN (+Anak)', group='Classification', kind='choice', stage='universe',
        columns=('state_owned',), markets=('JKSE',), default='swasta',
        choices={'swasta': 'No BUMN (+Anak)'},
        test=lambda df, v: ~df['state_owned'].isin(STATE_OWNED_TAGS),
        chip=lambda v: 'No BUMN (+Anak)',
        help='Hides state-owned companies and their listed subsidiaries. Rank is recomputed without them.',
    ),
    FilterSpec(
        key='sector', label='Sector', group='Classification', kind='multi', stage='view',
        columns=('sector',), default=[],
        test=lambda df, v: df['sector'].isin(v) if v else _all_rows(df),
        chip=_sector_chip,
    ),
    FilterSpec(
        key='payer', label='Pays dividends', group='Dividend', kind='flag', stage='view',
        columns=('yield', 'numDividendYear'), default=True,
        test=lambda df, v: (df['yield'] > 0) & (df['numDividendYear'] >= 1),
        chip=lambda v: 'Pays dividends',
        help='Has a dividend yield and at least one year of dividends.',
    ),
    FilterSpec(
        key='yield', label='Dividend yield', group='Dividend', kind='min', stage='view',
        columns=('yield',), default={'JKSE': 5.0, 'S&P500': 3.0},
        unit='%', step=0.5, min_value=0.0, max_value=30.0,
        test=lambda df, v: df['yield'] >= v,
        chip=lambda v: f'Yield ≥ {_fmt(v)}%',
    ),
    FilterSpec(
        key='years', label='Years paid', group='Dividend', kind='min', stage='view',
        columns=('numDividendYear',), default=10,
        unit='years', step=1, min_value=0, max_value=50,
        test=lambda df, v: df['numDividendYear'] >= v,
        chip=lambda v: f'Paid ≥ {v} yrs',
        help='Number of years with a dividend.',
    ),
    FilterSpec(
        key='pe', label='P/E', group='Valuation', kind='max', stage='view',
        columns=('peRatio',), default=15.0,
        step=1.0, min_value=1.0, max_value=500.0,
        test=lambda df, v: (df['peRatio'] > 0) & (df['peRatio'] <= v),
        chip=lambda v: f'P/E ≤ {_fmt(v)}',
        help='Loss-making stocks (P/E of 0 or below) are hidden.',
    ),
]
SPECS = {spec.key: spec for spec in FILTERS}

# The view the screener opens on: dividend payers with P/E at most 20
DEFAULT_FILTERS = {'payer': True, 'pe': 20.0}

# Quick screens, in display order. Values may be {market: value}; a preset is offered only in
# markets where all of its filters are available.
PRESETS = {
    'Default': DEFAULT_FILTERS,
    'High yield': {'payer': True, 'yield': {'JKSE': 6.0, 'S&P500': 4.0}},
    'Consistent': {'payer': True, 'years': 10},
    'Cheap': {'payer': True, 'pe': 10.0},
    'Syariah': {**DEFAULT_FILTERS, 'syariah': True},
    'All stocks': {},
}


def available_filters(market, columns):
    """The filters the screener can offer for this market and table, in registry order."""
    return [spec for spec in FILTERS if spec.available(market, columns)]


def resolve(filters, market, columns):
    """``filters`` with per-market values picked and filters this market or table lacks dropped."""
    resolved = {}
    for key, value in filters.items():
        spec = SPECS.get(key)
        if spec is None or not spec.available(market, columns):
            continue
        value = _for_market(value, market)
        if value is not None:
            resolved[key] = value
    return resolved


def defaults(market, columns):
    return resolve(DEFAULT_FILTERS, market, columns)


def presets_for(market, columns):
    """{preset name: resolved filters} for the presets every filter of which is available here."""
    offered = {}
    for name, filters in PRESETS.items():
        resolved = resolve(filters, market, columns)
        if len(resolved) == len(filters):
            offered[name] = resolved
    return offered


def _normalized(filters):
    return {key: sorted(value) if isinstance(value, list) else value for key, value in filters.items()}


def matching_preset(active, presets):
    """The name of the preset ``active`` equals, or None for a custom screen."""
    target = _normalized(active)
    for name, filters in presets.items():
        if _normalized(filters) == target:
            return name
    return None


def from_params(params, market, columns):
    """Active filters for a URL: the defaults, changed by each filter's query param."""
    active = defaults(market, columns)
    for spec in available_filters(market, columns):
        raw = params.get(spec.key)
        if raw is None:
            continue
        if str(raw).strip().lower() == OFF:
            active.pop(spec.key, None)
            continue
        value = spec.decode(raw)
        if value is not None:
            active[spec.key] = value
    return active


def to_params(active, market, columns):
    """{param: value or None} for every filter of this market; None means drop the param."""
    base = defaults(market, columns)
    params = {}
    for spec in FILTERS:
        if market not in spec.markets:
            continue
        value = active.get(spec.key)
        default = base.get(spec.key)
        if _normalized({spec.key: value}) == _normalized({spec.key: default}):
            params[spec.key] = None
        elif value is None:
            params[spec.key] = OFF
        else:
            params[spec.key] = spec.encode(value)
    return params


def param_names():
    return [spec.key for spec in FILTERS]


def apply(df, active, stage):
    """Rows of ``df`` that pass every active filter of ``stage``; filters whose columns are missing are skipped."""
    mask = _all_rows(df)
    for key, value in active.items():
        spec = SPECS.get(key)
        if spec is None or spec.stage != stage or not all(c in df.columns for c in spec.columns):
            continue
        mask &= spec.test(df, value).fillna(False).astype(bool)
    return df[mask]
