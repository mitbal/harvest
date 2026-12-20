import pandas as pd

from harvest import screens

JKSE_COLUMNS = ['is_syariah', 'state_owned', 'sector', 'yield', 'numDividendYear', 'peRatio']
US_COLUMNS = ['sector', 'yield', 'numDividendYear', 'peRatio']


def _table():
    return pd.DataFrame(
        {
            'is_syariah': [True, False, True, True],
            'state_owned': ['BUMN', 'Swasta', 'Anak BUMN', 'Swasta'],
            'sector': ['Energy', 'Financials', 'Energy', 'Consumer'],
            'yield': [8.0, 6.0, 0.0, 3.0],
            'numDividendYear': [12, 20, 0, 5],
            'peRatio': [5.0, 9.0, -3.0, 25.0],
        },
        index=['PTBA.JK', 'BBRI.JK', 'XXXX.JK', 'UNVR.JK'],
    )


def test_bare_url_opens_on_the_default_view():
    assert screens.from_params({}, 'JKSE', JKSE_COLUMNS) == screens.DEFAULT_FILTERS


def test_static_page_links_add_to_the_defaults():
    active = screens.from_params({'syariah': '1', 'ownership': 'swasta'}, 'JKSE', JKSE_COLUMNS)

    assert active == {**screens.DEFAULT_FILTERS, 'syariah': True, 'ownership': 'swasta'}


def test_off_removes_a_default_filter_and_invalid_values_are_ignored():
    active = screens.from_params({'pe': 'off', 'yield': 'abc', 'years': '99'}, 'JKSE', JKSE_COLUMNS)

    assert active == {'payer': True}


def test_jkse_only_filters_are_ignored_on_the_us_list():
    assert 'syariah' not in screens.from_params({'syariah': '1'}, 'S&P500', US_COLUMNS)


def test_params_round_trip_and_stay_empty_at_the_defaults():
    active = {'payer': True, 'yield': 6.5, 'years': 10, 'sector': ['Financials', 'Energy'], 'syariah': True}
    params = screens.to_params(active, 'JKSE', JKSE_COLUMNS)

    assert params['pe'] == screens.OFF
    assert params['payer'] is None
    assert params['sector'] == 'Energy|Financials'
    assert screens.from_params({k: v for k, v in params.items() if v}, 'JKSE', JKSE_COLUMNS) == {
        **active, 'sector': ['Energy', 'Financials'],
    }
    assert all(v is None for v in screens.to_params(screens.DEFAULT_FILTERS, 'JKSE', JKSE_COLUMNS).values())


def test_universe_and_view_stages_apply_separately():
    df = _table()
    active = {'syariah': True, 'ownership': 'swasta', 'payer': True, 'pe': 20.0}

    assert screens.apply(df, active, 'universe').index.tolist() == ['UNVR.JK']
    assert screens.apply(df, active, 'view').index.tolist() == ['PTBA.JK', 'BBRI.JK']


def test_filters_without_their_column_are_skipped():
    df = _table().drop(columns=['state_owned'])

    assert len(screens.apply(df, {'ownership': 'swasta'}, 'universe')) == len(df)
    assert 'ownership' not in {s.key for s in screens.available_filters('JKSE', df.columns)}


def test_presets_resolve_per_market_and_match_the_active_filters():
    jkse = screens.presets_for('JKSE', JKSE_COLUMNS)
    us = screens.presets_for('S&P500', US_COLUMNS)

    assert 'Syariah' in jkse and 'Syariah' not in us
    assert jkse['High yield']['yield'] != us['High yield']['yield']
    assert screens.matching_preset({**screens.DEFAULT_FILTERS, 'syariah': True}, jkse) == 'Syariah'
    assert screens.matching_preset({'payer': True, 'pe': 12.0}, jkse) is None


def test_every_filter_encodes_its_default_to_a_value_it_decodes():
    for spec in screens.FILTERS:
        for market in spec.markets:
            default = spec.default_for(market)
            if spec.kind == 'multi' and not default:
                continue
            assert spec.decode(spec.encode(default)) == default, spec.key
