from unittest.mock import MagicMock, patch

import pytest

import harvest.analytics as analytics
import harvest.donations as donations
import harvest.webhooks as webhooks


@pytest.fixture
def st():
    fake = MagicMock(name='st')
    fake.session_state = {}
    with patch.object(analytics, 'st', fake):
        yield fake


def _queue(st):
    return st.session_state.get(analytics._QUEUE_KEY, [])


def test_track_queues_event_without_empty_params(st):
    analytics.track('portfolio_load', method='csv', holdings=3, extra=None)

    [event] = _queue(st)
    assert event['name'] == 'portfolio_load'
    assert event['params'] == {'method': 'csv', 'holdings': 3}
    assert event['id']


def test_track_once_skips_repeats_of_the_same_key(st):
    analytics.track_once('stock_view', 'stock:JKSE:BBCA.JK', symbol='BBCA.JK')
    analytics.track_once('stock_view', 'stock:JKSE:BBCA.JK', symbol='BBCA.JK')
    analytics.track_once('stock_view', 'stock:JKSE:TLKM.JK', symbol='TLKM.JK')

    assert [e['params']['symbol'] for e in _queue(st)] == ['BBCA.JK', 'TLKM.JK']


def test_flush_hands_events_to_the_browser_once(st):
    component = MagicMock()
    st.components.v2.component.return_value = component
    analytics.track('simulator_run', mode='stock')
    analytics.track('simulator_run', mode='portfolio')

    analytics.flush()
    analytics.flush()

    component.assert_called_once()
    sent = component.call_args.kwargs['data']['events']
    assert [e['params']['mode'] for e in sent] == ['stock', 'portfolio']
    assert _queue(st) == []


def test_flush_with_nothing_queued_renders_nothing(st):
    analytics.flush()
    st.components.v2.component.assert_not_called()


@pytest.mark.parametrize('age, fresh', [(5, True), (120, True), (-30, True), (121, False), (-61, False)])
def test_is_fresh_login(age, fresh):
    assert analytics.is_fresh_login(1_000_000 - age, now=1_000_000) is fresh


@pytest.mark.parametrize('issued_at', [None, 'soon', {}])
def test_is_fresh_login_without_a_usable_claim(issued_at):
    assert analytics.is_fresh_login(issued_at, now=1_000_000) is False


def test_server_event_is_off_without_a_secret(monkeypatch):
    monkeypatch.delenv('GA_API_SECRET', raising=False)
    with patch('requests.post') as post:
        assert analytics.send_server_event('purchase', {'value': 1}) is False
    post.assert_not_called()


def test_server_event_posts_measurement_protocol_body(monkeypatch):
    monkeypatch.setenv('GA_API_SECRET', 'shh')
    with patch('requests.post') as post:
        assert analytics.send_server_event('telegram_connect', {'x': None}) is True

    kwargs = post.call_args.kwargs
    assert post.call_args.args == (analytics.MP_URL,)
    assert kwargs['params'] == {'measurement_id': analytics.GA_TAG_ID, 'api_secret': 'shh'}
    assert kwargs['json']['client_id'].startswith('server.')
    assert kwargs['json']['events'] == [{'name': 'telegram_connect', 'params': {}}]


def test_server_event_failure_never_raises(monkeypatch):
    monkeypatch.setenv('GA_API_SECRET', 'shh')
    with patch('requests.post', side_effect=OSError('down')):
        assert analytics.send_server_event('purchase', {}) is False


def test_purchase_params_carry_money_and_outcome_but_no_email():
    donation = donations.Donation(provider='trakteer', provider_tx_id='trx-1', email='fan@example.com',
                                  amount_idr=60_000, payload={'secret': 'x'})
    params = webhooks.purchase_params(donation, {'status': 'granted', 'email': 'fan@example.com', 'days': 92})

    assert params == {
        'transaction_id': 'trakteer:trx-1', 'value': 60_000, 'currency': 'IDR',
        'provider': 'trakteer', 'access': 'granted', 'access_days': 92,
    }
    assert 'fan@example.com' not in repr(params)
