"""Google Analytics events, from the browser and from the server.

Browser events: ``track()`` queues an event in the session and ``flush()`` hands the
queue to a tiny component that calls ``window.gtag`` (the tag that
``prep_index_html.py`` puts in Streamlit's index.html). ``main.py`` flushes before
and after every page run, so an event queued in a callback or just before
``st.rerun()`` goes out at the start of the next run. Each event carries an id and
the browser skips ids it has already sent, so a rerun never sends one twice.

Server events: payments and Telegram links finish in a webhook, with no browser
around, so ``send_server_event()`` posts them through GA's Measurement Protocol.
It needs ``GA_API_SECRET`` (GA Admin > Data streams > the web stream >
Measurement Protocol API secrets) and does nothing without it. These events
have no browser session to join, so GA counts each one as its own visitor.

Never put an email, name or other personal detail in an event's params.
"""
import logging
import os
import time
import uuid
from typing import Optional

import streamlit as st


logger = logging.getLogger(__name__)

GA_TAG_ID = 'G-V434YW6FCJ'
MP_URL = 'https://www.google-analytics.com/mp/collect'

_QUEUE_KEY = '_ga_event_queue'
_ONCE_KEY = '_ga_events_once'

_JS = """
export default function ({ data }) {
  const sent = (window.__hvGaSent = window.__hvGaSent || new Set())
  for (const ev of data?.events ?? []) {
    if (sent.has(ev.id)) continue
    sent.add(ev.id)
    if (typeof window.gtag === 'function') window.gtag('event', ev.name, ev.params || {})
  }
}
"""

# A Google token issued this recently means the visitor just came back from signing in.
FRESH_LOGIN_SECONDS = 120


def is_fresh_login(issued_at, now: Optional[float] = None) -> bool:
    """Whether a token issued at ``issued_at`` (epoch seconds, the ``iat`` claim) is a new login."""
    try:
        age = (time.time() if now is None else now) - float(issued_at)
    except (TypeError, ValueError):
        return False
    # A little slack for the token's clock running ahead of ours
    return -60 <= age <= FRESH_LOGIN_SECONDS


def _event(name: str, params: dict) -> dict:
    clean = {k: v for k, v in params.items() if v is not None}
    return {'id': uuid.uuid4().hex, 'name': name, 'params': clean}


def track(name: str, **params) -> None:
    """Queue a browser GA event; it is sent at the next ``flush()``."""
    st.session_state.setdefault(_QUEUE_KEY, []).append(_event(name, params))


def track_once(name: str, once_key: str, **params) -> None:
    """``track()`` at most once per session for ``once_key``, e.g. one paywall view per page."""
    seen = st.session_state.setdefault(_ONCE_KEY, set())
    if once_key in seen:
        return
    seen.add(once_key)
    track(name, **params)


def _component():
    # Registered on every call: the registry belongs to the Streamlit runtime (see page_ui).
    return st.components.v2.component('hv_ga_events', html='<span></span>', js=_JS)


def flush() -> None:
    """Send the queued events from the browser and empty the queue."""
    events = st.session_state.get(_QUEUE_KEY) or []
    if not events:
        return
    st.session_state[_QUEUE_KEY] = []
    try:
        with st.container(key=f'hv-ga-{events[0]["id"]}'):
            _component()(data={'events': events}, key=f'hv_ga_{events[0]["id"]}')
    except Exception:
        logger.warning('GA flush failed', exc_info=True)


def server_payload(name: str, params: dict, client_id: Optional[str] = None) -> dict:
    """The Measurement Protocol body for one event."""
    return {
        'client_id': client_id or f'server.{uuid.uuid4().hex}',
        'events': [{'name': name, 'params': {k: v for k, v in params.items() if v is not None}}],
    }


def send_server_event(name: str, params: dict, client_id: Optional[str] = None) -> bool:
    """Post one event to GA from the server; False when unset or failed, never raises."""
    secret = os.environ.get('GA_API_SECRET')
    if not secret:
        return False
    try:
        import requests

        response = requests.post(
            MP_URL, params={'measurement_id': GA_TAG_ID, 'api_secret': secret},
            json=server_payload(name, params, client_id), timeout=5,
        )
        response.raise_for_status()
        return True
    except Exception:
        logger.warning('GA server event failed | event=%s', name, exc_info=True)
        return False
