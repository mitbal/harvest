"""The screener's stock table: logo, ticker and company name in one cell, gains in green and
losses in orange, sector dots and a score bar, in the site's colours.

A custom component, because st.dataframe cannot put a picture and two lines of text in one
cell or style rows. Sorting happens in the browser, so clicking a header does not rerun the
page; clicking a row sends its ticker back once (a trigger), like a fresh table selection.
"""
import math

import pandas as pd
import streamlit as st


# Column kinds the frontend knows how to draw. Anything else is drawn as plain text.
KINDS = {'rank', 'number', 'pct', 'yield', 'signed', 'sector', 'text', 'score', 'date'}

_HTML = """
<div class="pdt">
  <div class="pdt-scroll"><table class="pdt-table"><thead></thead><tbody></tbody></table></div>
  <p class="pdt-empty" hidden>No stocks match these filters.</p>
</div>
"""

_CSS = """
:host { display: block; }
.pdt {
  font-family: 'Manrope', var(--st-font, system-ui), sans-serif;
  color: #10251d;
  background: #fff;
  border: 1px solid #dbe3df;
  border-radius: 16px;
  overflow: hidden;
}
.pdt.bare { border: 0; border-radius: 0; }
.pdt-scroll { overflow: auto; max-height: var(--pdt-height, 405px); }
.pdt-table {
  width: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-variant-numeric: tabular-nums;
}
.pdt-table th, .pdt-table td {
  padding: 8px 14px;
  border-bottom: 1px solid #edf1ef;
  font-size: 14px;
  line-height: 20px;
  white-space: nowrap;
  color: #3c5148;
  text-align: right;
  background: #fff;
}
.pdt-table thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  padding: 0;
  border-bottom: 1px solid #dbe3df;
}
.pdt-table thead th button {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  justify-content: flex-end;
  gap: 4px;
  width: 100%;
  padding: 9px 14px;
  font-size: 11.5px;
  line-height: 16px;
  font-weight: 800;
  letter-spacing: .06em;
  text-transform: uppercase;
  color: #5c6d66;
  cursor: pointer;
}
.pdt-table thead th button:hover { color: #073f2e; }
.pdt-table thead th button:focus-visible { outline: 2px solid #073f2e; outline-offset: -2px; border-radius: 6px; }
.pdt-table thead th[aria-sort] button { color: #073f2e; }
.pdt-table .l, .pdt-table thead th.l button { text-align: left; justify-content: flex-start; }
.pdt-arrow { font-size: 10px; }

/* Rank and stock stay put while the table scrolls sideways */
.pdt-table .c-rank { position: sticky; left: 0; z-index: 1; width: 44px; min-width: 44px; max-width: 44px; color: #5c6d66; }
.pdt-table .c-sym { position: sticky; left: 72px; z-index: 1; text-align: left; min-width: 260px; box-shadow: 1px 0 0 #edf1ef; }
.pdt-table thead .c-rank, .pdt-table thead .c-sym { z-index: 3; }

.pdt.selectable .pdt-table tbody tr { cursor: pointer; }
.pdt-table tbody tr:hover td { background: #f5f8f6; }
.pdt-table tbody tr.sel td { background: #e3f1eb; }
.pdt-table tbody tr:last-child td { border-bottom: 0; }

.sym { display: flex; align-items: center; gap: 10px; }
.logo, .ini {
  width: 22px; height: 22px; border-radius: 50%; flex: none;
}
.logo { object-fit: cover; background: #f1f5f3; }
.ini {
  display: grid; place-items: center;
  font-size: 9px; font-weight: 800; letter-spacing: .02em;
}
.sym-text { display: flex; align-items: baseline; gap: 8px; min-width: 0; }
.sym-top { display: flex; align-items: center; gap: 6px; }
.sym-btn {
  all: unset;
  font-weight: 800; color: #10251d; cursor: pointer; line-height: 20px;
}
.sym-btn:focus-visible { outline: 2px solid #073f2e; outline-offset: 2px; border-radius: 4px; }
.sym-name {
  font-size: 12.5px; line-height: 20px; color: #5c6d66;
  max-width: 200px; overflow: hidden; text-overflow: ellipsis;
}
.tag {
  font-size: 10px; font-weight: 800; line-height: 16px;
  padding: 0 5px; border-radius: 4px;
}
.tag-s { color: #0b5c55; background: #e3f1eb; }
.tag-b { color: #3c5148; background: #f1f5f3; }

.up { color: #15803d; font-weight: 700; }
.down { color: #c2410c; font-weight: 700; }
.flat { color: #5c6d66; }
.strong { color: #10251d; font-weight: 600; }
.yield { color: #073f2e; font-weight: 800; }
.na { color: #a8bcb2; }

.sector { display: inline-flex; align-items: center; gap: 8px; }
.dot { width: 8px; height: 8px; border-radius: 50%; flex: none; }

.score { display: inline-flex; align-items: center; justify-content: flex-end; gap: 10px; }
.track { width: 64px; height: 6px; border-radius: 3px; background: #e2e9e5; }
.fill { height: 6px; border-radius: 3px; background: #073f2e; }
.score span { min-width: 40px; color: #10251d; font-weight: 600; }

/* The screener's rows are roomier, so its ten rows fill the screen: a bigger logo, and the
   company name under the ticker. data_table (not selectable) keeps the compact rows. */
.pdt.selectable .pdt-table tbody td { padding-top: 10px; padding-bottom: 10px; }
.pdt.selectable .sym { gap: 12px; }
.pdt.selectable .logo, .pdt.selectable .ini { width: 32px; height: 32px; }
.pdt.selectable .ini { font-size: 11px; }
.pdt.selectable .sym-text { flex-direction: column; align-items: flex-start; gap: 0; }
.pdt.selectable .sym-name { line-height: 18px; max-width: 220px; }

.pdt-empty { margin: 0; padding: 28px 20px; text-align: center; color: #5c6d66; font-size: 14px; }
"""

_JS = """
// Sort order outlives a rerun and a column-set switch; keyed by the Python key.
const SORTS = new Map()
const STATE = new WeakMap()

const SECTOR_COLORS = {
  'Energy': '#d97706', 'Basic Materials': '#7c3aed', 'Industrials': '#2563eb',
  'Financial Services': '#0e7490', 'Consumer Cyclical': '#db2777', 'Consumer Defensive': '#16a34a',
  'Communication Services': '#ca8a04', 'Healthcare': '#0d9488', 'Real Estate': '#8b7355',
  'Technology': '#4f46e5', 'Utilities': '#0891b2',
}
// Initials stand in for a missing logo, on a soft tint picked from the ticker.
const TINTS = [['#e3f1eb', '#0b5c55'], ['#e6eefc', '#1d4ed8'], ['#fdf0d5', '#8a4207'],
               ['#fde6db', '#9a3412'], ['#efe9fb', '#6d28d9'], ['#f1f5f3', '#3c5148']]

function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, ch => (
    {'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]))
}

function fmt(value, decimals) {
  return Number(value).toLocaleString('en-US', {minimumFractionDigits: decimals, maximumFractionDigits: decimals})
}

function initials(ticker) {
  let hash = 0
  for (const ch of ticker) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0
  const [bg, fg] = TINTS[hash % TINTS.length]
  return `<span class="ini" style="background:${bg};color:${fg}" aria-hidden="true">${esc(ticker.slice(0, 2))}</span>`
}

function cell(col, value, scoreMax) {
  const align = ['sector', 'text', 'date'].includes(col.kind) ? ' class="l"' : ''
  if (value === null || value === undefined || value === '') return `<td${align}><span class="na">–</span></td>`
  const d = col.decimals ?? 2
  const suffix = esc(col.suffix ?? '')
  switch (col.kind) {
    case 'rank':
      return `<td class="c-rank">${fmt(value, 0)}</td>`
    case 'yield':
      return `<td><span class="yield">${fmt(value, d)}%</span></td>`
    case 'pct':
      return `<td>${fmt(value, d)}%</td>`
    case 'signed': {
      const tone = value > 0 ? 'up' : value < 0 ? 'down' : 'flat'
      const sign = value > 0 ? '+' : value < 0 ? '−' : ''
      return `<td><span class="${tone}">${sign}${fmt(Math.abs(value), d)}%</span></td>`
    }
    case 'sector': {
      const color = SECTOR_COLORS[value] ?? '#8a9a93'
      return `<td class="l"><span class="sector"><span class="dot" style="background:${color}"></span>${esc(value)}</span></td>`
    }
    case 'text':
      return `<td class="l">${esc(value)}</td>`
    case 'date': {
      const day = new Date(`${String(value).slice(0, 10)}T00:00:00`)
      const shown = isNaN(day) ? String(value) : day.toLocaleDateString('en-GB', {day: '2-digit', month: 'short', year: 'numeric'})
      return `<td class="l">${esc(shown)}</td>`
    }
    case 'score': {
      const width = scoreMax > 0 ? Math.max(3, Math.round(value / scoreMax * 100)) : 0
      return `<td><span class="score"><span class="track"><span class="fill" style="display:block;width:${width}%"></span></span><span>${fmt(value, d)}</span></span></td>`
    }
    default: {
      const cls = col.strong ? ' class="strong"' : ''
      return `<td><span${cls}>${fmt(value, d)}${suffix}</span></td>`
    }
  }
}

function sortedRows(rows, columns, sort) {
  if (!sort) return rows
  const index = columns.findIndex(c => c.key === sort.key)
  if (index < 0) return rows
  const dir = sort.dir === 'asc' ? 1 : -1
  return rows.slice().sort((a, b) => {
    const x = a.v[index], y = b.v[index]
    const xMissing = x === null || x === undefined || x === ''
    const yMissing = y === null || y === undefined || y === ''
    if (xMissing || yMissing) return xMissing === yMissing ? 0 : xMissing ? 1 : -1  // gaps always last
    if (typeof x === 'string' || typeof y === 'string') return String(x).localeCompare(String(y)) * dir
    return (x - y) * dir
  })
}

function render(state) {
  const {root, data} = state
  const columns = data.columns || []
  const rows = data.rows || []
  const sort = SORTS.get(data.user_key) || null
  const rankCol = columns[0] && columns[0].kind === 'rank' ? columns[0] : null
  const rest = rankCol ? columns.slice(1) : columns


  const header = (col, extraClass = '') => {
    const active = sort && sort.key === col.key
    const ariaSort = active ? ` aria-sort="${sort.dir === 'asc' ? 'ascending' : 'descending'}"` : ''
    const arrow = active ? `<span class="pdt-arrow" aria-hidden="true">${sort.dir === 'asc' ? '▲' : '▼'}</span>` : ''
    const left = ['sector', 'text', 'date'].includes(col.kind) || col.key === '__stock' ? ' l' : ''
    const title = col.help ? ` title="${esc(col.help)}"` : ''
    return `<th scope="col" class="${extraClass}${left}"${ariaSort}${title}><button type="button" data-sort="${esc(col.key)}">${esc(col.label)}${arrow}</button></th>`
  }
  const showStock = data.show_stock !== false
  root.classList.toggle('bare', data.bare === true)
  root.classList.toggle('selectable', data.selectable !== false)
  const stockCol = {key: '__stock', label: 'Stock', help: 'Click a row to open the stock below'}
  root.querySelector('thead').innerHTML = '<tr>'
    + (rankCol ? header(rankCol, 'c-rank') : '')
    + (showStock ? header(stockCol, 'c-sym') : '')
    + rest.map(col => header(col)).join('')
    + '</tr>'

  // Sorting by Stock sorts by ticker; it is not one of the data columns.
  const ordered = sort && sort.key === '__stock'
    ? rows.slice().sort((a, b) => a.t.localeCompare(b.t) * (sort.dir === 'asc' ? 1 : -1))
    : sortedRows(rows, columns, sort)

  const scoreMax = {}
  columns.forEach((col, i) => {
    if (col.kind === 'score') scoreMax[i] = Math.max(0, ...rows.map(r => r.v[i] ?? 0))
  })

  const body = ordered.map(row => {
    const sel = row.id === data.selected ? ' class="sel" aria-selected="true"' : ''
    const logo = row.logo
      ? `<img class="logo" src="${esc(row.logo)}" alt="" loading="lazy" data-ticker="${esc(row.t)}">`
      : initials(row.t)
    const tags = (row.sy ? '<span class="tag tag-s" title="Syariah-compliant">S</span>' : '')
      + (row.so ? '<span class="tag tag-b" title="State-owned">BUMN</span>' : '')
    const name = row.n ? `<span class="sym-name">${esc(row.n)}</span>` : ''
    const symbol = !showStock ? '' : `<td class="c-sym"><div class="sym">${logo}<div class="sym-text"><div class="sym-top">`
      + `<button type="button" class="sym-btn">${esc(row.t)}</button>${tags}</div>${name}</div></div></td>`
    const cells = columns.map((col, i) => {
      if (col === rankCol) return ''
      return cell(col, row.v[i], scoreMax[i])
    }).join('')
    const rank = rankCol ? cell(rankCol, row.v[0]) : ''
    return `<tr data-id="${esc(row.id)}"${sel}>${rank}${symbol}${cells}</tr>`
  }).join('')
  root.querySelector('tbody').innerHTML = body
  root.querySelector('.pdt-empty').hidden = rows.length > 0
  root.querySelector('.pdt-scroll').hidden = rows.length === 0
  fit(state)
}

// The box is exactly as tall as the header plus the first N rows (and a sideways scrollbar,
// if there is one), so no row is cut in half. Measured, with a fixed-size fallback for when
// the table is not laid out yet (a hidden tab).
const ROW_PX = 37, ROOMY_ROW_PX = 59, HEAD_PX = 35
function fit(state) {
  const {root, data} = state
  const n = data.visible_rows || 10
  const rowPx = data.selectable === false ? ROW_PX : ROOMY_ROW_PX
  const scroll = root.querySelector('.pdt-scroll')
  const head = root.querySelector('thead')
  const trs = root.querySelectorAll('tbody tr')
  let height = head.offsetHeight
  for (let i = 0; i < Math.min(n, trs.length); i++) height += trs[i].offsetHeight
  if (!head.offsetHeight) height = HEAD_PX + rowPx * n
  const scrollbar = Math.max(0, scroll.offsetHeight - scroll.clientHeight)
  root.style.setProperty('--pdt-height', `${height + scrollbar}px`)
}

export default function (component) {
  const {data, parentElement, setTriggerValue} = component
  const root = parentElement.querySelector('.pdt')
  if (!root) return

  let state = STATE.get(parentElement)
  if (!state) {
    state = {root}
    STATE.set(parentElement, state)

    root.addEventListener('click', event => {
      const sortButton = event.target.closest('button[data-sort]')
      if (sortButton) {
        // Numbers: highest first, then lowest first, then back to rank order. Text starts A to Z.
        // Rank is already shown best first, so its first click reverses it.
        const key = sortButton.dataset.sort
        const current = SORTS.get(state.data.user_key)
        const textFirst = key === '__stock' || ['sector', 'text', 'date'].includes(
          (state.data.columns.find(c => c.key === key) || {}).kind)
        const first = textFirst ? 'asc' : 'desc'
        let next
        if (!current || current.key !== key) next = {key, dir: first}
        else if (current.dir === first) next = {key, dir: first === 'asc' ? 'desc' : 'asc'}
        else next = null
        if (next) SORTS.set(state.data.user_key, next)
        else SORTS.delete(state.data.user_key)
        render(state)
        return
      }
      const row = event.target.closest('tbody tr[data-id]')
      if (!row || state.data.selectable === false) return
      root.querySelectorAll('tbody tr.sel').forEach(tr => { tr.classList.remove('sel'); tr.removeAttribute('aria-selected') })
      row.classList.add('sel')
      row.setAttribute('aria-selected', 'true')
      state.setTriggerValue('selected', row.dataset.id)
    })

    // A logo that fails to load becomes the ticker's initials. Error events do not
    // bubble, so listen in the capture phase.
    root.addEventListener('error', event => {
      const img = event.target
      if (!(img instanceof HTMLImageElement) || !img.dataset.ticker) return
      img.outerHTML = initials(img.dataset.ticker)
    }, true)
  }

  state.data = data || {}
  state.setTriggerValue = setTriggerValue
  render(state)
  // Measure again once the web font is in, in case it changed any width-driven wrapping.
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => fit(state))
}
"""

_TABLE = st.components.v2.component('pdx_screener_table', html=_HTML, css=_CSS, js=_JS)


def _clean(value):
    """JSON-safe cell value: NaN and missing become None, numbers are rounded to keep the payload small."""
    if value is None:
        return None
    if isinstance(value, (bool,)):
        return value
    if isinstance(value, (int, float)) or hasattr(value, 'item'):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return round(number, 4)
    if pd.isna(value):
        return None
    return str(value)


def table_rows(df: pd.DataFrame, columns: list[dict], *, logo_base: str | None = None,
               name_col: str = 'companyName') -> list[dict]:
    """One dict per row for the frontend: ticker, display name, logo url, tags and the column values."""
    keys = [col['key'] for col in columns]
    present = [key for key in keys if key in df.columns]
    values = df.reindex(columns=present)
    names = df[name_col] if name_col in df.columns else pd.Series(index=df.index, dtype=object)
    syariah = df['is_syariah'] if 'is_syariah' in df.columns else pd.Series(False, index=df.index)
    state_owned = df['state_owned'] if 'state_owned' in df.columns else pd.Series(False, index=df.index)

    rows = []
    for ticker, record in zip(df.index, values.itertuples(index=False, name=None)):
        by_key = dict(zip(present, record))
        short = str(ticker).removesuffix('.JK')
        name = names.get(ticker)
        rows.append({
            'id': str(ticker),
            't': short,
            'n': name if isinstance(name, str) else None,
            'logo': f"{logo_base}/{str(ticker).split('.')[0]}.svg" if logo_base else None,
            'sy': bool(syariah.get(ticker) is True or syariah.get(ticker) == 1),
            'so': bool(state_owned.get(ticker) is True or state_owned.get(ticker) == 1),
            'v': [_clean(by_key.get(key)) for key in keys],
        })
    return rows


def screener_table(df: pd.DataFrame, columns: list[dict], *, key: str, selected: str | None = None,
                   logo_base: str | None = None, name_col: str = 'companyName', visible_rows: int = 10) -> str | None:
    """
    Draw ``df`` (indexed by ticker) with ``columns`` and return the ticker of a row the user
    just clicked, or None. Each column is a dict with ``key`` (a column of ``df``), ``label``,
    and optional ``help``, ``kind`` (see KINDS), ``decimals``, ``suffix`` and ``strong``.
    Put a ``kind='rank'`` column first to pin it left of the stock cell. The table is sized to
    show ``visible_rows`` rows; the rest scroll inside it under a fixed header.
    """
    spec = [
        {
            'key': col['key'],
            'label': col.get('label', col['key']),
            'help': col.get('help'),
            'kind': col.get('kind') if col.get('kind') in KINDS else 'number',
            'decimals': col.get('decimals', 2),
            'suffix': col.get('suffix'),
            'strong': bool(col.get('strong')),
        }
        for col in columns
    ]
    result = _TABLE(
        key=key,
        data={
            'user_key': key,
            'columns': spec,
            'rows': table_rows(df, spec, logo_base=logo_base, name_col=name_col),
            'selected': selected,
            'visible_rows': int(visible_rows),
        },
        on_selected_change=lambda: None,
    )
    clicked = getattr(result, 'selected', None)
    return clicked if isinstance(clicked, str) else None


def data_table(df: pd.DataFrame, columns: list[dict], *, key: str, visible_rows: int = 10,
               bare: bool = True) -> None:
    """
    A plain table in the same style as the screener: no stock cell, rows are not clickable.
    ``columns`` is as for screener_table; a ``kind='date'`` column takes ISO date strings.
    ``bare`` drops the outer border, for a table that already sits inside a card.
    """
    spec = [
        {
            'key': col['key'],
            'label': col.get('label', col['key']),
            'help': col.get('help'),
            'kind': col.get('kind') if col.get('kind') in KINDS else 'number',
            'decimals': col.get('decimals', 2),
            'suffix': col.get('suffix'),
            'strong': bool(col.get('strong')),
        }
        for col in columns
    ]
    frame = df.reset_index(drop=True)
    keys = [col['key'] for col in spec]
    rows = [
        {'id': str(i), 't': '', 'v': [_clean(value) for value in record]}
        for i, record in enumerate(frame.reindex(columns=keys).itertuples(index=False, name=None))
    ]
    _TABLE(
        key=key,
        data={
            'user_key': key,
            'columns': spec,
            'rows': rows,
            'selected': None,
            'visible_rows': int(visible_rows),
            'show_stock': False,
            'selectable': False,
            'bare': bool(bare),
        },
        on_selected_change=lambda: None,
    )
