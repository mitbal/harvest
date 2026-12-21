"""The screener's stock table: logo, ticker and company name in one cell, gains in green and
losses in orange, sector dots and a score bar, in the site's colours.

A custom component, because st.dataframe cannot put a picture and two lines of text in one
cell or style rows. Sorting happens in the browser, so clicking a header does not rerun the
page; clicking a row sends its ticker back once (a trigger), like a fresh table selection.
"""
import datetime
import math
import re

import pandas as pd
import streamlit as st


# Column kinds the frontend knows how to draw. Anything else is drawn as plain text.
KINDS = {'rank', 'number', 'pct', 'yield', 'signed', 'sector', 'text', 'score', 'date', 'compact', 'check'}

_HTML = """
<div class="pdt">
  <div class="pdt-scroll"><table class="pdt-table"><thead></thead><tbody></tbody></table></div>
  <p class="pdt-empty" hidden></p>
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
.score .num { min-width: 40px; text-align: right; color: #10251d; font-weight: 600; }

/* The screener's rows are roomier, so its ten rows fill the screen: a bigger logo, and the
   company name under the ticker. data_table and table keep the compact rows. */
.pdt.roomy .pdt-table tbody td { padding-top: 10px; padding-bottom: 10px; }
.pdt.roomy .sym { gap: 12px; }
.pdt.roomy .logo, .pdt.roomy .ini { width: 32px; height: 32px; }
.pdt.roomy .ini { font-size: 11px; }
.pdt.roomy .sym-text { flex-direction: column; align-items: flex-start; gap: 0; }
.pdt.roomy .sym-name { line-height: 18px; max-width: 220px; }

/* Compact rows and narrow cell padding, for small tables side by side (the calendar's twelve months) */
.pdt.compact .pdt-table th, .pdt.compact .pdt-table td { padding: 4px 6px; font-size: 12.5px; line-height: 18px; }
.pdt.compact .pdt-table thead th { padding: 0; }
.pdt.compact .pdt-table thead th button { padding: 5px 6px; font-size: 10.5px; letter-spacing: .04em; }
.pdt.compact .pdt-table th:first-child button, .pdt.compact .pdt-table td:first-child { padding-left: 0; }
.pdt.compact .pdt-table th:last-child button, .pdt.compact .pdt-table td:last-child { padding-right: 0; }

/* Long text (a test's evidence, a setup's parameters) wraps instead of stretching the table */
.pdt-table td.wrap { white-space: normal; min-width: 220px; max-width: 420px; }
.lnk { color: #066642; font-weight: 700; text-decoration: none; }
.lnk:hover { text-decoration: underline; }
.lnk:focus-visible { outline: 2px solid #073f2e; outline-offset: 2px; border-radius: 4px; }
.check { color: #15803d; font-weight: 800; }
.cross { color: #c2410c; font-weight: 800; }

.pdt-empty { margin: 0; padding: 28px 20px; text-align: center; color: #5c6d66; font-size: 14px; }

/* Phones: the pinned rank (72px) and stock (260px) columns alone are wider than the screen, so
   scrolling sideways showed nothing new. Here they take about 180px, leaving room for the next
   columns; the company name is cut shorter and the score shows its number without the bar. */
@media (max-width: 640px) {
  .pdt-table th, .pdt-table td { padding-left: 10px; padding-right: 10px; }
  .pdt-table thead th button { padding-left: 10px; padding-right: 10px; }
  .pdt-table .c-rank { width: 24px; min-width: 24px; max-width: 24px; padding-left: 10px; padding-right: 6px; }
  .pdt-table thead th.c-rank button { padding-left: 10px; padding-right: 6px; }
  .pdt-table .c-sym { left: 40px; min-width: 0; max-width: 140px; }
  .pdt.roomy .sym { gap: 8px; }
  .pdt.roomy .logo, .pdt.roomy .ini { width: 26px; height: 26px; }
  .pdt.roomy .ini { font-size: 10px; }
  .sym-name, .pdt.roomy .sym-name { display: block; max-width: 96px; }
  .track { display: none; }
  .score .num { min-width: 0; }
}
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

// decimals < 0: as many as needed, up to four (0.009, 0.2635), like st.dataframe's default
function fmt(value, decimals, group = true) {
  const [lo, hi] = decimals < 0 ? [0, 4] : [decimals, decimals]
  return Number(value).toLocaleString('en-US', {
    minimumFractionDigits: lo, maximumFractionDigits: hi, useGrouping: group !== false})
}

const COMPACT = new Intl.NumberFormat('en-US', {notation: 'compact', maximumFractionDigits: 1})
const LEFT_KINDS = ['sector', 'text', 'date']

function initials(ticker) {
  let hash = 0
  for (const ch of ticker) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0
  const [bg, fg] = TINTS[hash % TINTS.length]
  return `<span class="ini" style="background:${bg};color:${fg}" aria-hidden="true">${esc(ticker.slice(0, 2))}</span>`
}

function cell(col, value, scoreMax, style, href, scoreChars) {
  const left = LEFT_KINDS.includes(col.kind)
  const cls = [left ? 'l' : '', col.wrap ? 'wrap' : ''].filter(Boolean).join(' ')
  const align = cls ? ` class="${cls}"` : ''
  if (value === null || value === undefined || value === '') return `<td${align}><span class="na">–</span></td>`
  const d = col.decimals ?? 2
  const g = col.group
  const pre = esc(col.prefix ?? '')
  const suffix = esc(col.suffix ?? '')
  const css = style ? ` style="${esc(style)}"` : ''
  switch (col.kind) {
    case 'rank':
      return `<td class="c-rank">${fmt(value, 0)}</td>`
    case 'yield':
      return `<td><span class="yield"${css}>${fmt(value, d, g)}%</span></td>`
    case 'pct':
      return `<td><span${css}>${pre}${fmt(value, d, g)}${col.suffix ?? '%'}</span></td>`
    case 'signed': {
      const tone = value > 0 ? 'up' : value < 0 ? 'down' : 'flat'
      const sign = value > 0 ? '+' : value < 0 ? '−' : ''
      return `<td><span class="${tone}"${css}>${sign}${pre}${fmt(Math.abs(value), d, g)}${esc(col.suffix ?? '%')}</span></td>`
    }
    case 'compact':
      return `<td><span${css}>${pre}${COMPACT.format(Number(value))}${suffix}</span></td>`
    case 'check':
      return value
        ? `<td><span class="check" aria-label="Yes">✓</span></td>`
        : `<td><span class="na" aria-label="No">–</span></td>`
    case 'sector': {
      const color = SECTOR_COLORS[value] ?? '#8a9a93'
      return `<td class="l"><span class="sector"><span class="dot" style="background:${color}"></span>${esc(value)}</span></td>`
    }
    case 'text':
      if (href) return `<td${align}><a class="lnk" href="${esc(href)}" target="_blank" rel="noopener"${css}>${esc(value)}</a></td>`
      return `<td${align}><span${css}>${esc(value)}</span></td>`
    case 'date': {
      const day = new Date(`${String(value).slice(0, 10)}T00:00:00`)
      const parts = col.noyear ? {day: '2-digit', month: 'short'} : {day: '2-digit', month: 'short', year: 'numeric'}
      const shown = isNaN(day) ? String(value) : day.toLocaleDateString('en-GB', parts)
      return `<td class="l">${esc(shown)}</td>`
    }
    case 'score': {
      // A bar from min to max (the column's largest value when no max is given), then the number
      const lo = col.min ?? 0
      const hi = col.max ?? scoreMax
      const share = hi > lo ? Math.min(1, Math.max(0, (value - lo) / (hi - lo))) : 0
      const width = hi > lo ? Math.max(3, Math.round(share * 100)) : 0
      // Every number in the column gets the widest one's width, so the bars line up
      const num = scoreChars ? ` style="min-width:${scoreChars}ch"` : ''
      return `<td><span class="score"><span class="track"><span class="fill" style="display:block;width:${width}%"></span></span><span class="num"${num}>${pre}${fmt(value, d, g)}${suffix}</span></span></td>`
    }
    default: {
      const strong = col.strong ? ' class="strong"' : ''
      return `<td><span${strong}${css}>${pre}${fmt(value, d, g)}${suffix}</span></td>`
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
    const left = LEFT_KINDS.includes(col.kind) || col.key === '__stock' ? ' l' : ''
    const title = col.help ? ` title="${esc(col.help)}"` : ''
    return `<th scope="col" class="${extraClass}${left}"${ariaSort}${title}><button type="button" data-sort="${esc(col.key)}">${esc(col.label)}${arrow}</button></th>`
  }
  const showStock = data.show_stock !== false
  root.classList.toggle('bare', data.bare === true)
  root.classList.toggle('selectable', data.selectable !== false)
  root.classList.toggle('roomy', data.roomy === true)
  root.classList.toggle('compact', data.compact === true)
  root.querySelector('.pdt-empty').textContent = data.empty_text || 'No rows to show.'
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
  const scoreChars = {}
  columns.forEach((col, i) => {
    if (col.kind !== 'score') return
    scoreMax[i] = Math.max(0, ...rows.map(r => r.v[i] ?? 0))
    const shown = rows.filter(r => r.v[i] !== null && r.v[i] !== undefined && r.v[i] !== '')
      .map(r => `${col.prefix ?? ''}${fmt(r.v[i], col.decimals ?? 2, col.group)}${col.suffix ?? ''}`.length)
    scoreChars[i] = shown.length ? Math.max(...shown) : 0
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
      return cell(col, row.v[i], scoreMax[i], row.c ? row.c[i] : null, row.h ? row.h[i] : null, scoreChars[i])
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
const ROW_PX = 37, ROOMY_ROW_PX = 59, COMPACT_ROW_PX = 27, HEAD_PX = 35, COMPACT_HEAD_PX = 27
function fit(state) {
  const {root, data} = state
  const n = data.visible_rows || 10
  const rowPx = data.roomy === true ? ROOMY_ROW_PX : data.compact === true ? COMPACT_ROW_PX : ROW_PX
  const scroll = root.querySelector('.pdt-scroll')
  const head = root.querySelector('thead')
  const trs = root.querySelectorAll('tbody tr')
  let height = head.offsetHeight
  for (let i = 0; i < Math.min(n, trs.length); i++) height += trs[i].offsetHeight
  if (!head.offsetHeight) height = (data.compact === true ? COMPACT_HEAD_PX : HEAD_PX) + rowPx * n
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
        const textFirst = key === '__stock' || LEFT_KINDS.includes(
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
      // A table that toggles (table() with on_select) lets a second click clear the selection
      const clearing = state.data.toggle === true && row.classList.contains('sel')
      root.querySelectorAll('tbody tr.sel').forEach(tr => { tr.classList.remove('sel'); tr.removeAttribute('aria-selected') })
      if (!clearing) {
        row.classList.add('sel')
        row.setAttribute('aria-selected', 'true')
      }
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

def _table_component():
    # Registered on every call, like page_ui's share bar: the registry belongs to the Streamlit
    # runtime, so a registration made when this module was first imported can be gone (a module
    # imported before the runtime started, as tests do, or a dev reload). Registering again is cheap.
    return st.components.v2.component('pdx_screener_table', html=_HTML, css=_CSS, js=_JS)


def _spec(col: dict) -> dict:
    """What the frontend needs to draw one column; see screener_table() for the keys."""
    return {
        'key': col['key'],
        'label': col.get('label', col['key']),
        'help': col.get('help'),
        'kind': col.get('kind') if col.get('kind') in KINDS else 'number',
        'decimals': col.get('decimals', 2),
        'prefix': col.get('prefix'),
        'suffix': col.get('suffix'),
        'group': col.get('group', True),
        'min': col.get('min'),
        'max': col.get('max'),
        'wrap': bool(col.get('wrap')),
        'noyear': bool(col.get('noyear')),
        'strong': bool(col.get('strong')),
    }


def _clean(value):
    """JSON-safe cell value: NaN and missing become None, numbers are rounded to keep the payload small."""
    if value is None:
        return None
    if isinstance(value, (bool,)):
        return value
    if isinstance(value, (list, tuple)):
        return ', '.join(str(item) for item in value)
    if isinstance(value, (datetime.date, pd.Timestamp)):
        return None if pd.isna(value) else value.isoformat()[:10]
    if isinstance(value, (int, float)) or hasattr(value, 'item'):
        try:
            number = float(value)
        except (TypeError, ValueError):
            return str(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return round(number, 6)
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
    spec = [_spec(col) for col in columns]
    result = _table_component()(
        key=key,
        data={
            'user_key': key,
            'columns': spec,
            'rows': table_rows(df, spec, logo_base=logo_base, name_col=name_col),
            'selected': selected,
            'visible_rows': int(visible_rows),
            'roomy': True,
            'empty_text': 'No stocks match these filters.',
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
    spec = [_spec(col) for col in columns]
    frame = df.reset_index(drop=True)
    keys = [col['key'] for col in spec]
    rows = [
        {'id': str(i), 't': '', 'v': [_clean(value) for value in record]}
        for i, record in enumerate(frame.reindex(columns=keys).itertuples(index=False, name=None))
    ]
    _table_component()(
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


# ---------------------------------------------------------------------------
# table(): st.dataframe's arguments, drawn as this table
# ---------------------------------------------------------------------------

# printf-style formats as st.column_config takes them: 'IDR %,d', '%+.1f%%', '%d sessions'
_FORMAT = re.compile(r'^(?P<pre>[^%]*)%(?P<flags>[+,\- 0]*)(?:\.(?P<dec>\d+))?(?P<conv>[dfi])(?P<post>.*)$')


def _from_format(fmt: str | None, spec: dict) -> dict:
    """Fill a number column's kind, decimals, prefix and suffix from a column_config format."""
    if not fmt or fmt in ('localized', 'plain', 'accounting'):
        return spec
    if fmt == 'compact':
        return {**spec, 'kind': 'compact'}
    if fmt == 'percent':
        return {**spec, 'kind': 'pct', 'decimals': 2, 'scale': 100}
    if fmt == 'dollar':
        return {**spec, 'prefix': '$', 'decimals': 2}
    match = _FORMAT.match(fmt)
    if not match:
        return spec
    flags = match['flags']
    decimals = int(match['dec']) if match['dec'] else (0 if match['conv'] in 'di' else 6)
    post = match['post'].replace('%%', '%')
    spec = {**spec, 'decimals': decimals, 'prefix': match['pre'] or None}
    if '+' in flags:
        return {**spec, 'kind': 'signed', 'suffix': post}
    if post.startswith('%'):
        return {**spec, 'kind': 'pct', 'suffix': post}
    return {**spec, 'suffix': post or None}


def _infer(series: pd.Series) -> dict:
    """A column with no config: numbers, dates, ticks or text, from its values."""
    if pd.api.types.is_bool_dtype(series):
        return {'kind': 'check'}
    if pd.api.types.is_datetime64_any_dtype(series):
        return {'kind': 'date'}
    if pd.api.types.is_numeric_dtype(series):
        values = series.dropna()
        whole = pd.api.types.is_integer_dtype(series) or (
            not values.empty and bool((values == values.round()).all()))
        return {'kind': 'number', 'decimals': 0 if whole else -1}
    sample = series.dropna()
    first = sample.iloc[0] if not sample.empty else None
    if type(first).__name__ in ('bool', 'bool_'):
        return {'kind': 'check'}
    if isinstance(first, (datetime.date, pd.Timestamp)):
        return {'kind': 'date'}
    return {'kind': 'text'}


def _column(name: str, series: pd.Series, config) -> dict | None:
    """One column spec from st.dataframe's column_config entry (None hides the column)."""
    spec = {'key': name, 'label': name, **_infer(series)}
    if isinstance(config, str):
        spec['label'] = config
    if not isinstance(config, dict):
        spec['group'] = not ('year' in f"{name} {spec['label']}".lower() and spec.get('decimals') == 0)
        return spec
    if config.get('hidden'):
        return None
    if config.get('label') is not None:
        spec['label'] = config['label']
    if config.get('help'):
        spec['help'] = config['help']
    type_config = config.get('type_config') or {}
    kind = type_config.get('type')
    if kind == 'link':
        spec.update({'kind': 'text', 'link': True, 'display_text': type_config.get('display_text')})
    elif kind in ('text', 'list', 'selectbox', 'multiselect'):
        spec['kind'] = 'text'
    elif kind in ('date', 'datetime', 'time'):
        spec['kind'] = 'date' if kind != 'time' else 'text'
        spec['noyear'] = bool(type_config.get('format')) and 'Y' not in type_config['format']
    elif kind == 'checkbox':
        spec['kind'] = 'check'
    elif kind == 'number':
        spec = _from_format(type_config.get('format'), {**spec, 'kind': 'number'})
    elif kind == 'progress':
        spec = _from_format(type_config.get('format'), {**spec, 'kind': 'number'})
        spec.update({'kind': 'score', 'min': type_config.get('min_value'), 'max': type_config.get('max_value')})
    # Thousands separators throughout (Rp 4,010), except on calendar years
    spec['group'] = not ('year' in f"{name} {spec['label']}".lower() and spec.get('decimals') == 0)
    return spec


def _link_text(url, display_text) -> str | None:
    """What a LinkColumn shows: its display_text, or the regex's first group matched on the URL."""
    if url is None or (not isinstance(url, str) and pd.isna(url)):
        return None
    if not display_text:
        return str(url)
    try:
        match = re.search(display_text, str(url))
    except re.error:
        return display_text
    if match is None:
        return display_text if not any(ch in display_text for ch in '()[]\\^$*+?') else str(url)
    return match.group(1) if match.groups() else display_text


def _cell_styles(styler, frame: pd.DataFrame, names: list) -> list[list[str | None]] | None:
    """Per-cell colours from a pandas Styler (st.dataframe draws them too), by row and shown column."""
    try:
        ctx = styler._compute().ctx
    except Exception:
        return None
    if not ctx:
        return None
    position = {str(name): i for i, name in enumerate(frame.columns)}
    keep = ('color', 'background-color', 'font-weight')
    styles = [[None] * len(names) for _ in range(len(frame))]
    for (row, col), props in ctx.items():
        name = str(styler.data.columns[col])
        if name not in names or row >= len(frame) or position.get(name) is None:
            continue
        css = '; '.join(f'{prop}: {value}' for prop, value in props if prop in keep)
        if css:
            styles[row][names.index(name)] = css + ('; padding: 1px 6px; border-radius: 6px' if 'background' in css else '')
    return styles


def _selection_key(key: str) -> str:
    return f'_table_selection_{key}'


def _on_click(key: str, index: list, on_select) -> None:
    """A row was clicked: select it, or clear it when it was already selected, then run on_select."""
    state = st.session_state.get(key)
    clicked = getattr(state, 'selected', None)
    if clicked is None and isinstance(state, dict):
        clicked = state.get('selected')
    if not isinstance(clicked, str) or not clicked.isdigit() or int(clicked) >= len(index):
        return
    label = index[int(clicked)]
    store = _selection_key(key)
    st.session_state[store] = None if st.session_state.get(store) == label else label
    if callable(on_select):
        on_select()


class _Selection(dict):
    """Like the result of a selectable st.dataframe: ``.selection.rows`` and ``.selection['rows']``."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def table(data, *, key: str, column_config: dict | None = None, column_order=None, hide_index: bool | None = None,
          height: int | None = None, on_select='ignore', selection_mode: str = 'single-row', bare: bool = False,
          visible_rows: int | None = None, empty_text: str | None = None, compact: bool = False, **_ignored):
    """
    ``st.dataframe`` in the screener's table style: same ``column_config`` (number formats,
    progress bars, dates, ticks, lists), ``column_order`` and ``hide_index``; a pandas Styler keeps
    its text and background colours. Sorting happens in the browser.

    With ``on_select`` ('rerun' or a callback) a click selects one row and a second click clears
    it; the result has ``.selection.rows`` like st.dataframe's. ``bare`` drops the outer border, for
    a table that sits inside a card. ``height`` in pixels becomes a number of visible rows.
    ``compact`` uses shorter rows and narrow cell padding, for small tables side by side.
    """
    styler = data if hasattr(data, '_compute') and hasattr(data, 'data') else None
    frame = styler.data if styler is not None else data
    if not isinstance(frame, pd.DataFrame):
        frame = pd.DataFrame(frame)
    column_config = dict(column_config or {})

    # The index is shown, as st.dataframe does, unless hide_index or it is a plain 0..n-1 range
    show_index = not hide_index and not (hide_index is None and isinstance(frame.index, pd.RangeIndex))
    shown = frame.reset_index() if show_index else frame.copy()
    if show_index:
        index_name = shown.columns[0]
        column_config.setdefault(index_name, column_config.pop('_index', None) or (
            frame.index.name if frame.index.name is not None else ''))
    shown.columns = [str(name) for name in shown.columns]
    column_config = {str(name): value for name, value in column_config.items()}

    order = [str(name) for name in column_order] if column_order is not None else list(shown.columns)
    if show_index and column_order is not None:
        order = [shown.columns[0]] + [name for name in order if name != shown.columns[0]]
    names, spec = [], []
    for name in order:
        if name not in shown.columns:
            continue
        col = _column(name, shown[name], column_config.get(name))
        if col is None:
            continue
        if col['kind'] == 'text' and not col.get('link'):
            lengths = shown[name].dropna().astype(str).str.len()
            col['wrap'] = bool(not lengths.empty and lengths.max() > 60)
        names.append(name)
        spec.append(col)
    # Sectors get the screener's coloured dots
    for col in spec:
        if col['kind'] == 'text' and not col.get('link') and col['label'].lower() == 'sector':
            col['kind'] = 'sector'
    # A leading Rank column is drawn muted and stays put when the table scrolls sideways
    if spec and spec[0]['label'].lower() == 'rank' and spec[0]['kind'] == 'number':
        spec[0]['kind'] = 'rank'

    columns = [_spec(col) for col in spec]
    values = shown.reindex(columns=names)
    links = {i: values[name].tolist() for i, (col, name) in enumerate(zip(spec, names)) if col.get('link')}
    for i, name in enumerate(names):
        if i in links:
            values[name] = [_link_text(url, spec[i].get('display_text')) for url in links[i]]
    for col, name in zip(spec, names):
        if col.get('scale'):
            values[name] = pd.to_numeric(values[name], errors='coerce') * col['scale']
    styles = _cell_styles(styler, shown if not show_index else frame, names) if styler is not None else None

    selectable = on_select not in (None, False, 'ignore')
    index = list(frame.index)
    selected = None
    if selectable:
        label = st.session_state.get(_selection_key(key))
        positions = [i for i, value in enumerate(index) if value == label] if label is not None else []
        selected = str(positions[0]) if len(positions) == 1 else None
        if selected is None:
            st.session_state[_selection_key(key)] = None

    rows = []
    for i, record in enumerate(values.itertuples(index=False, name=None)):
        row = {'id': str(i), 't': '', 'v': [_clean(value) for value in record]}
        if styles is not None:
            row['c'] = styles[i]
        if links:
            row['h'] = [(links[j][i] if j in links and isinstance(links[j][i], str) else None) for j in range(len(names))]
        rows.append(row)
    if visible_rows is None:
        visible_rows = max(3, round((height - 35) / 37)) if height else 10

    _table_component()(
        key=key,
        data={
            'user_key': key,
            'columns': columns,
            'rows': rows,
            'selected': selected,
            'visible_rows': int(visible_rows),
            'show_stock': False,
            'selectable': selectable,
            'toggle': selectable,
            'bare': bool(bare),
            'compact': bool(compact),
            'empty_text': empty_text,
        },
        on_selected_change=(lambda: _on_click(key, index, on_select)) if selectable else (lambda: None),
    )
    return _Selection(selection=_Selection(rows=[int(selected)] if selected is not None else [], columns=[], cells=[]))


def payload_frame(payload: dict) -> pd.DataFrame:
    """A drawn table's rows as a DataFrame with its column keys, for tests (AppTest sees the
    component's JSON, not a dataframe element). Values are as sent: link text, ISO dates, joined lists."""
    keys = [col['key'] for col in payload.get('columns', [])]
    return pd.DataFrame([row['v'] for row in payload.get('rows', [])], columns=keys)
