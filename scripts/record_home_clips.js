// Records the short page clips the home page plays in its tool tabs (static/home/clip_*.mp4).
//
// Each clip is the real page, filmed in a headless browser with the sidebar and header hidden and a drawn
// cursor, then trimmed to start once the page has loaded (with data loads cut out), scaled to 960px and
// encoded as a silent H.264 MP4
// with a WebP poster (the first frame). Durations go to static/home/clips.json, which home.py reads so each
// rotating tab waits for its clip.
//
// Run against a local app (paywall off, so trading pages show the supporter view):
//   node scripts/record_home_clips.js                 every clip
//   node scripts/record_home_clips.js calendar heatmap   only these
//   BASE_URL=http://localhost:8599 node scripts/record_home_clips.js
// Needs ffmpeg on PATH.
const { chromium } = require('@playwright/test');
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const OUT = path.join(ROOT, 'static', 'home');
const BASE = process.env.BASE_URL || 'http://localhost:8599';
const VIEW = { width: 1280, height: 800 };
const OUT_WIDTH = 960;

function installOverlays() {
  const install = () => {
    if (document.getElementById('__clip_css')) return;
    const style = document.createElement('style');
    style.id = '__clip_css';
    // The page alone: no sidebar, header, footer or "Running" badge
    style.textContent = `
      [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"],
      [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], .footer { display: none !important; }
      [data-testid="stStatusWidget"] { opacity: 0 !important; }
      [data-testid="stMainBlockContainer"] { padding-top: 2.5rem !important; }
      * { scrollbar-width: none !important; }
      *::-webkit-scrollbar { display: none !important; }`;
    document.documentElement.appendChild(style);
    const cur = document.createElement('div');
    cur.id = '__cur';
    cur.style.cssText = 'position:fixed;left:0;top:0;width:26px;height:26px;z-index:2147483647;'
      + 'pointer-events:none;transform:translate(-100px,-100px)';
    cur.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24"><path d="M4 2l14 10-6.5 1.2L15 21'
      + 'l-3 1.3-3.4-7.7L4 19z" fill="#111" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg>';
    document.documentElement.appendChild(cur);
    const ring = document.createElement('div');
    ring.style.cssText = 'position:fixed;left:0;top:0;width:40px;height:40px;margin:-20px 0 0 -20px;'
      + 'border-radius:50%;border:3px solid #16a34a;z-index:2147483646;pointer-events:none;opacity:0';
    document.documentElement.appendChild(ring);
    window.addEventListener('mousemove', (e) => {
      cur.style.transform = `translate(${e.clientX - 4}px,${e.clientY - 2}px)`;
    }, true);
    window.addEventListener('mousedown', (e) => {
      ring.style.left = `${e.clientX}px`;
      ring.style.top = `${e.clientY}px`;
      ring.animate([{ opacity: 1, transform: 'scale(.4)' }, { opacity: 0, transform: 'scale(1.7)' }],
        { duration: 550, easing: 'ease-out' });
    }, true);
  };
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', install);
  else install();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function helpers(page) {
  const h = {};
  h.idle = async (minMs = 600, timeout = 90000) => {
    await sleep(minMs);
    await page.locator('[data-testid="stStatusWidget"]').waitFor({ state: 'hidden', timeout }).catch(() => {});
    await sleep(400);
  };
  h.move = async (x, y, steps = 30) => { await page.mouse.move(x, y, { steps }); await sleep(150); };
  h.center = async (loc) => {
    const b = await loc.boundingBox();
    if (!b) throw new Error('element has no box');
    return { x: b.x + b.width / 2, y: b.y + b.height / 2, b };
  };
  h.hover = async (loc, steps = 16) => {
    const { x, y } = await h.center(loc);
    await h.move(x, y, steps);
  };
  h.click = async (loc, settle = 600) => {
    await loc.scrollIntoViewIfNeeded();
    const { x, y } = await h.center(loc);
    await h.move(x, y, 18);
    await sleep(200);
    await page.mouse.click(x, y);
    await h.idle(settle);
  };
  h.scroll = async (dy, ms) => {
    await page.evaluate((d) => {
      const el = [...document.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main')]
        .find((c) => c.scrollHeight > c.clientHeight + 10 && ['auto', 'scroll'].includes(getComputedStyle(c).overflowY))
        || document.scrollingElement;
      el.scrollBy({ top: d, behavior: 'smooth' });
    }, dy);
    await sleep(ms || Math.min(1600, 500 + Math.abs(dy)));
  };
  h.top = async (ms = 900) => {
    await page.evaluate((smooth) => {
      const behavior = smooth ? 'smooth' : 'instant';
      for (const c of document.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], section.main')) {
        c.scrollTo({ top: 0, behavior });
      }
      window.scrollTo({ top: 0, behavior });
    }, ms > 0);
    await sleep(ms);
  };
  // Bring an element near the top of the view; ms 0 jumps there (inside a cut)
  h.scrollTo = async (selector, ms) => {
    await page.evaluate(([sel, smooth]) => {
      const el = document.querySelector(sel);
      if (el) el.scrollIntoView({ block: 'start', behavior: smooth ? 'smooth' : 'instant' });
    }, [selector, ms > 0]);
    await sleep(ms);
  };
  // Drop the time inside fn from the clip (a load the viewer need not wait through)
  h.cuts = [];
  h.cut = async (fn) => {
    const a = (Date.now() - h.t0) / 1000;
    await fn();
    h.cuts.push([a, (Date.now() - h.t0) / 1000]);
  };
  // A read-only page: settle, then two short scrolls
  h.browse = async () => {
    await sleep(1200);
    await h.scroll(360, 1400);
    await sleep(900);
    await h.scroll(360, 1400);
    await sleep(700);
  };
  h.segment = (label) => page.locator('button[data-variant="segmented_control"]', { hasText: label }).first();
  h.sweep = async (loc, points, pause = 550) => {
    const b = await loc.boundingBox();
    if (!b) return;
    for (const [fx, fy] of points) {
      await h.move(b.x + b.width * fx, b.y + b.height * fy, 16);
      await sleep(pause);
    }
  };
  return h;
}

// What each clip does once its page has loaded: about 6 seconds of footage each. Waits for data (a stock's
// details, the timing calculation) go inside h.cut(), which drops them from the clip as a jump cut.
const CLIPS = {
  screener: {
    path: '/stock_picker',
    ready: '.st-key-screener_table_JKSE tr[data-id]',
    async act(page, h) {
      const rows = page.locator('.st-key-screener_table_JKSE tr[data-id]');
      await h.hover(rows.nth(0));
      await sleep(350);
      await h.hover(rows.nth(1));
      await sleep(350);
      const row = rows.nth(2);
      const { x, y } = await h.center(row);
      await h.move(x, y, 14);
      await sleep(300);
      await h.cut(async () => {
        await page.mouse.click(x, y);
        await page.locator('.st-key-stock-header').first().waitFor({ timeout: 120000 });
        await h.idle(800);
      });
      await sleep(400);
      await h.scrollTo('.st-key-stock-header', 1200);
      await sleep(1200);
      await h.scroll(320, 1300);
      await sleep(700);
    },
  },
  calendar: {
    path: '/calendar',
    ready: '[data-testid="stMainBlockContainer"] h1',
    async act(page, h) {
      await sleep(600);
      await h.click(h.segment('Single Month'));
      await sleep(500);
      const grid = page.locator('.pdx-cal').first();
      if (await grid.count()) await h.sweep(grid, [[0.3, 0.35], [0.6, 0.55]], 400);
      await h.click(h.segment('Month Tables'));
      await sleep(1300);
    },
  },
  portfolio: {
    path: '/porto_overview',
    ready: 'button:has-text("Load portfolio")',
    async act(page, h) {
      await sleep(400);
      const button = page.locator('button:has-text("Load portfolio")').first();
      const { x, y } = await h.center(button);
      await h.move(x, y, 18);
      await sleep(250);
      await h.cut(async () => {
        await page.mouse.click(x, y);
        await page.locator('.st-key-pdx-card-porto-holdings').first().waitFor({ timeout: 120000 });
        await h.idle(800);
        await h.top(0);
      });
      await sleep(1100);
      await h.scroll(420, 1400);
      await sleep(900);
      await h.scroll(380, 1300);
      await sleep(500);
    },
  },
  simulator: {
    path: '/simulator',
    ready: '[data-testid="stNumberInput"]',
    async act(page, h) {
      await sleep(400);
      const plus = page.locator('[data-testid="stNumberInput"]').nth(1).locator('button').last();
      for (let i = 0; i < 3; i += 1) await h.click(plus, 150);
      await h.scroll(330, 1300);
      await sleep(1300);
    },
  },
  heatmap: {
    path: '/market_watch',
    ready: '.st-key-mw_treemap iframe',
    async act(page, h) {
      await sleep(1500);   // the treemap draws itself in its frame
      const map = page.locator('.st-key-mw_treemap').first();
      await h.sweep(map, [[0.15, 0.25], [0.35, 0.5], [0.55, 0.3], [0.75, 0.6], [0.6, 0.85]], 550);
    },
  },
  comparison: {
    path: '/stock_comparison',
    ready: 'button[data-variant="pills"]',
    async act(page, h) {
      await sleep(400);
      const pill = page.locator('button[data-variant="pills"]', { hasText: 'Big banks' }).first();
      const { x, y } = await h.center(pill);
      await h.move(x, y, 18);
      await sleep(250);
      await h.cut(async () => {
        await page.mouse.click(x, y);
        await h.segment('Scatter').waitFor({ timeout: 120000 });
        await h.idle(800);
      });
      // The Table view: the metric table, then the charts under it
      await sleep(1300);
      const table = page.locator('[data-testid="stMainBlockContainer"]').first();
      await h.sweep(table, [[0.45, 0.62], [0.6, 0.68]], 400);
      await h.scroll(330, 1300);
      await sleep(1500);
    },
  },
  timing: {
    path: '/best_timing',
    ready: 'button:has-text("Calculate Seasonality")',
    async act(page, h) {
      await sleep(400);
      const button = page.locator('button:has-text("Calculate Seasonality")').first();
      await button.scrollIntoViewIfNeeded();
      const { x, y } = await h.center(button);
      await h.move(x, y, 18);
      await sleep(250);
      await h.cut(async () => {
        await page.mouse.click(x, y);
        await page.locator('[data-testid="stVegaLiteChart"]').first().waitFor({ timeout: 300000 });
        await h.idle(1500, 300000);
        await h.scrollTo('[data-testid="stVegaLiteChart"]', 0);
      });
      await sleep(1300);
      await h.scroll(420, 1400);
      await sleep(1200);
      await h.scroll(380, 1300);
      await sleep(400);
    },
  },
  swing: { path: '/day_trading', ready: '[data-testid="stMainBlockContainer"] h1', act: (page, h) => h.browse() },
  value: { path: '/backtester', ready: '[data-testid="stMainBlockContainer"] h1', act: (page, h) => h.browse() },
  mytrades: { path: '/my_trades', ready: '[data-testid="stMainBlockContainer"] h1', act: (page, h) => h.browse() },
};

function ffmpeg(args) {
  execFileSync('ffmpeg', ['-y', '-loglevel', 'error', ...args], { stdio: 'inherit' });
}

async function record(browser, name, clip) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), `clip-${name}-`));
  const context = await browser.newContext({ viewport: VIEW, recordVideo: { dir: tmp, size: VIEW } });
  await context.addInitScript(installOverlays);
  const page = await context.newPage();
  const t0 = Date.now();
  const h = helpers(page);
  h.t0 = t0;
  await page.goto(BASE + clip.path, { waitUntil: 'domcontentloaded' });
  await page.locator(clip.ready).first().waitFor({ timeout: 120000 });
  await h.idle(1500);
  await h.move(VIEW.width * 0.62, VIEW.height * 0.55, 5);
  const start = (Date.now() - t0) / 1000;
  await clip.act(page, h);
  const end = (Date.now() - t0) / 1000;
  const video = page.video();
  await context.close();
  const raw = await video.path();

  const mp4 = path.join(OUT, `clip_${name}.mp4`);
  const poster = path.join(OUT, `clip_${name}.webp`);
  // Times relative to the trimmed clip; the cut-out stretches are dropped and the rest closed up
  const cuts = h.cuts.map(([a, b]) => [a - start, b - start]);
  const cutSeconds = cuts.reduce((sum, [a, b]) => sum + (b - a), 0);
  const duration = Math.round((end - start - cutSeconds) * 10) / 10;
  const select = cuts.length
    ? `select='not(${cuts.map(([a, b]) => `between(t,${a.toFixed(2)},${b.toFixed(2)})`).join('+')})',setpts=N/24/TB,`
    : '';
  ffmpeg(['-ss', start.toFixed(2), '-i', raw, '-t', (end - start).toFixed(2), '-an',
    '-vf', `fps=24,${select}scale=${OUT_WIDTH}:-2:flags=lanczos`, '-c:v', 'libx264', '-preset', 'slow',
    '-crf', '30', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4]);
  ffmpeg(['-i', mp4, '-frames:v', '1', '-c:v', 'libwebp', '-quality', '78', poster]);
  fs.rmSync(tmp, { recursive: true, force: true });
  const kb = Math.round(fs.statSync(mp4).size / 1024);
  console.log(`${name}: ${duration}s, ${kb} KB`);
  return duration;
}

async function main() {
  const wanted = process.argv.slice(2);
  const names = wanted.length ? wanted : Object.keys(CLIPS);
  const manifestPath = path.join(OUT, 'clips.json');
  const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, 'utf8')) : {};
  const browser = await chromium.launch();
  try {
    for (const name of names) {
      if (!CLIPS[name]) throw new Error(`unknown clip ${name}; one of ${Object.keys(CLIPS).join(', ')}`);
      try {
        manifest[name] = { duration: await record(browser, name, CLIPS[name]) };
      } catch (err) {
        console.error(`${name}: failed, ${err.message}`);
        process.exitCode = 1;
      }
    }
  } finally {
    await browser.close();
  }
  const sorted = Object.fromEntries(Object.keys(manifest).sort().map((k) => [k, manifest[k]]));
  fs.writeFileSync(manifestPath, JSON.stringify(sorted, null, 2) + '\n');
}

main();
