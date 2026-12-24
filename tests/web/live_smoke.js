// Live smoke test of the web UI: loads the served page and scripts into jsdom and
// drives it against the running servers (relative-chess serve on :8787 and
// scripts/engine_server.py on :8788). It searches on the live engine service
// (CPU while training holds the GPU) and stores nothing outside its own page.
// Needs jsdom, e.g.  npm install --prefix /tmp/jsdom jsdom@24.1.3  then
//   NODE_PATH=/tmp/jsdom/node_modules node tests/web/live_smoke.js
const {JSDOM} = require('jsdom')
const assert = require('node:assert/strict')
const BASE = 'http://localhost:8787'
const sleep = ms => new Promise(r => setTimeout(r, ms))
async function until(fn, ms = 60000, what = 'condition') {
  const end = Date.now() + ms
  while (Date.now() < end) { const v = fn(); if (v) return v; await sleep(50) }
  throw Error('timeout waiting for ' + what)
}
async function page(storage = {}) {
  const html = await (await fetch(BASE + '/')).text()
  const dom = new JSDOM(html, {url:BASE + '/', pretendToBeVisual:true, runScripts:'dangerously'})
  const w = dom.window
  for (const [k, v] of Object.entries(storage)) w.localStorage.setItem(k, v)
  w.fetch = (url, opts) => fetch(new URL(url, BASE).href, opts)
  w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, {get:(t, k) => k in t ? t[k] : () => {}, set:(t, k, v) => (t[k] = v, true)})
  w.ResizeObserver = class { observe() {} }
  w.HTMLDialogElement.prototype.showModal = function () { this.open = true }
  w.HTMLDialogElement.prototype.close = function () { this.open = false }
  w.confirm = () => true
  w.URL.createObjectURL = () => 'blob:x'; w.URL.revokeObjectURL = () => {}
  const errors = []
  w.addEventListener('error', e => errors.push(e.error || e.message))
  w.addEventListener('unhandledrejection', e => errors.push(e.reason))
  for (const src of ['/game.js', '/storage.js', '/app.js']) {
    const script = w.document.createElement('script')
    script.textContent = await (await fetch(BASE + src)).text()
    w.document.body.append(script)
  }
  const ev = s => w.eval(s)
  await until(() => ev('state.game && !state.busy'), 20000, 'game open')
  return {w, ev, errors, $:id => w.document.getElementById(id), dom}
}
function setSelect(select, value, w) { select.value = String(value); select.dispatchEvent(new w.Event('change')) }
function playerSelect(p, side, label) {
  const card = p.$('player-' + side)
  const lab = [...card.querySelectorAll('label')].find(l => l.firstChild?.textContent?.trim() === label)
  return lab.querySelector('select, input')
}
function setPlayer(p, side, kind, fields = {}) {
  setSelect(playerSelect(p, side, 'Player'), kind, p.w)
  for (const [label, value] of Object.entries(fields)) {
    const control = playerSelect(p, side, label)
    if (control.type === 'checkbox') { control.checked = value; control.dispatchEvent(new p.w.Event('change')) }
    else setSelect(control, value, p.w)
  }
}
const plies = p => p.ev('state.game.record.plies.length')
const click = (p, id) => { assert.ok(!p.$(id).disabled, id + ' is disabled'); p.$(id).click() }

;(async () => {
  const p = await page()
  console.log('loaded:', p.ev('state.game.record.name'), '| chip:', p.$('service-chip').textContent)
  await until(() => p.ev('state.checkpoints.length'), 10000, 'checkpoints')
  // a fresh classical game, built-in (White) vs Apeiron L1 (Black)
  const firstId = p.ev('state.game.record.id')
  setSelect(p.$('preset'), 'classical', p.w)
  await until(() => p.ev(`state.game.record.id !== ${JSON.stringify(firstId)} && !state.busy`), 10000, 'new game')
  setPlayer(p, 'white', 'builtin', {Nodes:64})
  setPlayer(p, 'black', 'apeiron', {Level:1, Time:100})
  p.ev('match.delay = 0')
  assert.equal(p.ev('match.state'), 'idle')
  click(p, 'match-start')
  await until(() => plies(p) >= 4, 60000, '4 plies')
  click(p, 'match-pause')
  const pausedAt = await until(() => p.ev("match.state === 'paused' && state.game.record.plies.length"), 30000, 'paused')
  await sleep(1500)
  assert.equal(plies(p), pausedAt, 'no move after pause')
  console.log('pause ok at ply', pausedAt, '| progress:', p.$('match-progress').textContent)
  // resume, then stop while a search is pending: nothing lands
  click(p, 'match-start')
  await until(() => p.ev('match.pending'), 20000, 'pending')
  const before = plies(p)
  click(p, 'match-stop')
  await sleep(2000)
  assert.equal(plies(p), before, 'stop applied a move')
  assert.equal(p.ev('match.state'), 'stopped')
  console.log('stop ok at ply', before)
  // step back: position info shows what the engine saw from there
  p.$('step-first').click(); p.$('step-next').click()
  assert.equal(p.ev('state.view'), 1)
  const info = p.$('position-info').textContent
  assert.match(info, /Black played from here/); assert.match(info, /Apeiron .* level 1/)
  p.$('step-first').click()
  assert.match(p.$('position-info').textContent, /Built-in MCTS/)
  assert.ok(p.$('graph').querySelector('svg path'), 'graph has a series')
  // fresh analysis at the shown (earlier) position with the newest checkpoint
  p.$('tab-analyze').click()
  const analyzeSelect = [...p.$('analyze-engine').querySelectorAll('label')].find(l => l.firstChild.textContent.trim() === 'Player').querySelector('select')
  setSelect(analyzeSelect, 'checkpoint', p.w)
  setSelect([...p.$('analyze-engine').querySelectorAll('label')].find(l => l.firstChild.textContent.trim() === 'Fresh visits').querySelector('select'), 64, p.w)
  click(p, 'analyze')
  await until(() => p.ev('state.game.record.reanalysis.length') === 1, 60000, 'analysis')
  const r = p.ev('state.game.record.reanalysis[0]')
  assert.equal(r.index, 0); assert.equal(r.analysis.kind, 'checkpoint')
  assert.match(p.$('position-info').textContent, /Fresh analysis/)
  console.log('fresh analysis ok:', r.analysis.checkpoint, r.analysis.root_visits, 'visits on', r.analysis.device, '·', r.analysis.device_reason)
  // export/import round trip through the referee
  const exported = p.ev('G.serialize(state.game.record)')
  const imported = await p.ev(`importText(${JSON.stringify(exported)})`)
  assert.equal(JSON.stringify(imported.plies), JSON.stringify(JSON.parse(exported).plies))
  assert.notEqual(imported.id, JSON.parse(exported).id)
  // continue from ply 2: a new game, the original untouched in the library
  const originalId = p.ev('state.game.record.id'), originalPlies = plies(p)
  p.$('step-first').click(); p.$('step-next').click(); p.$('step-next').click()
  click(p, 'continue')
  await until(() => p.ev('state.game.record.id') !== originalId && !p.ev('state.busy'), 10000, 'continuation')
  assert.equal(plies(p), 2)
  assert.equal((await p.ev(`readGame(${JSON.stringify(originalId)})`)).plies.length, originalPlies)
  console.log('continue ok; library has', p.ev('libraryIndex().length'), 'games')
  // checkpoint vs checkpoint; Stop during a long search cancels it on the service
  const cps = p.ev('state.checkpoints.map(c => c.path)')
  setPlayer(p, 'white', 'checkpoint', {Checkpoint:cps[2], 'Fresh visits':64})
  setPlayer(p, 'black', 'checkpoint', {Checkpoint:cps[0], 'Fresh visits':64})
  click(p, 'match-start')
  await until(() => plies(p) >= 4, 120000, 'checkpoint plies')
  click(p, 'match-pause')
  await until(() => p.ev("match.state === 'paused'"), 60000, 'paused')
  const series = p.ev('G.graphSeries(state.game.record).map(s => s.label)')
  console.log('checkpoint match ok; graph series:', series)
  assert.equal(series.length, 5)
  assert.equal(p.$('graph').querySelectorAll('svg path').length, 5)
  setPlayer(p, 'white', 'checkpoint', {Checkpoint:cps[2], 'Fresh visits':4096})
  setPlayer(p, 'black', 'checkpoint', {Checkpoint:cps[0], 'Fresh visits':4096})
  click(p, 'match-start')
  await until(() => p.ev('match.pending && state.progress?.job === match.pending.job && state.progress.waves > 20'), 60000, 'service progress')
  await sleep(400)
  console.log('progress line:', p.$('match-progress').textContent)
  assert.match(p.$('match-progress').textContent, /searching · [0-9.]+ s · [0-9,]+ \/ 4,096 fresh visits/)
  const n = plies(p)
  const t = Date.now(); click(p, 'match-stop')
  await until(async () => true)
  let current = 'x'
  while (Date.now() - t < 5000) { current = (await (await fetch('http://127.0.0.1:8788/status')).json()).current; if (!current) break; await sleep(50) }
  assert.equal(current, null, 'service still searching after Stop')
  console.log(`service search cancelled ${Date.now() - t} ms after Stop`)
  await sleep(500); assert.equal(plies(p), n)
  // reload: the same game comes back paused
  const storage = {}
  for (let i = 0; i < p.w.localStorage.length; i++) { const k = p.w.localStorage.key(i); storage[k] = p.w.localStorage.getItem(k) }
  await sleep(400)  // the debounced save
  for (let i = 0; i < p.w.localStorage.length; i++) { const k = p.w.localStorage.key(i); storage[k] = p.w.localStorage.getItem(k) }
  const q = await page(storage)
  assert.equal(q.ev('state.game.record.id'), p.ev('state.game.record.id'))
  assert.equal(q.ev('match.state'), 'paused')
  assert.equal(q.ev('state.game.record.plies.length'), n)
  console.log('reload ok: paused, plies', n)
  // evaluation game: read-only, unresolved caps stay unresolved, continue makes a copy
  q.$('tab-library').click()
  await until(() => q.ev('state.evals.loaded'), 20000, 'eval reports')
  const reports = q.ev('state.evals.reports')
  const ri = reports.findIndex(r => r.path.includes('eval-028-level4') && r.games.some(g => g.outcome === 'capped'))
  setSelect(q.$('eval-report'), ri, q.w)
  const gi = reports[ri].games.find(g => g.outcome === 'capped').index
  setSelect(q.$('eval-game'), gi, q.w)
  click(q, 'eval-open')
  await until(() => q.ev("state.game.record.source?.kind === 'eval' && !state.busy"), 30000, 'eval game')
  assert.ok(q.ev('state.game.record.readonly'))
  assert.match(q.$('match-progress').textContent, /unresolved \(not a draw\)/)
  assert.ok(q.$('match-start').disabled)
  const evalId = q.ev('state.game.record.id'), evalPlies = q.ev('state.game.record.plies.length')
  console.log('eval game ok:', q.ev('state.game.record.name'), evalPlies, 'plies, prefix', q.ev('state.game.record.source.prefix_plies'))
  q.$('step-first').click(); for (let i = 0; i < 10; i++) q.$('step-next').click()
  click(q, 'continue')
  await until(() => q.ev('state.game.record.id') !== evalId && !q.ev('state.busy'), 10000, 'eval continuation')
  assert.equal(q.ev('state.game.record.plies.length'), 10); assert.ok(!q.ev('state.game.record.readonly'))
  assert.equal((await q.ev(`readGame(${JSON.stringify(evalId)})`)).plies.length, evalPlies)
  // Apeiron gets the full history from the eval start through its prefix
  setPlayer(q, 'white', 'apeiron', {Level:1, Time:100}); setPlayer(q, 'black', 'apeiron', {Level:1, Time:100})
  q.ev('match.delay = 0')
  q.$('engine-move').click()
  await until(() => q.ev('state.game.record.plies.length') === 11, 30000, 'apeiron move')
  assert.equal(q.ev('state.game.record.plies[10].analysis.full_history'), true)
  console.log('eval continuation ok; Apeiron full history:', q.ev('state.game.record.plies[10].analysis.full_history'))
  const errs = [...p.errors, ...q.errors]
  if (errs.length) { console.log('PAGE ERRORS', errs); process.exit(1) }
  console.log('ALL SMOKE CHECKS PASSED')
  process.exit(0)
})().catch(e => { console.error('FAILED', e); process.exit(1) })
