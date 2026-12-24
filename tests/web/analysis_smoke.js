// Live analysis checks against local servers :8787 / :8788. Uses an isolated
// jsdom page/storage; checkpoint queries follow the service's GPU policy.
// NODE_PATH=/path/to/node_modules node tests/web/analysis_smoke.js
const {JSDOM} = require('jsdom')
const assert = require('node:assert/strict')
const BASE = 'http://127.0.0.1:8787'
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms))
async function until(check, description, timeout = 120000) {
  const end = Date.now() + timeout
  while (Date.now() < end) { if (check()) return; await sleep(40) }
  throw Error('Timed out: ' + description)
}
async function page(storage = {}) {
  const dom = new JSDOM(await (await fetch(BASE)).text(), {url:BASE, pretendToBeVisual:true, runScripts:'dangerously'})
  const w = dom.window, errors = []
  for (const [key, value] of Object.entries(storage)) w.localStorage.setItem(key, value)
  w.fetch = (url, options) => fetch(new URL(url, BASE), options)
  w.HTMLCanvasElement.prototype.getContext = () => new Proxy({}, {get:(t,k) => t[k] || (() => {}), set:(t,k,v) => (t[k]=v,true)})
  w.ResizeObserver = class {observe() {}}
  w.HTMLDialogElement.prototype.showModal = function () {this.open = true}
  w.HTMLDialogElement.prototype.close = function () {this.open = false}
  w.confirm = () => true
  w.URL.createObjectURL = () => 'blob:analysis'; w.URL.revokeObjectURL = () => {}
  w.HTMLAnchorElement.prototype.click = function () {} // downloads are checked in Chromium
  w.addEventListener('error', e => errors.push(e.error || e.message))
  w.addEventListener('unhandledrejection', e => errors.push(e.reason))
  for (const file of ['/game.js','/storage.js','/app.js']) {
    const script = w.document.createElement('script')
    script.textContent = await (await fetch(BASE + file)).text()
    w.document.body.append(script)
  }
  const ev = code => w.eval(code), $ = id => w.document.getElementById(id)
  await until(() => ev('state.game && !state.busy && state.checkpoints.length'), 'page ready')
  return {dom,w,ev,$,errors}
}
function change(p, id, value) {
  p.$(id).value = String(value)
  p.$(id).dispatchEvent(new p.w.Event('change'))
}
function engineField(p, name, value) {
  const label = [...p.$('analyze-engine').querySelectorAll('label')].find(l => l.firstChild.textContent.trim() === name)
  assert.ok(label, 'missing field ' + name)
  const input = label.querySelector('select,input')
  input.value = String(value); input.dispatchEvent(new p.w.Event('change'))
}
async function analyze(p) {
  const n = p.ev('state.game.record.reanalysis.length')
  assert.equal(p.$('analyze').disabled, false)
  p.$('analyze').click()
  await until(() => p.ev('state.game.record.reanalysis.length') > n || p.ev('analysis.error'), 'analysis')
  assert.equal(p.ev('analysis.error'), null)
  return p.ev('state.game.record.reanalysis.at(-1).analysis')
}
function storage(p) {
  return Object.fromEntries(Array.from({length:p.w.localStorage.length}, (_,i) => {
    const key = p.w.localStorage.key(i); return [key,p.w.localStorage.getItem(key)]
  }))
}

;(async () => {
  const p = await page()
  const initial = p.ev('state.game.record.id')
  change(p,'preset','classical')
  await until(() => p.ev('state.game.record.id') !== initial && !p.ev('state.busy'), 'classical game')
  p.$('tab-analyze').click()
  engineField(p,'Player','checkpoint')
  engineField(p,'Checkpoint',p.ev("state.checkpoints.find(c=>c.path.includes('rebuild-v3d-20261024')).path"))
  engineField(p,'Fresh visits',256)
  change(p,'data-limit',0); change(p,'line-limit',3); change(p,'pv-limit',0)
  const a = await analyze(p)
  assert.equal(a.candidates.length,a.action_count)
  assert.ok(a.candidates.length > 25)
  assert.ok(a.variations[0].moves.length > 1, 'searched continuation has multiple plies')
  assert.equal(p.$('metric-actions').textContent, a.action_count.toLocaleString())
  assert.equal(p.$('metric-expanded').textContent,a.root_expanded.toLocaleString())
  assert.equal(p.$('candidates').querySelectorAll('.action-row').length,25)
  assert.ok(p.$('analysis-summary').querySelectorAll('.pv-moves button').length > 1)
  change(p,'row-limit',0); change(p,'arrow-limit',0)
  assert.equal(p.$('candidates').querySelectorAll('.action-row').length,a.candidates.length)
  p.ev('renderArrowLegend()') // jsdom has no canvas layout / resize observer
  assert.match(p.$('arrow-legend').textContent,new RegExp(`${a.candidates.length} of ${a.candidates.length}`))
  p.$('engine-debug').open = true; p.$('engine-debug').dispatchEvent(new p.w.Event('toggle'))
  assert.equal(JSON.parse(p.$('engine-debug-json').textContent).candidates.length,a.action_count)
  p.$('analysis-export').click()
  console.log('checkpoint:',a.checkpoint,a.device,a.action_count,'choices,',a.root_expanded,'searched, PV',a.variations[0].moves.length)

  // Clicking/stepping a line is read-only; branching copies the root history.
  const originalId = p.ev('state.game.record.id'), originalStart = p.ev('JSON.stringify(state.game.record.start)')
  p.$('analysis-summary').querySelector('.pv-moves button').click()
  await until(() => p.ev('state.linePreview?.step === 1'), 'PV preview')
  assert.equal(p.ev('state.game.record.plies.length'),0)
  assert.equal(p.$('line-preview').hidden,false)
  assert.equal(p.$('analyze').disabled,true)
  p.$('pv-next').click(); assert.equal(p.ev('state.linePreview.step'),2)
  p.$('pv-prev').click(); assert.equal(p.ev('state.linePreview.step'),1)
  p.$('pv-close').click(); assert.equal(p.ev('state.linePreview'),null)
  p.ev('renderArrowLegend()')
  assert.equal(p.$('arrow-legend').hidden,false)
  p.$('analysis-summary').querySelectorAll('.pv-moves button')[1].click()
  await until(() => p.ev('state.linePreview?.step === 2'), 'PV preview again')
  p.$('pv-branch').click()
  await until(() => p.ev('state.game.record.id') !== originalId && !p.ev('state.busy'), 'PV branch')
  assert.equal(p.ev('state.game.record.plies.length'),2)
  assert.equal(p.ev('JSON.stringify(state.game.record.start)'),originalStart)
  const savedOriginal=await p.ev(`readGame(${JSON.stringify(originalId)})`)
  assert.equal(savedOriginal.plies.length,0)
  assert.equal(savedOriginal.reanalysis[0].analysis.candidates.length,a.action_count)

  // Reopen original, inspect Apeiron MultiPV with metrics that it actually reports.
  await p.ev(`readGame(${JSON.stringify(originalId)}).then(record=>openRecord(record,0))`)
  engineField(p,'Player','apeiron'); engineField(p,'Level',8)
  engineField(p,'Time',1000); engineField(p,'Analysis lines (MultiPV)',3)
  const b = await analyze(p)
  assert.ok(b.variations.length >= 2)
  assert.ok(b.principal_variation.length > 1)
  assert.ok(b.nodes > 0)
  assert.equal(p.$('builtin-coverage').hidden,true)
  assert.match(p.$('metric-expanded-label').textContent,/not root coverage/)
  assert.equal(p.$('metric-nodes').textContent,b.nodes.toLocaleString())
  assert.match(p.$('analysis-summary').textContent,/Principal line/)
  assert.equal(p.ev('state.game.record.reanalysis[0].analysis.candidates.length'),a.action_count)
  console.log('Apeiron:',b.variations.length,'lines,',b.nodes,'nodes, PV',b.principal_variation.length)

  // Settings and all saved data survive reload/import; no eight-choice storage cap.
  await sleep(450)
  const q = await page(storage(p))
  assert.equal(q.ev('state.inspect.rows'),0); assert.equal(q.ev('state.inspect.arrows'),0)
  assert.equal(q.ev('state.game.record.reanalysis[0].analysis.candidates.length'),a.action_count)
  assert.equal(q.ev('state.game.record.reanalysis[1].analysis.variations.length'),b.variations.length)
  const imported = await q.ev('importText(G.serialize(state.game.record))')
  assert.equal(imported.reanalysis[0].analysis.candidates.length,a.action_count)
  assert.equal(imported.reanalysis[1].analysis.variations.length,b.variations.length)
  assert.deepEqual([...p.errors,...q.errors],[])
  p.dom.window.close(); q.dom.window.close()
  console.log('ALL ANALYSIS SMOKE CHECKS PASSED')
})().then(() => process.exit(0)).catch(e => {console.error(e);process.exit(1)})
