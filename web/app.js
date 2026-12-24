'use strict'
// Relative Chess web UI. Game records, engine settings and the match/analysis
// controllers live in game.js (tested with mocked engines in tests/web); this
// file is the DOM, the board and the two servers' APIs.
const G = window.RelativeGame
const $ = id => document.getElementById(id)
const canvas = $('board'), ctx = canvas.getContext('2d')
const glyph = {K:'♚', Q:'♛', R:'♜', B:'♝', N:'♞', P:'♟'}
const pieceName = {K:'king',Q:'queen',R:'rook',B:'bishop',N:'knight',P:'pawn'}
const camera = {x:4n, y:4n, cell:58, width:0, height:0}
const clone = G.clone
const square = p => ({x:String(p.x), y:String(p.y)})
const num = (x, d = 0) => Number.isFinite(Number(x)) ? Number(x) : d
const format = n => new Intl.NumberFormat('en', {maximumFractionDigits:1}).format(n)
const signed = v => v == null || !Number.isFinite(v) ? '—' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2)
const cap = s => s[0].toUpperCase() + s.slice(1)
const sq = s => `${s.x},${s.y}`
const moveText = mv => `${sq(mv.from)} → ${sq(mv.to)}${mv.promotion ? '=' + mv.promotion : ''}`
const sameMove = (a, b) => a && b && sq(a.from) === sq(b.from) && sq(a.to) === sq(b.to) && (a.promotion || null) === (b.promotion || null)
const ENGINE_SERVICE = `http://${location.hostname}:8788`
const SERIES = ['--series-1', '--series-2', '--series-3', '--series-4', '--series-5', '--series-6']  // validated categorical order
const LIBRARY = 'relative-chess-library', CURRENT = 'relative-chess-current', GAME = id => 'relative-chess-game:' + id
const PREFS = 'relative-chess-ui'

const state = {
  // board and relative-action browsing (the shown position)
  position:null, selected:null, preview:null, hover:null, actions:[], relations:false, seed:42, version:0,
  modelLocations:false, modelLocationScope:'all', actionsReady:false,
  presets:[], versions:null, model:null,
  // the open game: record plus derived positions/statuses (from the referee)
  game:null, view:0, busy:false,
  follow:true, arrows:true, tab:'game', analyzeSpec:null,
  checkpoints:[], apeironVersions:[], service:{online:null}, progress:null, lastRaw:null, storageError:null,
  evals:{loaded:false, reports:[]},
  inspect:G.inspectionOptions(), linePreview:null, pvToken:0, guide:null, editor:null,
}
const gameStorage = new window.RelativeStorage.Store({indexedDB:window.indexedDB,localStorage:window.localStorage})
gameStorage.ready.catch(error => {state.storageError=`Game storage unavailable: ${error.message}. Export the current game.`;renderLibrary()})
let offscreen = []
let modelLocationMarkers = new Map()

// ---- small DOM helpers -------------------------------------------------------------
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag)
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue
    if (k === 'class') node.className = v
    else if (k === 'text') node.textContent = v
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v)
    else if (k === 'disabled' || k === 'checked') node[k] = Boolean(v)
    else node.setAttribute(k, v === true ? '' : v)
  }
  for (const c of children.flat()) if (c != null && c !== false) node.append(c.nodeType ? c : document.createTextNode(String(c)))
  return node
}
function choice(options, value, onchange, props = {}) {
  const node = el('select', props, options.map(([v, text]) => el('option', {value:String(v), text})))
  if (!options.some(([v]) => String(v) === String(value))) node.append(el('option', {value:String(value), text:String(value)}))
  node.value = String(value)
  node.addEventListener('change', () => onchange(node.value))
  return node
}
const labelled = (text, control) => el('label', {}, text, control)
const checkbox = (text, checked, onchange, props = {}) =>
  el('label', {class:'check'}, el('input', {type:'checkbox', checked, onchange:e => onchange(e.target.checked), ...props}), text)
function notice(text, error = false) {
  const recorded = state.game?.record.versions?.rules, current = state.versions?.rules
  const warning = recorded && current && recorded !== current
    ? `Recorded rules: ${recorded}; current referee: ${current}.` : ''
  $('notice').textContent = warning && !String(text).includes(warning) ? `${text} ${warning}` : text
  $('notice').className = 'notice' + (error || warning ? ' error' : '')
}

// ---- servers ----------------------------------------------------------------------
async function api(path, body = {}, {signal, timeout = 45000} = {}) {
  const controller = new AbortController()
  let timedOut = false
  const abort = () => controller.abort()
  if (signal?.aborted) abort()
  signal?.addEventListener('abort',abort,{once:true})
  const timer = setTimeout(() => {timedOut=true;abort()},timeout)
  try {
    const response = await fetch('/api/' + path, {method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body), signal:controller.signal})
    const data = await response.json()
    if (!response.ok || data.error) throw Error(data.error || `Request failed (${response.status})`)
    return data
  } catch (e) {
    if (timedOut) throw Error('The referee request timed out. You can retry; the current game is kept.')
    if (signal?.aborted) throw Object.assign(Error('Loading cancelled.'),{name:'AbortError'})
    throw e
  } finally {clearTimeout(timer);signal?.removeEventListener('abort',abort)}
}
async function service(path, body) {
  let response
  try {
    response = await fetch(ENGINE_SERVICE + path, body === undefined ? {} :
      {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)})
  } catch { throw Error('Engine service offline: run python scripts/run_web_engine.py') }
  const data = await response.json()
  if (!response.ok || data.error) throw Error(data.error || `Engine service failed (${response.status})`)
  return data
}
function baseConfig() {
  const width = num($('width').value, 4)
  return {widening_base:width, widening_scale:num($('growth').value, 1.5), widening_exponent:.5, alpha_depth:8,
          alpha_width:Math.max(4, width * 6), seed:state.seed, local_radius:2, group:true}
}
const webClient = window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random()}`
const searchEpochs = new Map(), liveTrees = new Map(), cancelledJobs = new Set()
let inspectionToken = 0, inspectionPending = false
const treeKey = (game, role, position) => `${game.record.id}:${role}:${G.positionKey(position)}`
const searchOwner = (game, role) => ({client:webClient, game:game.record.id, role})
async function completeLines(a, owner, position, options, current) {
  const wanted = options.lines, all = [...(a.variations || [])]
  while (a.next_line_offset != null && (!wanted || all.length < wanted) && current()) {
    const reply = await service('/inspect', {owner, tree_id:a.tree.id, generation:a.tree.generation,
      position, ...options, line_offset:a.next_line_offset, lines:wanted ? wanted-all.length : 0})
    a = reply.analysis; all.push(...a.variations)
  }
  return {...a, variations:all}
}
let jobCounter = 0
const newJob = () => Date.now() * 1000 + (jobCounter++ % 1000)  // unique, below 2^53
const seedFor = (record, index) => parseInt(G.positionKey({id:record.id, index}).slice(0, 8), 16) >>> 0

// One engine request for the position at `index` of the open game.
function engineSearch(spec, index, {role = null} = {}) {
  const game = state.game, position = game.positions[index], id = newJob()
  role ||= position.turn
  const key = G.positionKey(position), owner = searchOwner(game, role)
  const seed = seedFor(game.record, `${role}:${searchEpochs.get(`${game.record.id}:${role}`) || 0}`)
  if (spec.kind === 'builtin') return {id, promise:builtinSearch(spec, position, id, key).finally(() => cancelledJobs.delete(id))}
  if (spec.kind === 'checkpoint' && !spec.checkpoint) throw Error('Choose a checkpoint for the trained net')
  const options = {top:state.inspect.candidateLimit, lines:state.inspect.lines,
                   pv_plies:state.inspect.pvPlies, line_mode:state.inspect.lineMode}
  const body = {job:id, engine:spec, position, seed, ...options}
  if (spec.kind === 'checkpoint') body.owner = owner
  if (['checkpoint','apeiron'].includes(spec.kind)) {body.base=game.record.start; body.moves=G.moves(game.record,index)}
  return {id, promise:service('/search', body).then(async reply => {
    if (!reply.cancelled && !cancelledJobs.has(id)) {
      if (reply.analysis.tree) {
        reply.analysis = await completeLines(reply.analysis, owner, position, options, () => !cancelledJobs.has(id))
        liveTrees.set(treeKey(game,role,position),{owner, tree:reply.analysis.tree, analysis:reply.analysis})
        while (liveTrees.size > 32) liveTrees.delete(liveTrees.keys().next().value)
      }
      reply.analysis.position_key = key
    }
    if (cancelledJobs.has(id)) reply={job:id,cancelled:true}
    return reply
  }).finally(() => cancelledJobs.delete(id))}
}
async function builtinSearch(spec, position, job, key) {
  const config = {...baseConfig(), simulations:spec.simulations, mode:spec.mode, job,
                  milliseconds:spec.time_limit ? spec.milliseconds : G.BUILTIN_MAX_MS}
  const r = await api('analyze', {position, config})
  if (r.stats.cancelled) return {cancelled:true}
  if (!r.best_move) throw Error(r.proof || 'The built-in search found no move')
  return {cancelled:false, analysis:{kind:'builtin', mode:spec.mode, simulations_requested:spec.simulations,
    time_limit:spec.time_limit, milliseconds:config.milliseconds, simulations:r.stats.simulations, nodes:r.stats.nodes,
    seconds:r.stats.elapsed_ms / 1000, value:r.value, perspective:'side_to_move', side:position.turn,
    evaluator:r.evaluator, proof:r.proof, mv:r.best_move, position_key:key,
    candidates:G.visibleItems(r.candidates, state.inspect.candidateLimit).map(c => ({...c, q:c.value})),
    stats:r.stats, candidate_total:r.candidates.length,
    candidates_complete:state.inspect.candidateLimit === 0 || state.inspect.candidateLimit >= r.candidates.length,
    principal_variation:G.visibleItems(r.principal_variation || [], state.inspect.pvPlies),
    variations:r.principal_variation?.length ? [{moves:G.visibleItems(r.principal_variation,state.inspect.pvPlies),
      source:'builtin_search', stop:'searched_frontier'}] : [], raw:r}}
}
function cancelJob(pending) {
  cancelledJobs.add(pending.job)
  const request = pending.spec.kind === 'builtin' ? api('cancel', {job:pending.job}) : service('/cancel', {job:pending.job})
  request.catch(() => {})
}
// What a record keeps of an analysis (the raw built-in result stays in memory only).
const stored = G.storedAnalysis

// ---- controllers ------------------------------------------------------------------
const host = {
  game: () => state.game,
  search: (spec, index) => engineSearch(spec, index),
  cancel: cancelJob,
  async apply({index, mv, by, analysis, current}) {
    const game = state.game
    const data = await api('play', {position:game.positions[index], mv, config:baseConfig()})
    if (!current() || state.game !== game || game.positions.length - 1 !== index) return false
    if (analysis?.raw) state.lastRaw = {key:analysis.position_key, raw:analysis.raw}
    appendPly(mv, by, analysis, data)
    return true
  },
  setTimer: (fn, ms) => setTimeout(fn, ms),
  clearTimer: id => clearTimeout(id),
  now: () => performance.now(),
  changed: () => render(),
  storeAnalysis,
}
const match = new G.Match(host, 300)
const analysis = new G.Analysis({...host, search:(spec, index) => engineSearch(spec, index, {role:'analysis'})})

function storeAnalysis({id, index, key, by, analysis: a}) {
  const game = state.game
  if (!game || game.record.id !== id || !game.positions[index] || G.positionKey(game.positions[index]) !== key) return
  if (a.raw) state.lastRaw = {key, raw:a.raw}
  game.record.reanalysis.push({index, key, by, analysis:stored(a), at:new Date().toISOString()})
  save()
  renderPositionInfo(); renderAnalysisSummary(); renderShownActions(); draw()
}

// ---- the open game ---------------------------------------------------------------
function appendPly(mv, by, a, data) {
  const game = state.game, live = state.view === game.positions.length - 1
  game.record.plies.push({mv, by:clone(by), analysis:stored(a), at:new Date().toISOString()})
  game.positions.push(data.position); game.statuses.push(data.status)
  game.revision++; game.over = data.status.state !== 'playing'
  save()
  renderMoves()
  if (live) setView(game.positions.length - 1)
  else { renderGraph(); render() }
}
const checkedReplays = new WeakMap()
const replaySignature = record => JSON.stringify({start:record.start,moves:G.moves(record)})
const replayGame = (record, options = {}) => G.replay(record,(body,signal)=>api('replay',body,{signal}),options)
let opening = 0
async function openRecord(record, view = 'end', options = {}) {
  const token = ++opening, previous = {game:state.game,view:state.view,position:state.position,editor:state.editor}
  match.invalidate(); analysis.stop()
  state.guide = null
  state.busy = true; render()
  try {
    clearTimeout(saveTimer)
    if (previous.game && !options.skipSavePrevious) await writeGame(previous.game.record)
    const cached = checkedReplays.get(record)
    checkedReplays.delete(record)
    const data = cached?.signature === replaySignature(record) ? cached.data : await replayGame(record,options)
    if (token !== opening || options.signal?.aborted) return false
    closeLine(false); state.editor = null; $('position-editor').hidden = true
    state.game = {record, positions:data.positions, statuses:data.statuses, revision:0,
                  over:data.statuses.at(-1).state !== 'playing'}
    state.view = 0; state.position = data.positions[0]
    match.state = G.restoredState(record); match.error = null
    state.lastRaw = null
    if (record.versions?.rules && state.versions && record.versions.rules !== state.versions.rules)
      notice(`Recorded with rules ${record.versions.rules}; the referee is ${state.versions.rules}. Every move still replayed.`, true)
    renderPlayers(); renderMoves()
    state.view = -1
    setView(view === 'end' ? data.positions.length - 1 : view)
    fit()
    await writeGame(record)
    return true
  } catch (e) {
    if (token !== opening) return false
    const replaced=state.game!==previous.game
    Object.assign(state,previous)
    $('position-editor').hidden = !state.editor
    if(replaced && state.game){
      state.version++;state.actions=[];state.actionsReady=false
      renderPlayers();renderMoves();updateBadge();renderMaterial();renderPositionInfo();renderGraph();renderAnalysisSummary();draw()
      refreshActions()
    }
    if ($('import-dialog').open) $('import-error').textContent = e.message
    if (state.editor) $('editor-error').textContent = e.message
    notice(`Could not open “${record.name}”: ${e.message}`, true)
    return false
  } finally { if (token === opening) {state.busy = false; renderLibrary(); render()} }
}
function presetGame(preset, players) {
  return G.newGame({start:preset.position, name:preset.name, source:{kind:'preset', id:preset.id}, versions:state.versions,
                    players:players || state.game?.record.players})
}
const offView = p => p.x < 30 || p.y < 60 || p.x > camera.width - 30 || p.y > camera.height - 50
function setView(index) {
  if (state.editor) return
  closeLine(false)
  const game = state.game
  state.view = Math.max(0, Math.min(index, game.positions.length - 1))
  state.position = game.positions[state.view]
  state.actions = []; state.actionsReady = false
  state.selected = null; state.preview = null; state.hover = null; state.version++
  $('preview').hidden = true
  match.navigated(state.view === game.positions.length - 1)
  if (state.follow && state.view > 0) {
    const to = game.record.plies[state.view - 1].mv.to
    if (offView(point(to))) focus(to, camera.cell)
  }
  updateBadge(); renderMaterial(); highlightMove(); renderPositionInfo(); renderGraph(); renderAnalysisSummary(); renderShownActions()
  draw(); render()
  refreshActions()
}
// What the board's arrows show for a position: your newest fresh analysis of it,
// else the search recorded when the move from it was played; plus that move.
function shownAnalysis(index) {
  const game = state.game, key = G.positionKey(game.positions[index]), ply = game.record.plies[index]
  const fresh = game.record.reanalysis.filter(r => r.index === index && r.key === key).at(-1)
  if (fresh) return {analysis:fresh.analysis, by:fresh.by, fresh:true, played:ply?.mv}
  const original = ply?.analysis
  if (original && (!original.position_key || original.position_key === key)) return {analysis:original, by:ply.by, fresh:false, played:ply.mv}
  return ply ? {analysis:null, by:ply.by, played:ply.mv} : null
}
const ARROW = {candidate:a => `rgba(122,184,232,${a})`, choice:'#ff8f6bdd', played:'#d8b04ccc', preview:'#c9ef7ba6'}
function renderArrowLegend() {
  if (state.editor || state.linePreview) {$('arrow-legend').hidden=true;$('arrow-legend').dataset.signature='';return}
  const node = $('arrow-legend'), shown = state.arrows && state.game ? shownAnalysis(state.view) : null
  const key = (color, text, dashed) => el('span', {}, el('i', {class:dashed ? 'dashed' : null, style:`background:${color}`}), text)
  const items = []
  if (shown?.analysis) {
    const a = shown.analysis
    items.push(el('span', {class:'legend-title', text:`${shown.fresh ? 'Fresh analysis' : 'Recorded search'} · ${G.engineLabel(shown.by)}`}))
    if (a.candidates?.length) items.push(key(ARROW.candidate(.8), `${G.visibleItems(a.candidates,state.inspect.arrows).length} of ${a.candidates.length} returned choices${a.candidates.some(c=>c.visits>0) ? ' (thicker: more visits)' : ''}`))
    if (a.mv) items.push(key(ARROW.choice, 'its choice'))
  }
  if (shown?.played) items.push(key(ARROW.played, shown.analysis ? 'move played in this game' : 'move played in this game (no search recorded)', true))
  if (state.preview || state.hover) items.push(key(ARROW.preview, 'previewed relative choice'))
  const signature = items.map(i => i.textContent).join('|')  // draw() runs on every pan; rebuild only on change
  if (node.dataset.signature === signature) return
  node.dataset.signature = signature
  node.replaceChildren(...items)
  node.hidden = !items.length
}
function moveBlocked() {
  const game = state.game
  if (!game) return 'Loading…'
  if (state.editor) return 'Apply or cancel the position editor before playing.'
  if (game.record.readonly) return 'This is a saved evaluation game. Use “Continue from here” to play from a position.'
  if (state.view !== game.positions.length - 1) return 'You are viewing an earlier position. Step to the live position (End) or use “Continue from here”.'
  if (game.over) return 'The game is over.'
  if (match.pending) return 'An engine is searching.'
  if (state.busy) return 'Busy…'
  const spec = game.record.players[game.positions.at(-1).turn]
  if (match.state === 'running' && G.isEngine(spec)) return 'An engine plays this side. Pause first to move by hand.'
  return null
}
async function makeMove(mv) {
  if (state.linePreview) {notice('Return to the game or open this line as a separate game before playing.',true);return}
  const blocked = moveBlocked()
  if (blocked) { notice(blocked, true); return }
  const game = state.game, index = game.positions.length - 1
  state.busy = true; render()
  try {
    const data = await api('play', {position:game.positions[index], mv, config:baseConfig()})
    if (state.game !== game || game.positions.length - 1 !== index) return
    appendPly(mv, G.spec('human'), null, data)
    notice(moveText(mv))
  } catch (e) { notice(e.message, true); return } finally { state.busy = false; render() }
  match.humanMoved()
}
function manualMove(to) {
  const p = state.position.pieces.find(p => p.id === state.selected)
  if (!p) { notice('Select one of the side-to-move pieces first.', true); return }
  const mv = {from:square(p.at), to:square(to)}
  if (p.kind === 'P' && BigInt(to.y) === BigInt(p.color === 'white' ? state.position.rules.white_promotion : state.position.rules.black_promotion))
    mv.promotion = $('promotion').value
  makeMove(mv)
}
function undo() {
  const game = state.game
  if (!game || game.record.readonly || !game.record.plies.length || match.pending || state.busy) return
  if (match.state === 'running') match.pause()
  game.record.plies.pop(); game.positions.pop(); game.statuses.pop()
  const n = game.positions.length - 1
  game.record.reanalysis = game.record.reanalysis.filter(r => r.index <= n)
  game.revision++; game.over = game.statuses[n].state !== 'playing'
  save(); renderMoves(); setView(Math.min(state.view, n))
}
async function continueHere() {
  const record = state.game.record, copy = G.continueFrom(record, state.view)
  if (await openRecord(copy)) notice(`New game from ply ${copy.source.ply} of “${record.name}”. The original is unchanged in the library.`)
}
function setPlayer(side, spec) {
  rememberSpec(spec)
  state.game.record.players[side] = spec
  match.playersChanged(side)
  save(); renderPlayers()
}

// ---- rolling autosaves / protected manual snapshots / separate file exports ----------------
function libraryIndex() { return gameStorage.entries() }
const storageKey = id => /^(auto|manual):/.test(id) ? id : `auto:${id}`
let saveTimer = null
function save() {
  clearTimeout(saveTimer)
  $('autosave-status').textContent='Saving…'
  saveTimer = setTimeout(() => {saveTimer=null;if (state.game) writeGame(state.game.record)},250)
}
async function writeGame(record, current = true, kind = 'auto') {
  record.updated = new Date().toISOString()
  try {
    await gameStorage.save(record,{kind,current})
    state.storageError = null
    return true
  } catch (e) {
    state.storageError = `Not saved (${e.name || e.message}). Manual saves were preserved. Export the current game to keep it.`
    return false
  } finally {
    renderLibrary()
  }
}
async function readGame(id) {
  const record = await gameStorage.read(storageKey(id))
  return record ? G.validate(record) : null
}
async function saveManual() {
  if (!state.game) return
  const copy=clone(state.game.record)
  copy.id=G.newGame({start:copy.start}).id
  copy.manual_origin_id=state.game.record.id
  if (await writeGame(copy,false,'manual')) notice(`Saved a manual snapshot of “${copy.name}” (${copy.plies.length} plies).`)
}
function flushAutosave() {
  clearTimeout(saveTimer);saveTimer=null
  if (state.game) return writeGame(state.game.record)
}
addEventListener('pagehide',flushAutosave)
document.addEventListener('visibilitychange',()=>{if (document.hidden) flushAutosave()})
function lastSpecs() { try { return JSON.parse(localStorage.getItem('relative-chess-specs')) || {} } catch { return {} } }
function rememberSpec(spec) {
  if (!G.isEngine(spec)) return
  try { localStorage.setItem('relative-chess-specs', JSON.stringify({...lastSpecs(), [spec.kind]:spec})) } catch {}
}
function prefs() { try { return JSON.parse(localStorage.getItem(PREFS)) || {} } catch { return {} } }
function savePrefs() {
  try { localStorage.setItem(PREFS, JSON.stringify({follow:state.follow, arrows:state.arrows, tab:state.tab,
    delay:match.delay, analyze:state.analyzeSpec, inspection:state.inspect,
    modelLocations:state.modelLocations, modelLocationScope:state.modelLocationScope})) } catch {}
}
// Before the game library: one position plus its move line under separate keys.
function migrateOld() {
  try {
    const line = JSON.parse(localStorage.getItem('relative-chess-line'))
    const position = JSON.parse(localStorage.getItem('relative-chess-position'))
    if (!position) return null
    const record = G.newGame({start:line?.base || position, name:'Restored position', versions:state.versions,
                              source:{kind:'migrated'}})
    if (line?.base && Array.isArray(line.moves)) record.plies = line.moves.map(mv => ({mv, by:{kind:'unknown'}, analysis:null}))
    return record
  } catch { return null }
}

// ---- board --------------------------------------------------------------------------
function point(s) { return G.projectSquare(s,camera) }
function world(x, y) { return {x:String(camera.x + BigInt(Math.round((x - camera.width / 2) / camera.cell))), y:String(camera.y - BigInt(Math.round((y - camera.height / 2) / camera.cell)))} }
function focus(s, scale = 58) { camera.x = BigInt(s.x); camera.y = BigInt(s.y); camera.cell = scale; draw() }
function boardPosition() { return state.editor?.position || state.linePreview?.positions[state.linePreview.step] || state.position }
function home() { const position=boardPosition(); if (!position) return; const king = position.pieces.find(p => p.color === position.turn && p.kind === 'K'); if (king) focus(king.at) }
function fit() {
  const position=boardPosition()
  if (!position || camera.width <= 100 || camera.height <= 110) return
  if (!position.pieces.length) {focus({x:'4',y:'4'});return}
  fitSquares(position.pieces.map(p=>p.at))
}
function fitSquares(squares) {
  if (!squares.length || camera.width <= 100 || camera.height <= 110) return
  const xs = squares.map(p => BigInt(p.x)), ys = squares.map(p => BigInt(p.y))
  const min = x => x.reduce((a, b) => a < b ? a : b), max = x => x.reduce((a, b) => a > b ? a : b)
  const x0 = min(xs), x1 = max(xs), y0 = min(ys), y1 = max(ys)
  camera.x = (x0 + x1) / 2n; camera.y = (y0 + y1) / 2n
  camera.cell = Math.min(64, (camera.width - 100) / Number(x1 - x0 + 3n), (camera.height - 110) / Number(y1 - y0 + 3n))
  draw()
}
function modelLocationActions() {
  if (!state.actionsReady || state.editor || state.linePreview) return []
  return state.modelLocationScope === 'selected' ? state.actions.filter(a=>a.piece_id === state.selected) : state.actions
}
function drawModelLocations(position) {
  modelLocationMarkers = new Map()
  $('model-location-panel').hidden = !state.modelLocations
  if (!state.modelLocations) return
  const actions = modelLocationActions(), paused = state.editor || state.linePreview
  for (const a of actions) {
    const key = sq(a.mv.to)
    if (!modelLocationMarkers.has(key)) modelLocationMarkers.set(key,{at:a.mv.to,actions:[]})
    modelLocationMarkers.get(key).actions.push(a)
  }
  let visible = 0
  ctx.save()
  const size = Math.max(4,Math.min(34,camera.cell * .7))
  for (const marker of modelLocationMarkers.values()) {
    const p = point(marker.at)
    if (p.x < 0 || p.y < 0 || p.x > camera.width || p.y > camera.height) continue
    visible++
    ctx.fillStyle = '#59d4ee33';ctx.strokeStyle = '#79e1f4';ctx.lineWidth = 1.5
    ctx.fillRect(p.x-size/2,p.y-size/2,size,size);ctx.strokeRect(p.x-size/2,p.y-size/2,size,size)
  }
  if (!paused) for (const piece of position.pieces) {
    const p = point(piece.at)
    if (p.x < 0 || p.y < 0 || p.x > camera.width || p.y > camera.height) continue
    circle(p.x,p.y,Math.max(12,Math.min(33,camera.cell * .48)),null,'#d7a8f3')
  }
  ctx.restore()
  $('model-location-fit').disabled = !actions.length
  $('model-location-count').textContent = paused ? 'Return to the game to inspect its inputs.'
    : !state.actionsReady ? 'Generating relative actions…'
    : state.modelLocationScope === 'selected' && state.selected === null ? 'Select a side-to-move piece to see its destinations.'
    : `${format(actions.length)} actions · ${format(modelLocationMarkers.size)} distinct destinations · ${format(visible)} on screen · ${format(modelLocationMarkers.size-visible)} off screen · ${position.pieces.length} piece tokens · seed ${state.seed}`
}
function modelLocationTitle(at) {
  if (!state.modelLocations || camera.cell < 12) return ''
  const marker = modelLocationMarkers.get(sq(at))
  if (!marker) return ''
  return `Policy destination (${sq(at)})\n` + marker.actions.map(a=>{
    const piece = state.position.pieces.find(p=>p.id === a.piece_id)
    const dx = BigInt(a.mv.to.x)-BigInt(a.mv.from.x), dy = BigInt(a.mv.to.y)-BigInt(a.mv.from.y)
    return `${pieceName[piece?.kind] || 'Piece'} #${a.piece_id}: (${sq(a.mv.from)}) → (${sq(a.mv.to)})${a.mv.promotion ? '='+a.mv.promotion : ''}; Δ (${dx},${dy})\n${a.label || ''}${a.meaning ? ': '+a.meaning : ''}`
  }).join('\n')
}
function resize() { const r = canvas.getBoundingClientRect(); camera.width = r.width; camera.height = r.height; const dpr = window.devicePixelRatio || 1; canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); draw() }
function circle(x, y, r, fill, stroke) { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); if (fill) { ctx.fillStyle = fill; ctx.fill() } if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.2; ctx.stroke() } }
function line(a, b, color, width = 1, dash = []) { ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash); ctx.stroke(); ctx.setLineDash([]) }
function arrow(a, b, color, width = 2, dash = []) {
  const dx = b.x - a.x, dy = b.y - a.y, angle = Math.atan2(dy, dx)
  if (Math.hypot(dx, dy) < 5) return
  const margin = 30
  const t = Math.min(1, (camera.width / 2 - margin) / Math.max(Math.abs(b.x - camera.width / 2), 1), (camera.height / 2 - margin) / Math.max(Math.abs(b.y - camera.height / 2), 1))
  const end = t < 1 ? {x:camera.width / 2 + (b.x - camera.width / 2) * t, y:camera.height / 2 + (b.y - camera.height / 2) * t} : b
  line(a, end, color, width, dash)
  const head = 8 + width * 1.5
  ctx.beginPath(); ctx.moveTo(end.x, end.y)
  ctx.lineTo(end.x - head * Math.cos(angle - .4), end.y - head * Math.sin(angle - .4))
  ctx.lineTo(end.x - head * Math.cos(angle + .4), end.y - head * Math.sin(angle + .4))
  ctx.closePath(); ctx.fillStyle = color; ctx.fill()
}
function draw() {
  const w = camera.width, h = camera.height, s = camera.cell
  if (!w || !h) return
  ctx.clearRect(0, 0, w, h); ctx.fillStyle = '#10191c'; ctx.fillRect(0, 0, w, h)
  if (s >= 12) {
    const cols = Math.ceil(w / s / 2) + 1, rows = Math.ceil(h / s / 2) + 1
    for (let dx = -cols; dx <= cols; dx++) for (let dy = -rows; dy <= rows; dy++) {
      const x = w / 2 + (dx - .5) * s, y = h / 2 - (dy + .5) * s
      ctx.fillStyle = ((camera.x + camera.y + BigInt(dx + dy)) & 1n) === 0n ? '#1c292c' : '#243438'
      ctx.fillRect(x, y, s + .5, s + .5)
    }
    ctx.font = '9px ui-monospace,Consolas,monospace'; ctx.fillStyle = '#5a7676'; ctx.textAlign = 'center'
    for (let dx = -cols; dx <= cols; dx++) ctx.fillText(String(camera.x + BigInt(dx)), w / 2 + dx * s, h - 35)
    ctx.textAlign = 'left'
    for (let dy = -rows; dy <= rows; dy++) ctx.fillText(String(camera.y + BigInt(dy)), 10, h / 2 - dy * s + 3)
  } else {
    ctx.strokeStyle = '#1c2b2f'; ctx.lineWidth = 1
    for (let x = w / 2 % 40; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke() }
    for (let y = h / 2 % 40; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke() }
  }
  if (!state.position) return
  const position = boardPosition()
  const game = state.game
  // the move that led to the shown position
  const last = state.editor ? null : state.linePreview ? state.linePreview.moves[state.linePreview.step - 1] : game && state.view > 0 ? game.record.plies[state.view - 1].mv : null
  if (last) {
    ctx.save(); ctx.lineWidth = 2; ctx.strokeStyle = '#d8b04c'
    for (const p of [point(last.from), point(last.to)]) ctx.strokeRect(p.x - s / 2, p.y - s / 2, s, s)
    ctx.restore()
  }
  const selectedId = state.editor ? state.editor.selected : state.selected
  const selected = !state.linePreview && position.pieces.find(p => p.id === selectedId)
  if (state.relations && selected) {
    const a = point(selected.at)
    for (const q of position.pieces) {
      if (q.id === selected.id) continue
      const dx = BigInt(q.at.x) - BigInt(selected.at.x), dy = BigInt(q.at.y) - BigInt(selected.at.y)
      const aligned = dx === 0n || dy === 0n || dx === dy || dx === -dy
      line(a, point(q.at), aligned ? '#b7dc6566' : '#6e92851f', aligned ? 1.2 : .6, aligned ? [] : [3, 6])
    }
  }
  drawModelLocations(position)
  for (const a of state.actions.filter(a => !state.editor && !state.linePreview && a.piece_id === state.selected)) {
    const p = point(a.mv.to)
    if (p.x > 0 && p.x < w && p.y > 0 && p.y < h) circle(p.x, p.y, Math.max(2, Math.min(5, s * .08)), a.capture ? '#e5977466' : '#b8dc6555', null)
  }
  // arrows for exactly this position: the shown analysis's candidates (thicker: more
  // visits) and its choice, and the move played from here in this game (dashed)
  if (state.arrows && game && !state.editor && !state.linePreview) {
    const shown = shownAnalysis(state.view), a = shown?.analysis
    const top = G.visibleItems(a?.candidates || [], state.inspect.arrows)
    const most = top.reduce((max,c) => Math.max(max,c.visits || 0),1)
    for (const c of [...top].reverse()) arrow(point(c.mv.from), point(c.mv.to), ARROW.candidate(.25 + .6 * (c.visits || 0) / most), 1.5 + 3.5 * (c.visits || 0) / most)
    if (shown?.played) arrow(point(shown.played.from), point(shown.played.to), ARROW.played, 2, [6, 4])
    if (a?.mv) arrow(point(a.mv.from), point(a.mv.to), ARROW.choice, 2.5)
  }
  const preview = !state.editor && !state.linePreview && (state.hover || state.preview)
  if (preview) arrow(point(preview.mv.from), point(preview.mv.to), ARROW.preview)
  const guided = position.pieces.find(p => p.id === state.guide)
  if (guided) {
    for (const segment of G.alignmentLines(guided.at,camera)) line(segment.a,segment.b,'#ff7770c9',1.5,[8,5])
  }
  renderGuideInfo(guided)
  renderArrowLegend()
  const groups = new Map()
  const distance = p => {
    const dx = BigInt(p.at.x) - camera.x, dy = BigInt(p.at.y) - camera.y
    const ax = dx < 0n ? -dx : dx, ay = dy < 0n ? -dy : dy
    return ax > ay ? ax : ay
  }
  for (const p of position.pieces) for (const marker of G.boardMarkers(p,camera)) {
    const key = `${marker.x.toFixed(6)},${marker.y.toFixed(6)}`
    if (!groups.has(key)) groups.set(key,{...marker,members:[]})
    const group = groups.get(key)
    if (!group.members.some(q => q.id === p.id)) group.members.push(p)
  }
  offscreen = [...groups.values()].map(group => {
    group.members.sort((a,b) => distance(a) < distance(b) ? -1 : distance(a) > distance(b) ? 1 : a.id - b.id)
    return {...group,p:group.members.find(p => p.id === state.guide) || group.members[0]}
  })
  for (const p of position.pieces) {
    const a = point(p.at), bounds = G.markerBounds(camera)
    if (a.x < bounds.left || a.x > bounds.right || a.y < bounds.top || a.y > bounds.bottom) continue
    if (p.id === state.guide) circle(a.x,a.y,Math.max(16,Math.min(32,s * .5)),null,'#ff7770')
    if (p.id === selectedId) {
      ctx.fillStyle = '#c9ef7b24'; const size = Math.min(s, 64); ctx.fillRect(a.x - size / 2, a.y - size / 2, size, size)
      circle(a.x, a.y, Math.max(13, Math.min(29, s * .46)), null, '#c9ef7b')
    }
    const size = Math.max(16, Math.min(48, s * .78))
    ctx.font = `${size}px "Segoe UI Symbol","DejaVu Sans",serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.lineWidth = 2.2
    ctx.strokeStyle = p.color === 'white' ? '#102121' : '#9aa99a'; ctx.fillStyle = p.color === 'white' ? '#f0f1df' : '#182125'
    ctx.strokeText(glyph[p.kind], a.x, a.y + 2); ctx.fillText(glyph[p.kind], a.x, a.y + 2)
  }
  for (const marker of offscreen) {
    const {p,x,y,inside,members} = marker, active = p.id === state.guide
    if (inside) {
      const dx = inside.x - x, dy = inside.y - y, length = Math.hypot(dx,dy)
      if (length > 1) line({x:x + 14 * dx / length,y:y + 14 * dy / length},
                           {x:x + 28 * dx / length,y:y + 28 * dy / length},active ? '#ff7770' : '#8ea9a2',1.5)
    }
    if (marker.slope === 'position') ctx.setLineDash([2,2])
    circle(x,y,13,'#162427',active ? '#ff7770' : '#6d8984')
    ctx.setLineDash([])
    ctx.font = '16px "Segoe UI Symbol",serif';ctx.textAlign='center';ctx.textBaseline='middle'
    ctx.fillStyle = p.color === 'white' ? '#e6eedb' : '#91a899';ctx.fillText(glyph[p.kind],x,y + 1)
    if (members.length > 1) {
      circle(x + 10,y - 10,7,'#364b4b',null);ctx.font='9px ui-monospace,monospace';ctx.fillStyle='#edf0de'
      ctx.fillText(String(members.length),x + 10,y - 10)
    }
  }
  $('board-hint').textContent = s < 12 ? 'Overview · Click a marker to focus · Right-click for guides' : 'Drag to pan · Scroll to zoom · Right-click a piece for guides'
}
function renderGuideInfo(piece) {
  $('alignment-guide-info').hidden = !piece
  if (piece) {
    const label=`${cap(piece.color)} ${pieceName[piece.kind]} (${sq(piece.at)}) · rank, file & diagonal guides`
    if ($('alignment-guide-label').textContent !== label) $('alignment-guide-label').textContent=label
  }
}
function boardHit(x,y) {
  const markers = offscreen.filter(a => Math.hypot(a.x - x,a.y - y) < 17)
  markers.sort((a,b) => Math.hypot(a.x-x,a.y-y) - Math.hypot(b.x-x,b.y-y))
  if (markers.length) return {p:markers[0].p,marker:markers[0]}
  const p = boardPosition()?.pieces.find(p => {const a=point(p.at);return Math.hypot(a.x-x,a.y-y) < Math.max(12,Math.min(camera.cell * .45,28))})
  return {p,marker:null}
}
// Material of the shown position; captures and promotions counted over this game's moves.
const OUTLINE = {K:'♔', Q:'♕', R:'♖', B:'♗', N:'♘', P:'♙'}
function pieceGlyphs(kinds, color) {
  const marks = color === 'white' ? OUTLINE : glyph
  return ['K', 'Q', 'R', 'B', 'N', 'P'].map(k => [k, kinds.filter(x => x === k).length]).filter(([, n]) => n)
    .map(([k, n]) => marks[k] + (n > 1 ? `×${n}` : '')).join(' ')
}
function renderMaterial() {
  const m = state.editor ? G.material([state.editor.position],0) : state.linePreview ? G.material(state.linePreview.positions,state.linePreview.step) : G.material(state.game.positions, state.view)
  const row = color => {
    const s = m[color], them = G.other(color)
    return el('div', {class:'material-row'}, el('span', {class:'material-side', text:cap(color)}),
      el('span', {class:'material-pieces', text:pieceGlyphs(s.pieces, color)}),
      el('b', {text:String(s.value)}),
      el('span', {class:'material-taken', text:s.taken.length ? `took ${pieceGlyphs(s.taken, them)} (${s.taken_value})` : 'took nothing'}),
      s.promoted.length ? el('span', {class:'material-taken', text:`promoted ${pieceGlyphs(s.promoted, color)}`}) : null)
  }
  const lead = m.balance === 0 ? 'Material even' : `${m.balance > 0 ? 'White' : 'Black'} +${Math.abs(m.balance)}`
  $('material').replaceChildren(row('white'), row('black'),
    el('div', {class:'material-balance'}, el('b', {text:lead}), ` · standard values 1/3/3/5/9 · captures since this game's start${state.view < state.game.positions.length - 1 ? `, up to ply ${state.view}` : ''}`))
}
const statusText = s => s.state === 'checkmate' ? `${cap(s.winner)} wins · Checkmate` : `Draw · ${s.reason}`
function updateBadge() {
  if (state.editor) {
    const turn=state.editor.position.turn
    $('turn').textContent=`Editing · ${cap(turn)} to move`
    $('turn-dot').style.background=turn==='white' ? '#edf0de' : '#4b6264'
    return
  }
  if (state.linePreview) {
    const p=state.linePreview, position=p.positions[p.step]
    $('turn').textContent=`Line preview · ${cap(position.turn)} to move`
    $('turn-dot').style.background=position.turn==='white' ? '#edf0de' : '#4b6264'
    return
  }
  const status = state.game.statuses[state.view], turn = state.position.turn
  $('turn-dot').style.background = turn === 'white' ? '#edf0de' : '#7f9788'
  $('turn').textContent = status.state !== 'playing' ? statusText(status) : `${cap(turn)} to move${status.in_check ? ' · Check' : ''}`
}
let drag = null
canvas.addEventListener('pointerdown', e => {
  if (e.button !== 0) return
  canvas.setPointerCapture(e.pointerId); drag = {x:e.offsetX, y:e.offsetY, cx:camera.x, cy:camera.y, moved:false}
})
canvas.addEventListener('pointermove', e => {
  const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, s = world(x, y)
  $('coordinate').textContent = `${s.x}, ${s.y}`
  const {p,marker} = boardHit(x,y)
  const pieceTitle = marker ? marker.members.map(p => `${cap(p.color)} ${pieceName[p.kind]} (${sq(p.at)})`).join('\n')
    + `\n${marker.slope === 'position' ? 'Position indicator' : marker.slope === 'rank' ? 'Rank alignment' : marker.slope === 'file' ? 'File alignment' : 'Diagonal alignment'}`
    : p ? `${cap(p.color)} ${pieceName[p.kind]} (${sq(p.at)})` : ''
  const title = [pieceTitle,modelLocationTitle(s)].filter(Boolean).join('\n')
  if (!title) canvas.removeAttribute('title')
  else if (canvas.title !== title) canvas.title=title
  if (!drag) return
  const dx = x - drag.x, dy = y - drag.y
  if (Math.hypot(dx, dy) > 4) drag.moved = true
  if (drag.moved) { camera.x = drag.cx - BigInt(Math.round(dx / camera.cell)); camera.y = drag.cy + BigInt(Math.round(dy / camera.cell)); draw() }
})
canvas.addEventListener('pointerup', e => {
  if (!drag) return
  const was = drag; drag = null
  if (was.moved || !state.position || state.busy) return
  const r = canvas.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top
  const {p,marker} = boardHit(x,y)
  if (state.editor) {
    if (marker) {focus(p.at);editorSelect(p);return}
    if (camera.cell<12) {if (p) {focus(p.at);editorSelect(p)} else notice('Zoom in or use the editor coordinates to place a piece.');return}
    editorClick(world(x,y),p);return
  }
  if (marker) {focus(p.at);if (!state.linePreview) selectPiece(p);return}
  if (state.linePreview) return
  if (p && p.color === state.position.turn) { selectPiece(p); return }
  if (camera.cell < 12) { if (p) { focus(p.at); return } notice('Zoom in or use exact coordinates to choose a square.'); return }
  if (state.selected !== null) manualMove(world(x, y))
  else if (p) selectPiece(p)
})
canvas.addEventListener('pointercancel', () => drag = null)
canvas.addEventListener('contextmenu', e => {
  e.preventDefault();drag=null
  const r=canvas.getBoundingClientRect(), {p,marker}=boardHit(e.clientX-r.left,e.clientY-r.top)
  if (marker && marker.members.length > 1) {
    const index=marker.members.findIndex(q=>q.id===state.guide)
    state.guide=marker.members[index+1]?.id ?? null
  } else state.guide=p && p.id!==state.guide ? p.id : null
  draw()
})
function zoom(factor) { camera.cell = Math.max(1e-18, Math.min(180, camera.cell * factor)); draw() }
canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(-e.deltaY * .0015)) }, {passive:false})
function selectPiece(p) {
  state.selected = p ? p.id : null; state.preview = null; $('preview').hidden = true
  $('source-label').textContent = p ? `${p.color} ${p.kind} (${p.at.x}, ${p.at.y})` : 'Select a piece'
  draw()
}
// A clickable coordinate that centres the board on that square.
const coord = s => el('button', {class:'coord', title:`Focus ${sq(s)}`, onclick:() => focus(s, Math.max(camera.cell, 24)), text:sq(s)})
const moveButtons = mv => [coord(mv.from), ' → ', coord(mv.to), mv.promotion ? `=${mv.promotion}` : '']

// ---- relative actions of the shown position (Analyze tab) -------------------------------
async function refreshActions() {
  if (state.editor) return
  const version = state.version, position = state.position
  try {
    const data = await api('moves', {position, config:baseConfig()})
    if (version !== state.version) return
    state.actions = data.set.actions
    state.actionsReady = true
    renderShownActions(); draw()
  } catch (e) { if (version === state.version) notice(e.message, true) }
}
function renderShownActions() {
  if (!state.game) return
  const raw = state.lastRaw && state.position && state.lastRaw.key === G.positionKey(state.position) ? state.lastRaw.raw : null
  const a = shownAnalysis(state.view)?.analysis
  const m = G.analysisMetrics(a, state.actions.length)
  $('builtin-metrics').hidden = false
  for (const [key,value,label] of [['actions',m.actions,m.actionsLabel],['expanded',m.expanded,m.expandedLabel],['nodes',m.nodes,m.nodesLabel]]) {
    $('metric-'+key).textContent = value == null ? '—' : format(value)
    $('metric-'+key+'-label').textContent = label
  }
  $('metric-ms').textContent = m.milliseconds == null ? '—' : format(m.milliseconds)
  $('builtin-coverage').hidden = m.coverage == null
  if (m.coverage != null) {
    $('coverage-label').textContent = `${(m.coverage * 100).toFixed(1)}% of engine root choices searched`
    $('coverage-bar').style.width = Math.min(100,m.coverage * 100)+'%'
  }
  $('profile').hidden = a?.kind !== 'builtin' || !raw
  $('advanced').hidden = state.analyzeSpec?.kind !== 'builtin'
  if (raw && a?.kind === 'builtin') {
    const s = raw.stats
    $('candidate-ms').textContent = format(s.candidate_ms) + ' ms'; $('ranking-ms').textContent = format(s.ranking_ms) + ' ms'
    $('raw-count').textContent = format(s.raw_representatives); $('generated-count').textContent = format(s.generated_actions)
    $('search-depth').textContent = s.completed_depth ? `${s.completed_depth} complete · ${s.max_depth} reached` : String(s.max_depth)
  }
  $('engine-debug').hidden = !a
  if ($('engine-debug').open) $('engine-debug-json').textContent = JSON.stringify(a || {},null,2)
  const engine = state.inspect.source === 'engine' && a?.candidates
  $('candidate-help').textContent = engine ? `Engine root choices · ${a.candidates.length} returned${a.candidate_total != null ? ` of ${a.candidate_total}` : ''}${a.candidates_complete === false ? '. Increase “Root choices returned” and analyze again for more data.' : ''}. Preview or play any choice.`
    : 'Relative actions generated by our referee for this position. These are not Apeiron’s internal move groups.'
  if (a) $('model-status').textContent = a.kind === 'checkpoint' ? `Trained net · ${G.checkpointName(a.checkpoint)} · ${a.weights} · ${a.device.toUpperCase()}` : a.kind === 'apeiron' ? `Pinned Apeiron ${a.version ? a.version + ' · ' : ''}${a.commit} · ${a.multipv || 1} requested line(s)` : 'Legacy built-in search'
  else if (state.analyzeSpec) $('model-status').textContent = `${G.engineLabel(state.analyzeSpec)} · awaiting analysis`
  renderCandidates(engine ? a.candidates : state.actions)
}
function limitNote(total, shown) {
  if (shown >= total) return null
  return el('div', {class:'limit-note'}, `Showing ${shown} of ${total}.`,
    el('button',{text:'Show more',onclick:() => setInspection('rows',shown + 25)}),
    el('button',{text:'Show all',onclick:() => setInspection('rows',0)}))
}
function renderCandidates(candidates) {
  const list = $('candidates')
  $('candidate-count').textContent = String(candidates.length)
  const max = candidates.reduce((max,a) => Math.max(max,a.visits || 0),1)
  const shown = G.visibleItems(candidates,state.inspect.rows)
  const definitions = new Map(state.actions.map(d => [moveText(d.mv),d]))
  const rows = shown.map((candidate,index) => {
    const definition = definitions.get(moveText(candidate.mv))
    const a = {...definition,...candidate, id:candidate.id ?? `engine-${index}`}
    a.piece_id ??= state.position.pieces.find(p => sq(p.at) === sq(a.mv.from))?.id
    a.label ||= moveText(a.mv)
    a.meaning ||= a.score != null ? `Engine score ${signed(a.score)} · depth ${a.depth ?? 'not reported'}`
      : `${a.visits ?? 0} visits · Q ${signed(a.q)} · prior ${a.prior == null ? '—' : (a.prior * 100).toFixed(2)+'%'}`
    const preview = el('button', {class:'action-preview', onclick:() => previewAction(a),
      onmouseenter:() => { state.hover = a; draw() }, onmouseleave:() => { state.hover = null; draw() }},
      el('span', {class:'visit-bar', style:`width:${(a.visits || 0) / max * 100}%`}),
      el('span', {class:'action-name', text:a.label}), el('span', {class:'action-meaning', text:a.meaning}))
    return el('div', {class:'action-row' + (state.preview?.id === a.id ? ' active' : '')}, preview,
      el('span', {class:'visit-count', title:'Visits', text:a.visits ?? '·'}),
      el('button', {class:'action-play', title:'Play this move', 'aria-label':'Play ' + a.label, text:'↗', onclick:() => makeMove(a.mv)}))
  })
  list.replaceChildren(...(rows.length ? rows : [el('p', {class:'empty-state', text:'No moves in this position.'})]))
  const note = limitNote(candidates.length,shown.length)
  if (note) list.append(note)
}
function previewAction(a) {
  closeLine()
  state.preview = a; state.selected = a.piece_id
  const p = state.position.pieces.find(p => p.id === a.piece_id)
  $('source-label').textContent = p ? `${p.color} ${p.kind} (${p.at.x}, ${p.at.y})` : ''
  $('target-x').value = a.mv.to.x; $('target-y').value = a.mv.to.y
  $('preview').hidden = false
  $('preview-meaning').textContent = a.meaning; $('preview-coordinates').textContent = a.label
  $('preview-region').textContent = `${format(BigInt(a.represented_squares || 1))} concrete squares · ${a.regions?.length || 0} ray segments`
  $('resample').disabled = !(a.regions?.length && BigInt(a.represented_squares || 1) > 1n)
  for (const row of $('candidates').children) row.classList.remove('active')
  draw()
}

// ---- engine settings cards ----------------------------------------------------------------
const NODES = [64, 256, 1024, 4096, 16384].map(n => [n, format(n)])
const VISITS = G.CHECKPOINT_VISITS.map(n => [n, String(n.toLocaleString('en'))])
const TIMES = [[100, '0.1 s'], [250, '0.25 s'], [1000, '1 s'], [3000, '3 s'], [10000, '10 s']]
const KINDS = [['human', 'You'], ['builtin', 'Built-in search'], ['checkpoint', 'Trained net'], ['apeiron', 'Apeiron']]
function defaultSpec(kind) {
  const spec = G.spec(kind, lastSpecs()[kind] || {})
  if (kind === 'checkpoint' && !spec.checkpoint && state.checkpoints[0]) spec.checkpoint = state.checkpoints[0].path
  return spec
}
function engineCard(node, title, spec, {allowHuman = true, disabled = false, onChange}) {
  const set = values => onChange(G.spec(spec.kind, {...spec, ...values}))
  const dot = {White:'background:#f0f1df', Black:'background:#182125'}[title]
  const children = [el('h4', {}, dot && el('i', {style:dot}), title),
    labelled('Player', choice(KINDS.filter(([k]) => allowHuman || k !== 'human'), spec.kind, kind => onChange(defaultSpec(kind)), {disabled}))]
  if (spec.kind === 'builtin') {
    children.push(el('div', {class:'pair'},
      labelled('Nodes', choice(NODES, spec.simulations, v => set({simulations:Number(v)}), {disabled})),
      labelled('Search', choice([['mcts', 'MCTS'], ['alpha_beta', 'Alpha-beta']], spec.mode, v => set({mode:v}), {disabled}))))
    children.push(el('div', {class:'pair'}, checkbox('Time limit', spec.time_limit, v => set({time_limit:v}), {disabled}),
      spec.time_limit ? choice(TIMES, spec.milliseconds, v => set({milliseconds:Number(v)}), {disabled, 'aria-label':'Time limit'})
                      : el('span', {class:'small-note', text:`nodes only (max ${G.BUILTIN_MAX_MS / 1000} s)`})))
  } else if (spec.kind === 'checkpoint') {
    const options = state.checkpoints.map(c => [c.path, G.checkpointName(c.path)])
    children.push(labelled('Checkpoint', options.length || spec.checkpoint
      ? choice(options, spec.checkpoint || options[0][0], v => set({checkpoint:v}), {disabled})
      : el('span', {class:'small-note', text:'No checkpoints (is the engine service running?)'})))
    children.push(labelled('Search', choice([['puct', 'PUCT'], ['gumbel', 'Gumbel (no noise)']], spec.search,
      v => set({search:v, ...(v === 'gumbel' ? {milliseconds:0} : {})}), {disabled, title:'PUCT is the evaluation search. Gumbel uses the selected checkpoint\'s root candidate settings, without noise. Newer checkpoints keep the top 16 and add one move per missing piece, up to 32.'})))
    if (spec.search !== 'gumbel')
      children.push(labelled('Limit', choice([[0, 'by visits'], ...TIMES.map(([ms, text]) => [ms, `${text} per move`])], spec.milliseconds,
        v => set({milliseconds:Number(v)}), {disabled, title:'With a time limit the search stops on the clock and plays its best move so far. Gumbel search needs a fixed number of visits. 16 or 32 leaves per wave are fastest.'})))
    children.push(el('div', {class:'pair'},
      labelled(spec.search === 'gumbel' ? 'Visits' : 'Fresh visits', choice(VISITS, spec.visits, v => set({visits:Number(v)}), {disabled:disabled || Boolean(spec.milliseconds)})),
      labelled('Leaves per wave', choice([1, 4, 8, 16, 32].map(n => [n, n === 1 ? '1 (sequential)' : String(n)]), spec.leaves,
        v => set({leaves:Number(v)}), {disabled, title:'Batch several descents of one search (unscored virtual visits): faster, nearly the same moves'}))))
    children.push(checkbox('Moves-left bonus', spec.moves_left, v => set({moves_left:v}),
      {disabled, title:'Prefer faster wins; applied only when the checkpoint has a trained moves-left head'}))
  } else if (spec.kind === 'apeiron') {
    const versions = state.apeironVersions.filter(v => v.available)
    if (versions.length > 1 || spec.version)
      children.push(labelled('Version', choice([['', `${versions.find(v => v.series)?.version || 'pinned'} (evaluation pin)`],
        ...versions.filter(v => !v.series).map(v => [v.version, `${v.version} · ${v.commit}`])], spec.version || '',
        v => set({version:v}), {disabled, title:'Pinned Apeiron builds (eval/apeiron*.json). Reviews and training evaluations use the evaluation pin.'})))
    children.push(el('div', {class:'pair'},
      labelled('Level', choice([1, 2, 3, 4, 5, 6, 7, 8].map(n => [n, n === 8 ? '8 (full strength)' : String(n)]), spec.level, v => set({level:Number(v)}), {disabled})),
      labelled('Time', choice(TIMES, spec.milliseconds, v => set({milliseconds:Number(v)}), {disabled}))))
    children.push(labelled('Depth cap', choice([[0, 'none (time only)'], ...[1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20].map(n => [n, String(n)])],
      spec.depth || 0, v => set({depth:Number(v)}), {disabled, title:'The evaluation ladder plays level 8 at these depths'})))
    children.push(labelled('Analysis lines (MultiPV)', choice([[1,'1'],[3,'3'],[5,'5'],[10,'10'],[0,'All available']], spec.multipv,
      v => set({multipv:Number(v)}), {disabled:disabled || spec.level !== 8,
        title:'Level 8 only. More lines divide the same time budget across alternatives.'})))
  }
  node.replaceChildren(...children)
}
function renderPlayers() {
  const record = state.game.record
  for (const side of ['white', 'black'])
    engineCard($('player-' + side), cap(side), record.players[side], {disabled:record.readonly || Boolean(state.editor), onChange:spec => setPlayer(side, spec)})
  engineCard($('analyze-engine'), 'Analyze with', state.analyzeSpec, {allowHuman:false,
    onChange:spec => { rememberSpec(spec); state.analyzeSpec = spec; savePrefs(); renderPlayers(); renderShownActions() }})
  render()
}

// ---- match bar, steps, move list ------------------------------------------------------------
function render() {
  const game = state.game
  if (!game) return
  const record = game.record, live = state.view === game.positions.length - 1
  const turn = game.positions.at(-1).turn, toMove = record.players[turn]
  const pill = $('match-state')
  let label = {idle:'Idle', running:'Running', pausing:'Pausing…', paused:'Paused', stopped:'Stopped'}[match.state]
  if (record.readonly) label = 'Review'
  else if (game.over) label = 'Game over'
  pill.textContent = label
  pill.className = 'state-pill ' + (match.error ? 'error' : match.pending ? 'searching' : match.state)
  $('match-players').replaceChildren('White ', el('b', {text:G.engineLabel(record.players.white)}), ' · Black ', el('b', {text:G.engineLabel(record.players.black)}))
  const automatable = !record.readonly && !game.over && (G.isEngine(record.players.white) || G.isEngine(record.players.black))
  $('match-start').disabled = !automatable || match.state === 'running' || Boolean(analysis.pending) || state.busy
  $('match-start').textContent = ['paused', 'stopped', 'pausing'].includes(match.state) ? '▶ Resume' : '▶ Start'
  $('match-pause').disabled = match.state !== 'running'
  $('match-stop').disabled = !match.pending && match.state !== 'running' && match.state !== 'pausing'
  $('engine-move').disabled = record.readonly || game.over || !live || !G.isEngine(toMove) || Boolean(match.pending) ||
    match.timer != null || match.state === 'running' || Boolean(analysis.pending) || state.busy
  for (const side of ['white', 'black']) $('player-' + side).classList.toggle('searching', match.pending?.side === side)
  const progress = $('match-progress')
  progress.className = 'match-progress' + (match.error ? ' error' : '')
  if (match.error) progress.textContent = `Paused: ${match.error}`
  else if (match.pending) progress.textContent = progressText(match.pending)
  else if (record.readonly && record.source?.kind === 'eval') progress.textContent = G.outcomeLabel(record.source)
  else if (game.over) progress.textContent = statusText(game.statuses.at(-1))
  else if (!live && match.state !== 'idle') progress.textContent = 'Reviewing an earlier position; automation is paused.'
  else if (match.state === 'running' && !G.isEngine(toMove)) progress.textContent = `Your move (${cap(turn)})`
  else progress.textContent = ''
  renderSteps()
  $('analyze').disabled = inspectionPending || Boolean(analysis.pending) || Boolean(match.pending) || state.busy || Boolean(state.linePreview)
  if (state.linePreview) {$('match-start').disabled=true;$('engine-move').disabled=true}
  $('analyze-stop').disabled = !analysis.pending && !inspectionPending
  $('analysis-reset').disabled = Boolean(match.pending) || state.busy || state.analyzeSpec?.kind !== 'checkpoint'
  $('edit-position').disabled = state.busy || Boolean(state.editor)
  $('import').disabled = state.busy || Boolean(state.editor)
  $('preset').disabled = state.busy || Boolean(state.editor)
  $('move').disabled = $('export').disabled = $('icn').disabled = state.busy || Boolean(state.editor)
  if (state.editor) {
    for (const input of $('position-editor').querySelectorAll('button,input,select')) input.disabled=state.busy
    $('editor-place').disabled=state.busy || (state.editor.tool==='move' && state.editor.selected===null)
    $('match-start').disabled=$('match-pause').disabled=$('match-stop').disabled=$('engine-move').disabled=true
    $('analyze').disabled=$('move').disabled=true
    $('match-state').textContent='Editing'
    $('match-progress').textContent='Draft position · apply to create a new game, or cancel to return.'
  }
  $('analysis-progress').textContent = analysis.pending ? progressText(analysis.pending) : analysis.error ? `Analysis failed: ${analysis.error}` : ''
}
function progressText(pending) {
  const elapsed = (performance.now() - pending.started) / 1000
  let text = `${pending.side ? cap(pending.side) + ' · ' : ''}${G.engineLabel(pending.spec)} searching · ${elapsed.toFixed(1)} s`
  const p = state.progress
  if (pending.spec.kind === 'checkpoint' && pending.spec.milliseconds) text += ` of ${(pending.spec.milliseconds / 1000).toFixed(2)} s`
  if (p && p.job === pending.job && pending.spec.kind === 'checkpoint') text += ` · ${format(p.fresh_visits || 0)}${pending.spec.milliseconds ? '' : ` / ${format(pending.spec.visits)}`} fresh visits${p.retained_visits ? ` · ${format(p.retained_visits)} retained` : ''}`
  if (pending.spec.kind === 'apeiron') text += ` of ${(pending.spec.milliseconds / 1000).toFixed(2)} s`
  if (pending.spec.kind === 'builtin') text += pending.spec.time_limit ? ` of ${(pending.spec.milliseconds / 1000).toFixed(2)} s` : ` (no time limit; max ${G.BUILTIN_MAX_MS / 1000} s)`
  return text
}
function renderSteps() {
  const game = state.game, n = game.positions.length - 1, v = state.view
  $('step-label').replaceChildren(v === n ? el('b', {text:`Live · ply ${n}`}) : `Ply ${v} of ${n}`)
  $('step-first').disabled = $('step-prev').disabled = v === 0
  $('step-next').disabled = $('step-last').disabled = v === n
  $('undo').disabled = game.record.readonly || n === 0 || Boolean(match.pending) || state.busy
  $('continue').disabled = state.busy || (v === n && !game.record.readonly)
  if (state.editor) for (const id of ['step-first','step-prev','step-next','step-last','undo','continue']) $(id).disabled=true
  $('description').textContent = `${game.record.name}${game.record.source?.kind === 'eval' ? ' · evaluation record (read-only)' : ''}`
}
function byTag(by) {
  if (!by) return ''
  if (by.kind === 'checkpoint') return G.checkpointName(by.checkpoint).replace(/^.* · /, '')
  return {human:'you', prefix:'prefix', builtin:'built-in', apeiron:`A${by.level}`, unknown:''}[by.kind] ?? by.kind
}
function renderMoves() {
  const game = state.game, plies = game.record.plies, list = $('move-list')
  $('move-count').textContent = `${plies.length} plies`
  const rows = [el('div', {class:'move-row'}, el('button', {class:'ply start', 'data-ply':0, onclick:() => setView(0), text:'Start position'}))]
  let row = null
  plies.forEach((p, i) => {
    const before = game.positions[i]
    const cell = el('button', {class:'ply', 'data-ply':i + 1, onclick:() => setView(i + 1),
      title:`${cap(before.turn)}: ${moveText(p.mv)} · ${G.engineLabel(p.by)}`},
      `${sq(p.mv.from)}→${sq(p.mv.to)}${p.mv.promotion ? '=' + p.mv.promotion : ''}`, el('small', {text:byTag(p.by)}))
    if (before.turn === 'white' || !row) {
      row = el('div', {class:'move-row'}, el('span', {text:`${before.fullmove}.`}))
      if (before.turn === 'black') row.append(el('span', {text:'…'}))
      rows.push(row)
    }
    row.append(cell)
    if (before.turn === 'black') row = null
  })
  list.replaceChildren(...rows)
  highlightMove()
}
function highlightMove() {
  const list = $('move-list')
  for (const b of list.querySelectorAll('.ply')) b.classList.toggle('current', Number(b.dataset.ply) === state.view)
  list.querySelector('.ply.current')?.scrollIntoView?.({block:'nearest'})
}

// ---- position panel: what each engine saw, on the exact position it searched ----------------
function block(title, ...lines) { return el('div', {class:'info-block'}, el('h4', {text:title}), ...lines.filter(Boolean)) }
const para = (...parts) => el('p', {}, ...parts)
function analysisLines(a, played, position = state.position) {
  if (!a) return [para('No engine analysis was recorded for this move.')]
  const side = cap(a.side), lines = []
  if (a.kind === 'checkpoint') {
    lines.push(para(`${G.checkpointName(a.checkpoint)} · ${a.search === 'gumbel' ? `Gumbel search (${a.considered} root candidates, no noise)` : 'PUCT'} · ${a.weights} weights · ${format(a.root_visits)} total visits (${format(a.retained_visits || 0)} retained + ${format(a.fresh_visits)} fresh${a.leaves_per_wave > 1 ? `, ${a.leaves_per_wave} leaves per wave` : ''}) · ${a.seconds.toFixed(1)} s on ${a.device.toUpperCase()}`))
    if (G.depthLabel(a.depth)) lines.push(para(G.depthLabel(a.depth)))
    if (a.stop_reason === 'memory_limit') lines.push(para(`Search-tree RAM limit${a.tree_memory?.limit_bytes ? ` (${format(a.tree_memory.limit_bytes / 2**20)} MiB)` : ''} interrupted this search: ${a.visits_requested == null ? `${format(a.fresh_visits)} fresh visits completed before its time was up.` : `${format(a.fresh_visits)} of ${format(a.visits_requested)} requested fresh visits completed.`}`))
    if (a.terminal) lines.push(para(a.terminal.winner ? `${cap(a.terminal.winner)} wins · ${a.terminal.reason}` : `Draw · ${a.terminal.reason}`))
    lines.push(para(`Search Q ${signed(a.q)} · raw net ${signed(a.net)} for ${side} (side to move). For White: Q ${signed(G.forWhite(a.q, a.side))}, net ${signed(G.forWhite(a.net, a.side))}. Q is a mean search value in [−1, 1], not a win probability.`))
    lines.push(para(a.moves_left_head ? `Moves-left head: ≈${Math.round(a.moves_left)} plies to the end · bonus ${a.moves_left_bonus ? 'applied' : 'off'}` : 'Moves-left head not trained in this checkpoint · bonus not applied'))
  } else if (a.kind === 'apeiron') {
    lines.push(para(`Apeiron ${a.version ? a.version + ' · ' : ''}${a.commit} · level ${a.level}${a.depth ? ` · depth ${a.depth}` : ''} · ${(a.milliseconds / 1000).toFixed(2)} s limit · answered in ${Math.round(a.seconds * 1000)} ms`))
    // Apeiron scores from the side to move's view (checked: an extra queen is about +2,800 for its owner to move).
    const score = v => v == null ? '—' : (v > 0 ? '+' : '') + format(v)
    const estimate = G.apeironEstimate(a, position)
    if (estimate) lines.push(para(`Its estimate for White: ${signed(G.forWhite(estimate.value, a.side))}${estimate.reported == null ? ' (it sees a forced mate)' : ` · ${score(G.forWhite(estimate.reported, a.side))} on its own scale, where +100 wins half the games`}. The estimate is wins minus losses in [−1, 1], converted from its score by our own fit, so it is comparable with our values.`))
    lines.push(para(`${estimate ? 'Raw score' : 'Score'} ${score(a.score)} for ${side} (side to move)${a.side === 'white' ? '' : `; for White ${score(G.forWhite(a.score, a.side))}`}. ${estimate ? 'Internal units, before that scale' : "Apeiron's own units, not comparable with our values"}${a.reported?.depth != null ? ` · depth ${a.reported.depth}` : ''}`))
    if (!a.full_history) lines.push(el('p', {class:'warn', text:'Sent without the move history: Apeiron could not see repetitions here.'}))
  } else if (a.kind === 'builtin') {
    lines.push(para(`Built-in ${a.mode === 'alpha_beta' ? 'alpha-beta' : 'MCTS'} · ${format(a.simulations)} simulations · ${format(a.nodes)} nodes · ${a.seconds.toFixed(2)} s${a.time_limit ? '' : ` (no time limit; max ${G.BUILTIN_MAX_MS / 1000} s)`}`))
    lines.push(para(`Search value ${signed(a.value)} for ${side} (handcrafted evaluation; for White ${signed(G.forWhite(a.value, a.side))})`))
  }
  if (a.candidates?.length) {
    const pct = p => p == null ? '—' : (p * 100).toFixed(1) + '%'
    // Gumbel searches also report the improved policy, the target self-play trains towards.
    const improved = a.candidates.some(c => c.improved != null)
    const apeiron = a.kind === 'apeiron'
    const head = el('tr', {}, el('th', {text:'Move'}), el('th', {text:apeiron ? 'Depth' : 'Visits'}), el('th', {text:apeiron ? 'Score' : a.kind === 'builtin' ? 'Value' : 'Q'}), !apeiron && el('th', {text:'Prior'}),
      improved && el('th', {text:'Improved', title:'Gumbel improved policy: the prior moved by each move\'s search value'}))
    const table=el('details',{class:'root-choice-table'},el('summary',{text:`Root-choice scores · ${a.candidates.length} returned`}))
    table.addEventListener('toggle',()=>{
      if (!table.open || table.children.length>1)return
      const shown = G.visibleItems(a.candidates,state.inspect.rows)
      const rows = shown.map(c => el('tr', {class:sameMove(c.mv, played) ? 'played' : null},
        el('td', {}, ...moveButtons(c.mv)), el('td', {text:(apeiron ? c.depth : c.visits) == null ? '—' : format(apeiron ? c.depth : c.visits)}), el('td', {text:signed(apeiron ? c.score : c.q)}),
        !apeiron && el('td', {text:pct(c.prior)}), improved && el('td', {text:pct(c.improved)})))
      table.append(el('div',{class:'table-scroll'},el('table', {class:'cand-table'}, el('thead', {}, head), el('tbody', {}, rows))))
      const note=limitNote(a.candidates.length,shown.length);if(note)table.append(note)
      if (a.candidates_complete === false)table.append(para(`Returned ${a.candidates.length} of ${a.candidate_total} choices. Set “Root choices returned” to 0 to inspect all cached choices.`))
    })
    lines.push(table)
  } else if (a.mv) lines.push(para('Chose ', ...moveButtons(a.mv)))
  const variations = a.variations?.length ? a.variations : a.principal_variation?.length ? [{moves:a.principal_variation,stop:'searched_frontier'}] : []
  if (a.pv_note) lines.push(para(a.pv_note))
  variations.forEach((v,index) => {
    const ends = {unexpanded:'Ends at an unexpanded search frontier.',display_limit:'Stopped at the requested display depth; increase the plies limit to inspect farther.',
      verified_mate:'Exact checkmate at this line’s endpoint; earlier opponent replies may differ.',search_cutoff:'Ends at a search cutoff; this is not a terminal game result.',terminal:'Ends at a terminal position.',coordinate_frontier:'Coordinate mapping ends here.',
      referee_frontier:'Our referee could not validate the continuation beyond here.',searched_frontier:'End of the engine’s reported continuation.'}
    const principal = v.principal ?? (index === 0 && sameMove(v.moves[0],a.mv))
    const shared = index > 0 && variations[0].moves
      ? v.moves.findIndex((mv,i) => !sameMove(mv,variations[0].moves[i])) : -1
    const name = principal ? 'Principal line' : `Line ${index + 1}${shared > 0 ? ` · branches at ply ${shared+1}` : ''}`
    lines.push(el('div',{class:'pv-line'},el('h5',{text:`${name} · ${v.line_plies ?? v.moves.length} plies · ${G.lineValueLabel(v)}`}),
      el('div',{class:'pv-moves'}, v.moves.map((mv,i) => el('button',{text:`${i + 1}. ${moveText(mv)}`,
        title:'Preview the position after this move without changing the game',onclick:() => previewLine(v,i + 1)}))),
      el('small',{text:ends[v.stop] || v.stop || 'Reported continuation.'})))
  })
  if (!variations.length && !a.terminal) lines.push(para('No continuation was recorded for this analysis. Re-analyze with the updated engine service.'))
  return lines.filter(Boolean)
}

function setInspection(key,value) {
  state.inspect=G.inspectionOptions({...state.inspect,[key]:value})
  const ids={candidateLimit:'data-limit',rows:'row-limit',arrows:'arrow-limit',lines:'line-limit',pvPlies:'pv-limit',source:'choice-source',graphSeries:'graph-series-limit',lineMode:'line-mode'}
  for (const [k,id] of Object.entries(ids)) $(id).value=String(state.inspect[k])
  savePrefs()
  if (state.game) {renderPositionInfo();renderAnalysisSummary();renderShownActions();renderGraph();draw()}
  if (['candidateLimit','lines','pvPlies','lineMode'].includes(key)) refreshInspection()
}
async function refreshInspection() {
  const game=state.game, index=state.view, latest=game?.record.reanalysis.filter(r=>r.index===index).at(-1)
  if (!latest || analysis.pending || match.pending || latest.analysis.kind !== 'checkpoint') return
  const position=game.positions[index], entry=liveTrees.get(treeKey(game,'analysis',position))
  if (!entry || latest.analysis.checkpoint !== entry.analysis.checkpoint || latest.analysis.seed !== entry.analysis.seed) return
  const token=++inspectionToken, version=state.version
  inspectionPending=true; render()
  const current=()=>token===inspectionToken && state.game===game && state.version===version && state.view===index
  try {
    const options={top:state.inspect.candidateLimit,lines:state.inspect.lines,pv_plies:state.inspect.pvPlies,line_mode:state.inspect.lineMode}
    const reply=await service('/inspect',{owner:entry.owner,tree_id:entry.tree.id,generation:entry.tree.generation,position,...options})
    const a=await completeLines(reply.analysis,entry.owner,position,options,current)
    if (!current()) return
    a.position_key=G.positionKey(position);latest.analysis=stored(a)
    entry.analysis=a;entry.tree=a.tree
    save();renderPositionInfo();renderAnalysisSummary();renderShownActions();draw()
  } catch(e) {if(current()) notice(e.message,true)}
  finally {if(token===inspectionToken){inspectionPending=false;render()}}
}
async function resetAnalysisSearch() {
  const game=state.game;if(!game)return
  analysis.stop();const token=++inspectionToken;inspectionPending=true
  const prefix=`${game.record.id}:analysis`
  searchEpochs.set(prefix,(searchEpochs.get(prefix)||0)+1)
  for(const key of liveTrees.keys())if(key.startsWith(prefix+':'))liveTrees.delete(key)
  render()
  try {await service('/reset',{owner:searchOwner(game,'analysis')});notice('Search cleared. The next analysis starts a fresh tree.')}
  catch(e){notice(e.message,true)}
  finally {if(token===inspectionToken){inspectionPending=false;render()}}
}

async function previewLine(line,step=0) {
  if(state.editor){notice('Apply or cancel the position editor before previewing a line.');return}
  const game=state.game, version=state.version, token=++state.pvToken, root=state.view
  match.navigated(false)
  try {
    const replay=await api('replay',{start:game.positions[root],moves:line.moves})
    if (state.game !== game || state.version !== version || token !== state.pvToken) return
    const previous=state.linePreview?.camera || {...camera}
    state.linePreview={...replay,moves:line.moves,step,root,camera:previous,gameId:game.record.id}
    state.selected=null;state.preview=null;state.hover=null;$('preview').hidden=true
    renderLine()
  } catch (e) {notice(`Cannot preview this line: ${e.message}`,true)}
}
function renderLine() {
  const p=state.linePreview
  $('line-preview').hidden=!p
  if (!p) return
  $('line-preview-label').textContent=`Line preview · ply ${p.step} of ${p.moves.length}`
  $('pv-prev').disabled=p.step===0;$('pv-next').disabled=p.step===p.moves.length
  const target=p.step ? p.moves[p.step-1].to : p.positions[0].pieces.find(p=>p.kind==='K')?.at
  if (target && state.follow && offView(point(target))) focus(target,camera.cell)
  updateBadge();renderMaterial();render();draw()
}
function stepLine(delta) {
  if (!state.linePreview) return
  state.linePreview.step=Math.max(0,Math.min(state.linePreview.moves.length,state.linePreview.step+delta));renderLine()
}
function closeLine(redraw=true) {
  state.pvToken++
  const p=state.linePreview;state.linePreview=null
  if (p) {camera.x=p.camera.x;camera.y=p.camera.y;camera.cell=p.camera.cell}
  $('line-preview').hidden=true
  if (redraw && state.position) {updateBadge();renderMaterial();render();draw()}
}
async function branchLine() {
  const p=state.linePreview
  if (!p) return
  const record=G.continueFrom(state.game.record,p.root)
  record.name=`${state.game.record.name} · analysis line`
  record.source={kind:'analysis_variation',from_id:p.gameId,ply:p.root}
  record.plies.push(...p.moves.slice(0,p.step).map(mv=>({mv,by:{kind:'variation'},analysis:null})))
  await openRecord(record)
}
function renderPositionInfo() {
  const game = state.game, i = state.view, position = game.positions[i], status = game.statuses[i]
  const blocks = [block(i === 0 ? 'Start position' : `After ply ${i}`,
    para(`${cap(position.turn)} to move${status.in_check ? ' · check' : ''}${status.state !== 'playing' ? ' · ' + statusText(status) : ''}`),
    i === game.positions.length - 1 && game.record.source?.kind === 'eval' && para(G.outcomeLabel(game.record.source)))]
  if (i > 0) {
    const p = game.record.plies[i - 1]
    blocks.push(block('Last move', para(`${cap(game.positions[i - 1].turn)} `, ...moveButtons(p.mv), ` · ${G.engineLabel(p.by)}`),
      p.meta && para(`Evaluation report: ${format(p.meta.root_visits ?? 0)} root visits (${format(p.meta.retained_visits ?? 0)} retained) · ${(p.meta.wall_seconds ?? 0).toFixed(2)} s. The report stores no values.`)))
  }
  const next = game.record.plies[i]
  if (next) blocks.push(block(`${cap(position.turn)} played from here`, para(...moveButtons(next.mv), ` · ${G.engineLabel(next.by)}`),
    ...(G.isEngine(next.by) || next.analysis ? analysisLines(next.analysis, next.mv) : [])))
  const key = G.positionKey(position)
  for (const r of game.record.reanalysis.filter(r => r.index === i && r.key === key).reverse())
    blocks.push(block(`Fresh analysis · ${G.engineLabel(r.by)} · ${new Date(r.at).toLocaleTimeString()}`,
      para('A new search of this position, kept separate from the game record.'), ...analysisLines(r.analysis, next?.mv)))
  $('position-info').replaceChildren(...blocks)
}
function renderAnalysisSummary() {
  const game = state.game
  if (!game) return
  const key = G.positionKey(state.position)
  const latest = game.record.reanalysis.filter(r => r.index === state.view && r.key === key).at(-1)
  $('analysis-summary').replaceChildren(...(latest ? [block(`Latest analysis of the shown position · ${G.engineLabel(latest.by)}`,
    ...analysisLines(latest.analysis, game.record.plies[state.view]?.mv))] : []))
}

// ---- evaluation graph (White's perspective; one series per engine and measurement) ------
const seriesColor = k => k < SERIES.length ? `var(${SERIES[k]})` : `hsl(${k * 137.508 % 360} 58% 40%)`
function renderGraph() {
  const game = state.game, node = $('graph')
  const all = G.graphSeries(game.record, game.positions), series = G.visibleItems(all,state.inspect.graphSeries)
  const n = Math.max(1, game.positions.length - 1)
  if (!series.length) {
    node.replaceChildren(el('p', {class:'empty-state', text:'No engine values yet. Trained-net and built-in moves add their values here; Apeiron 8.2 and 8.3 add their converted estimate; scores of older versions have their own units and are listed per move instead.'}))
    return
  }
  const W = 360, H = 130, L = 26, R = 6, T = 6, B = 16
  const x = i => L + (W - L - R) * i / n, y = v => T + (H - T - B) * (1 - v) / 2
  const svgNS = 'http://www.w3.org/2000/svg'
  const make = (tag, attrs) => { const e = document.createElementNS(svgNS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e }
  const svg = make('svg', {viewBox:`0 0 ${W} ${H}`, preserveAspectRatio:'none', role:'img', 'aria-label':'Engine values per ply; positive favours White'})
  for (const v of [1, 0, -1]) {
    svg.append(make('line', {x1:L, x2:W - R, y1:y(v), y2:y(v), stroke:v === 0 ? '#b7bfb0' : '#e2e5dc', 'stroke-width':1, 'vector-effect':'non-scaling-stroke'}))
    const t = make('text', {x:L - 4, y:y(v) + 3, 'text-anchor':'end', 'font-size':8, fill:'#6b7a76'})
    t.textContent = v > 0 ? '+1' : v < 0 ? '−1' : '0'
    svg.append(t)
  }
  svg.append(make('line', {x1:x(state.view), x2:x(state.view), y1:T, y2:H - B, stroke:'#152022', 'stroke-width':1, 'stroke-dasharray':'2 3', 'vector-effect':'non-scaling-stroke'}))
  series.forEach((s, k) => {
    const d = s.points.map((p, j) => `${j ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(Math.max(-1, Math.min(1, p.y))).toFixed(1)}`).join('')
    const path = make('path', {d, fill:'none', 'stroke-width':2, 'stroke-linejoin':'round', 'stroke-linecap':'round', 'vector-effect':'non-scaling-stroke'})
    path.style.stroke = seriesColor(k)
    svg.append(path)
  })
  const hover = make('line', {y1:T, y2:H - B, stroke:'#6b7a76', 'stroke-width':1, 'vector-effect':'non-scaling-stroke', visibility:'hidden'})
  svg.append(hover)
  const tip = el('div', {class:'tip', hidden:true})
  const plyAt = event => { const r = svg.getBoundingClientRect(); return Math.max(0, Math.min(n, Math.round(((event.clientX - r.left) / r.width * W - L) / (W - L - R) * n))) }
  svg.addEventListener('mousemove', event => {
    const i = plyAt(event)
    hover.setAttribute('x1', x(i)); hover.setAttribute('x2', x(i)); hover.setAttribute('visibility', 'visible')
    const values = series.map((s, k) => [s, k, s.points.find(p => p.x === i)]).filter(v => v[2])
    tip.replaceChildren(el('div', {text:`Position ${i}${values.length ? '' : ' · no value'}`}),
      ...values.map(([s, k, p]) => el('div', {}, el('i', {style:`background:${seriesColor(k)}`}), `${s.label}: ${signed(p.y)}`)))
    const r = svg.getBoundingClientRect()
    tip.style.left = Math.max(0, Math.min(event.clientX - r.left + 10, r.width - 210)) + 'px'; tip.style.top = '8px'; tip.hidden = false
  })
  svg.addEventListener('mouseleave', () => { hover.setAttribute('visibility', 'hidden'); tip.hidden = true })
  svg.addEventListener('click', event => setView(plyAt(event)))
  const legend = el('div', {class:'legend'}, series.map((s, k) => el('span', {}, el('i', {style:`background:${seriesColor(k)}`}), s.label)),
    all.length > series.length && el('span', {text:`+${all.length - series.length} more series not drawn`}))
  node.replaceChildren(svg, tip, legend)
}

// ---- library tab ------------------------------------------------------------------------------
function sourceText(record) {
  const s = record.source
  if (!s) return 'Created here'
  if (s.kind === 'preset') return `New game from the ${s.id} preset`
  if (s.kind === 'eval') return `Evaluation game ${s.case}, our model as ${s.relative_color}: ${s.path}. ${G.outcomeLabel(s)}`
  if (s.kind === 'continuation') return `Continued from ply ${s.ply} of “${s.from_name}”`
  if (s.kind === 'import') return 'Imported'
  if (s.kind === 'migrated') return 'Restored from the previous page version'
  if (s.kind === 'custom') return 'Custom position from the board editor'
  return s.kind
}
function renderLibrary() {
  const game = state.game
  if (game) {
    if (document.activeElement !== $('game-name')) $('game-name').value = game.record.name
    $('game-source').textContent = `${sourceText(game.record)} · ${game.record.plies.length} plies`
  }
  const storageMessage=state.storageError || gameStorage.warnings.join(' ') || 'Autosaved in this browser. Manual snapshots do not rotate; export downloads a file.'
  $('storage-status').textContent = storageMessage
  $('storage-status').className = 'small-note' + (state.storageError ? ' error' : '')
  $('autosave-status').textContent=state.storageError || (saveTimer ? 'Saving…' : 'Autosaved · rolling recent games. Save snapshot to keep a game in the library.')
  $('autosave-status').className='small-note' + (state.storageError ? ' error' : '')
  const index = libraryIndex()
  $('library-count').textContent = String(index.length)
  $('library').replaceChildren(...index.map(e => el('div', {class:'library-row' + (e.key === `auto:${game?.record.id}` ? ' current' : '')},
    el('div', {}, el('b', {text:e.name}), el('small', {text:`${e.kind === 'manual' ? 'Manual snapshot' : 'Rolling autosave'} · ${e.plies} plies · ${e.source || 'game'}${e.readonly ? ' · read-only' : ''} · ${new Date(e.updated).toLocaleString()}`})),
    el('div', {class:'row-buttons'},
      el('button', {text:'Open', disabled:e.key === `auto:${game?.record.id}` || state.busy, onclick:() => openSaved(e.key)}),
      el('button', {text:'Duplicate', onclick:() => duplicate(e.key)}),
      el('button', {text:'Delete', onclick:() => removeGame(e.key)})))))
}
async function openSaved(id) {
  if(state.editor){notice('Apply or cancel the position editor before opening another game.');return}
  let record
  try { record = await readGame(id) } catch (e) { notice(`Saved game unreadable: ${e.message}`, true); return }
  if (record) await openRecord(record)
}
async function duplicate(id) {
  try {
    const record = id === state.game.record.id ? state.game.record : await readGame(id)
    const copy = G.continueFrom(record, record.plies.length)
    copy.name = `${record.name} (copy)`; copy.readonly = record.readonly
    if (await writeGame(copy, false,'manual')) notice(`Duplicated “${record.name}” as a manual snapshot.`)
  } catch (e) { notice(e.message, true) }
}
async function removeGame(id) {
  id=storageKey(id)
  const entry = libraryIndex().find(e => e.key === id)
  if (!entry || !confirm(`Delete “${entry.name}” from this browser? Export it first to keep a copy.`)) return
  const wasCurrent=id === `auto:${state.game.record.id}`
  try {await gameStorage.remove(id)} catch(error) {notice(`Could not delete game: ${error.message}`,true);return}
  if (wasCurrent) {
    const nextId = libraryIndex()[0]?.key
    let next = null
    try { next = nextId ? await readGame(nextId) : null } catch {}
    await openRecord(next || presetGame(state.presets[0]),'end',{skipSavePrevious:true})
  } else renderLibrary()
}
async function loadEvalReports() {
  try {
    const data = await api('evals')
    state.evals = {loaded:true, reports:data.reports}
    $('eval-report').replaceChildren(...data.reports.map((r, i) => el('option', {value:i, text:evalLabel(r), title:r.path})))
    $('eval-info').textContent = data.reports.length ? 'Saved evaluation reports. Unfinished reports can belong to interrupted attempts; they do not indicate a live process.' : 'No evaluation reports with replayable games under runs/.'
    evalGames()
  } catch (e) { $('eval-info').textContent = e.message }
}
function evalLabel(r) {
  const s = r.summary || {}, round = r.checkpoint?.match(/model-(\d+)\.pt$/)?.[1]
  const name = round ? `Checkpoint ${Number(round)}` : r.path.replace(/\/report\.json$/, '')
  const search = r.path.includes('gumbel') ? 'Gumbel' : 'PUCT'
  const recorded = r.games?.length ?? s.completed_games ?? 0
  return `${name} · ${search}-${r.visits ?? '?'} · L${r.level ?? '?'} · ${recorded}/${r.requested_games ?? '?'} games · ${s.wins ?? 0}W ${s.losses ?? 0}L ${s.draws ?? 0}D ${s.capped ?? 0}cap${r.state === 'completed' ? '' : ' · unfinished report'}`
}
function evalGames() {
  const r = state.evals.reports[$('eval-report').value]
  $('eval-game').replaceChildren(...(r?.games || []).map(g => el('option', {value:g.index,
    text:`${g.case} · we play ${g.relative_color} · ${g.outcome} (${g.termination}) · ${g.plies} plies`})))
}
async function openEvalGame() {
  const r = state.evals.reports[$('eval-report').value]
  if (!r) return
  try {
    const data = await api('eval-game', {path:r.path, game:Number($('eval-game').value)})
    const existing = libraryIndex().find(e => e.source_key === `${data.path}#${data.index}`)
    if (existing) { await openSaved(existing.key); return }
    await openRecord(evalRecord(data))
  } catch (e) { notice(e.message, true) }
}
function evalRecord(data) {
  const config = data.configuration, ours = data.relative_color, theirs = G.other(ours)
  const checkpoint = String(config.checkpoint || '').replace(/^.*?(runs\/)/, '$1')
  const players = G.evaluationPlayers(config,ours)
  const round = /model-(\d+)\.pt$/.exec(checkpoint)?.[1]
  const record = G.newGame({start:data.start, name:`Eval r${Number(round)} L${config.level} · ${data.case} · we play ${ours}`, players,
    readonly:true, versions:data.versions || null, source:{kind:'eval', path:data.path, index:data.index, case:data.case, relative_color:ours,
      outcome:data.outcome, termination:data.termination, error:data.error, configuration:config,
      opponent_commit:data.opponent_commit, prefix_plies:data.prefix.length}})
  record.plies = [...data.prefix.map(mv => ({mv, by:{kind:'prefix'}, analysis:null})),
    ...data.moves.map(m => ({mv:m.mv, by:m.player === 'apeiron' ? players[theirs] : players[ours], analysis:null,
      meta:{player:m.player, root_visits:m.root_visits, retained_visits:m.retained_visits, new_simulations:m.new_simulations,
            wall_seconds:m.wall_seconds, reported_elapsed_ms:m.reported_elapsed_ms}}))]
  return record
}

// ---- board editor --------------------------------------------------------------------------
function beginEditor() {
  if (!state.game || state.busy || state.editor) return
  const position=clone(boardPosition())
  match.invalidate();analysis.stop();closeLine(false)
  clearTimeout(saveTimer);writeGame(state.game.record)
  state.editor={position,original:clone(position),selected:null,tool:'move',color:'white',kind:'Q',
    source:{kind:'custom',from_id:state.game.record.id,ply:state.view}}
  state.selected=null;state.preview=null;state.hover=null;state.guide=null;state.version++
  $('position-editor').hidden=false;$('editor-error').textContent='';$('editor-name').value='Custom position'
  fillEditorFields();renderEditorTools();renderPlayers();updateBadge();renderMaterial();draw()
  if(camera.cell<12)home()
  $('position-editor').scrollIntoView({block:'nearest'})
}
function fillEditorRights() {
  const p=state.editor.position
  for (const right of 'KQkq') $('editor-castle-'+right).checked=(p.castling || '').includes(right)
  $('editor-ep-x').value=p.ep?.x || '';$('editor-ep-y').value=p.ep?.y || ''
}
function fillEditorFields() {
  const p=state.editor.position,r=p.rules || {},b=r.bounds
  $('editor-turn').value=p.turn
  fillEditorRights()
  $('editor-white-promotion').value=r.white_promotion ?? '8'
  $('editor-black-promotion').value=r.black_promotion ?? '1'
  $('editor-halfmove').value=p.halfmove ?? 0;$('editor-fullmove').value=p.fullmove ?? 1
  $('editor-fifty').checked=r.fifty_move ?? true;$('editor-bounded').checked=Boolean(b)
  $('editor-bounds').hidden=!b
  for (const [key,fallback] of [['min_x','1'],['max_x','8'],['min_y','1'],['max_y','8']])
    $('editor-'+key.replace('_','-')).value=b?.[key] ?? fallback
}
function renderEditorTools() {
  const e=state.editor
  if (!e) return
  const tool=(name,text)=>el('button',{type:'button',id:'editor-tool-'+name,text,'aria-pressed':String(e.tool===name),
    onclick:()=>{e.tool=name;if(name!=='move')e.selected=null;renderEditorTools();draw()}})
  const pieces=['white','black'].map(color=>el('div',{class:'editor-color'},el('span',{text:cap(color)}),
    ['K','Q','R','B','N','P'].map(kind=>el('button',{type:'button','data-color':color,'data-piece':kind,
      'aria-label':`Place ${color} ${pieceName[kind]}`,'aria-pressed':String(e.tool==='place'&&e.color===color&&e.kind===kind),
      text:(color==='white'?OUTLINE:glyph)[kind],onclick:()=>{e.tool='place';e.color=color;e.kind=kind;e.selected=null;renderEditorTools();draw()}}))))
  $('editor-palette').replaceChildren(el('div',{class:'editor-tools'},tool('move','Move'),tool('erase','Erase')), ...pieces)
  const selected=e.position.pieces.find(p=>p.id===e.selected)
  $('editor-selection').textContent=`${e.position.pieces.length} pieces · `+(e.tool==='place'
    ? `Placing ${e.color} ${pieceName[e.kind]}` : selected ? `Selected ${selected.color} ${pieceName[selected.kind]} (${sq(selected.at)})`
    : e.tool==='erase' ? 'Click a piece to erase it' : 'Click any piece to select it')
  $('editor-place').textContent=e.tool==='erase'?'Erase at coordinates':e.tool==='move'?'Move selected piece':'Place at coordinates'
  $('editor-place').disabled=e.tool==='move'&&!selected
}
function editorSelect(piece) {
  state.editor.selected=piece.id;state.editor.tool='move'
  $('editor-x').value=piece.at.x;$('editor-y').value=piece.at.y
  renderEditorTools();draw()
}
function editorChange(change) {
  const e=state.editor
  try {
    e.position=G.editedPosition(e.position,change)
    if (change.type==='place') e.selected=null
    if (!e.position.pieces.some(p=>p.id===e.selected)) e.selected=null
    fillEditorRights()
    if (change.type==='clear') {$('editor-halfmove').value=0;$('editor-fullmove').value=1}
    $('editor-error').textContent=''
    renderEditorTools();updateBadge();renderMaterial();draw()
  } catch (error) {$('editor-error').textContent=error.message}
}
function editorClick(at,piece) {
  const e=state.editor
  if (e.tool==='place') editorChange({type:'place',at,color:e.color,kind:e.kind})
  else if (e.tool==='erase') {if (piece)editorChange({type:'remove',id:piece.id})}
  else if (piece) editorSelect(piece)
  else if (e.selected!==null) editorChange({type:'move',at,id:e.selected})
}
function editorExact() {
  const e=state.editor
  try {
    const at={x:G.exactCoordinate($('editor-x').value),y:G.exactCoordinate($('editor-y').value)}
    if(e.tool==='erase') editorChange({type:'remove',id:e.position.pieces.find(p=>sq(p.at)===sq(at))?.id})
    else editorClick(at,null)
    if (!$('editor-error').textContent) focus(at,Math.max(24,camera.cell))
  } catch(error) {$('editor-error').textContent=error.message}
}
function cancelEditor() {
  if(state.busy)return
  state.editor=null;state.guide=null;$('position-editor').hidden=true
  renderPlayers();updateBadge();renderMaterial();draw();refreshActions()
}
function editorPosition() {
  const p=clone(state.editor.position)
  const integer=(id,min,max)=>{const n=Number($(id).value);if(!Number.isInteger(n)||n<min||n>max)throw Error(`Invalid ${$(id).parentElement.firstChild.textContent.toLowerCase()}.`);return n}
  p.turn=$('editor-turn').value;p.castling=[...'KQkq'].filter(r=>$('editor-castle-'+r).checked).join('')
  const x=$('editor-ep-x').value.trim(),y=$('editor-ep-y').value.trim()
  if(Boolean(x)!==Boolean(y))throw Error('Enter both en passant coordinates, or leave both blank.')
  p.ep=x?{x:G.exactCoordinate(x),y:G.exactCoordinate(y)}:null
  p.halfmove=integer('editor-halfmove',0,65535);p.fullmove=integer('editor-fullmove',1,4294967295)
  p.rules={...p.rules,white_promotion:G.exactCoordinate($('editor-white-promotion').value),
    black_promotion:G.exactCoordinate($('editor-black-promotion').value),fifty_move:$('editor-fifty').checked,bounds:null}
  if($('editor-bounded').checked)p.rules.bounds=Object.fromEntries(['min_x','max_x','min_y','max_y'].map(key=>[key,G.exactCoordinate($('editor-'+key.replace('_','-')).value)]))
  p.history=[];p.history_squares=[]
  return p
}
async function applyEditor() {
  if(!state.editor||state.busy)return
  $('editor-apply').disabled=true;$('editor-error').textContent=''
  try {
    const record=G.newGame({start:editorPosition(),name:$('editor-name').value.trim()||'Custom position',
      players:state.game.record.players,versions:state.versions,source:state.editor.source})
    if(await openRecord(record))notice('Custom position ready. Choose players to play, or open Analyze.')
  } catch(error) {$('editor-error').textContent=error.message}
  finally {$('editor-apply').disabled=false}
}

// ---- import / export ------------------------------------------------------------------------
async function importText(text,options={}) {
  text = text.trim()
  if (!text) throw Error('Paste a game, a position or a FEN first.')
  if (text.startsWith('{')) {
    const parsed = JSON.parse(text)
    if (parsed.format === G.FORMAT) {
      const record = G.validate(parsed)
      record.source = {kind:'import', original_id:record.id, original_source:record.source}
      record.id = G.newGame({start:record.start}).id  // never overwrite a saved game
      const data=await replayGame(record,options)
      checkedReplays.set(record,{signature:replaySignature(record),data})
      return record
    }
    const position = parsed.position || parsed
    const record=G.newGame({start:position, name:'Imported position', source:{kind:'import'}, versions:state.versions, players:state.game?.record.players})
    const data=await replayGame(record,options)
    checkedReplays.set(record,{signature:replaySignature(record),data})
    return record
  }
  const position = (await api('fen', {fen:text, bounded:$('bounded').checked})).position
  return G.newGame({start:position, name:'Imported FEN', source:{kind:'import'}, versions:state.versions, players:state.game?.record.players})
}
function exportGame() {
  const record = state.game.record
  const blob = new Blob([JSON.stringify(record, null, 1)], {type:'application/json'}), url = URL.createObjectURL(blob)
  const a = el('a', {href:url, download:`${record.name.replace(/[^\w.-]+/g, '-').slice(0, 60) || 'game'}.relative-chess.json`})
  document.body.append(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

// ---- engine service status and progress -----------------------------------------------------
async function pollService() {
  const chip = $('service-chip')
  try {
    const status = await service('/status')
    const wasOnline = state.service.online
    state.service = {online:true, status}
    const gpu = status.gpu
    chip.className = 'service-chip online'
    chip.lastElementChild.textContent = 'Engine service online · ' +
      (gpu.device ? `${gpu.device.toUpperCase()} (${gpu.reason})` : `GPU policy “${gpu.policy}”; device chosen per search`)
    if (!wasOnline) { loadCheckpoints(); loadApeironVersions() }
  } catch {
    state.service = {online:false}
    chip.className = 'service-chip offline'
    chip.lastElementChild.textContent = 'Engine service offline: python scripts/run_web_engine.py'
  }
}
async function loadCheckpoints() {
  try {
    state.checkpoints = (await service('/checkpoints')).checkpoints
    const newest = state.checkpoints[0]?.path
    if (newest && state.game && !state.game.record.readonly)
      for (const side of ['white', 'black']) {
        const s = state.game.record.players[side]
        if (s.kind === 'checkpoint' && !s.checkpoint) s.checkpoint = newest
      }
    if (newest && state.analyzeSpec.kind === 'checkpoint' && !state.analyzeSpec.checkpoint) state.analyzeSpec.checkpoint = newest
    if (state.game) renderPlayers()
  } catch {}
}
async function loadApeironVersions() {
  try {
    state.apeironVersions = (await service('/apeiron')).versions
    if (state.game) renderPlayers()
  } catch {}
}
let lastProgressPoll = 0
setInterval(() => {
  const pending = match.pending || analysis.pending
  if (!pending) return
  const now = performance.now()
  if (pending.spec.kind !== 'builtin' && now - lastProgressPoll > 400) {
    lastProgressPoll = now
    service('/status').then(s => { state.progress = s.current }).catch(() => {})
  }
  render()
}, 250)
setInterval(() => { if (!match.pending && !analysis.pending) pollService() }, 5000)

// ---- controls ---------------------------------------------------------------------------------
function selectTab(tab) {
  state.tab = tab; savePrefs()
  for (const t of ['game', 'analyze', 'library']) {
    $('tab-' + t).setAttribute('aria-selected', String(t === tab))
    $('panel-' + t).hidden = t !== tab
  }
  if (tab === 'library' && !state.evals.loaded) loadEvalReports()
}
for (const t of ['game', 'analyze', 'library']) $('tab-' + t).onclick = () => selectTab(t)
$('zoom-in').onclick = () => zoom(1.5); $('zoom-out').onclick = () => zoom(1 / 1.5); $('home').onclick = home; $('fit').onclick = fit
const toggle = (id, key) => { $(id).onclick = () => { state[key] = !state[key]; $(id).setAttribute('aria-pressed', String(state[key])); savePrefs(); draw() } }
toggle('follow', 'follow'); toggle('arrows', 'arrows'); toggle('relations', 'relations')
toggle('model-locations', 'modelLocations')
$('model-location-scope').onchange = () => {state.modelLocationScope = $('model-location-scope').value;savePrefs();draw()}
$('model-location-fit').onclick = () => {
  const actions = modelLocationActions()
  if (actions.length) fitSquares([...actions.map(a=>a.mv.to),...state.position.pieces.map(p=>p.at)])
}
$('match-start').onclick = () => match.start()
$('match-pause').onclick = () => match.pause()
$('match-stop').onclick = () => match.stop()
$('engine-move').onclick = () => match.engineMove()
$('match-delay').onchange = () => { match.delay = Number($('match-delay').value); savePrefs() }
$('step-first').onclick = () => setView(0)
$('step-prev').onclick = () => setView(state.view - 1)
$('step-next').onclick = () => setView(state.view + 1)
$('step-last').onclick = () => setView(Infinity)
$('undo').onclick = undo
$('continue').onclick = continueHere
$('analyze').onclick = () => { if (state.game) analysis.run(state.analyzeSpec, state.view) }
$('analyze-stop').onclick = () => {analysis.stop();inspectionToken++;inspectionPending=false;render()}
$('analysis-reset').onclick = resetAnalysisSearch
for (const [id,key] of [['data-limit','candidateLimit'],['row-limit','rows'],['arrow-limit','arrows'],['line-limit','lines'],['pv-limit','pvPlies'],['choice-source','source'],['graph-series-limit','graphSeries'],['line-mode','lineMode']])
  $(id).onchange=()=>setInspection(key,['source','lineMode'].includes(key) ? $(id).value : Number($(id).value))
$('engine-debug').ontoggle=()=>{if ($('engine-debug').open) $('engine-debug-json').textContent=JSON.stringify(shownAnalysis(state.view)?.analysis || {},null,2)}
$('pv-prev').onclick=()=>stepLine(-1);$('pv-next').onclick=()=>stepLine(1)
$('pv-close').onclick=()=>closeLine();$('pv-branch').onclick=()=>branchLine()
$('clear-alignment-guides').onclick=()=>{state.guide=null;draw()}
$('analysis-export').onclick=()=>{
  const a=shownAnalysis(state.view)?.analysis
  if (!a) {notice('Analyze this position first.');return}
  const url=URL.createObjectURL(new Blob([JSON.stringify(a,null,2)],{type:'application/json'}))
  const link=el('a',{href:url,download:`analysis-ply-${state.view}.json`});link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)
}
$('preset').onchange = async () => {
  const preset = state.presets.find(p => p.id === $('preset').value)
  $('preset').value = ''
  if (preset && await openRecord(presetGame(preset))) notice(`New game: ${preset.name}. The previous game is in the library.`)
}
$('move').onclick = () => { try { manualMove({x:String(BigInt($('target-x').value)), y:String(BigInt($('target-y').value))}) } catch { notice('Enter whole-number coordinates.', true) } }
$('resample').onclick = async () => {
  if (!state.preview) return
  try {
    state.seed = (state.seed + 7919) >>> 0
    const data = await api('resolve', {position:state.position, config:baseConfig(), action_id:state.preview.id})
    previewAction(data.action)
    state.actions=[];state.actionsReady=false;draw();refreshActions()
    notice('New concrete sample from the same relative class. Analyze again to evaluate its continuations.')
  } catch (e) { notice(e.message, true) }
}
let importController=null
$('import').onclick = () => {
  $('import-text').value='';$('import-error').textContent='';$('import-file').value=''
  $('import-file-info').textContent='';$('import-progress').textContent='';$('import-dialog').showModal()
}
$('import-file').onchange = () => {
  const file=$('import-file').files[0]
  $('import-text').value=''
  $('import-file-info').textContent=file?`${file.name} · ${format(file.size/1024)} KB · ready to load`:''
}
$('import-text').oninput=()=>{$('import-file').value='';$('import-file-info').textContent=''}
$('import-dialog').addEventListener('close',()=>importController?.abort())
$('import-cancel').onclick=()=>importController?.abort()
$('import-load').onclick = async () => {
  if(importController)return
  const controller=new AbortController();importController=controller
  match.invalidate();analysis.stop();state.busy=true;render()
  $('import-load').disabled=true;$('import-file').disabled=true;$('import-text').disabled=true
  $('import-cancel').hidden=false;$('import-error').textContent='';$('import-progress').textContent='Reading game…'
  try {
    await new Promise(resolve=>setTimeout(resolve,0))
    const file=$('import-file').files[0],text=$('import-text').value.trim() || (file?await file.text():'')
    if(controller.signal.aborted)throw Error('Loading cancelled.')
    const options={signal:controller.signal,progress:(done,total)=>{
      $('import-progress').textContent=total?`Checking moves · ${done} / ${total} plies`:'Checking position…'
    }}
    const record = await importText(text,options)
    if (await openRecord(record,'end',options)) {
      $('import-dialog').close()
      notice(`Imported “${record.name}” (${record.plies.length} plies, every move replayed by the referee).${state.storageError?' '+state.storageError:''}`,Boolean(state.storageError))
    }
  } catch (e) { $('import-error').textContent = e.message }
  finally {
    importController=null;state.busy=false
    $('import-load').disabled=false;$('import-file').disabled=false;$('import-text').disabled=false;$('import-cancel').hidden=true
    $('import-progress').textContent='';render()
  }
}
$('edit-position').onclick=beginEditor
$('editor-cancel').onclick=cancelEditor
$('editor-apply').onclick=applyEditor
$('editor-place').onclick=editorExact
$('editor-clear').onclick=()=>{editorChange({type:'clear'});focus({x:'4',y:'4'})}
$('editor-reset').onclick=()=>{state.editor.position=clone(state.editor.original);state.editor.selected=null;$('editor-error').textContent='';fillEditorFields();renderEditorTools();updateBadge();renderMaterial();draw()}
$('editor-turn').onchange=()=>{state.editor.position.turn=$('editor-turn').value;updateBadge()}
$('editor-bounded').onchange=()=>{$('editor-bounds').hidden=!$('editor-bounded').checked}
for(const right of 'KQkq')$('editor-castle-'+right).onchange=()=>{
  state.editor.position.castling=[...'KQkq'].filter(r=>$('editor-castle-'+r).checked).join('')
}
$('export').onclick = exportGame
$('save-game').onclick = saveManual
$('icn').onclick = async () => {
  try {
    const data = await api('relations', {position:state.position, config:baseConfig()})
    await navigator.clipboard.writeText(data.icn)
    notice('ICN setup copied. This exports the setup, not the move history or en-passant state.')
  } catch (e) { notice(e.message, true) }
}
$('game-name').onchange = () => { const name = $('game-name').value.trim(); if (name) { state.game.record.name = name; writeGame(state.game.record); renderSteps() } }
$('game-duplicate').onclick = () => duplicate(state.game.record.id)
$('game-delete').onclick = () => removeGame(state.game.record.id)
$('eval-report').onchange = evalGames
$('eval-open').onclick = openEvalGame
window.addEventListener('keydown', e => {
  if (['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName) || $('import-dialog').open || !state.game) return
  const step = {ArrowRight:1, ArrowLeft:-1}[e.key]
  if (e.key==='Escape' && state.guide!==null) {e.preventDefault();state.guide=null;draw();return}
  if (state.editor) {if(e.key==='Escape'){e.preventDefault();cancelEditor()}return}
  if (state.busy) return
  if (state.linePreview && (step || e.key==='Escape')) {
    e.preventDefault();if (step) stepLine(step);else closeLine();return
  }
  if (step) { e.preventDefault(); setView(state.view + step) }
  else if (e.key === 'Home') { e.preventDefault(); setView(0) }
  else if (e.key === 'End') { e.preventDefault(); setView(Infinity) }
  else if (e.key === 'Escape') selectPiece(null)
})
new ResizeObserver(resize).observe(canvas.parentElement)

// ---- start: restore the last game (paused), else a new one ------------------------------------
;(async () => {
  const saved = prefs()
  state.inspect=G.inspectionOptions(saved.inspection)
  for (const [id,key] of [['data-limit','candidateLimit'],['row-limit','rows'],['arrow-limit','arrows'],['line-limit','lines'],['pv-limit','pvPlies'],['choice-source','source'],['graph-series-limit','graphSeries'],['line-mode','lineMode']]) $(id).value=String(state.inspect[key])
  state.follow = saved.follow ?? true; state.arrows = saved.arrows ?? true
  state.modelLocations = saved.modelLocations ?? false
  state.modelLocationScope = saved.modelLocationScope === 'selected' ? 'selected' : 'all'
  $('model-locations').setAttribute('aria-pressed',String(state.modelLocations))
  $('model-location-scope').value = state.modelLocationScope
  $('follow').setAttribute('aria-pressed', String(state.follow)); $('arrows').setAttribute('aria-pressed', String(state.arrows))
  match.delay = saved.delay ?? 300; $('match-delay').value = String(match.delay)
  state.analyzeSpec = saved.analyze?.kind && saved.analyze.kind !== 'human' ? G.spec(saved.analyze.kind, saved.analyze) : defaultSpec('checkpoint')
  selectTab(saved.tab || 'game')
  pollService()
  try {
    const data = await api('presets')
    state.presets = data.presets; state.model = data.model
    state.versions = {rules:data.rules_version, tensor:data.tensor_schema, resolver:data.resolver_version}
    $('preset').replaceChildren(el('option', {value:'', text:'Choose a position…'}), ...data.presets.map(p => el('option', {value:p.id, text:p.name})))
    if (data.model) $('model-status').textContent = `Built-in search: learned CPU model · ${format(data.model.steps)} training steps`
    let record = null
    try { await gameStorage.ready;const id=gameStorage.current;if (id) record=await readGame(id) }
    catch (e) {
      state.storageError=`Game storage unavailable: ${e.message}. Export the current game.`
      try {const id=localStorage.getItem(CURRENT),text=id && localStorage.getItem(GAME(id));if(text)record=G.parse(text)} catch {}
    }
    record = record || migrateOld()
    if (!record || !(await openRecord(record))) await openRecord(presetGame(data.presets[0], {white:G.spec('human'), black:G.spec('human')}))
  } catch (e) { notice(e.message, true) }
})()
