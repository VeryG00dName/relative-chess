// Interaction tests for web/game.js with mocked engines and timers: node --test tests/web
'use strict'
const test = require('node:test')
const assert = require('node:assert/strict')
const G = require('../../web/game.js')

const FAR = '-9000000000000000000'
const start = {turn:'white', halfmove:0, fullmove:1, castling:'', ep:null, history:[],
  rules:{bounds:null, fifty_move:true, white_promotion:'8', black_promotion:'1'},
  pieces:[{id:0, color:'white', kind:'K', at:{x:'5', y:'1'}}, {id:1, color:'black', kind:'K', at:{x:FAR, y:'8'}}]}
const mv = n => ({from:{x:'5', y:String(n)}, to:{x:FAR, y:String(n + 1)}})
const flush = () => new Promise(r => setImmediate(r))

test('evaluation players preserve Gumbel and Apeiron strength/depth settings',()=>{
  const players=G.evaluationPlayers({checkpoint:'/project/runs/model/training/model-0030.pt',
    visits:1024,search:'gumbel',leaves_per_wave:16,level:3,opponent_strength:8,
    opponent_depth:3,opponent_ms:20000},'black')
  assert.equal(players.black.search,'gumbel');assert.equal(players.black.leaves,16)
  assert.equal(players.black.checkpoint,'runs/model/training/model-0030.pt')
  assert.equal(players.white.level,8);assert.equal(players.white.depth,3)
  assert.equal(players.white.milliseconds,20000)
})

test('a cancelled or failed single move preserves a stopped match',async()=>{
  for(const failure of [false,true]) {
    const h=harness();h.match.state='stopped';h.match.engineMove()
    if(failure)h.jobs[0].reject(Error('engine failed'))
    else h.jobs[0].resolve({cancelled:true})
    await flush();await flush()
    assert.equal(h.match.state,'stopped');assert.equal(h.match.pending,null)
  }
})

test('analysis storage preserves all returned choices and full continuation lines', () => {
  const candidates=Array.from({length:137},(_,i)=>({mv:mv(i),visits:i}))
  const a={kind:'checkpoint',candidates,principal_variation:Array.from({length:40},(_,i)=>mv(i)),
    variations:[{moves:Array.from({length:40},(_,i)=>mv(i)),stop:'unexpanded'}],candidate_total:137,raw:{large:true}}
  const stored=G.storedAnalysis(a)
  assert.equal(stored.candidates.length,137)
  assert.equal(stored.principal_variation.length,40)
  assert.equal(stored.variations[0].moves.length,40)
  assert.equal(stored.raw,undefined)
  assert.equal(G.visibleItems(candidates,0).length,137)
  assert.equal(G.visibleItems(candidates,25).length,25)
  assert.deepEqual(G.inspectionOptions({rows:0,arrows:0,pvPlies:0}).rows,0)
})

test('trained and Apeiron metrics distinguish search coverage from reported lines', () => {
  const trained=G.analysisMetrics({kind:'checkpoint',action_count:300,root_expanded:12,nodes:501,seconds:.5},310)
  assert.equal(trained.actions,300);assert.equal(trained.expanded,12);assert.equal(trained.coverage,.04)
  const apeiron=G.analysisMetrics({kind:'apeiron',nodes:900,seconds:1,variations:[{},{}]},310)
  assert.equal(apeiron.actions,310);assert.equal(apeiron.expanded,2);assert.equal(apeiron.nodes,900)
  assert.equal(apeiron.coverage,null);assert.match(apeiron.expandedLabel,/not root coverage/)
})

test('higher fresh budgets, depth, exact endings and transient tree handles', () => {
  assert.ok(G.CHECKPOINT_VISITS.includes(8192));assert.ok(G.CHECKPOINT_VISITS.includes(16384))
  assert.equal(G.inspectionOptions({lineMode:'root_moves'}).lineMode,'root_moves')
  assert.equal(G.inspectionOptions({lineMode:'bad'}).lineMode,'branches')
  assert.match(G.lineValueLabel({evaluation:{value:.4,side:'black',source:'search_mean'}}),/−0.40 estimate for White/)
  assert.match(G.lineValueLabel({moves:[{},{}],line_plies:2,endpoint:{terminal_state:'checkmate',winner:'black'}}),/Black wins.*2 plies on this line/)
  assert.match(G.lineValueLabel({moves:[{}],forced_from_root:true,endpoint:{terminal_state:'checkmate',winner:'white'}}),/verified mate in 1 ply/)
  assert.match(G.lineValueLabel({endpoint:{terminal_state:'draw',winner:null,reason:'threefold repetition'}}),/exact endpoint/)
  assert.match(G.depthLabel({batch_max_plies:7,batch_mean_plies:3.25,tree_max_plies:12}),/Depth 7 max.*average 3.3.*retained tree 12/)
  const saved=G.storedAnalysis({tree:{id:'transient',generation:5,reused:true},depth:{tree_max_plies:12}})
  assert.deepEqual(saved.tree,{reused:true});assert.equal(saved.depth.tree_max_plies,12)
})

function harness(players = {white:G.spec('checkpoint', {checkpoint:'runs/a/model-0002.pt'}), black:G.spec('apeiron')}) {
  const game = {record:G.newGame({start, players}), positions:[start], revision:0, over:false}
  const jobs = [], cancels = [], stored = [], timers = new Map()
  let timerId = 0
  const host = {
    game: () => game,
    search(spec, index) {
      const job = {id:jobs.length + 1, spec, index}
      job.promise = new Promise((resolve, reject) => Object.assign(job, {resolve, reject}))
      jobs.push(job)
      return {id:job.id, promise:job.promise}
    },
    cancel: pending => cancels.push(pending.job),
    async apply({mv, by, analysis, current}) {
      await flush()  // the referee round trip
      if (!current()) return false
      game.record.plies.push({mv, by, analysis})
      game.positions.push({...game.positions.at(-1), turn:G.other(game.positions.at(-1).turn), fullmove:game.positions.length})
      game.revision++
      return true
    },
    setTimer: (fn) => { timers.set(++timerId, fn); return timerId },
    clearTimer: id => timers.delete(id),
    now: () => 0,
    storeAnalysis: x => stored.push(x),
  }
  const fire = () => { const due = [...timers]; timers.clear(); for (const [, fn] of due) fn() }
  const reply = (job, n = job.id) => job.resolve({cancelled:false, analysis:{kind:'checkpoint', mv:mv(n), side:'white', q:.5, net:.4}})
  return {game, jobs, cancels, stored, timers, host, fire, reply, match:new G.Match(host)}
}

test('Stop during a delayed reply applies no move and cancels the job', async () => {
  const h = harness()
  h.match.start(); h.fire()
  assert.equal(h.jobs.length, 1)
  h.match.stop()
  assert.deepEqual(h.cancels, [1])
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 0)
  assert.equal(h.match.state, 'stopped')
  assert.equal(h.timers.size, 0)
})

test('Stop while the reply is being played through the referee still applies nothing', async () => {
  const h = harness()
  h.match.start(); h.fire(); h.reply(h.jobs[0])
  await Promise.resolve(); await Promise.resolve()  // reply received, apply in progress
  h.match.stop(); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 0)
})

test('New game during a delayed reply applies no move', async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.match.invalidate()
  h.game.record = G.newGame({start, players:h.game.record.players}); h.game.revision++
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 0)
  assert.equal(h.match.state, 'paused')
})

test('A reply for an edited game is dropped even without an explicit invalidation', async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.game.revision++  // e.g. an undo
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 0)
  assert.equal(h.match.pending, null)
})

test('Pause lets exactly the move in flight land, then nothing more is requested', async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.match.pause()
  assert.equal(h.match.state, 'pausing')
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 1)
  assert.equal(h.match.state, 'paused')
  assert.equal(h.timers.size, 0)
  assert.equal(h.jobs.length, 1)
})

test('Rapid pause/resume never issues a second request', async () => {
  const h = harness()
  h.match.start()
  h.match.pause(); h.match.start(); h.match.pause(); h.match.start()
  assert.equal(h.timers.size, 1)
  h.fire()
  for (let i = 0; i < 5; i++) { h.match.pause(); h.match.start() }
  assert.equal(h.jobs.length, 1)
  assert.equal(h.match.state, 'running')
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 1)
  h.fire()
  assert.equal(h.jobs.length, 2)  // automation continues with the other side
  assert.equal(h.jobs[1].spec.kind, 'apeiron')
})

test('Engine failure pauses with the error and plays nothing', async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.jobs[0].reject(Error('service offline')); await flush()
  assert.equal(h.match.state, 'paused')
  assert.equal(h.match.error, 'service offline')
  assert.equal(h.game.record.plies.length, 0)
  assert.equal(h.timers.size, 0)
})

test('A cancelled reply pauses without a move', async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.jobs[0].resolve({cancelled:true}); await flush()
  assert.equal(h.match.state, 'paused')
  assert.equal(h.game.record.plies.length, 0)
})

test("Changing the searching side's player cancels its search; changing the other pauses", async () => {
  const h = harness()
  h.match.start(); h.fire()
  h.match.playersChanged('white')
  assert.deepEqual(h.cancels, [1])
  assert.equal(h.match.state, 'paused')
  h.reply(h.jobs[0]); await flush(); await flush()
  assert.equal(h.game.record.plies.length, 0)
  const k = harness()
  k.match.start(); k.fire(); k.match.playersChanged('black')
  assert.equal(k.match.state, 'pausing')
  assert.deepEqual(k.cancels, [])
})

test('Navigation pauses; one engine move does not start automation', async () => {
  const h = harness()
  h.match.start(); h.match.navigated(false)
  assert.equal(h.match.state, 'paused'); assert.equal(h.timers.size, 0)
  const k = harness()
  assert.ok(k.match.engineMove())
  assert.ok(!k.match.engineMove())  // one request at a time
  k.reply(k.jobs[0]); await flush(); await flush()
  assert.equal(k.game.record.plies.length, 1)
  assert.equal(k.match.state, 'idle'); assert.equal(k.timers.size, 0); assert.equal(k.jobs.length, 1)
})

test('A human side waits for your move', async () => {
  const h = harness({white:G.spec('human'), black:G.spec('builtin')})
  h.match.start()
  assert.equal(h.timers.size, 0)
  await h.host.apply({mv:mv(1), by:G.spec('human'), analysis:null, current:() => true})
  h.match.humanMoved(); h.fire()
  assert.equal(h.jobs.length, 1); assert.equal(h.jobs[0].spec.kind, 'builtin')
})

test('Re-analysis while stepping lands on the position it evaluated, without autoplay', async () => {
  const h = harness()
  const analysis = new G.Analysis(h.host)
  const run = analysis.run(G.spec('checkpoint', {checkpoint:'runs/b/model-0007.pt'}), 0)
  const key = G.positionKey(h.game.positions[0])
  await h.host.apply({mv:mv(1), by:G.spec('human'), analysis:null, current:() => true})  // the game moves on meanwhile
  h.reply(h.jobs[0]); assert.ok(await run)
  assert.equal(h.stored.length, 1)
  assert.equal(h.stored[0].index, 0); assert.equal(h.stored[0].key, key)
  assert.equal(h.match.state, 'idle'); assert.equal(h.timers.size, 0)
  const stopped = analysis.run(G.spec('apeiron'), 1); analysis.stop()
  h.reply(h.jobs[1]); assert.equal(await stopped, false)
  assert.equal(h.stored.length, 1)
})

test('Records round-trip losslessly; imports are checked; continuing leaves the source intact', () => {
  const record = G.newGame({start, name:'huge', players:{white:G.spec('checkpoint', {checkpoint:'runs/x/training/model-0032.pt'}), black:G.spec('apeiron', {level:5})}})
  record.plies.push({mv:{from:{x:FAR, y:'7'}, to:{x:FAR, y:'8'}, promotion:'N'}, by:G.spec('human'), analysis:null})
  record.plies.push({mv:mv(2), by:record.players.black, analysis:{kind:'apeiron', mv:mv(2), score:-0.3}})
  const back = G.parse(G.serialize(record))
  assert.deepEqual(back, record)
  assert.equal(back.plies[0].mv.from.x, FAR)
  assert.equal(G.positionKey(back.start), G.positionKey(start))
  assert.notEqual(G.positionKey({...start, history:['1']}), G.positionKey(start))
  const bad = JSON.parse(G.serialize(record)); bad.plies[0].mv.to.x = 12
  assert.throws(() => G.validate(bad), /strings/)
  const promo = JSON.parse(G.serialize(record)); promo.plies[0].mv.promotion = 'K'
  assert.throws(() => G.validate(promo), /promotion/)
  assert.throws(() => G.validate({...record, version:2}), /version/)
  const copy = G.continueFrom(back, 1)
  assert.equal(copy.plies.length, 1); assert.notEqual(copy.id, back.id)
  assert.equal(copy.source.from_id, back.id)
  assert.deepEqual(back, record)  // the original is untouched
  assert.equal(G.restoredState(record), 'paused')
  assert.equal(G.restoredState(G.newGame({start})), 'idle')
})

test('Material counts captures by piece id, so a promotion is not a capture', () => {
  const piece = (id, color, kind, x, y) => ({id, color, kind, at:{x:String(x), y:String(y)}})
  const p0 = {turn:'white', pieces:[piece(0, 'white', 'K', 5, 1), piece(1, 'white', 'P', 1, 7), piece(2, 'white', 'P', 5, 4),
    piece(3, 'black', 'K', 5, 8), piece(4, 'black', 'P', 4, 5), piece(5, 'black', 'N', 7, 8)]}
  const p1 = {turn:'black', pieces:p0.pieces.filter(p => p.id !== 4).map(p => p.id === 2 ? {...p, at:{x:'4', y:'5'}} : p)}  // exd5
  const p2 = {turn:'white', pieces:p1.pieces.map(p => p.id === 5 ? {...p, at:{x:'6', y:'6'}} : p)}
  const p3 = {turn:'black', pieces:p2.pieces.map(p => p.id === 1 ? {...p, kind:'Q', at:{x:'1', y:'8'}} : p)}  // a8=Q
  const m = G.material([p0, p1, p2, p3], 3)
  assert.deepEqual(m.white.taken, ['P']); assert.deepEqual(m.black.taken, [])
  assert.deepEqual(m.white.promoted, ['Q'])
  assert.equal(m.white.value, 10); assert.equal(m.black.value, 3); assert.equal(m.balance, 7)
  assert.deepEqual(G.material([p0, p1, p2, p3], 1).white.promoted, [])  // only up to the shown position
  assert.equal(G.material([p0], 0).balance, -2)  // two pawns against a knight and a pawn
})

test('Apeiron 8.2 scores use its own report scale and become values; other versions stay out of the graph', () => {
  const men = text => ({pieces:[...text.matchAll(/([a-zA-Z])(-?\d+),(-?\d+)/g)].map(([, k, x, y], id) => ({id, kind:k.toUpperCase(), color:k === k.toUpperCase() ? 'white' : 'black', at:{x, y}}))})
  // Reference values from its own test (src/search/report.rs, v8.2.0)
  const rooks = men('K5,1|R1,1|P2,4|k6,8|r8,8|p3,6')
  const classical = men([...'12345678'].map(x => `P${x},2|p${x},7|${'RNBQKBNR'[x - 1]}${x},1|${'rnbqkbnr'[x - 1]}${x},8`).join('|'))
  assert.ok(Math.abs(G.apeironScale(rooks) - 479.5050980004054) < 1e-6)
  assert.ok(Math.abs(G.apeironScale(classical) - 206.07768305335262) < 1e-6)
  const far = men('K5,1|R-444205879106934575,1|k6,8|q3,3'); assert.ok(Number.isFinite(G.apeironScale(far)))
  const a = (score, side, version = '8.2.0') => ({kind:'apeiron', version, level:8, milliseconds:1000, score, side})
  assert.equal(G.apeironEstimate(a(480, 'white'), rooks).reported, 100)
  assert.ok(Math.abs(G.apeironEstimate(a(0, 'white'), rooks).value) < 1e-12)
  assert.ok(Math.abs(G.apeironEstimate(a(480, 'white'), rooks).value + G.apeironEstimate(a(-480, 'white'), rooks).value) < 1e-12)
  assert.deepEqual(G.apeironEstimate(a(-899998, 'black'), rooks), {reported:null, value:-1})
  assert.equal(G.apeironEstimate(a(480, 'white', '8.3.0'), rooks).reported, 100)  // the same scale in 8.3
  assert.equal(G.apeironEstimate(a(480, 'white', '8.3.0 · 8 threads'), rooks).reported, 100)
  assert.equal(G.engineLabel(G.spec('apeiron', {level:8, version:'8.3.0 · 8 threads'})), 'Apeiron 8.3.0 · 8 threads L8 · 1 s')
  assert.equal(G.apeironEstimate(a(480, 'white', '8.0.0'), rooks), null); assert.equal(G.apeironEstimate(a(480, 'white', '7.10.0'), rooks), null)
  const record = G.newGame({start})
  record.plies = [{mv:mv(1), analysis:a(480, 'black')}, {mv:mv(2), analysis:a(480, 'white', '7.10.0')}, {mv:mv(3), analysis:a(480, 'white')}]
  const [line, ...rest] = G.graphSeries(record, [rooks, rooks, rooks, rooks])
  assert.equal(rest.length, 0); assert.equal(line.label, 'Apeiron 8.2.0 · 1 s · its estimate')
  assert.deepEqual(line.points.map(p => [p.x, Math.sign(p.y)]), [[0, -1], [2, 1]])  // Black's advantage is below zero
  assert.equal(G.graphSeries(record).length, 0)  // no positions, no conversion
})

test('Graph values use one perspective; unnormalized Apeiron scores and caps are never merged into it', () => {
  const record = G.newGame({start})
  const a = side => ({kind:'checkpoint', checkpoint:'runs/r/training/model-0032.pt', visits_requested:512, side, q:.4, net:.2})
  record.plies = [{mv:mv(1), analysis:a('white')}, {mv:mv(2), analysis:{kind:'apeiron', score:-3, side:'black'}},
                  {mv:mv(3), analysis:a('black')}]
  const series = G.graphSeries(record)
  assert.deepEqual(series.map(s => s.measurement), ['search Q', 'raw net value'])
  assert.deepEqual(series[0].points, [{x:0, y:.4}, {x:2, y:-.4}])
  assert.match(G.outcomeLabel({kind:'eval', outcome:'capped', configuration:{plies:512}}), /unresolved \(not a draw\)/)
  assert.match(G.outcomeLabel({kind:'eval', outcome:'errors', termination:'evaluation_error'}), /unresolved/)
  assert.match(G.engineLabel(G.spec('builtin', {time_limit:false})), /no time limit \(max 30 s\)/)
  assert.equal(G.engineLabel(G.spec('apeiron', {level:8, depth:6})), 'Apeiron L8 · depth 6 · 1 s')
  assert.equal(G.engineLabel(G.spec('apeiron', {level:8, version:'8.0.0'})), 'Apeiron 8.0.0 L8 · 1 s')
  assert.equal(G.spec('apeiron').version, '')
})

test('Checkpoint engines default to PUCT; Gumbel is a labelled choice and old records keep loading', () => {
  assert.equal(G.spec('checkpoint').search, 'puct')
  const old = G.spec('checkpoint', {checkpoint:'runs/r/training/model-0019.pt', visits:256})  // a record without `search`
  assert.equal(old.search, 'puct')
  assert.equal(G.engineLabel(old), 'r · r19 · 256 visits')
  assert.equal(G.engineLabel(G.spec('checkpoint', {...old, search:'gumbel'})), 'r · r19 · 256 visits · Gumbel')
  assert.equal(old.milliseconds, 0)  // records before time limits: by visits
  assert.equal(G.engineLabel(G.spec('checkpoint', {...old, milliseconds:1000})), 'r · r19 · 1 s')
})
