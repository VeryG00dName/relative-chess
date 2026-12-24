// Game records, engine settings and the match/analysis controllers for the web
// UI. No DOM here: the page supplies a host object, and tests (tests/web) drive
// the same code with mocked engines and timers.
'use strict'
;(function (root, factory) {
  const api = factory()
  if (typeof module === 'object' && module.exports) module.exports = api
  else root.RelativeGame = api
})(typeof self !== 'undefined' ? self : this, function () {
  const FORMAT = 'relative-chess-game', VERSION = 1
  const COORDINATE = /^-?\d+$/
  const PROMOTIONS = ['Q', 'R', 'B', 'N']
  const KINDS = ['human', 'builtin', 'checkpoint', 'apeiron']
  const clone = x => JSON.parse(JSON.stringify(x))
  const other = side => side === 'white' ? 'black' : 'white'

  // ---- engine settings -------------------------------------------------------
  const DEFAULTS = {
    human: {kind:'human'},
    builtin: {kind:'builtin', simulations:256, time_limit:true, milliseconds:1000, mode:'mcts'},
    // leaves: descents per wave (unscored virtual visits); one game alone fills batches only with several.
    // search: 'puct' (evaluation's search) or 'gumbel' (self-play's, here without noise)
    // milliseconds: a time limit per move instead of `visits` (0: by visits). PUCT only: Gumbel divides a fixed number of visits.
    checkpoint: {kind:'checkpoint', checkpoint:'', visits:512, milliseconds:0, moves_left:true, leaves:8, search:'puct'},
    // version: a pinned upstream version; '' is the evaluation series pin (records before versions existed)
    apeiron: {kind:'apeiron', level:3, milliseconds:1000, depth:0, multipv:1, version:''},
  }
  // With the ordinary time limit off, the built-in search still stops at the
  // server's 30-second deadline.
  const BUILTIN_MAX_MS = 30000

  function spec(kind, values = {}) {
    if (!KINDS.includes(kind)) throw Error(`Unknown engine kind ${kind}`)
    const base = DEFAULTS[kind]
    const out = {kind}
    for (const key of Object.keys(base)) if (key !== 'kind') out[key] = values[key] ?? base[key]
    return out
  }
  function evaluationPlayers(config, ours) {
    const checkpoint=String(config.checkpoint || '').replace(/^.*?(runs\/)/,'$1')
    return {[ours]:spec('checkpoint',{checkpoint,visits:config.visits,search:config.search || 'puct',
              leaves:config.leaves_per_wave ?? 1,moves_left:Boolean(config.moves_left_bonus_applied)}),
            [other(ours)]:spec('apeiron',{level:config.opponent_strength ?? config.level,
              depth:config.opponent_depth ?? 0,milliseconds:config.opponent_ms || 1000})}
  }
  function checkpointName(path) {
    const m = /^runs\/(.+?)\/(?:training\/)?model-(\d+)\.pt$/.exec(path || '')
    return m ? `${m[1]} · r${Number(m[2])}` : (path || 'no checkpoint')
  }
  function seconds(ms) { return ms >= 1000 ? `${+(ms / 1000).toFixed(2)} s` : `${ms} ms` }
  function engineLabel(s) {
    if (!s) return 'Unknown'
    switch (s.kind) {
      case 'human': return 'You'
      case 'prefix': return 'Opening prefix'
      case 'builtin': return `Built-in ${s.mode === 'alpha_beta' ? 'alpha-beta' : 'MCTS'} · ${s.simulations} nodes · `
        + (s.time_limit ? seconds(s.milliseconds) : `no time limit (max ${BUILTIN_MAX_MS / 1000} s)`)
      case 'checkpoint': return `${checkpointName(s.checkpoint)} · ${s.milliseconds ? seconds(s.milliseconds) : `${s.visits} visits`}${s.search === 'gumbel' ? ' · Gumbel' : ''}`
      case 'apeiron': return `Apeiron${s.version ? ' ' + s.version : ''} L${s.level}${s.depth ? ` · depth ${s.depth}` : ''} · ${seconds(s.milliseconds)}${s.multipv != null && s.multipv !== 1 ? ` · MultiPV ${s.multipv || 'all'}` : ''}`
      default: return s.kind
    }
  }
  const isEngine = s => s && ['builtin', 'checkpoint', 'apeiron'].includes(s.kind)

  const CHECKPOINT_VISITS = [64,128,256,512,1024,2048,4096,8192,16384]
  const INSPECTION_DEFAULTS = {candidateLimit:0, rows:25, arrows:5, lines:3, pvPlies:24, graphSeries:0, source:'engine', lineMode:'branches'}
  function inspectionOptions(values = {}) {
    const out = {...INSPECTION_DEFAULTS}
    for (const key of ['candidateLimit','rows','arrows','lines','pvPlies','graphSeries']) {
      const n = Number(values[key])
      if (Number.isSafeInteger(n) && n >= 0) out[key] = key === 'pvPlies' ? Math.min(n,256) : n
    }
    if (['engine','relative'].includes(values.source)) out.source = values.source
    if (['branches','root_moves'].includes(values.lineMode)) out.lineMode = values.lineMode
    return out
  }
  const visibleItems = (items, limit) => limit === 0 ? items : items.slice(0, limit)
  function storedAnalysis(analysis) {
    if (!analysis) return null
    const {raw, ...data} = analysis
    if (data.tree) {
      const {id, generation, ...metadata} = data.tree
      data.tree = metadata  // server handles are transient; snapshots retain only provenance
    }
    return data  // preserve all returned candidates, lines, limits and statistics
  }
  function lineValueLabel(line) {
    const endpoint = line.endpoint
    if (endpoint && endpoint.terminal_state !== 'playing') {
      if (endpoint.winner) return `${endpoint.winner === 'white' ? 'White' : 'Black'} wins · ` +
        (line.forced_from_root ? 'verified mate in 1 ply' : `checkmate after ${line.line_plies ?? line.moves.length} plies on this line`)
      return `Draw · ${endpoint.reason || 'terminal position'} · exact endpoint`
    }
    const e = line.evaluation
    if (e && Number.isFinite(e.value)) {
      const v = forWhite(e.value, e.side)
      return `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)} ${e.source === 'twofold_heuristic' ? 'search draw estimate' : 'estimate'} for White`
    }
    return line.score != null ? `score ${line.score}` : 'Value unavailable in this record'
  }
  function depthLabel(depth) {
    if (!depth) return null
    const avg = Number.isFinite(depth.batch_mean_plies) ? ` · average ${depth.batch_mean_plies.toFixed(1)}` : ''
    const tree = depth.tree_max_plies !== depth.batch_max_plies ? ` · retained tree ${depth.tree_max_plies}` : ''
    const cap = depth.cutoffs ? ` · ${depth.cutoffs} cutoffs at ${depth.depth_limit_plies}` : ''
    return `Depth ${depth.batch_max_plies} max${avg} plies this search${tree}${cap}`
  }
  function analysisMetrics(a, relativeCount = 0) {
    const stats = a?.stats || a?.raw?.stats
    if (a?.kind === 'checkpoint') return {actions:a.action_count, actionsLabel:'engine relative actions',
      expanded:a.root_expanded, expandedLabel:'root choices searched', nodes:a.nodes, nodesLabel:'tree nodes',
      milliseconds:a.seconds * 1000, coverage:a.action_count ? a.root_expanded / a.action_count : null}
    if (a?.kind === 'apeiron') return {actions:relativeCount, actionsLabel:'referee relative actions',
      expanded:a.variations?.length ?? null, expandedLabel:'lines reported (not root coverage)',
      nodes:a.nodes ?? a.reported?.nodes, nodesLabel:'nodes visited', milliseconds:a.seconds * 1000, coverage:null}
    return {actions:stats?.root_actions ?? relativeCount, actionsLabel:'relative actions', expanded:stats?.root_expanded,
      expandedLabel:'root choices searched', nodes:stats?.nodes, nodesLabel:'tree nodes', milliseconds:stats?.elapsed_ms,
      coverage:stats?.root_coverage ?? null}
  }

  // ---- board geometry --------------------------------------------------------
  function projectSquare(square, view) {
    return {x:view.width / 2 + Number(BigInt(square.x) - BigInt(view.x)) * view.cell,
            y:view.height / 2 - Number(BigInt(square.y) - BigInt(view.y)) * view.cell}
  }
  const markerBounds = view => ({left:22, top:22, right:view.width - 22, bottom:view.height - 22})
  function clipBoardLine(origin, direction, bounds) {
    let lo = -Infinity, hi = Infinity
    for (const [axis, min, max] of [['x',bounds.left,bounds.right],['y',bounds.top,bounds.bottom]]) {
      const v = direction[axis], p = origin[axis]
      if (v === 0) { if (p < min || p > max) return null; continue }
      const a = (min - p) / v, b = (max - p) / v
      lo = Math.max(lo,Math.min(a,b)); hi = Math.min(hi,Math.max(a,b))
      if (lo > hi) return null
    }
    return {a:{x:origin.x + lo * direction.x,y:origin.y + lo * direction.y},
            b:{x:origin.x + hi * direction.x,y:origin.y + hi * direction.y}}
  }
  function alignmentLine(square, view, slope, bounds) {
    const x = BigInt(square.x) - BigInt(view.x), y = BigInt(square.y) - BigInt(view.y)
    const cx = view.width / 2, cy = view.height / 2
    if (slope === 'file') return clipBoardLine({x:cx + Number(x) * view.cell,y:cy},{x:0,y:1},bounds)
    // Subtract the integer line invariant BEFORE conversion. Far-away x/y can
    // differ by one square even when both round to the same JavaScript Number.
    const intercept = slope === 'rank' ? y : slope === 'rising' ? y - x : y + x
    return clipBoardLine({x:cx,y:cy - Number(intercept) * view.cell},
                         {x:1,y:slope === 'rank' ? 0 : slope === 'rising' ? -1 : 1},bounds)
  }
  function alignmentLines(square, view) {
    const bounds = {left:0,top:0,right:view.width,bottom:view.height}
    return ['rank','file','rising','falling'].map(slope => alignmentLine(square,view,slope,bounds)).filter(Boolean)
  }
  function boardMarkers(piece, view) {
    const bounds = markerBounds(view), point = projectSquare(piece.at,view)
    if (point.x >= bounds.left && point.x <= bounds.right && point.y >= bounds.top && point.y <= bounds.bottom) return []
    const slopes = {Q:['rank','file','rising','falling'],R:['rank','file'],B:['rising','falling']}[piece.kind] || []
    const markers = slopes.flatMap(slope => {
      const segment = alignmentLine(piece.at,view,slope,bounds)
      if (!segment) return []
      const {a,b} = segment, mid = {x:(a.x + b.x) / 2,y:(a.y + b.y) / 2}
      const dot = (point.x - mid.x) * (b.x - a.x) + (point.y - mid.y) * (b.y - a.y)
      const entry = dot > 0 ? b : a, inside = dot > 0 ? a : b
      return [{...entry,slope,inside}]
    })
    return markers.length ? markers : [{x:Math.max(bounds.left,Math.min(bounds.right,point.x)),
      y:Math.max(bounds.top,Math.min(bounds.bottom,point.y)),slope:'position',inside:null}]
  }

  // ---- position editing ------------------------------------------------------
  function exactCoordinate(value) {
    const text = String(value).trim()
    if (!COORDINATE.test(text)) throw Error('Coordinates must be whole numbers.')
    const n = BigInt(text)
    if (n < -(1n << 63n) || n >= (1n << 63n)) throw Error('Coordinate is outside the supported 64-bit range.')
    return String(n)
  }
  function editedPosition(position, change) {
    const out = clone(position)
    out.history = []; out.history_squares = []; out.ep = null
    if (change.type === 'clear') {
      out.pieces = []; out.castling = ''; out.halfmove = 0; out.fullmove = 1
      return out
    }
    const piece = out.pieces.find(p => p.id === change.id)
    if (change.type === 'remove') out.pieces = out.pieces.filter(p => p.id !== change.id)
    else {
      const at = {x:exactCoordinate(change.at.x), y:exactCoordinate(change.at.y)}
      out.pieces = out.pieces.filter(p => p.id === piece?.id || p.at.x !== at.x || p.at.y !== at.y)
      if (change.type === 'move') {
        if (!piece) throw Error('Select a piece to move first.')
        piece.at = at
      } else if (change.type === 'place') {
        if (!['K','Q','R','B','N','P'].includes(change.kind) || !['white','black'].includes(change.color))
          throw Error('Choose a piece and color.')
        if (out.pieces.length >= 256) throw Error('A position can contain at most 256 pieces.')
        const used = new Set(out.pieces.map(p => p.id))
        let id = 0; while (used.has(id)) id++
        out.pieces.push({id, color:change.color, kind:change.kind, at})
      } else throw Error('Unknown editor action.')
    }
    // Moving/removing a king or its original rook loses the corresponding
    // right. Returning it later does not silently restore castling.
    const has = (color,kind,x,y) => out.pieces.some(p => p.color === color && p.kind === kind && p.at.x === x && p.at.y === y)
    out.castling = [...(out.castling || '')].filter(right => {
      const color = right === right.toUpperCase() ? 'white' : 'black', y = color === 'white' ? '1' : '8'
      return has(color,'K','5',y) && has(color,'R',right.toUpperCase() === 'K' ? '8' : '1',y)
    }).join('')
    return out
  }

  // ---- game records ----------------------------------------------------------
  function newId() { return `g${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}` }
  function newGame({start, name = 'New game', source = null, players, readonly = false, versions = null, now = new Date()}) {
    const at = now.toISOString()
    return {format:FORMAT, version:VERSION, id:newId(), name, created:at, updated:at, start:clone(start), source,
      readonly, versions, players:clone(players || {white:spec('human'), black:spec('human')}), plies:[], reanalysis:[]}
  }
  function checkSquare(s, where) {
    const exact = v => typeof v === 'string' && COORDINATE.test(v)  // numbers would lose precision
    if (!s || typeof s !== 'object' || !exact(s.x) || !exact(s.y))
      throw Error(`${where}: coordinates must be whole numbers written as strings`)
  }
  function checkMove(mv, where) {
    if (!mv || typeof mv !== 'object') throw Error(`${where}: missing move`)
    checkSquare(mv.from, where); checkSquare(mv.to, where)
    if (mv.promotion != null && !PROMOTIONS.includes(mv.promotion)) throw Error(`${where}: bad promotion ${mv.promotion}`)
  }
  /** Structural check of an imported record (legality is the referee's job: /api/replay). */
  function validate(record) {
    if (!record || record.format !== FORMAT) throw Error('Not a relative-chess game file')
    if (record.version !== VERSION) throw Error(`Unsupported game file version ${record.version}`)
    const start = record.start
    if (!start || !Array.isArray(start.pieces) || !['white', 'black'].includes(start.turn)) throw Error('Missing start position')
    start.pieces.forEach((p, i) => checkSquare(p.at, `Start piece ${i + 1}`))
    if (!Array.isArray(record.plies)) throw Error('Missing plies')
    record.plies.forEach((p, i) => checkMove(p.mv, `Ply ${i + 1}`))
    const out = clone(record)
    out.id = typeof out.id === 'string' && out.id ? out.id : newId()
    out.name = typeof out.name === 'string' && out.name ? out.name : 'Imported game'
    out.reanalysis = Array.isArray(out.reanalysis) ? out.reanalysis : []
    out.players = out.players && out.players.white && out.players.black ? out.players : {white:spec('human'), black:spec('human')}
    for (const side of ['white', 'black']) out.players[side] = spec(out.players[side].kind, out.players[side])
    out.readonly = Boolean(out.readonly)
    for (const p of out.plies) { p.analysis = p.analysis ?? null; p.by = p.by ?? {kind:'unknown'} }
    return out
  }
  const serialize = record => JSON.stringify(record)
  const parse = text => validate(JSON.parse(text))
  const moves = (record, upto = record.plies.length) => record.plies.slice(0, upto).map(p => p.mv)

  /** Replay in bounded requests, yielding between batches. Only exact referee
   *  responses become positions; preserve the full history at every boundary. */
  async function replay(record, request, {batchSize = 32, signal, progress} = {}) {
    const line = moves(record), positions = [], statuses = []
    let position = record.start
    const check = () => { if (signal?.aborted) throw Object.assign(Error('Loading cancelled.'), {name:'AbortError'}) }
    if (!Number.isInteger(batchSize) || batchSize < 1) throw Error('Invalid replay batch size.')
    progress?.(0,line.length); check()
    for (let offset = 0; offset < line.length || offset === 0; offset += batchSize) {
      check()
      const batch = line.slice(offset, offset + batchSize)
      let data
      try { data = await request({start:position, moves:batch}, signal) }
      catch (e) {
        e.message = e.message.replace(/Move (\d+)/g, (_,n) => `Move ${offset + Number(n)}`)
        throw e
      }
      check()
      if (data.positions?.length !== batch.length + 1 || data.statuses?.length !== batch.length + 1)
        throw Error('The referee returned an incomplete replay.')
      positions.push(...data.positions.slice(offset === 0 ? 0 : 1))
      statuses.push(...data.statuses.slice(offset === 0 ? 0 : 1))
      position = data.positions.at(-1)
      progress?.(Math.min(offset + batch.length,line.length),line.length)
    }
    return {positions,statuses}
  }

  /** A new editable game from position `index` of `record`; the source is untouched. */
  function continueFrom(record, index, now = new Date()) {
    const copy = newGame({start:record.start, name:`${record.name} (from ply ${index})`, players:record.players,
      versions:record.versions, now,
      source:{kind:'continuation', from_id:record.id, from_name:record.name, ply:index, from_source:record.source}})
    copy.plies = clone(record.plies.slice(0, index))
    copy.reanalysis = clone(record.reanalysis.filter(r => r.index <= index))
    return copy
  }

  // A stable fingerprint of an exact position (rules, history and all), so an
  // analysis is only ever shown on the position it evaluated.
  function positionKey(position) {
    const text = JSON.stringify(position)
    let h1 = 0xdeadbeef, h2 = 0x41c6ce57
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i)
      h1 = Math.imul(h1 ^ c, 2654435761); h2 = Math.imul(h2 ^ c, 1597334677)
    }
    h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909)
    h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909)
    return (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0')
  }

  // ---- material ----------------------------------------------------------------
  const VALUES = {P:1, N:3, B:3, R:5, Q:9, K:0}  // standard values; not tuned for the unbounded board
  /** Material of `positions[upto]` and what happened since `positions[0]`: pieces each
   *  side captured (the opponent's piece ids that vanished on its move) and promotions
   *  (a piece keeps its id when it promotes). */
  function material(positions, upto) {
    const taken = {white:[], black:[]}, promoted = {white:[], black:[]}
    for (let i = 0; i < upto; i++) {
      const after = new Map(positions[i + 1].pieces.map(p => [p.id, p]))
      for (const p of positions[i].pieces) {
        const q = after.get(p.id)
        if (!q) taken[positions[i].turn].push(p.kind)
        else if (q.kind !== p.kind) promoted[p.color].push(q.kind)
      }
    }
    const side = color => {
      const pieces = positions[upto].pieces.filter(p => p.color === color).map(p => p.kind)
      return {pieces, value:pieces.reduce((s, k) => s + VALUES[k], 0), taken:taken[color],
              taken_value:taken[color].reduce((s, k) => s + VALUES[k], 0), promoted:promoted[color]}
    }
    const white = side('white'), black = side('black')
    return {white, black, balance:white.value - black.value}
  }

  // ---- Apeiron 8.2's and 8.3's value estimate ---------------------------------------------
  // Its report scale (src/search/report.rs, identical in tags v8.2.0 and v8.3.0, for the six orthodox pieces): the internal score at which it
  // wins half its games outright from this position, fitted by its author on 49.2k self-play games. The analysis adapter
  // returns internal scores, so the scale is applied here. Steepness: our fit on 1,200 finished self-play games
  // of ours (95% 1.36 to 1.66; runs/website-20261224/apeiron-scale). Display only, never training data.
  const APEIRON_SCALE = {
    intercept:5.66303825378418,
    base:[0.8336887359619141, -0.0033510178327560425, 0.17853876948356628, -1.2726765871047974, 0.1808243691921234, 0.6011514663696289, -0.06707238405942917, 0.09104565531015396, -0.3033381998538971],
    quad:[0.1396501511335373, 0.051229771226644516, 0.052717071026563644, -0.21872350573539734, -0.19252155721187592, 0.07721490412950516, -0.010765024460852146, 0.1709117591381073, -0.04522569105029106, -0.026109805330634117, 0.07036672532558441, -0.15992332994937897, 0.05287276208400726, -0.04598768427968025, -0.053287651389837265, -0.0724925622344017, 0.0026073954068124294, -0.09718146920204163, 0.72502201795578, -0.49173399806022644, -0.03626950457692146, 0.0386645644903183, -0.13248232007026672, 0.04072271287441254, -0.44499021768569946, 1.187364935874939, 0.285158634185791, -0.0260500255972147, -0.14204823970794678, 0.018107106909155846, -0.2774600684642792, -0.1579153835773468, 0.10972176492214203, 0.03023366816341877, -0.011583604849874973, -0.09459012746810913, 0.09097235649824142, -0.17034785449504852, 0.005962779745459557, 0.11397676169872284, -0.05810220539569855, -0.00999677088111639, -0.013776328414678574, 0.12270417809486389, 0.04764712601900101],
    count:{P:0.25084829330444336, N:-0.2727685272693634, B:-0.42071616649627686, R:-0.6340559124946594, Q:-1.167832851409912},
    baseRange:[[-2.995732273553991, 0.9125618396394037], [-2.995732273553991, 1.411374045516914], [-2.772588722239781, 1.4759065198095778], [-1.2685113254635072, 1.0775588794702773], [0.0, 2.8], [0.0, 3.0], [-0.980829253011726, 1.3862943611198908], [0.0, 2.9], [-0.3101549283038394, 1.4508328822574614]],
    countRange:{P:[0.125, 8.75], N:[0.0, 1.0], B:[0.0, 1.0], R:[0.0, 1.0], Q:[0.0, 0.5]},
    value:{P:100, N:315, B:450, R:618, Q:1518, K:0}, steepness:1.47,
  }
  const scaleCache = new WeakMap()
  function apeironScale(position) {
    if (scaleCache.has(position)) return scaleCache.get(position)
    const S = APEIRON_SCALE, n = position.pieces.length
    const clamp = (v, [lo, hi]) => Math.min(Math.max(v, lo), hi)
    const at = position.pieces.map(p => ({kind:p.kind, color:p.color, x:BigInt(p.at.x), y:BigInt(p.at.y)}))
    const gap = (a, b) => { const d = a > b ? a - b : b - a; return d > 1000000n ? 1000000 : Number(d) }
    const total = kinds => at.reduce((s, p) => s + (kinds.includes(p.kind) ? S.value[p.kind] : 0), 0)
    const kings = at.filter(p => p.kind === 'K')
    let distance = 0, shelter = 0
    if (kings.length === 2) {
      distance = Math.max(gap(kings[0].x, kings[1].x), gap(kings[0].y, kings[1].y))
      for (const p of at) if (p.kind !== 'K')
        shelter += kings.filter(k => k.color === p.color && Math.max(gap(k.x, p.x), gap(k.y, p.y)) <= 2).length
    }
    const order = axis => at.map(p => p[axis]).sort((a, b) => a < b ? -1 : a > b ? 1 : 0)
    const xs = order('x'), ys = order('y'), lo = Math.floor(n / 10), hi = Math.floor(9 * n / 10)
    const spread = gap(xs[hi], xs[lo]) + gap(ys[hi], ys[lo])
    const imbalance = Math.abs(at.reduce((s, p) => s + (p.color === 'white' ? 1 : -1) * S.value[p.kind], 0))
    const relative = (v, reference) => Math.log(Math.max(v, reference * .05)) - Math.log(reference)
    const base = [relative(total('BRQ'), 7308), relative(total('N'), 1260), relative(total('P'), 1600), Math.log(Math.max(n, 2) / 32), 0,
      Math.min(imbalance, 3000) / 1000, Math.log1p(Math.min(distance, 100000)) - Math.log(8), shelter / 10,
      Math.log1p(Math.min(spread, 100000)) - Math.log(15)].map((v, i) => clamp(v, S.baseRange[i]))
    let log = S.intercept, q = 0
    for (let i = 0; i < 9; i++) {
      log += S.base[i] * base[i]
      for (let j = i; j < 9; j++) log += S.quad[q++] * base[i] * base[j]
    }
    for (const kind of Object.keys(S.count)) log += S.count[kind] * clamp(at.filter(p => p.kind === kind).length / 8, S.countRange[kind])
    const scale = Math.min(Math.max(Math.exp(log), 50), 1000)
    scaleCache.set(position, scale)
    return scale
  }
  /** Apeiron 8.2's or 8.3's score as it reports it (+100: it wins half its games) and as a value in [-1, 1] (wins minus losses),
   *  for the side to move. Null for other versions (their scores are not normalized) and without the searched position. */
  function apeironEstimate(analysis, position) {
    if (analysis?.kind !== 'apeiron' || !/^8\.[23]\./.test(analysis.version || '') || !Number.isFinite(analysis.score) || !position?.pieces) return null
    if (Math.abs(analysis.score) > 800000) return {reported:null, value:Math.sign(analysis.score)}
    const score = analysis.score / apeironScale(position), chance = z => 1 / (1 + Math.exp(-z / APEIRON_SCALE.steepness))
    return {reported:Math.round(100 * score), value:chance(score - 1) - chance(-score - 1)}
  }

  // ---- values ------------------------------------------------------------------
  /** Side-to-move value converted to White's perspective (positive favours White). */
  const forWhite = (value, side) => value == null ? null : side === 'white' ? value : -value
  /** Graph series: one per engine and measurement, in White's perspective. Apeiron 8.2's and 8.3's
   *  scores are converted (apeironEstimate, needs `positions`); other versions' have their own units and are not drawn. */
  function graphSeries(record, positions = []) {
    const series = new Map()
    const add = (key, label, measurement, x, y) => {
      if (y == null || !Number.isFinite(y)) return
      if (!series.has(key)) series.set(key, {key, label, measurement, points:[]})
      series.get(key).points.push({x, y})
    }
    record.plies.forEach((p, i) => {
      const a = p.analysis
      if (!a) return
      if (a.kind === 'checkpoint') {
        const who = `${checkpointName(a.checkpoint)} · ${a.milliseconds ? seconds(a.milliseconds) : `${a.visits_requested} v`}`
        add(`${who}|q`, `${who} · search Q`, 'search Q', i, forWhite(a.q, a.side))
        add(`${who}|net`, `${who} · net value`, 'raw net value', i, forWhite(a.net, a.side))
      } else if (a.kind === 'apeiron') {
        const who = `Apeiron ${a.version}${a.level === 8 ? '' : ` L${a.level}`}${a.depth ? ` · depth ${a.depth}` : ''} · ${seconds(a.milliseconds || 0)}`
        add(`${who}|value`, `${who} · its estimate`, 'Apeiron estimate', i, forWhite(apeironEstimate(a, positions[i])?.value, a.side))
      } else if (a.kind === 'builtin') {
        add(`builtin|${a.mode}`, `Built-in ${a.mode} · search value`, 'built-in value', i, forWhite(a.value, a.side))
      }
    })
    return [...series.values()]
  }
  /** Automation state after a reload: a game with an engine player comes back paused. */
  const restoredState = record => (isEngine(record.players.white) || isEngine(record.players.black)) ? 'paused' : 'idle'
  function outcomeLabel(source) {
    if (!source || source.kind !== 'eval') return null
    const o = source.outcome
    if (o === 'capped') return `Capped at the ${source.configuration?.plies ?? ''}-ply limit: unresolved (not a draw)`
    if (o === 'errors') return `Evaluation error: unresolved (${source.error || source.termination})`
    return `Evaluation result: ${o} for our model (${source.termination})`
  }

  // ---- match controller --------------------------------------------------------
  // States: idle (no automation), running, pausing (the move in flight will be
  // played, then pause), paused, stopped (the move in flight was cancelled).
  // One engine request at a time; every reply is checked against the token,
  // game id and revision captured when it was sent.
  class Match {
    constructor(host, delay = 300) {
      this.host = host; this.delay = delay
      this.state = 'idle'; this.pending = null; this.timer = null; this.error = null; this.token = 0
    }
    changed() { this.host.changed?.() }
    clearTimer() { if (this.timer != null) { this.host.clearTimer(this.timer); this.timer = null } }
    start() {
      this.error = null
      if (this.state === 'pausing') { this.state = 'running'; this.changed(); return }  // the move in flight continues
      if (this.state === 'running') return
      this.state = 'running'; this.changed(); this.next()
    }
    pause() {
      this.clearTimer()
      if (this.state === 'running' || this.state === 'pausing') this.state = this.pending ? 'pausing' : 'paused'
      this.changed()
    }
    stop() {
      this.clearTimer()
      if (this.pending) { this.host.cancel(this.pending); this.pending = null }
      this.token++
      this.state = this.state === 'idle' ? 'idle' : 'stopped'
      this.changed()
    }
    /** The game was replaced or edited (new game, import, continue, undo): cancel work, pause. */
    invalidate() {
      const automated = this.state !== 'idle'
      this.stop()
      this.state = automated ? 'paused' : 'idle'
      this.changed()
    }
    /** A side's player settings changed: cancel that side's search; pause automation. */
    playersChanged(side) {
      if (this.pending && this.pending.side === side) {
        this.host.cancel(this.pending); this.pending = null; this.token++
        if (this.state === 'running' || this.state === 'pausing') this.state = 'paused'
      } else if (this.state === 'running') this.pause()
      this.changed()
    }
    /** Viewing an earlier position pauses automation (the move in flight still lands at the end). */
    navigated(live) { if (!live && this.state === 'running') this.pause() }
    humanMoved() { if (this.state === 'running') this.next() }
    /** One move by the side to move's engine, without starting automation. */
    engineMove() {
      if (this.pending || this.timer != null) return false
      const game = this.host.game(), side = game.positions.at(-1).turn, s = game.record.players[side]
      if (!isEngine(s) || game.over || game.record.readonly) return false
      this.request(s, true)
      return true
    }
    next() {
      if (this.state !== 'running' || this.pending || this.timer != null) return
      const game = this.host.game()
      if (game.over || game.record.readonly) { this.state = 'paused'; this.changed(); return }
      const side = game.positions.at(-1).turn, s = game.record.players[side]
      if (!isEngine(s)) return  // waiting for your move
      this.timer = this.host.setTimer(() => { this.timer = null; this.request(s, false) }, this.delay)
    }
    async request(s, single) {
      const game = this.host.game(), index = game.positions.length - 1, side = game.positions[index].turn
      const token = ++this.token, revision = game.revision, id = game.record.id
      const frozen = clone(s)
      const current = () => this.pending?.token === token
      let job
      try { job = this.host.search(frozen, index) } catch (e) { this.fail(e); return }
      this.pending = {token, job:job.id, side, spec:frozen, index, started:this.host.now(), single}
      this.changed()
      let reply
      try { reply = await job.promise } catch (e) { if (current()) this.fail(e); return }
      if (!current()) return  // stopped, invalidated or superseded
      const now = this.host.game()
      if (now.record.id !== id || now.revision !== revision) { this.pending = null; this.changed(); return }
      if (reply.cancelled) { this.pending = null; if (!['idle','stopped'].includes(this.state)) this.state = 'paused'; this.changed(); return }
      try {
        const applied = await this.host.apply({index, revision, id, mv:reply.analysis.mv, by:frozen,
                                               analysis:reply.analysis, current})
        if (!applied || !current()) return
      } catch (e) { if (current()) this.fail(e); return }
      this.pending = null
      if (this.state === 'pausing') this.state = 'paused'
      this.changed()
      this.next()
    }
    fail(error) {
      this.pending = null; this.clearTimer()
      this.error = error.message || String(error)
      if (!['idle','stopped'].includes(this.state)) this.state = 'paused'
      this.changed()
    }
  }

  // ---- analysis controller ---------------------------------------------------------
  // An additional search of one position; its result is stored separately from the
  // original record and only against the exact position it evaluated.
  class Analysis {
    constructor(host) { this.host = host; this.pending = null; this.token = 0; this.error = null }
    async run(s, index) {
      if (this.pending) return false
      const game = this.host.game()
      const token = ++this.token, id = game.record.id, key = positionKey(game.positions[index])
      this.error = null
      let job
      try { job = this.host.search(clone(s), index) } catch (e) { this.error = e.message; this.host.changed?.(); return false }
      this.pending = {token, job:job.id, index, key, id, spec:clone(s), started:this.host.now()}
      this.host.changed?.()
      let reply
      try { reply = await job.promise } catch (e) {
        if (this.pending?.token === token) { this.pending = null; this.error = e.message || String(e); this.host.changed?.() }
        return false
      }
      if (this.pending?.token !== token) return false
      this.pending = null
      if (!reply.cancelled) this.host.storeAnalysis({id, index, key, by:clone(s), analysis:reply.analysis})
      this.host.changed?.()
      return !reply.cancelled
    }
    stop() {
      if (!this.pending) return
      this.host.cancel(this.pending); this.pending = null; this.token++
      this.host.changed?.()
    }
  }

  return {FORMAT, VERSION, BUILTIN_MAX_MS, DEFAULTS, spec, evaluationPlayers, engineLabel, checkpointName, isEngine, other,
    newGame, validate, serialize, parse, moves, continueFrom, positionKey, forWhite, apeironScale, apeironEstimate, graphSeries, outcomeLabel,
    restoredState, material, VALUES,
    Match, Analysis, clone, inspectionOptions, visibleItems, storedAnalysis, analysisMetrics,
    CHECKPOINT_VISITS, lineValueLabel, depthLabel,
    projectSquare, markerBounds, alignmentLines, boardMarkers, exactCoordinate, editedPosition, replay}
})
