//! Partial pawnless endgame oracle. A win is a finite AND/OR certificate,
//! including EVERY legal defending king reply. Search limits mean unknown.
//! Attacking moves are exact production representatives, not assumed-equivalent
//! regions. Distances are verified upper bounds, not unrestricted shortest mates.
use crate::{actions::{self, ActionConfig}, chess::*, material::RULES_VERSION};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

pub const FORMAT: &str = "relative-endgame-proof-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    pub max_plies: u16,
    pub max_nodes: u64,
    pub max_ms: u64,
    pub seed: u64,
    pub checking_only: bool,
    /// Opt-in most-proving-leaf search. Certificates use the same verifier.
    pub proof_number: bool,
    /// Opt-in OR-node batches. Deferred attacking witnesses remain unresolved;
    /// defending king replies are always expanded completely.
    pub widening: usize,
}
impl Default for Limits {
    fn default() -> Self { Self { max_plies: 7, max_nodes: 200_000, max_ms: 2000, seed: 42, checking_only: false, proof_number: false, widening: 0 } }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Edge { pub mv: Move, pub child: usize }
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProofNode {
    pub position: Position,
    pub plies_bound: u16,
    pub edges: Vec<Edge>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Certificate {
    pub format: String,
    pub rules_version: String,
    pub resolver_version: String,
    pub seed: u64,
    pub attacker: Color,
    pub root: usize,
    pub nodes: Vec<ProofNode>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub nodes: u64, pub cache_hits: u64, pub milliseconds: u128,
    pub advisory_prunes: u64,
    pub depth_completed: u16, pub limit_reached: bool,
}
#[derive(Debug, Serialize)]
pub struct Result {
    pub status: String,
    pub certificate: Option<Certificate>,
    pub stats: Stats,
}

fn scope(p: &Position) -> std::result::Result<Color, String> {
    p.validate()?;
    if p.rules.bounds.is_some() || !p.castling.is_empty() || p.ep.is_some()
        || p.pieces.len() > 6 || p.pieces.iter().any(|q| q.kind == Kind::P) {
        return Err("Oracle supports unbounded pawnless positions of at most six pieces, without castling/EP".into());
    }
    let white = p.pieces.iter().filter(|q| q.color == Color::White).count();
    let black = p.pieces.len() - white;
    match (white, black) {
        (1, 1) => Ok(p.turn),
        (_, 1) => Ok(Color::White),
        (1, _) => Ok(Color::Black),
        _ => Err("Oracle defender must be a bare king".into()),
    }
}

/// Complete physical king move enumeration, independent of action grouping.
pub fn king_replies(p: &Position) -> Vec<Move> {
    let at = p.king(p.turn).unwrap();
    let mut moves = vec![];
    for dx in -1..=1 { for dy in -1..=1 {
        if dx == 0 && dy == 0 { continue; }
        if let Some(to) = at.offset(dx, dy) {
            let mv = Move::new(at, to);
            if p.legal(mv) { moves.push(mv); }
        }
    }}
    moves
}

fn config(seed: u64) -> ActionConfig { ActionConfig { seed, describe: false, ..Default::default() } }
fn terminal(p: &Position, attacker: Color) -> Status {
    // The attacking king always has a legal square in this <=6-piece scope:
    // at most four friendly blockers plus three squares covered by the bare
    // opposing king cannot occupy all eight neighbors on an unbounded board.
    p.status_with_moves(p.turn == attacker || !king_replies(p).is_empty())
}

struct Search {
    limits: Limits, attacker: Color, start: Instant, nodes: u64, cache_hits: u64,
    cache: HashMap<(String, u16), Option<usize>>, proof: Vec<ProofNode>, stopped: bool,
    failed_attempts: HashSet<(String,u16)>, advisory_prunes: u64,
}
impl Search {
    fn exhausted(&mut self) -> bool {
        self.stopped |= self.nodes >= self.limits.max_nodes || self.start.elapsed().as_millis() >= self.limits.max_ms as u128;
        self.stopped
    }
    fn store(&mut self, p: &Position, edges: Vec<Edge>) -> usize {
        let bound = edges.iter().map(|e| self.proof[e.child].plies_bound + 1).max().unwrap_or(0);
        let id = self.proof.len();
        self.proof.push(ProofNode { position: p.clone(), plies_bound: bound, edges });
        id
    }
    fn prove(&mut self, p: &Position, depth: u16) -> Option<usize> {
        if self.exhausted() { return None; }
        self.nodes += 1;
        let status = terminal(p, self.attacker);
        if status.state != "playing" {
            return (status.winner == Some(self.attacker)).then(|| self.store(p, vec![]));
        }
        if depth == 0 { return None; }
        // Exact full rule state, including history/clock. No clipped features or
        // geometry-only signatures are used to assert transposition equality.
        let key = (serde_json::to_string(p).unwrap(), depth);
        if let Some(&found) = self.cache.get(&key) { self.cache_hits += 1; return found; }
        // Advisory failure pruning, NOT equivalence of continuations: an
        // unsuccessful attempt at the same geometry/clock/depth may suppress a
        // useful attempt under a different history. This can lose coverage,
        // never establish a draw or a win. Positive certificates always retain
        // and independently verify the complete actual history.
        let mut geometry=p.clone();geometry.history.clear();geometry.history_squares.clear();geometry.fullmove=1;
        let hint=(serde_json::to_string(&geometry).unwrap(),depth);
        if self.failed_attempts.contains(&hint) { self.advisory_prunes+=1;return None; }
        let found = if p.turn == self.attacker {
            let mut moves = vec![];
            for a in actions::generate(p, config(self.limits.seed)).actions {
                if self.exhausted() { return None; }
                let checking = a.gives_check;
                // A final attacking ply must itself checkmate. This removes
                // impossible leaves, not quiet setup moves at larger depths.
                if (self.limits.checking_only || depth == 1) && !checking { continue; }
                // Ordering needs geometry only; cloning/hashing full game
                // history here was repeated again for the actual search edge.
                let after = p.after_geometry(a.mv);
                let replies = king_replies(&after).len();
                let kind = p.at(a.mv.from).unwrap().kind;
                let minor = match kind { Kind::N | Kind::B => 0, Kind::R => 1, Kind::Q => 2, _ => 3 };
                let king = p.king(self.attacker.other()).unwrap();
                moves.push(((u8::from(!checking), replies, minor, a.mv.to.distance(king), a.mv.to), a.mv));
            }
            moves.sort_by_key(|x| x.0);
            let mut win = None;
            for (_, mv) in moves {
                if let Some(child) = self.prove(&p.after(mv), depth - 1) {
                    win = Some(self.store(p, vec![Edge { mv, child }]));
                    break;
                }
                if self.stopped { break; }
            }
            win
        } else {
            let mut edges = vec![];
            let mut all = true;
            for mv in king_replies(p) {
                if let Some(child) = self.prove(&p.after(mv), depth - 1) {
                    edges.push(Edge { mv, child });
                } else { all = false; break; }
            }
            (all && !edges.is_empty()).then(|| self.store(p, edges))
        };
        if !self.stopped {
            if found.is_none() { self.failed_attempts.insert(hint); }
            self.cache.insert(key, found);
        }
        found
    }
}

const PN_INF: u64 = u64::MAX / 4;
struct PnNode {
    position: Position, depth: u16, parent: Option<usize>,
    children: Vec<(Move, usize)>, expanded: bool, pn: u64, dn: u64,
    pending: Vec<Move>, next_move: usize,
}
impl PnNode {
    fn new(position: Position, depth: u16, parent: Option<usize>, attacker: Color) -> Self {
        let status = terminal(&position, attacker);
        let won = status.winner == Some(attacker);
        let closed = status.state != "playing" || depth == 0;
        Self { position, depth, parent, children: vec![], expanded: closed, pending: vec![], next_move: 0,
               pn: if won { 0 } else if closed { PN_INF } else { 1 },
               dn: if won { PN_INF } else if closed { 0 } else { 1 } }
    }
}

/// Independent tree proof-number implementation: select the least expensive
/// unresolved witness at OR nodes and refutation at AND nodes. Exact history
/// stays on every edge; no geometry-only positive transposition reuse. Unknown
/// due to a depth/time/arena bound never becomes a draw or a training label.
fn proof_number(p: &Position, limits: Limits, attacker: Color) -> std::result::Result<Result, String> {
    let started = Instant::now();
    let mut arena = vec![PnNode::new(p.clone(), limits.max_plies, None, attacker)];
    let mut stopped = false;
    while arena[0].pn != 0 && arena[0].dn != 0 {
        if arena.len() as u64 >= limits.max_nodes || started.elapsed().as_millis() >= limits.max_ms as u128 {
            stopped = true; break;
        }
        let mut leaf = 0;
        while arena[leaf].expanded && !arena[leaf].children.is_empty() {
            let or_node = arena[leaf].position.turn == attacker;
            // An unexpanded OR suffix is a virtual unknown child (pn=dn=1).
            // Expand another batch when existing branches are more expensive.
            // This changes discovery order, never the meaning of a certificate.
            if or_node && arena[leaf].next_move < arena[leaf].pending.len()
                && arena[leaf].children.iter().map(|(_,i)| arena[*i].pn).min().unwrap() > 1 {
                break;
            }
            leaf = arena[leaf].children.iter().min_by_key(|(_,i)|
                if or_node { arena[*i].pn } else { arena[*i].dn }).unwrap().1;
        }
        let node = &arena[leaf];
        let position = node.position.clone(); let depth = node.depth;
        if !node.expanded {
        let moves = if position.turn == attacker {
            let king = position.king(attacker.other()).unwrap();
            let mut candidates = vec![];
            for action in actions::generate(&position, config(limits.seed)).actions {
                if (limits.checking_only || depth == 1) && !action.gives_check { continue; }
                let after = position.after_geometry(action.mv);
                let minor = match position.at(action.mv.from).unwrap().kind {
                    Kind::N | Kind::B => 0, Kind::R => 1, Kind::Q => 2, _ => 3 };
                candidates.push(((u8::from(!action.gives_check), king_replies(&after).len(),
                    minor, action.mv.to.distance(king), action.mv.to), action.mv));
            }
            candidates.sort_by_key(|v| v.0);
            candidates.into_iter().map(|v| v.1).collect::<Vec<_>>()
        } else { king_replies(&position) };
        arena[leaf].pending = moves;
        arena[leaf].expanded = true;
        }
        let available = limits.max_nodes.saturating_sub(arena.len() as u64) as usize;
        let remaining = arena[leaf].pending.len() - arena[leaf].next_move;
        let count = if position.turn == attacker && limits.widening > 0 {
            remaining.min(limits.widening).min(available)
        } else { remaining };
        // Never expand only a prefix of the legal defender replies and then
        // accidentally call its incomplete AND node a forced win.
        if count > available || (remaining > 0 && count == 0)
            || started.elapsed().as_millis() >= limits.max_ms as u128 {
            stopped = true; break;
        }
        let begin = arena[leaf].next_move;
        let moves = arena[leaf].pending[begin..begin+count].to_vec();
        arena[leaf].next_move += count;
        let mut children = vec![];
        for mv in moves {
            let id = arena.len();
            arena.push(PnNode::new(position.after(mv), depth - 1, Some(leaf), attacker));
            children.push((mv,id));
        }
        arena[leaf].children.extend(children);
        let mut current = Some(leaf);
        while let Some(id) = current {
            let node = &arena[id];
            let pending = node.next_move < node.pending.len();
            let (pn,dn) = if node.children.is_empty() { if pending { (1,1) } else { (PN_INF,0) } }
            else if node.position.turn == attacker {
                (node.children.iter().map(|(_,i)| arena[*i].pn).min().unwrap().min(if pending {1} else {PN_INF}),
                 node.children.iter().fold(u64::from(pending),|sum,(_,i)| sum.saturating_add(arena[*i].dn).min(PN_INF)))
            } else {
                (node.children.iter().fold(0u64,|sum,(_,i)| sum.saturating_add(arena[*i].pn).min(PN_INF)),
                 node.children.iter().map(|(_,i)| arena[*i].dn).min().unwrap())
            };
            arena[id].pn = pn; arena[id].dn = dn; current = arena[id].parent;
        }
    }
    fn extract(id: usize, arena: &[PnNode], attacker: Color, out: &mut Vec<ProofNode>) -> usize {
        let node = &arena[id];
        let selected: Vec<_> = if node.position.turn == attacker {
            node.children.iter().find(|(_,i)| arena[*i].pn == 0).into_iter().collect()
        } else { node.children.iter().collect() };
        let edges: Vec<_> = selected.into_iter().map(|&(mv,child)|
            Edge { mv, child: extract(child,arena,attacker,out) }).collect();
        let plies_bound = edges.iter().map(|e| out[e.child].plies_bound+1).max().unwrap_or(0);
        let next = out.len();
        out.push(ProofNode { position: node.position.clone(), plies_bound, edges }); next
    }
    let certificate = if arena[0].pn == 0 {
        let mut nodes = vec![]; let root = extract(0,&arena,attacker,&mut nodes);
        let c = Certificate { format: FORMAT.into(), rules_version: RULES_VERSION.into(),
            resolver_version: actions::RESOLVER_VERSION.into(), seed: limits.seed, attacker, root, nodes };
        verify(&c)?; Some(c)
    } else { None };
    let initial = terminal(p,attacker);
    Ok(Result { status: if certificate.is_some() { "proven_win" }
        else if initial.state == "draw" { "terminal_draw" } else { "unknown" }.into(),
        certificate, stats: Stats { nodes: arena.len() as u64, cache_hits: 0, advisory_prunes: 0,
            milliseconds: started.elapsed().as_millis(), depth_completed: if arena[0].dn == 0 { limits.max_plies } else { 0 },
            limit_reached: stopped } })
}

fn compact(nodes: &[ProofNode], root: usize) -> (Vec<ProofNode>, usize) {
    fn copy(id: usize, nodes: &[ProofNode], out: &mut Vec<ProofNode>, ids: &mut HashMap<usize, usize>) -> usize {
        if let Some(&known) = ids.get(&id) { return known; }
        let edges = nodes[id].edges.iter().map(|e| Edge { mv: e.mv, child: copy(e.child, nodes, out, ids) }).collect();
        let mut node = nodes[id].clone(); node.edges = edges;
        let next = out.len(); out.push(node); ids.insert(id, next); next
    }
    let mut out = vec![];
    let root = copy(root, nodes, &mut out, &mut HashMap::new());
    (out, root)
}

pub fn solve(p: &Position, limits: Limits) -> std::result::Result<Result, String> {
    let attacker = scope(p)?;
    if limits.max_plies > 100 || limits.max_nodes == 0 || limits.max_ms == 0 || limits.widening > 4096 {
        return Err("Oracle limits need plies<=100 and positive nodes/time".into());
    }
    if limits.proof_number { return proof_number(p,limits,attacker); }
    let mut s = Search { limits, attacker, start: Instant::now(), nodes: 0, cache_hits: 0,
        cache: HashMap::new(), proof: vec![], stopped: false, failed_attempts:HashSet::new(),advisory_prunes:0 };
    let mut certificate = None;
    let mut completed = 0;
    let initial = terminal(p, attacker);
    if initial.state != "draw" {
        for depth in 0..=s.limits.max_plies {
            if let Some(root) = s.prove(p, depth) {
                let (nodes, root) = compact(&s.proof, root);
                certificate = Some(Certificate { format: FORMAT.into(), rules_version: RULES_VERSION.into(),
                    resolver_version: actions::RESOLVER_VERSION.into(), seed: s.limits.seed, attacker, root, nodes });
                break;
            }
            if s.stopped { break; }
            completed = depth;
        }
    }
    if let Some(ref c) = certificate { verify(c)?; }
    Ok(Result { status: if certificate.is_some() { "proven_win" } else if initial.state == "draw" { "terminal_draw" } else { "unknown" }.into(),
        certificate, stats: Stats { nodes: s.nodes, cache_hits: s.cache_hits,
            advisory_prunes:s.advisory_prunes,
            milliseconds: s.start.elapsed().as_millis(), depth_completed: completed, limit_reached: s.stopped } })
}

/// Recheck every physical edge and all defender replies; never trust the search
/// cache, move ordering, grouping equivalence, or claimed distance as proof.
pub fn verify(c: &Certificate) -> std::result::Result<(), String> {
    if c.format != FORMAT || c.rules_version != RULES_VERSION || c.resolver_version != actions::RESOLVER_VERSION
        || c.root >= c.nodes.len() || c.nodes.len() > 1_000_000 {
        return Err("Invalid endgame proof identity/root".into());
    }
    let root_attacker = scope(&c.nodes[c.root].position)?;
    if root_attacker != c.attacker { return Err("Proof attacker mismatch".into()); }
    let mut seen = HashSet::new();
    let mut stack = vec![c.root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) { continue; }
        let node = &c.nodes[id];
        node.position.validate()?;
        let status = terminal(&node.position, c.attacker);
        if node.edges.is_empty() {
            if node.plies_bound != 0 || status.state != "checkmate" || status.winner != Some(c.attacker) {
                return Err("Proof leaf is not a legal attacking checkmate".into());
            }
            continue;
        }
        if status.state != "playing" { return Err("Proof continues after a terminal position".into()); }
        let moves: HashSet<_> = node.edges.iter().map(|e| e.mv).collect();
        if moves.len() != node.edges.len() { return Err("Duplicate proof edge".into()); }
        if node.position.turn == c.attacker {
            if moves.len() != 1 || !actions::generate(&node.position, config(c.seed)).actions.iter().any(|a| moves.contains(&a.mv)) {
                return Err("Proof attacker needs one exact resolver witness".into());
            }
        } else if moves != king_replies(&node.position).into_iter().collect() {
            return Err("Proof omits or adds a legal defending king reply".into());
        }
        let mut bound = 0;
        for edge in &node.edges {
            if edge.child >= c.nodes.len() || !node.position.legal(edge.mv) { return Err("Illegal proof edge".into()); }
            let child = &c.nodes[edge.child];
            if child.plies_bound >= node.plies_bound || child.position != node.position.after(edge.mv) {
                return Err("Proof state/rank mismatch or cycle".into());
            }
            bound = bound.max(child.plies_bound + 1);
            stack.push(edge.child);
        }
        if bound != node.plies_bound { return Err("Incorrect proof distance bound".into()); }
    }
    if seen.len() != c.nodes.len() { return Err("Unverified unreachable proof nodes".into()); }
    Ok(())
}
