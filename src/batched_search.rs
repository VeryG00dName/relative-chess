//! Batched deferred PUCT, matching scripts/gpu_selfplay.py. No neural runtime.
//! Several leaves per game may be pending; supplied priors preserve caller RNG order.
//! `Config::gumbel` replaces PUCT with Gumbel search (Danihelka et al., ICLR
//! 2022): Sequential Halving with Gumbel at the root and the deterministic
//! improved-policy selection below it.
use crate::{actions, chess::*, neural};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};

pub const MAX_GAMES: usize = 256;
pub const MAX_SEARCH_THREADS: usize = 16;

/// An explicitly owned set of search/encoding workers, independent of trees.
pub type WorkerPool = Option<Arc<rayon::ThreadPool>>;

/// What search needs per action: 48 bytes instead of a full `Action` (~1.2 KB
/// with its signature and description strings). Ids are summarised once per
/// node in `action_digest`; tensor export re-derives full actions.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct SearchAction {
    pub mv: Move,
    pub piece_id: u32,
    pub capture: Option<crate::chess::Kind>,
    pub gives_check: bool,
}
impl From<&actions::Action> for SearchAction {
    fn from(a: &actions::Action) -> Self {
        Self {
            mv: a.mv,
            piece_id: a.piece_id,
            capture: a.capture,
            gives_check: a.gives_check,
        }
    }
}

pub struct Node {
    pub position: Position,
    pub status: Status,
    /// Shared with the game's kept answers (`Config::keep_answers`), as are `priors` and `order`.
    pub actions: Arc<Vec<SearchAction>>,
    pub action_digest: u64,
    pub generation: actions::GenerationStats,
    pub mate: Option<usize>,
    pub initialized: bool,
    pub priors: Arc<Vec<f64>>,
    pub estimate: f64,
    /// Network estimate of plies until the game ends from this node (0 at a
    /// terminal), and the visit-weighted sum backed up through it.
    pub moves_left: f64,
    pub msum: f64,
    /// Network (or terminal) draw probability here, and the visit-weighted sum
    /// backed up through it; a perspective flip leaves a draw a draw.
    pub draw: f64,
    pub dsum: f64,
    /// Plies back to this position's previous occurrence since the last
    /// irreversible move (0: none), and whether the tree scores it as a twofold
    /// draw (its visits are then draw backups only).
    pub cycle: u32,
    pub twofold: bool,
    /// Leaves of the current wave in flight through this node (unscored virtual
    /// visits), children being expanded, and a policy request in flight.
    pub inflight: u64,
    pub pending: Vec<usize>,
    pub initializing: bool,
    /// Gumbel search: policy requests in flight below this node. They count as
    /// virtual visits for non-root selection only, never for the root schedule.
    pub reserved: u64,
    pub n: u64,
    pub w: f64,
    pub children: Vec<Option<Box<Node>>>,
    pub order: Arc<Vec<usize>>,
    // Sparse child indices in action-index and prior order. The two orders
    // preserve floating-point accumulation and selection tie breaks exactly.
    expanded: Vec<usize>,
    expanded_order: Vec<usize>,
}

static LIVE_NODES: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
static LIVE_SLOTS: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
/// (search nodes alive in every session, per-action slots of their policies):
/// each slot holds an action, a prior, a child pointer and an order entry (~72 B).
pub fn live_tree() -> (i64, i64) {
    use std::sync::atomic::Ordering::Relaxed;
    (LIVE_NODES.load(Relaxed), LIVE_SLOTS.load(Relaxed))
}
fn count_node(slots: i64) {
    use std::sync::atomic::Ordering::Relaxed;
    LIVE_NODES.fetch_add(1, Relaxed);
    LIVE_SLOTS.fetch_add(slots, Relaxed);
}
impl Drop for Node {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::Relaxed;
        LIVE_NODES.fetch_sub(1, Relaxed);
        LIVE_SLOTS.fetch_sub(self.priors.len() as i64, Relaxed);
    }
}

impl Node {
    fn empty(position: Position) -> Self {
        let status = actions::status(&position);
        let terminal = status.state != "playing";
        let estimate = if terminal {
            status
                .winner
                .map_or(0., |winner| if winner == position.turn { 1. } else { -1. })
        } else {
            0.
        };
        let draw = f64::from(terminal && status.winner.is_none());
        let cycle = repetition_cycle(&position);
        count_node(0);
        Self {
            position,
            status,
            actions: Default::default(),
            action_digest: neural::action_digest([]),
            generation: actions::GenerationStats::default(),
            mate: None,
            initialized: terminal,
            priors: Default::default(),
            estimate,
            moves_left: 0.,
            msum: 0.,
            draw,
            dsum: 0.,
            cycle,
            twofold: false,
            inflight: 0,
            pending: vec![],
            initializing: false,
            reserved: 0,
            n: 0,
            w: 0.,
            children: vec![],
            order: Default::default(),
            expanded: vec![],
            expanded_order: vec![],
        }
    }
    fn insert_child(&mut self, index: usize, child: Box<Node>) {
        if self.children[index].is_none() {
            let at = self.expanded.binary_search(&index).unwrap_err();
            self.expanded.insert(at, index);
            let at = self
                .expanded_order
                .binary_search_by(|&i| {
                    self.priors[index]
                        .total_cmp(&self.priors[i])
                        .then(i.cmp(&index))
                })
                .unwrap_err();
            self.expanded_order.insert(at, index);
        }
        self.children[index] = Some(child);
    }
    fn expanded_in_order<'a>(&'a self, order: &'a [usize]) -> impl Iterator<Item = usize> + 'a {
        // Root PUCT priors can include noise/temperature. Its external order
        // remains authoritative; interior nodes use the cached sparse order.
        let indices = if std::ptr::eq(order.as_ptr(), self.order.as_ptr()) {
            &self.expanded_order[..]
        } else {
            order
        };
        indices
            .iter()
            .copied()
            .filter(|&i| self.children[i].is_some())
    }
    pub fn terminal(&self) -> Option<f64> {
        (self.status.state != "playing").then(|| {
            self.status.winner.map_or(0., |winner| {
                if winner == self.position.turn {
                    1.
                } else {
                    -1.
                }
            })
        })
    }
    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            self.estimate
        } else {
            self.w / self.n as f64
        }
    }
    /// Read-only, sparse, stable action-order access for the web inspector.
    pub fn visited_children(&self) -> impl Iterator<Item = (usize, &Node)> {
        self.expanded.iter().filter_map(|&i| {
            self.children[i].as_deref().filter(|n| n.n > 0).map(|n| (i,n))
        })
    }
    /// Expected plies until the game ends, averaged like the value.
    pub fn mean_draw(&self) -> f64 {
        if self.n == 0 {
            self.draw
        } else {
            self.dsum / self.n as f64
        }
    }
    pub fn mean_moves_left(&self) -> f64 {
        if self.n == 0 {
            self.moves_left
        } else {
            self.msum / self.n as f64
        }
    }
    fn set_policy(&mut self, payload: Payload, priors: Arc<Vec<f64>>, order: Arc<Vec<usize>>) {
        LIVE_SLOTS.fetch_add(
            priors.len() as i64 - self.priors.len() as i64,
            std::sync::atomic::Ordering::Relaxed,
        );
        self.position = payload.position;
        self.status = payload.status;
        self.actions = payload.actions;
        self.action_digest = payload.action_digest;
        self.generation = payload.generation;
        self.mate = payload.mate;
        self.initialized = !payload.value_only;
        self.priors = priors;
        self.order = order;
        self.children.resize_with(self.priors.len(), || None);
        self.expanded = self
            .children
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.as_ref().map(|_| i))
            .collect();
        self.expanded_order = self
            .order
            .iter()
            .copied()
            .filter(|&i| self.children[i].is_some())
            .collect();
    }
}

fn order(priors: &[f64]) -> Vec<usize> {
    let mut indices: Vec<_> = (0..priors.len()).collect();
    indices.sort_by(|a, b| priors[*b].total_cmp(&priors[*a]).then(a.cmp(b)));
    indices
}

struct Payload {
    position: Position,
    status: Status,
    actions: Arc<Vec<SearchAction>>,
    action_digest: u64,
    generation: actions::GenerationStats,
    mate: Option<usize>,
    value_only: bool,
}
impl Payload {
    fn terminal(&self) -> Option<f64> {
        (self.status.state != "playing").then(|| {
            self.status.winner.map_or(0., |winner| {
                if winner == self.position.turn {
                    1.
                } else {
                    -1.
                }
            })
        })
    }
}
/// Everything the network can see of a position but its game's history, and that with the history
/// (which moves repeat a position changes the moves offered and their features). Pieces count in
/// their order and with their ids: the same squares with two knights exchanged list moves differently.
/// `rules` are the game's own, and a slot's answers go with its game.
#[derive(Clone, Copy)]
struct Keys {
    value: u128,
    policy: u128,
}
struct Mixer(u64, u64);
impl Mixer {
    #[inline]
    fn add(&mut self, word: u64) {
        let fold = |x: u64, k: u64| {
            let t = u128::from(x) * u128::from(k);
            (t as u64) ^ ((t >> 64) as u64)
        };
        self.0 = fold(self.0 ^ word, 0x9e37_79b9_7f4a_7c15).wrapping_add(0xa076_1d64_78bd_642f);
        self.1 = fold(self.1.rotate_left(23) ^ word, 0xe703_7ed1_a0b4_28db).wrapping_add(0x8ebc_6af0_9c88_c6e3);
    }
    fn get(&self) -> u128 {
        u128::from(self.0) << 64 | u128::from(self.1)
    }
}
impl Keys {
    fn new(p: &Position) -> Self {
        let mut h = Mixer(0x2d35_8dcc_aa6c_78a5, 0x589f_ccd5_0a3b_21d7);
        for q in &p.pieces {
            h.add(u64::from(q.id) << 8 | (q.kind.index() as u64) << 1 | q.color.index() as u64);
            h.add(q.at.x as u64);
            h.add(q.at.y as u64);
        }
        h.add(p.pieces.len() as u64);
        h.add(p.turn.index() as u64);
        for b in p.castling.bytes() {
            h.add(u64::from(b));
        }
        h.add(256 + p.castling.len() as u64);
        if let Some(at) = p.ep {
            h.add(at.x as u64);
            h.add(at.y as u64);
        }
        h.add(u64::from(p.ep.is_some()));
        h.add(u64::from(p.halfmove));
        h.add(p.history.len() as u64);
        let key = if p.history.is_empty() { 0 } else { p.key() };
        h.add(p.history.iter().filter(|&&k| k == key).count() as u64);
        let value = h.get();
        for &k in &p.history {
            h.add(k);
        }
        for at in &p.history_squares {
            h.add(at.x as u64);
            h.add(at.y as u64);
        }
        Self { value, policy: h.get() }
    }
}
/// A position's moves and priors, as its node holds them.
struct Policy {
    key: u128,
    actions: Arc<Vec<SearchAction>>,
    action_digest: u64,
    generation: actions::GenerationStats,
    mate: Option<usize>,
    priors: Arc<Vec<f64>>,
    order: Arc<Vec<usize>>,
}
/// What the network said about one position (value, plies to the end, draw probability: its own, before
/// a mate in one replaces them), or only `status` where the game is over.
struct Answer {
    status: Status,
    prediction: (f64, f64, f64),
    policy: Option<Policy>,
    used: u64,
}
/// `Config::keep_answers`: one game's answers from this search and the one before. A Gumbel search starts
/// from an empty tree at every move, one or two plies further on, and meets much of the last tree again.
#[derive(Default)]
struct Answers {
    kept: crate::fast_hash::FastMap<u128, Answer>,
    search: u64,
    epoch: u64,
    values: u64,
    policies: u64,
}
static ANSWER_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The network changed: every session drops its kept answers before its next search.
pub fn forget_answers() {
    ANSWER_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
/// Priors, their order, value, plies to the end and draw probability for one pending position.
type Known = (Arc<Vec<f64>>, Arc<Vec<usize>>, f64, f64, f64);
impl Answers {
    /// Between two searches: keep what the last one used.
    fn next_search(&mut self) {
        let epoch = ANSWER_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
        if self.epoch != epoch {
            self.kept.clear();
            self.epoch = epoch;
        }
        let last = self.search;
        self.kept.retain(|_, a| a.used >= last);
        self.search += 1;
    }
    fn find(&mut self, keys: Keys, position: &Position, value_only: bool) -> Option<(Payload, Known)> {
        let a = self.kept.get_mut(&keys.value)?;
        let over = a.status.state != "playing";
        if !value_only && !over && a.policy.as_ref().is_none_or(|p| p.key != keys.policy) {
            return None;
        }
        a.used = self.search;
        let (value, moves, draw) = a.prediction;
        let mut payload = Payload {
            position: position.clone(),
            status: a.status.clone(),
            actions: Default::default(),
            action_digest: neural::action_digest([]),
            generation: Default::default(),
            mate: None,
            value_only,
        };
        let mut known: Known = (Default::default(), Default::default(), value, moves, draw);
        if let Some(p) = a.policy.as_ref().filter(|_| !value_only) {
            payload.actions = p.actions.clone();
            payload.action_digest = p.action_digest;
            payload.generation = p.generation.clone();
            payload.mate = p.mate;
            (known.0, known.1) = (p.priors.clone(), p.order.clone());
            self.policies += 1;
        } else {
            self.values += 1;
        }
        Some((payload, known))
    }
    fn keep(&mut self, keys: Keys, payload: &Payload, known: &Known) {
        let search = self.search;
        let a = self.kept.entry(keys.value).or_insert_with(|| Answer {
            status: payload.status.clone(),
            prediction: (known.2, known.3, known.4),
            policy: None,
            used: search,
        });
        a.used = search;
        if !payload.value_only && payload.terminal().is_none() {
            a.policy = Some(Policy {
                key: keys.policy,
                actions: payload.actions.clone(),
                action_digest: payload.action_digest,
                generation: payload.generation.clone(),
                mate: payload.mate,
                priors: known.0.clone(),
                order: known.1.clone(),
            });
        }
    }
}
struct Pending {
    keys: Option<Keys>,
    /// Kept from before: nothing to ask the network.
    known: Option<Known>,
    game: usize,
    path: Vec<usize>,
    kind: Kind,
    payload: Payload,
    prediction: Option<usize>,
}
enum Kind {
    Root,
    Initialize,
    Leaf(usize),
}
pub struct Work {
    pub ticket: u64,
    pub tensors: Vec<neural::Tensors>,
    pub value_only: Vec<bool>,
    pub action_counts: Vec<usize>,
    pub done: bool,
    pub needs_response: bool,
}

#[derive(Deserialize)]
pub struct PlayedMove {
    pub before: Position,
    pub mv: Move,
    pub after: Position,
}

#[derive(Serialize)]
pub struct MoveReuse {
    pub reused: bool,
    pub retained_visits: u64,
    pub reset_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub struct EvalResult {
    pub active: bool,
    pub root_visits: u64,
    pub retained_visits: u64,
    pub mv: Option<Move>,
    pub search: Stats,
}

#[derive(Default, Clone, Serialize)]
pub struct Stats {
    pub new_simulations: u64,
    /// Sum over simulations of the depth each one reached (mean = depth_sum / new_simulations).
    pub depth_sum: u64,
    pub maximum_depth: usize,
    pub depth_cutoffs: u64,
    pub waves: u64,
    pub policy_expansions: u64,
    pub value_only_leaves: u64,
    pub known_mate_selections: u64,
    /// Extra leaves of a wave that found no new leaf (already in flight).
    pub collisions: u64,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub seed: u64,
    pub verify_mate: bool,
    pub lazy: bool,
    /// Encode the line policy head's inputs (line_policy) instead of the dense policy relations.
    pub line_policy: bool,
    pub cpuct: f64,
    pub base: f64,
    pub scale: f64,
    pub max_depth: usize,
    pub use_fpu: bool,
    pub fpu_reduction: f64,
    pub fpu_root_reduction: f64,
    /// Moves-left utility per ply of difference (0 disables), its bound, and
    /// the |value| above which it applies.
    pub moves_left_slope: f64,
    pub moves_left_max: f64,
    pub moves_left_threshold: f64,
    /// Utility of a draw for the side choosing (0: draws worth 0, as the value
    /// head's W - L; negative: both sides avoid draws). Selection only.
    pub draw_score: f64,
    /// Score a position repeated since the last irreversible move as a draw in
    /// the tree (the root excluded), as Lc0 does; the game itself keeps threefold.
    pub twofold_draw: bool,
    /// Remember each game's network answers from one search to the next, by everything the network sees.
    /// The searches are the same visit for visit; only their network requests are fewer.
    pub keep_answers: bool,
    /// Gumbel search instead of PUCT (cpuct and FPU unused): roots begun with
    /// Gumbel noise run Sequential Halving over `gumbel_considered` sampled
    /// moves; other nodes take argmax(pi'(a) - N(a) / (1 + sum N)). Q-values are
    /// `utility` mapped to [0, 1] and scaled by (c_visit + max N) * c_scale.
    pub gumbel: bool,
    pub gumbel_considered: usize,
    /// Preserve the normal top base, then add up to piece_extra candidates
    /// from each piece absent from that base, bounded by gumbel_considered.
    /// Zero extras preserves ordinary Gumbel-Top-k exactly.
    pub gumbel_base_considered: usize,
    pub gumbel_piece_extra: usize,
    pub gumbel_c_visit: f64,
    pub gumbel_c_scale: f64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            seed: 42,
            verify_mate: false,
            lazy: true,
            line_policy: false,
            cpuct: 1.5,
            base: 4.,
            scale: 1.5,
            max_depth: 128,
            use_fpu: true,
            fpu_reduction: 0.25,
            fpu_root_reduction: 0.10,
            moves_left_slope: 0.,
            moves_left_max: 0.05,
            moves_left_threshold: 0.75,
            draw_score: 0.,
            twofold_draw: false,
            keep_answers: false,
            gumbel: false,
            gumbel_considered: 16,
            gumbel_base_considered: 16,
            gumbel_piece_extra: 0,
            gumbel_c_visit: 50.,
            gumbel_c_scale: 1.,
        }
    }
}

pub struct Session {
    pub roots: Vec<Box<Node>>,
    pub stats: Stats,
    pub game_stats: Vec<Stats>,
    config: Config,
    pool: Option<Arc<rayon::ThreadPool>>,
    root_priors: Vec<Vec<f64>>,
    root_orders: Vec<Vec<usize>>,
    /// Per game: Gumbel root state of the current search (None: none begun with noise).
    gumbel_roots: Vec<Option<GumbelRoot>>,
    targets: Vec<u64>,
    /// Leaves per wave per game (1: one descent per wave, the sequential search).
    leaves: Vec<u32>,
    /// Waves awaiting predictions, oldest first: one, or two after `advance_ahead`.
    pending: VecDeque<(u64, Vec<Pending>)>,
    next_ticket: u64,
    running: bool,
    closed: bool,
    prepared_expansions: u64,
    prepared_by_game: Vec<u64>,
    /// One per game with `Config::keep_answers`, else none are used.
    answers: Vec<Answers>,
    active: Vec<bool>,
    initial_visits: Vec<u64>,
    pub encodings: u64,
    pub mate_checks: u64,
    pub mate_witnesses: u64,
    pub mate_check_seconds: f64,
}

fn node_at<'a>(mut node: &'a Node, path: &[usize]) -> &'a Node {
    for &i in path {
        node = node.children[i].as_ref().expect("retained path");
    }
    node
}
fn node_at_mut<'a>(mut node: &'a mut Node, path: &[usize]) -> &'a mut Node {
    for &i in path {
        node = node.children[i].as_mut().expect("retained path");
    }
    node
}
/// Back up a leaf value (sign flips per ply), its plies-to-end estimate (one
/// more ply per level up) and its draw probability (the same for both sides).
fn backup(node: &mut Node, path: &[usize], value: f64, moves_left: f64, draw: f64) -> (f64, f64) {
    let (here, m) = if let Some((&index, rest)) = path.split_first() {
        let (v, m) = backup(
            node.children[index].as_mut().expect("backup child"),
            rest,
            value,
            moves_left,
            draw,
        );
        (-v, m + 1.)
    } else {
        (value, moves_left)
    };
    node.n += 1;
    node.w += here;
    node.msum += m;
    node.dsum += draw;
    (here, m)
}
fn correct_backup(
    node: &mut Node,
    path: &[usize],
    delta: f64,
    delta_moves: f64,
    delta_draw: f64,
) -> f64 {
    // A deferred leaf can have many max-depth visits before it is promoted.
    // Replace every contribution, including moves-left/draw sums, exactly once.
    let count = node_at(node, path).n as f64;
    correct_backup_total(
        node,
        path,
        delta * count,
        delta_moves * count,
        delta_draw * count,
    )
}
fn correct_backup_total(
    node: &mut Node,
    path: &[usize],
    delta: f64,
    delta_moves: f64,
    delta_draw: f64,
) -> f64 {
    let here = if let Some((&index, rest)) = path.split_first() {
        -correct_backup_total(
            node.children[index].as_mut().expect("backup child"),
            rest,
            delta,
            delta_moves,
            delta_draw,
        )
    } else {
        delta
    };
    node.w += here;
    node.msum += delta_moves;
    node.dsum += delta_draw;
    here
}
/// A child's selection utility for the side choosing at its parent.
pub fn utility(config: &Config, node: &Node, child: &Node) -> f64 {
    -child.mean() + config.draw_score * child.mean_draw() + moves_left_bonus(config, node, child)
}
/// Plies back to the previous occurrence of this position (0: none).
fn repetition_cycle(position: &Position) -> u32 {
    if position.history.is_empty() {
        return 0;
    }
    let key = position.key();
    position
        .history
        .iter()
        .rposition(|&k| k == key)
        .map_or(0, |j| (position.history.len() - j) as u32)
}
/// Any repetition of a position in the game or search history (`cycle > 0`)
/// below the root (`depth > 0`) is scored as a draw in the tree.
fn twofold_applies(config: &Config, cycle: u32, depth: usize) -> bool {
    config.twofold_draw && cycle > 0 && depth > 0
}
/// After the root moves down a ply, a twofold draw whose cycle no longer fits
/// in the search is not a draw: remove its draw-only visits from it and from
/// every ancestor exactly, as if they had never been made. Returns the removed
/// (visits, value, draw sum, moves-left sum) as seen from `node`.
fn revalidate_twofold(node: &mut Node, depth: usize, config: &Config) -> (u64, f64, f64, f64) {
    if node.twofold {
        if twofold_applies(config, node.cycle, depth) {
            return (0, 0., 0., 0.);
        }
        let removed = (node.n, node.w, node.dsum, node.msum);
        (node.twofold, node.n, node.w, node.dsum, node.msum) = (false, 0, 0., 0., 0.);
        return removed;
    }
    let mut total = (0, 0., 0., 0.);
    for slot in &mut node.children {
        if let Some(child) = slot {
            let (n, w, d, m) = revalidate_twofold(child, depth + 1, config);
            (total.0, total.1, total.2, total.3) =
                (total.0 + n, total.1 + w, total.2 + d, total.3 + m);
            if n > 0 && child.n == 0 {
                // Its draw-only contributions are gone. It must be selected as
                // a fresh leaf, not as an expanded child with no backed-up value.
                *slot = None;
            }
        }
    }
    let children = &node.children;
    node.expanded.retain(|&i| children[i].is_some());
    node.expanded_order.retain(|&i| children[i].is_some());
    // Seen from here the value flips sign and each visit is one more ply from the end.
    let here = (total.0, -total.1, total.2, total.3 + total.0 as f64);
    node.n -= here.0;
    node.w -= here.1;
    node.dsum -= here.2;
    node.msum -= here.3;
    here
}
/// Add (or release) one in-flight leaf below `path` on every node along it.
fn mark_inflight(root: &mut Node, path: &[usize], index: usize, add: bool) {
    let mut node = root;
    for depth in 0..=path.len() {
        if add {
            node.inflight += 1;
        } else {
            node.inflight -= 1;
        }
        if depth == path.len() {
            if add {
                node.pending.push(index);
            } else {
                node.pending.retain(|&i| i != index);
            }
            return;
        }
        node = node.children[path[depth]].as_mut().expect("in-flight path");
    }
}

/// Add (or release) one policy reservation on every node from the root to `path`.
fn mark_reserved(root: &mut Node, path: &[usize], add: bool) {
    let mut node = root;
    for depth in 0..=path.len() {
        if add {
            node.reserved += 1;
        } else {
            node.reserved -= 1;
        }
        if depth == path.len() {
            return;
        }
        node = node.children[path[depth]].as_mut().expect("reserved path");
    }
}

/// Moves-left utility (Lc0-style): when a child is clearly winning for the
/// mover, prefer the one that ends sooner; when clearly losing, the one that
/// lasts longer. Bounded so it only orders moves of similar value.
fn moves_left_bonus(config: &Config, node: &Node, child: &Node) -> f64 {
    if config.moves_left_slope <= 0. {
        return 0.;
    }
    let v = -child.mean();
    if v.abs() < config.moves_left_threshold {
        return 0.;
    }
    let longer = child.mean_moves_left() - (node.mean_moves_left() - 1.);
    -v.signum()
        * (config.moves_left_slope * longer).clamp(-config.moves_left_max, config.moves_left_max)
}

/// Gumbel root state for one search: noise and log-priors per action, the
/// sampled moves, and the Sequential Halving schedule over this search's visits.
pub struct GumbelRoot {
    noise: Vec<f64>,
    logits: Vec<f64>,
    considered: Vec<usize>,
    /// Visit count the next simulation's move must have, per simulation index,
    /// and whether that level is selective: it visits only some of the moves that
    /// reach it (the first level of each halving phase, a truncated last level).
    schedule: Vec<u64>,
    selective: Vec<bool>,
}

/// mctx `get_sequence_of_considered_visits`: log2(m) phases splitting the budget
/// equally, every remaining move visited equally, the better half kept. Returns
/// (visit count, phase) per simulation index.
pub fn considered_visits(m: usize, n: usize) -> Vec<(u64, u32)> {
    if m <= 1 {
        return (0..n as u64).map(|v| (v, 0)).collect();
    }
    let log2max = (m as f64).log2().ceil() as usize;
    let (mut sequence, mut visits, mut considered, mut phase) = (vec![], vec![0u64; m], m, 0);
    while sequence.len() < n {
        let extra = (n / (log2max * considered)).max(1);
        for _ in 0..extra {
            sequence.extend(visits[..considered].iter().map(|&v| (v, phase)));
            for v in &mut visits[..considered] {
                *v += 1;
            }
        }
        let next = (considered / 2).max(2);
        phase += u32::from(next < considered);
        considered = next;
    }
    sequence.truncate(n);
    sequence
}

/// Mixed value (paper eq. 33) of a node for its side to move, the largest and
/// the summed child visits: the network estimate interpolated with the
/// prior-weighted utility of visited children. It completes unvisited moves.
fn mixed_value(config: &Config, node: &Node, priors: &[f64]) -> (f64, u64, u64) {
    let (mut sum_n, mut max_n, mut mass, mut weighted) = (0, 0, 0., 0.);
    for &i in &node.expanded {
        if let Some(child) = node.children[i].as_ref().filter(|c| c.n > 0) {
            sum_n += child.n;
            max_n = max_n.max(child.n);
            let p = priors[i].max(f64::MIN_POSITIVE);
            mass += p;
            weighted += p * utility(config, node, child);
        }
    }
    let network = node.estimate + config.draw_score * node.draw;
    let value = if sum_n == 0 {
        network
    } else {
        (network + sum_n as f64 * weighted / mass) / (1 + sum_n) as f64
    };
    (value, max_n, sum_n)
}
/// sigma(q) = (c_visit + max N) * c_scale * (q + 1) / 2, monotonic in q.
fn sigma(config: &Config, max_n: u64, q: f64) -> f64 {
    (config.gumbel_c_visit + max_n as f64) * config.gumbel_c_scale * (q + 1.) / 2.
}
/// Completed utility of action i: its search utility if visited, else `mixed`.
fn completed(config: &Config, node: &Node, i: usize, mixed: f64) -> f64 {
    match node.children[i].as_ref() {
        Some(child) if child.n > 0 => utility(config, node, child),
        _ => mixed,
    }
}
fn log_prior(p: f64) -> f64 {
    p.max(1e-30).ln()
}
/// The improved policy pi' = softmax(log prior + sigma(completed Q)) over every
/// action of a node (paper eq. 11): unvisited moves keep their prior ratios.
pub fn improved_policy(config: &Config, node: &Node, priors: &[f64]) -> Vec<f64> {
    if let Some(mate) = node.mate {
        let mut policy = vec![0.; priors.len()];
        policy[mate] = 1.;
        return policy;
    }
    let (mixed, max_n, _) = mixed_value(config, node, priors);
    let logits: Vec<f64> = (0..priors.len())
        .map(|i| log_prior(priors[i]) + sigma(config, max_n, completed(config, node, i, mixed)))
        .collect();
    let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.iter().map(|w| w / total).collect()
}
/// Virtual visit count of action i for selection: completed and in-flight
/// visits, a child being expanded counting once; reservations (policy requests
/// in flight) only when `reserved`.
fn virtual_visits(node: &Node, i: usize, reserved: bool) -> u64 {
    match node.children[i].as_ref() {
        Some(c) => c.n + c.inflight + if reserved { c.reserved } else { 0 },
        None => u64::from(node.pending.contains(&i)),
    }
}
/// Root move of the next simulation (Sequential Halving with Gumbel), or None
/// when it must wait: halving needs every earlier visit backed up, and a move
/// being expanded cannot take a second leaf. Only this search's simulations
/// count (the root is fresh), not policy reservations.
/// Whether a root move's subtree has a leaf or a policy request in flight, or
/// the move itself is being expanded.
fn subtree_busy(node: &Node, i: usize) -> bool {
    match node.children[i].as_ref() {
        Some(c) => c.inflight > 0 || c.reserved > 0,
        None => node.pending.contains(&i),
    }
}
/// Root move of the next simulation (Sequential Halving with Gumbel), or None
/// when it must wait. Several leaves of a wave go to different sampled moves,
/// at most one in flight per move's subtree, so every subtree grows exactly as
/// in the one-leaf search (one descent at a time, no virtual visits inside).
/// A level that visits every move reaching it may take them in any order, so a
/// busy move is skipped. A selective level (where halving drops moves) takes
/// them in the one-leaf search's order: it waits for every earlier visit to be
/// backed up before its first pick, then for the best move if that is busy.
/// sigma's scale counts in-flight visits, as the one-leaf search would have
/// completed them. Only this search's simulations count, not policy requests.
fn gumbel_root_pick(config: &Config, node: &Node, g: &GumbelRoot, priors: &[f64]) -> Option<usize> {
    let t = (node.n + node.inflight) as usize;
    let level = *g.schedule.get(t)?;
    let selective = g.selective[t];
    if selective && t > 0 && g.schedule[t - 1] != level && node.inflight > 0 {
        return None;
    }
    let (mixed, _, _) = mixed_value(config, node, priors);
    let max_n = node
        .expanded
        .iter()
        .filter_map(|&i| node.children[i].as_ref())
        .map(|c| c.n + c.inflight)
        .max()
        .unwrap_or(0);
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    for &i in &g.considered {
        if virtual_visits(node, i, false) != level || (!selective && subtree_busy(node, i)) {
            continue;
        }
        let score =
            g.noise[i] + g.logits[i] + sigma(config, max_n, completed(config, node, i, mixed));
        if score > best_score {
            (best, best_score) = (Some(i), score);
        }
    }
    best.filter(|&i| !subtree_busy(node, i))
}
/// Non-root selection (paper eq. 14): argmax pi'(a) - N(a) / (1 + sum N), with
/// in-flight leaves and reservations as virtual visits. Unvisited moves share
/// the mixed value, so only the most probable of them can win. None: every
/// candidate is being expanded.
fn gumbel_interior_pick(
    config: &Config,
    node: &Node,
    priors: &[f64],
    order: &[usize],
) -> Option<usize> {
    let (mixed, max_n, _) = mixed_value(config, node, priors);
    let unvisited_sigma = sigma(config, max_n, mixed);
    // log Z: visited moves one by one, unvisited ones as a block of their prior mass.
    let (mut top, mut terms, mut visited_mass, mut total_virtual) =
        (unvisited_sigma, vec![], 0., 0);
    total_virtual += node
        .pending
        .iter()
        .filter(|&&i| node.children[i].is_none())
        .count() as u64;
    for &i in &node.expanded {
        total_virtual += virtual_visits(node, i, true);
        if let Some(child) = node.children[i].as_ref().filter(|c| c.n > 0) {
            let l = log_prior(priors[i]) + sigma(config, max_n, utility(config, node, child));
            visited_mass += priors[i];
            top = top.max(l);
            terms.push(l);
        }
    }
    let rest = (1. - visited_mass).max(0.);
    let mut z: f64 = terms.iter().map(|l| (l - top).exp()).sum();
    z += rest * (unvisited_sigma - top).exp();
    let log_z = top + z.max(f64::MIN_POSITIVE).ln();
    let denominator = (1 + total_virtual) as f64;
    let score = |i: usize| {
        let q = completed(config, node, i, mixed);
        let target = (log_prior(priors[i]) + sigma(config, max_n, q) - log_z).exp();
        target - virtual_visits(node, i, true) as f64 / denominator
    };
    let unvisited = order
        .iter()
        .copied()
        .find(|&i| node.children[i].is_none() && !node.pending.contains(&i));
    let mut best = None;
    let mut best_score = f64::NEG_INFINITY;
    // `order` is by prior, so ties go to the more probable move.
    for i in node.expanded_in_order(order).chain(unvisited) {
        let s = score(i);
        if s > best_score {
            (best, best_score) = (Some(i), s);
        }
    }
    best
}
/// Keep the highest-scoring base unchanged, then cover missing piece identities
/// in rounds (one per piece before any second move). Never fill unused capacity
/// with ordinary extra moves. Scores include the same Gumbel noise in training.
pub fn piece_coverage_candidates(priors: &[f64], noise: &[f64], pieces: &[u32], base: usize, cap: usize, extra: usize) -> Result<Vec<usize>, String> {
    if priors.len() != noise.len() || priors.len() != pieces.len() || base == 0 || cap < base || extra > 2
        || noise.iter().any(|g| !g.is_finite()) || priors.iter().any(|p| !p.is_finite() || *p < 0.) {
        return Err("Invalid piece coverage candidates".into());
    }
    let mut ranked: Vec<_> = (0..priors.len()).collect();
    let score = |i: usize| noise[i] + log_prior(priors[i]);
    ranked.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
    let mut chosen: Vec<_> = ranked.iter().take(base).copied().collect();
    let covered: std::collections::HashSet<_> = chosen.iter().map(|&i| pieces[i]).collect();
    let mut missing: Vec<(u32, Vec<usize>)> = vec![];
    for &i in ranked.iter().skip(chosen.len()) {
        if covered.contains(&pieces[i]) { continue; }
        if let Some((_, moves)) = missing.iter_mut().find(|(p, _)| *p == pieces[i]) {
            moves.push(i);
        } else { missing.push((pieces[i], vec![i])); }
    }
    for rank in 0..extra {
        for (_, moves) in &missing {
            if chosen.len() >= cap { return Ok(chosen); }
            if let Some(&i) = moves.get(rank) { chosen.push(i); }
        }
    }
    Ok(chosen)
}

impl GumbelRoot {
    /// Top-m moves by Gumbel noise + log prior (Gumbel-Top-k: sampling without
    /// replacement), and the halving schedule for `visits` simulations.
    fn new(noise: Vec<f64>, priors: &[f64], m: usize, visits: u64) -> Result<Self, String> {
        if noise.len() != priors.len() || noise.iter().any(|g| !g.is_finite()) {
            return Err("Gumbel noise must be finite, one value per root action".into());
        }
        let logits: Vec<f64> = priors.iter().map(|&p| log_prior(p)).collect();
        let mut considered: Vec<usize> = (0..priors.len()).collect();
        considered.sort_by(|&a, &b| {
            (noise[b] + logits[b])
                .total_cmp(&(noise[a] + logits[a]))
                .then(a.cmp(&b))
        });
        considered.truncate(m.min(priors.len()));
        Self::from_candidates(noise, logits, considered, visits)
    }
    fn from_candidates(noise: Vec<f64>, logits: Vec<f64>, considered: Vec<usize>, visits: u64) -> Result<Self, String> {
        let schedule: Vec<u64> = considered_visits(considered.len(), visits as usize)
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        // Visits per level; every move visited at level v - 1 reaches level v.
        let mut per_level = vec![0usize; schedule.last().map_or(0, |&v| v as usize + 1)];
        for &v in &schedule {
            per_level[v as usize] += 1;
        }
        let reaching = |v: usize| {
            if v == 0 {
                considered.len()
            } else {
                per_level[v - 1]
            }
        };
        let selective = schedule
            .iter()
            .map(|&v| per_level[v as usize] < reaching(v as usize))
            .collect();
        Ok(Self {
            noise,
            logits,
            considered,
            schedule,
            selective,
        })
    }
    /// The search's move: the best g + log prior + sigma(q) among the most-visited
    /// sampled moves (a verified mate in one wins outright).
    fn choice(&self, config: &Config, node: &Node, priors: &[f64]) -> Option<usize> {
        if let Some(mate) = node.mate {
            return Some(mate);
        }
        let (mixed, max_n, _) = mixed_value(config, node, priors);
        let most = self
            .considered
            .iter()
            .map(|&i| virtual_visits(node, i, false))
            .max()?;
        self.considered
            .iter()
            .copied()
            .filter(|&i| virtual_visits(node, i, false) == most && node.children[i].is_some())
            .max_by(|&a, &b| {
                let score = |i: usize| {
                    self.noise[i]
                        + self.logits[i]
                        + sigma(config, max_n, completed(config, node, i, mixed))
                };
                score(a).total_cmp(&score(b)).then(b.cmp(&a))
            })
    }
}

/// Freeing a replaced search tree (thousands of nodes, each with action
/// strings) took ~25% of a self-play lane's time when done inline. Hand it to
/// background dropper threads instead; nothing observable depends on when the
/// memory is released.
static DROPS_QUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DROPS_DONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// (values handed to the dropper threads, values they have freed) since start:
/// their difference is the backlog still holding memory.
pub fn deferred_drops() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DROPS_QUEUED.load(Relaxed), DROPS_DONE.load(Relaxed))
}
pub fn defer_drop<T: Send + 'static>(value: T) {
    use std::sync::atomic::Ordering::Relaxed;
    type Garbage = Box<dyn Send>;
    static DROPPER: OnceLock<Mutex<mpsc::Sender<Garbage>>> = OnceLock::new();
    let sender = DROPPER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Garbage>();
        let rx = Arc::new(Mutex::new(rx));
        for k in 0..2 {
            let rx = Arc::clone(&rx);
            let _ = std::thread::Builder::new()
                .name(format!("tree-dropper-{k}"))
                .spawn(move || {
                    loop {
                        let item = rx.lock().ok().and_then(|r| r.recv().ok());
                        match item {
                            Some(garbage) => {
                                drop(garbage);
                                DROPS_DONE.fetch_add(1, Relaxed);
                            }
                            None => return,
                        }
                    }
                });
        }
        Mutex::new(tx)
    });
    let garbage: Garbage = Box::new(value);
    DROPS_QUEUED.fetch_add(1, Relaxed);
    if let Ok(tx) = sender.lock() {
        // On a closed channel the value comes back and is dropped here.
        let _ = tx.send(garbage);
    }
}

// Dedicated bounded pools: no use of Rayon's machine-wide global pool.
// Sessions with the same thread count share workers rather than oversubscribing.
pub fn search_pool(threads: usize) -> Result<Option<Arc<rayon::ThreadPool>>, String> {
    if !(1..=MAX_SEARCH_THREADS).contains(&threads) {
        return Err(format!("Expected 1..{MAX_SEARCH_THREADS} search threads"));
    }
    if threads == 1 {
        return Ok(None);
    }
    type Pools = Mutex<Vec<(usize, Weak<rayon::ThreadPool>)>>;
    static POOLS: OnceLock<Pools> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(Default::default)
        .lock()
        .map_err(|e| e.to_string())?;
    pools.retain(|(_, p)| p.strong_count() > 0);
    if let Some(pool) = pools
        .iter()
        .find_map(|(n, p)| (*n == threads).then(|| p.upgrade()).flatten())
    {
        return Ok(Some(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("chess-search-{i}"))
            .build()
            .map_err(|e| e.to_string())?,
    );
    pools.push((threads, Arc::downgrade(&pool)));
    Ok(Some(pool))
}

pub fn private_pool(threads: usize) -> Result<Option<Arc<rayon::ThreadPool>>, String> {
    if !(1..=MAX_SEARCH_THREADS).contains(&threads) {
        return Err(format!("Expected 1..{MAX_SEARCH_THREADS} search threads"));
    }
    if threads == 1 {
        return Ok(None);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("chess-search-{i}"))
        .build()
        .map(|pool| Some(Arc::new(pool)))
        .map_err(|e| e.to_string())
}

impl Stats {
    fn merge(&mut self, other: &Stats) {
        self.new_simulations += other.new_simulations;
        self.depth_sum += other.depth_sum;
        self.maximum_depth = self.maximum_depth.max(other.maximum_depth);
        self.depth_cutoffs += other.depth_cutoffs;
        self.waves += other.waves;
        self.policy_expansions += other.policy_expansions;
        self.value_only_leaves += other.value_only_leaves;
        self.collisions += other.collisions;
        self.known_mate_selections += other.known_mate_selections;
    }
}

#[derive(Default)]
struct EncodingStats {
    encodings: u64,
    mate_checks: u64,
    mate_witnesses: u64,
    mate_check_seconds: f64,
}
impl EncodingStats {
    fn encode(&mut self, config: Config, position: &Position, cheap: bool) -> neural::Encoded {
        let item = neural::encode_policy(
            position,
            actions::ActionConfig {
                seed: config.seed,
                describe: false,
                ..Default::default()
            },
            cheap,
            config.verify_mate,
            config.line_policy,
        );
        self.encodings += 1;
        self.mate_checks += item.mate_checks as u64;
        self.mate_witnesses += u64::from(item.mate_in_one.is_some());
        self.mate_check_seconds += item.mate_check_ms / 1000.;
        item
    }
}

/// What the tree keeps of an encoded position, and the network's inputs.
fn compact(mut item: neural::Encoded) -> (Payload, neural::Tensors) {
    let full = std::mem::take(&mut item.actions);
    let payload = Payload {
        position: item.position,
        status: item.status,
        actions: Arc::new(full.iter().map(SearchAction::from).collect()),
        action_digest: neural::action_digest(full.iter().map(|a| a.id.as_str())),
        generation: item.generation,
        mate: item.mate_in_one,
        value_only: item.value_only,
    };
    defer_drop(full);
    if let Some(lines) = &mut item.tensors.lines {
        lines.halve();
    }
    (payload, item.tensors)
}

// Game trees never share nodes. Work/results are collected in game order,
// so thread scheduling cannot change inference ordering or caller RNG usage.
type Entry = (Vec<usize>, Kind, Leaf);
/// A selected position still to be encoded. Selection never reads an encoding made in the
/// same wave, so a game's leaves can be encoded in parallel after its descents.
/// It is the node at the entry's path, or that node's position after `mv`; the position itself
/// (a full copy with its history) is made by the encoding step, also in parallel.
struct Leaf {
    mv: Option<Move>,
    cheap: bool,
}
/// A selected position with its inputs for the network, or with the answer kept from before.
struct Selected {
    game: usize,
    path: Vec<usize>,
    kind: Kind,
    payload: Payload,
    item: Option<neural::Tensors>,
    keys: Option<Keys>,
    known: Option<Known>,
}
/// A leaf looked up among the kept answers: the position it names, its keys and the answer if there is one.
type Lookup = (Position, Keys, Option<(Payload, Known)>);
type Chosen = (Vec<usize>, Kind, Leaf, Option<Lookup>);
/// Put one answered position into its game's tree and back it up. Returns whether it was a policy expansion
/// (`Some(true)`: of a node already visited).
fn settle(root: &mut Node, config: &Config, path: Vec<usize>, kind: Kind, payload: Payload, known: Known) -> bool {
    let (priors, order, mut value, mut moves, mut draw) = known;
    if payload.mate.is_some() {
        // A verified mate in one: won, and over in one ply.
        value = 1.;
        moves = 1.;
        draw = 0.;
    }
    match kind {
        Kind::Root | Kind::Initialize => {
            let first = matches!(kind, Kind::Root);
            if !first && config.gumbel {
                mark_reserved(root, &path, false);
            }
            let has_mate = payload.mate.is_some();
            let node = node_at_mut(root, &path);
            let (old_estimate, old_moves, old_draw) = (node.estimate, node.moves_left, node.draw);
            node.initializing = false;
            if first || has_mate {
                node.estimate = value;
                node.moves_left = moves;
                node.draw = draw;
            }
            node.set_policy(payload, priors, order);
            if !first && has_mate {
                correct_backup(root, &path, value - old_estimate, moves - old_moves, draw - old_draw);
            }
            !first
        }
        Kind::Leaf(index) => {
            mark_inflight(root, &path, index, false);
            let cycle = repetition_cycle(&payload.position);
            let twofold =
                payload.status.state == "playing" && twofold_applies(config, cycle, path.len() + 1);
            // A value-only leaf never reads its actions: requesting its policy
            // generates them again. Keeping them cost ~48 B per action (~67 KB
            // per leaf at 1,400 actions), most of a large tree's memory.
            let actions = if payload.value_only { Default::default() } else { payload.actions };
            count_node(priors.len() as i64);
            let child = Node {
                position: payload.position,
                status: payload.status,
                actions,
                action_digest: payload.action_digest,
                generation: payload.generation,
                mate: payload.mate,
                initialized: !payload.value_only,
                order,
                children: (0..priors.len()).map(|_| None).collect(),
                expanded: vec![],
                expanded_order: vec![],
                priors,
                estimate: value,
                moves_left: moves,
                msum: 0.,
                draw,
                dsum: 0.,
                cycle,
                twofold,
                inflight: 0,
                pending: vec![],
                initializing: false,
                reserved: 0,
                n: 0,
                w: 0.,
            };
            node_at_mut(root, &path).insert_child(index, Box::new(child));
            let mut path = path;
            path.push(index);
            if twofold {
                // Scored as a draw in the tree from its first visit on.
                backup(root, &path, 0., 0., 1.);
            } else {
                backup(root, &path, value, moves, draw);
            }
            false
        }
    }
}
fn advance_game(
    root: &mut Node,
    root_priors: &[f64],
    root_order: &[usize],
    gumbel: Option<&GumbelRoot>,
    config: Config,
    stats: &mut Stats,
) -> Result<(Option<Entry>, bool), String> {
    // Returns the leaf to evaluate (None: a visit was backed up at once) and
    // whether the descent only found work already in flight this wave.
    let collision = Ok((None, true));
    let mut entry = None;
    let mut path = vec![];
    let mut node: &Node = root;
    loop {
        if let Some(value) = node.terminal() {
            let draw = node.draw;
            backup(root, &path, value, 0., draw);
            stats.new_simulations += 1;
            stats.depth_sum += path.len() as u64;
            break;
        }
        if config.twofold_draw && node.twofold {
            backup(root, &path, 0., 0., 1.);
            stats.new_simulations += 1;
            stats.depth_sum += path.len() as u64;
            break;
        }
        if path.len() >= config.max_depth {
            let (value, moves, draw) = (node.estimate, node.moves_left, node.draw);
            backup(root, &path, value, moves, draw);
            stats.new_simulations += 1;
            stats.depth_sum += path.len() as u64;
            stats.depth_cutoffs += 1;
            break;
        }
        if !node.initialized {
            if node.initializing {
                return collision;
            }
            let item = Leaf { mv: None, cheap: false };
            entry = Some((path.clone(), Kind::Initialize, item));
            break;
        }
        let priors = if path.is_empty() {
            root_priors
        } else {
            &node.priors[..]
        };
        let order = if path.is_empty() {
            root_order
        } else {
            &node.order[..]
        };
        if let Some(mate) = node.mate {
            stats.known_mate_selections += 1;
            if node.children[mate].is_none() {
                if node.pending.contains(&mate) {
                    return collision;
                }
                let item = Leaf { mv: Some(node.actions[mate].mv), cheap: config.lazy };
                entry = Some((path.clone(), Kind::Leaf(mate), item));
                stats.new_simulations += 1;
                stats.depth_sum += path.len() as u64 + 1;
                stats.maximum_depth = stats.maximum_depth.max(path.len() + 1);
                break;
            }
            path.push(mate);
            node = node.children[mate].as_deref().expect("selected child");
            continue;
        }
        if config.gumbel {
            let pick = match (path.is_empty(), gumbel) {
                (true, Some(g)) => gumbel_root_pick(&config, node, g, priors),
                _ => gumbel_interior_pick(&config, node, priors, order),
            };
            let Some(index) = pick else {
                return collision;
            };
            if node.children[index].is_some() {
                path.push(index);
                node = node.children[index].as_deref().expect("selected child");
                continue;
            }
            if node.pending.contains(&index) {
                return collision;
            }
            // Sampled root moves get their policy with their first visit, so the
            // halving schedule never waits on a separate policy request.
            let cheap = config.lazy && !(path.is_empty() && gumbel.is_some());
            let item = Leaf { mv: Some(node.actions[index].mv), cheap };
            entry = Some((path.clone(), Kind::Leaf(index), item));
            stats.new_simulations += 1;
            stats.depth_sum += path.len() as u64 + 1;
            stats.maximum_depth = stats.maximum_depth.max(path.len() + 1);
            break;
        }
        if config.use_fpu {
            if order.is_empty() {
                return Err("Playing node has no generated action".into());
            }
            // In-flight leaves count as unscored virtual visits (N grows, Q does
            // not); a child being expanded this wave is not chosen again.
            let first_unvisited = order
                .iter()
                .copied()
                .find(|&i| node.children[i].is_none() && !node.pending.contains(&i));
            let sqrt_n = ((node.n + node.inflight).max(1) as f64).sqrt();
            let mut best_visited = None;
            let mut best_score = f64::NEG_INFINITY;
            let mut visited_mass: f64 = node.pending.iter().map(|&i| priors[i]).sum();
            for index in node.expanded_in_order(order) {
                if let Some(child) = &node.children[index] {
                    visited_mass += priors[index];
                    let s = utility(&config, node, child)
                        + config.cpuct * priors[index] * sqrt_n
                            / (1 + child.n + child.inflight) as f64;
                    if s > best_score {
                        best_score = s;
                        best_visited = Some(index);
                    }
                }
            }
            let expand = match (best_visited, first_unvisited) {
                (None, Some(u)) => Some(u),
                (Some(_), Some(u)) => {
                    // The parent's own utility, including its draw term.
                    let (parent_mean, reduction) = if path.is_empty() {
                        let n = node.n as f64 + 1.;
                        (
                            (node.estimate + node.w) / n
                                + config.draw_score * (node.draw + node.dsum) / n,
                            config.fpu_root_reduction,
                        )
                    } else {
                        (
                            node.mean() + config.draw_score * node.mean_draw(),
                            config.fpu_reduction,
                        )
                    };
                    let fpu = parent_mean - reduction * visited_mass.max(0.).sqrt();
                    let unvisited_score = fpu + config.cpuct * priors[u] * sqrt_n;
                    (unvisited_score > best_score).then_some(u)
                }
                (None, None) => return collision,
                _ => None,
            };
            if let Some(index) = expand {
                let item = Leaf { mv: Some(node.actions[index].mv), cheap: config.lazy };
                entry = Some((path.clone(), Kind::Leaf(index), item));
                stats.new_simulations += 1;
                stats.depth_sum += path.len() as u64 + 1;
                stats.maximum_depth = stats.maximum_depth.max(path.len() + 1);
                break;
            }
            let index = best_visited.expect("visited child exists");
            path.push(index);
            node = node.children[index].as_deref().expect("selected child");
            continue;
        }
        let allowed: Vec<usize> = order
            .iter()
            .take(
                ((config.base + config.scale * (node.n as f64).sqrt()) as usize)
                    .max(1)
                    .min(order.len()),
            )
            .copied()
            .collect();
        if allowed.is_empty() {
            return Err("Playing node has no generated action".into());
        }
        if let Some(&index) = allowed
            .iter()
            .find(|&&i| node.children[i].is_none() && !node.pending.contains(&i))
        {
            let item = Leaf { mv: Some(node.actions[index].mv), cheap: config.lazy };
            entry = Some((path.clone(), Kind::Leaf(index), item));
            stats.new_simulations += 1;
            stats.depth_sum += path.len() as u64 + 1;
            stats.maximum_depth = stats.maximum_depth.max(path.len() + 1);
            break;
        }
        let active = allowed.iter().map(|&i| priors[i]).sum::<f64>().max(1e-12);
        let score = |index: usize| {
            let child = node.children[index].as_ref().unwrap();
            utility(&config, node, child)
                + config.cpuct * priors[index] / active
                    * ((node.n + node.inflight).max(1) as f64).sqrt()
                    / (1 + child.n + child.inflight) as f64
        };
        let visited: Vec<usize> = allowed
            .iter()
            .copied()
            .filter(|&i| node.children[i].is_some())
            .collect();
        let Some(&first) = visited.first() else {
            return collision;
        };
        let mut best = first;
        for &index in &visited[1..] {
            if score(index) > score(best) {
                best = index;
            }
        }
        path.push(best);
        node = node.children[best].as_deref().expect("selected child");
    }
    stats.maximum_depth = stats.maximum_depth.max(path.len());
    Ok((entry, false))
}

impl Session {
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn new(starts: Vec<Position>, config: Config) -> Result<Self, String> {
        Self::new_with_threads(starts, config, 1)
    }
    pub fn new_with_threads(
        starts: Vec<Position>,
        config: Config,
        threads: usize,
    ) -> Result<Self, String> {
        Self::new_with_pool(starts, config, threads, false)
    }
    /// `private = true` gives this session its own workers (one pool per
    /// self-play lane), instead of sharing a pool with same-sized sessions.
    pub fn new_with_pool(
        starts: Vec<Position>,
        config: Config,
        threads: usize,
        private: bool,
    ) -> Result<Self, String> {
        let pool = if private {
            private_pool(threads)?
        } else {
            search_pool(threads)?
        };
        Self::new_with_worker_pool(starts, config, pool)
    }
    /// A caller-owned pool can outlive one round's trees. Every new session
    /// still starts with fresh roots, tickets, search state and counters.
    pub fn new_with_worker_pool(
        starts: Vec<Position>, config: Config, pool: Option<Arc<rayon::ThreadPool>>,
    ) -> Result<Self, String> {
        if starts.is_empty() || starts.len() > MAX_GAMES {
            return Err(format!("Expected 1..{MAX_GAMES} games"));
        }
        for p in &starts {
            p.validate()?;
        }
        if !config.cpuct.is_finite()
            || config.cpuct < 0.
            || !config.base.is_finite()
            || config.base < 1.
            || !config.scale.is_finite()
            || config.scale < 0.
            || config.max_depth == 0
            || config.max_depth > 512
            || !(config.moves_left_slope.is_finite() && config.moves_left_slope >= 0.)
            || !(config.moves_left_max.is_finite() && config.moves_left_max >= 0.)
            || !(config.moves_left_threshold.is_finite() && config.moves_left_threshold >= 0.)
            || !(1..=256).contains(&config.gumbel_considered)
            || config.gumbel_piece_extra > 2
            || (config.gumbel_piece_extra > 0 && !(1..=config.gumbel_considered).contains(&config.gumbel_base_considered))
            || !(config.gumbel_c_visit.is_finite() && config.gumbel_c_visit >= 0.)
            || !(config.gumbel_c_scale.is_finite() && config.gumbel_c_scale > 0.)
        {
            return Err("Invalid search configuration".into());
        }
        let games = starts.len();
        Ok(Self {
            roots: starts
                .into_iter()
                .map(|p| Box::new(Node::empty(p)))
                .collect(),
            stats: Stats::default(),
            game_stats: vec![Stats::default(); games],
            config,
            pool,
            root_priors: vec![],
            root_orders: vec![],
            gumbel_roots: (0..games).map(|_| None).collect(),
            targets: vec![0; games],
            leaves: vec![1; games],
            pending: VecDeque::new(),
            next_ticket: 1,
            running: false,
            closed: false,
            prepared_expansions: 0,
            prepared_by_game: vec![0; games],
            answers: (0..games).map(|_| Answers::default()).collect(),
            active: vec![true; games],
            initial_visits: vec![0; games],
            encodings: 0,
            mate_checks: 0,
            mate_witnesses: 0,
            mate_check_seconds: 0.,
        })
    }
    fn idle(&self) -> Result<(), String> {
        if self.closed {
            Err("Session is closed".into())
        } else if !self.pending.is_empty() {
            Err("Submit or close outstanding ticket first".into())
        } else {
            Ok(())
        }
    }
    fn record_encodings(&mut self, counts: EncodingStats) {
        self.encodings += counts.encodings;
        self.mate_checks += counts.mate_checks;
        self.mate_witnesses += counts.mate_witnesses;
        self.mate_check_seconds += counts.mate_check_seconds;
    }
    fn work(
        &mut self,
        entries: Vec<Selected>,
        done: bool,
    ) -> Work {
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        let mut tensors = vec![];
        let mut value_only = vec![];
        let mut action_counts = vec![];
        let mut pending = vec![];
        for Selected { game, path, kind, payload, item, keys, known } in entries {
            let prediction = if let Some(item) = item.filter(|_| payload.terminal().is_none()) {
                let index = tensors.len();
                value_only.push(payload.value_only);
                action_counts.push(payload.actions.len());
                tensors.push(item);
                Some(index)
            } else {
                None
            };
            pending.push(Pending {
                keys,
                known,
                game,
                path,
                kind,
                payload,
                prediction,
            });
        }
        let needs_response = !pending.is_empty();
        if needs_response {
            self.pending.push_back((ticket, pending));
        }
        Work {
            ticket,
            tensors,
            value_only,
            action_counts,
            done,
            needs_response,
        }
    }
    /// Initialize deferred actual roots before asking the caller for noisy priors.
    pub fn prepare(&mut self) -> Result<Work, String> {
        self.prepare_active(vec![true; self.roots.len()])
    }
    pub fn prepare_active(&mut self, active: Vec<bool>) -> Result<Work, String> {
        self.idle()?;
        if self.running || active.len() != self.roots.len() {
            return Err("Search already running".into());
        }
        let config = self.config;
        let mut keys = vec![None; self.roots.len()];
        if config.keep_answers {
            for game in 0..self.roots.len() {
                let root = &self.roots[game];
                if !active[game] || root.initialized || root.terminal().is_some() {
                    continue;
                }
                let k = Keys::new(&root.position);
                keys[game] = Some(k);
                if let Some((payload, known)) = self.answers[game].find(k, &root.position, false) {
                    let kind = if root.n == 0 { Kind::Root } else { Kind::Initialize };
                    if config.gumbel && matches!(kind, Kind::Initialize) {
                        mark_reserved(&mut self.roots[game], &[], true);
                    }
                    self.settle(game, vec![], kind, payload, known);
                }
            }
        }
        let encode = |(game, root): (usize, &Node)| {
            if active[game] && !root.initialized && root.terminal().is_none() {
                let kind = if root.n == 0 {
                    Kind::Root
                } else {
                    Kind::Initialize
                };
                let mut counts = EncodingStats::default();
                let (payload, item) = compact(counts.encode(config, &root.position, false));
                Some((
                    Selected { game, path: vec![], kind, payload, item: Some(item), keys: keys[game], known: None },
                    counts,
                ))
            } else {
                None
            }
        };
        let encoded: Vec<_> = if let Some(pool) = &self.pool {
            pool.install(|| {
                self.roots
                    .par_iter()
                    .enumerate()
                    .map(|(i, root)| encode((i, root)))
                    .collect()
            })
        } else {
            self.roots
                .iter()
                .enumerate()
                .map(|(i, root)| encode((i, root)))
                .collect()
        };
        let mut entries = vec![];
        for (entry, counts) in encoded.into_iter().flatten() {
            self.record_encodings(counts);
            if config.gumbel && matches!(&entry.kind, Kind::Initialize) {
                mark_reserved(&mut self.roots[entry.game], &entry.path, true);
            }
            entries.push(entry);
        }
        Ok(self.work(entries, true))
    }
    pub fn begin(&mut self, target: u64, priors: Vec<Vec<f64>>) -> Result<(), String> {
        self.begin_active(target, priors, vec![true; self.roots.len()])
    }
    pub fn begin_eval(&mut self, target: u64, active: Vec<bool>) -> Result<(), String> {
        let priors = self.roots.iter().map(|r| r.priors.to_vec()).collect();
        self.begin_active(target, priors, active)
    }
    pub fn begin_active(
        &mut self,
        target: u64,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
    ) -> Result<(), String> {
        self.begin_active_targets(vec![target; self.roots.len()], priors, active)
    }
    pub fn begin_active_targets(
        &mut self,
        targets: Vec<u64>,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
    ) -> Result<(), String> {
        let leaves = vec![1; self.roots.len()];
        self.begin_active_leaves(targets, priors, active, leaves)
    }
    /// Per-game visit targets and leaves per wave (more than 1 batches several
    /// descents of one game with unscored virtual visits, as Lc0 does).
    pub fn begin_active_leaves(
        &mut self,
        targets: Vec<u64>,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
        leaves: Vec<u32>,
    ) -> Result<(), String> {
        self.idle()?;
        if leaves.len() != self.roots.len() || leaves.iter().any(|&k| !(1..=64).contains(&k)) {
            return Err("Leaves per wave must be 1..64 per game".into());
        }
        if self.running
            || targets.len() != self.roots.len()
            || targets.contains(&0)
            || priors.len() != self.roots.len()
            || active.len() != self.roots.len()
        {
            return Err("Invalid begin".into());
        }
        for ((root, p), enabled) in self.roots.iter().zip(&priors).zip(&active) {
            if !enabled {
                continue;
            }
            if root.terminal().is_none() && !root.initialized {
                return Err("Prepare roots first".into());
            }
            validate_prediction(p, 0., root.priors.len())?;
        }
        self.root_orders = priors.iter().map(|p| order(p)).collect();
        self.root_priors = priors;
        self.gumbel_roots = (0..self.roots.len()).map(|_| None).collect();
        self.targets = targets;
        self.leaves = leaves;
        self.active = active;
        self.initial_visits = self.roots.iter().map(|r| r.n).collect();
        self.game_stats = self
            .prepared_by_game
            .iter_mut()
            .zip(&self.active)
            .map(|(n, active)| Stats {
                policy_expansions: if *active { std::mem::take(n) } else { 0 },
                ..Stats::default()
            })
            .collect();
        let prepared = self.game_stats.iter().map(|s| s.policy_expansions).sum();
        self.prepared_expansions -= prepared;
        self.stats = Stats {
            policy_expansions: prepared,
            ..Default::default()
        };
        self.running = true;
        Ok(())
    }
    /// Gumbel search (`Config::gumbel`): roots with `noise` (one Gumbel value per
    /// action) run Sequential Halving over this search's `targets` simulations
    /// and must be fresh (moves accepted without reuse); roots without noise
    /// select like inner nodes. Other arguments as `begin_active_leaves`;
    /// `priors` must be the network's (no Dirichlet noise or temperature).
    pub fn begin_active_gumbel(
        &mut self,
        targets: Vec<u64>,
        priors: Vec<Vec<f64>>,
        active: Vec<bool>,
        leaves: Vec<u32>,
        noise: Vec<Option<Vec<f64>>>,
    ) -> Result<(), String> {
        self.idle()?;
        if !self.config.gumbel {
            return Err("Gumbel noise needs a Gumbel search session".into());
        }
        let games = self.roots.len();
        if [targets.len(), priors.len(), active.len(), noise.len()] != [games; 4] {
            return Err("Invalid begin".into());
        }
        let mut roots = vec![];
        for (i, g) in noise.into_iter().enumerate() {
            let root = &self.roots[i];
            roots.push(match g {
                Some(g) if active[i] && root.terminal().is_none() => {
                    if root.n != 0 {
                        return Err(
                            "Gumbel search needs fresh roots (accept moves without reuse)".into(),
                        );
                    }
                    Some(if self.config.gumbel_piece_extra == 0 {
                        GumbelRoot::new(g, &priors[i], self.config.gumbel_considered, targets[i])?
                    } else {
                        let pieces: Vec<_> = root.actions.iter().map(|a| a.piece_id).collect();
                        let chosen = piece_coverage_candidates(&priors[i], &g, &pieces,
                            self.config.gumbel_base_considered, self.config.gumbel_considered,
                            self.config.gumbel_piece_extra)?;
                        GumbelRoot::from_candidates(g, priors[i].iter().map(|&p| log_prior(p)).collect(), chosen, targets[i])?
                    })
                }
                _ => None,
            });
        }
        self.begin_active_leaves(targets, priors, active, leaves)?;
        self.gumbel_roots = roots;
        Ok(())
    }
    /// A finished Gumbel search of `game`: the improved policy over every root
    /// action (the training target), the search's move and the sampled count.
    pub fn gumbel_result(&self, game: usize) -> Option<(Vec<f64>, Option<usize>, usize)> {
        let g = self.gumbel_roots.get(game)?.as_ref()?;
        let (root, priors) = (&self.roots[game], &self.root_priors[game]);
        Some((
            improved_policy(&self.config, root, priors),
            g.choice(&self.config, root, priors),
            g.considered.len(),
        ))
    }
    pub fn workers(&self) -> Option<Arc<rayon::ThreadPool>> {
        self.pool.clone()
    }
    /// Runs `f` on this session's search workers, so its parallel iterators use them (no
    /// pool: runs here, and callers' `rayon::current_thread_index()` stays None).
    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(pool) => pool.install(f),
            None => f(),
        }
    }
    /// At most 64 no-inference waves; callers can check cancellation at each return.
    pub fn advance(&mut self) -> Result<Work, String> {
        self.idle()?;
        self.next_wave()
    }
    /// Select and encode one more wave while the previous one is still being evaluated: its
    /// leaves stay in flight (unscored virtual visits), as if both waves were one selection.
    /// Predictions are submitted in wave order. An empty wave that is not `done` means that
    /// nothing more can be selected before the outstanding results arrive.
    pub fn advance_ahead(&mut self) -> Result<Work, String> {
        if self.closed {
            return Err("Session is closed".into());
        }
        if self.pending.len() > 1 {
            return Err("Submit the oldest of two outstanding tickets first".into());
        }
        if self.config.gumbel {
            return Err("Gumbel search takes one wave at a time".into());
        }
        self.next_wave()
    }
    /// Ends a started search before its visit targets (a time limit), once every wave is answered.
    pub fn halt(&mut self) -> Result<(), String> {
        self.idle()?;
        self.running = false;
        Ok(())
    }
    fn next_wave(&mut self) -> Result<Work, String> {
        if !self.running {
            return Err("Begin search first".into());
        }
        for _ in 0..64 {
            let config = self.config;
            let active = &self.active;
            let targets = &self.targets;
            let leaves = &self.leaves;
            let priors = &self.root_priors;
            let orders = &self.root_orders;
            let gumbel = &self.gumbel_roots;
            let step = |(game, (root, answers)): (usize, (&mut Box<Node>, &mut Answers))| {
                if !active[game] || root.n >= targets[game] || root.terminal().is_some() {
                    return Ok(None);
                }
                let mut stats = Stats::default();
                let mut found: Vec<Chosen>;
                // With kept answers a game goes on by itself for as long as it needs no new ones.
                loop {
                    let before = root.n;
                    stats.waves += 1;
                    found = vec![];
                    // One descent per wave per leaf; immediate backups (terminal,
                    // draw, depth cap) are visits too, so allow twice as many calls.
                    let k = leaves[game] as usize;
                    let calls = if k == 1 { 1 } else { 2 * k };
                    for _ in 0..calls {
                        if found.len() >= k || root.n + root.inflight >= targets[game] {
                            break;
                        }
                        let (entry, collided) = advance_game(
                            root,
                            &priors[game],
                            &orders[game],
                            gumbel[game].as_ref(),
                            config,
                            &mut stats,
                        )?;
                        if collided {
                            stats.collisions += 1;
                            break;
                        }
                        if let Some((path, kind, leaf)) = entry {
                            match kind {
                                Kind::Leaf(index) => mark_inflight(root, &path, index, true),
                                Kind::Initialize => {
                                    node_at_mut(root, &path).initializing = true;
                                    if config.gumbel {
                                        mark_reserved(root, &path, true);
                                    }
                                }
                                Kind::Root => {}
                            }
                            let lookup = config.keep_answers.then(|| {
                                let at = &node_at(root, &path).position;
                                let position = leaf.mv.map_or_else(|| at.clone(), |mv| at.after(mv));
                                let keys = Keys::new(&position);
                                let answer = answers.find(keys, &position, leaf.cheap);
                                (position, keys, answer)
                            });
                            found.push((path, kind, leaf, lookup));
                        }
                    }
                    let known = |c: &Chosen| c.3.as_ref().is_some_and(|l| l.2.is_some());
                    if !config.keep_answers || !found.iter().all(known) {
                        break;
                    }
                    for (path, kind, _, lookup) in found.drain(..) {
                        let (payload, known) = lookup.and_then(|l| l.2).expect("known answer");
                        if matches!(kind, Kind::Leaf(_)) {
                            stats.value_only_leaves += u64::from(payload.value_only);
                        }
                        stats.policy_expansions += u64::from(settle(root, &config, path, kind, payload, known));
                    }
                    if root.n >= targets[game] || root.n == before {
                        break;
                    }
                }
                Ok(Some((found, stats)))
            };
            let results: Vec<Result<_, String>> = if let Some(pool) = self.pool.as_ref().filter(|_| self.roots.len() > 1) {
                pool.install(|| self.roots.par_iter_mut().zip(self.answers.par_iter_mut()).enumerate().map(step).collect())
            } else {
                self.roots.iter_mut().zip(self.answers.iter_mut()).enumerate().map(step).collect()
            };
            let mut entries = vec![];
            let mut progressed = false;
            for (game, result) in results.into_iter().enumerate() {
                if let Some((found, mut stats)) = result? {
                    progressed = true;
                    self.game_stats[game].merge(&stats);
                    stats.waves = 0; // cohort waves count once, not once per game
                    self.stats.merge(&stats);
                    for (path, kind, leaf, lookup) in found {
                        entries.push((game, path, kind, leaf, lookup));
                    }
                }
            }
            if entries.is_empty() && !self.pending.is_empty() {
                return Ok(self.work(vec![], false));
            }
            if !progressed {
                self.running = false;
                return Ok(self.work(vec![], true));
            }
            self.stats.waves += 1;
            if !entries.is_empty() {
                let roots = &self.roots;
                let encode = |(game, path, kind, leaf, lookup): (usize, Vec<usize>, Kind, Leaf, Option<Lookup>)| {
                    let mut counts = EncodingStats::default();
                    let (next, keys) = match lookup {
                        Some((_, keys, Some((payload, known)))) => {
                            let known = Some(known);
                            return (Selected { game, path, kind, payload, item: None, keys: Some(keys), known }, counts);
                        }
                        Some((position, keys, None)) => (Some(position), Some(keys)),
                        None => (leaf.mv.map(|mv| node_at(&roots[game], &path).position.after(mv)), None),
                    };
                    let position = next.as_ref().unwrap_or_else(|| &node_at(&roots[game], &path).position);
                    let (payload, item) = compact(counts.encode(config, position, leaf.cheap));
                    (Selected { game, path, kind, payload, item: Some(item), keys, known: None }, counts)
                };
                let encoded: Vec<_> = if let Some(pool) = &self.pool {
                    pool.install(|| entries.into_par_iter().map(encode).collect())
                } else {
                    entries.into_iter().map(encode).collect()
                };
                let mut entries = Vec::with_capacity(encoded.len());
                for (entry, counts) in encoded {
                    self.record_encodings(counts);
                    entries.push(entry);
                }
                return Ok(self.work(entries, false));
            }
        }
        Ok(self.work(vec![], false))
    }
    fn settle(&mut self, game: usize, path: Vec<usize>, kind: Kind, payload: Payload, known: Known) {
        if matches!(kind, Kind::Leaf(_)) {
            self.stats.value_only_leaves += u64::from(payload.value_only);
            self.game_stats[game].value_only_leaves += u64::from(payload.value_only);
        }
        if settle(&mut self.roots[game], &self.config, path, kind, payload, known) {
            if self.running {
                self.stats.policy_expansions += 1;
                self.game_stats[game].policy_expansions += 1;
            } else {
                self.prepared_expansions += 1;
                self.prepared_by_game[game] += 1;
            }
        }
    }
    /// Network requests saved by `Config::keep_answers` since the session began: (values, policies).
    pub fn answers_reused(&self) -> (u64, u64) {
        self.answers.iter().fold((0, 0), |t, a| (t.0 + a.values, t.1 + a.policies))
    }
    /// Validate the entire response before changing any node/count/backup.
    /// Predictions are (priors, value, plies-to-end) per pending network row.
    pub fn submit(
        &mut self,
        ticket: u64,
        predictions: Vec<(Vec<f64>, f64, f64, f64)>,
    ) -> Result<(), String> {
        if self.closed {
            return Err("Session is closed".into());
        }
        let (expected, pending) = self.pending.front().ok_or("No outstanding ticket")?;
        if *expected != ticket {
            return Err("Stale or wrong ticket".into());
        }
        let count = pending.iter().filter(|p| p.prediction.is_some()).count();
        if predictions.len() != count {
            return Err("Prediction count mismatch".into());
        }
        for p in pending {
            if matches!(p.kind, Kind::Root | Kind::Initialize) {
                let old = &node_at(&self.roots[p.game], &p.path).status;
                let new = &p.payload.status;
                if old.state != new.state
                    || old.in_check != new.in_check
                    || old.winner != new.winner
                    || old.reason != new.reason
                {
                    return Err("Full and cheap terminal checks disagree".into());
                }
            }
            if let Some(index) = p.prediction {
                validate_prediction(
                    &predictions[index].0,
                    predictions[index].1,
                    p.payload.actions.len(),
                )?;
                let m = predictions[index].2;
                if !m.is_finite() || m < 0. {
                    return Err("Invalid moves-left prediction".into());
                }
                let d = predictions[index].3;
                if !d.is_finite() || !(0. ..=1.).contains(&d) {
                    return Err("Invalid draw probability".into());
                }
            }
        }
        let (_, pending) = self.pending.pop_front().unwrap();
        let mut predictions: Vec<_> = predictions.into_iter().map(Some).collect();
        for p in pending {
            let known = match (&p.known, p.prediction) {
                (Some(known), _) => known.clone(),
                (None, Some(i)) => {
                    let (priors, value, moves, draw) = predictions[i].take().unwrap();
                    let order = order(&priors);
                    (Arc::new(priors), Arc::new(order), value, moves, draw)
                }
                (None, None) => {
                    let terminal = p.payload.terminal().unwrap();
                    let draw = f64::from(p.payload.status.winner.is_none());
                    (Default::default(), Default::default(), terminal, 0., draw)
                }
            };
            if let Some(keys) = p.keys.filter(|_| p.known.is_none()) {
                self.answers[p.game].keep(keys, &p.payload, &known);
            }
            self.settle(p.game, p.path, p.kind, p.payload, known);
        }
        Ok(())
    }
    /// Accept exact played moves (including moves outside the searched action set).
    /// Validate the complete batch before consuming any retained child.
    pub fn accept_moves(
        &mut self,
        moves: Vec<Option<PlayedMove>>,
        reuse: bool,
    ) -> Result<Vec<Option<MoveReuse>>, String> {
        self.idle()?;
        if self.running || moves.len() != self.roots.len() {
            return Err("Finish search and supply one slot per game".into());
        }
        for played in moves.iter().flatten() {
            played.before.validate()?;
            played.after.validate()?;
            if !played.before.legal(played.mv) || played.before.after(played.mv) != played.after {
                return Err("Illegal move or mismatched resulting state".into());
            }
        }
        let mut result = vec![];
        for (i, played) in moves.into_iter().enumerate() {
            let Some(played) = played else {
                result.push(None);
                continue;
            };
            self.answers[i].next_search();
            let root = &mut self.roots[i];
            let index = (reuse && root.position == played.before)
                .then(|| {
                    root.actions.iter().enumerate().find_map(|(j, a)| {
                        (a.mv == played.mv
                            && root.children[j]
                                .as_ref()
                                .is_some_and(|c| c.position == played.after))
                        .then_some(j)
                    })
                })
                .flatten();
            let reason = if !reuse {
                "reuse_disabled"
            } else if root.position != played.before {
                "state_mismatch"
            } else {
                "unvisited_move"
            };
            if let Some(j) = index {
                let child = root.children[j].take().unwrap();
                defer_drop(std::mem::replace(root, child));
                if self.config.twofold_draw {
                    // Every node is now one ply nearer the root: twofold draws whose
                    // cycle no longer fits lose their draw-only visits.
                    revalidate_twofold(root, 0, &self.config);
                }
            } else {
                defer_drop(std::mem::replace(&mut **root, Node::empty(played.after)));
            }
            self.prepared_expansions -= self.prepared_by_game[i];
            self.prepared_by_game[i] = 0;
            self.gumbel_roots[i] = None;
            result.push(Some(MoveReuse {
                reused: index.is_some(),
                retained_visits: root.n,
                reset_reason: index.is_none().then_some(reason),
            }));
        }
        Ok(result)
    }
    /// Rolling refill: load new games into finished (or otherwise idle) slots.
    /// `None` keeps a slot. Validates the whole batch before changing anything;
    /// a replaced slot gets a fresh tree and per-game counters.
    pub fn replace_roots(&mut self, positions: Vec<Option<Position>>) -> Result<(), String> {
        self.idle()?;
        if self.running || positions.len() != self.roots.len() {
            return Err("Finish search and supply one slot per game".into());
        }
        for p in positions.iter().flatten() {
            p.validate()?;
        }
        for (i, p) in positions.into_iter().enumerate() {
            if let Some(p) = p {
                defer_drop(std::mem::replace(&mut *self.roots[i], Node::empty(p)));
                self.prepared_expansions -= self.prepared_by_game[i];
                self.prepared_by_game[i] = 0;
                self.game_stats[i] = Stats::default();
                self.initial_visits[i] = 0;
                self.gumbel_roots[i] = None;
                let Answers { values, policies, .. } = self.answers[i];
                self.answers[i] = Answers { values, policies, ..Default::default() };
            }
        }
        Ok(())
    }
    pub fn eval_results(&self) -> Result<Vec<EvalResult>, String> {
        self.idle()?;
        if self.running {
            return Err("Finish search first".into());
        }
        self.roots
            .iter()
            .enumerate()
            .map(|(i, root)| {
                let gumbel = self.gumbel_roots[i]
                    .as_ref()
                    .map(|g| g.choice(&self.config, root, &self.root_priors[i]));
                let mv = if let Some(choice) = gumbel {
                    Some(root.actions[choice.ok_or("No visited move")?].mv)
                } else if self.active[i] && root.terminal().is_none() {
                    if let Some(mate) = root.mate {
                        return Ok(EvalResult {
                            active: self.active[i],
                            root_visits: root.n,
                            retained_visits: self.initial_visits[i],
                            mv: Some(root.actions[mate].mv),
                            search: self.game_stats[i].clone(),
                        });
                    }
                    // Most visits; equal visits go to the higher search Q, then the higher
                    // prior (Lc0), not to the lower action index.
                    let key = |j: usize, c: &Node| {
                        (
                            c.n,
                            utility(&self.config, root, c),
                            root.priors.get(j).copied().unwrap_or(0.),
                        )
                    };
                    let best = root
                        .children
                        .iter()
                        .enumerate()
                        .filter_map(|(j, c)| c.as_ref().map(|c| (j, key(j, c))))
                        .max_by(|(ja, a), (jb, b)| {
                            a.0.cmp(&b.0)
                                .then(a.1.total_cmp(&b.1))
                                .then(a.2.total_cmp(&b.2))
                                .then_with(|| jb.cmp(ja))
                        })
                        .ok_or("No visited move")?
                        .0;
                    Some(root.actions[best].mv)
                } else {
                    None
                };
                Ok(EvalResult {
                    active: self.active[i],
                    root_visits: root.n,
                    retained_visits: self.initial_visits[i],
                    mv,
                    search: self.game_stats[i].clone(),
                })
            })
            .collect()
    }
    pub fn promote(&mut self, indices: Vec<Option<usize>>) -> Result<(), String> {
        self.idle()?;
        if self.running || indices.len() != self.roots.len() {
            return Err("Finish search before promoting".into());
        }
        for (root, index) in self.roots.iter().zip(&indices) {
            if let Some(i) = index {
                if root.children.get(*i).and_then(Option::as_ref).is_none() {
                    return Err("Unvisited move".into());
                }
            } else if root.terminal().is_none() {
                return Err("Missing move for playing game".into());
            }
        }
        for (((root, index), gumbel), answers) in self
            .roots
            .iter_mut()
            .zip(indices)
            .zip(&mut self.gumbel_roots)
            .zip(&mut self.answers)
        {
            if let Some(i) = index {
                answers.next_search();
                *gumbel = None;
                let child = root.children[i].take().unwrap();
                defer_drop(std::mem::replace(root, child));
                if self.config.twofold_draw {
                    revalidate_twofold(root, 0, &self.config);
                }
            }
        }
        Ok(())
    }
    /// Root tensors for training/inspection. Search nodes keep compact actions,
    /// so full actions are re-derived (deterministically) and must reproduce
    /// the node's action digest.
    pub fn export(&self, index: usize) -> Result<neural::Encoded, String> {
        if self.closed {
            return Err("Session is closed".into());
        }
        let node = self.roots.get(index).ok_or("Invalid game")?;
        if !node.initialized {
            return self.export_value(index);
        }
        let mut item = neural::encode_request(
            &node.position,
            actions::ActionConfig {
                seed: self.config.seed,
                ..Default::default()
            },
            false,
            false,
        );
        if neural::action_digest(item.actions.iter().map(|a| a.id.as_str())) != node.action_digest {
            return Err("Root export changed action alignment".into());
        }
        item.mate_in_one = node.mate;
        Ok(item)
    }
    pub fn export_value(&self, index: usize) -> Result<neural::Encoded, String> {
        if self.closed {
            return Err("Session is closed".into());
        }
        let node = self.roots.get(index).ok_or("Invalid game")?;
        Ok(neural::encode_prepared(
            &node.position,
            actions::ActionSet {
                actions: vec![],
                stats: actions::GenerationStats::default(),
            },
            node.status.clone(),
            true,
            false,
        ))
    }
    /// Finish between fully submitted waves without discarding completed work.
    pub fn finish_search(&mut self) -> Result<(), String> {
        self.idle()?;
        let mut stack: Vec<_> = self.roots.iter().map(|r| r.as_ref()).collect();
        while let Some(n) = stack.pop() {
            if n.inflight != 0 || n.reserved != 0 || n.initializing || !n.pending.is_empty() {
                return Err("Cannot finish a search with outstanding work".into());
            }
            stack.extend(n.visited_children().map(|(_,c)| c));
        }
        self.running = false;
        Ok(())
    }
    pub fn close(&mut self) {
        self.pending.clear();
        defer_drop(std::mem::take(&mut self.roots));
        self.pool = None;
        self.closed = true;
        self.running = false;
    }
}

fn validate_prediction(priors: &[f64], value: f64, count: usize) -> Result<(), String> {
    if priors.len() != count
        || !value.is_finite()
        || value.abs() > 1.00001
        || priors.iter().any(|p| !p.is_finite() || *p < 0.)
        || (!priors.is_empty() && (priors.iter().sum::<f64>() - 1.).abs() > 1e-4)
    {
        Err("Invalid prediction shape, probability or value".into())
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn web_interruption_preserves_completed_work_and_resumes() {
        let mut s = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        ready(&mut s);
        s.begin_eval(64,vec![true]).unwrap();
        let w = s.advance().unwrap();
        assert!(s.finish_search().is_err()); // outstanding prediction cannot be abandoned
        answer(&mut s,w);
        s.finish_search().unwrap();
        let retained = s.roots[0].n;
        assert!(retained > 0 && retained < 64);
        run(&mut s,retained+16);
        assert_eq!(s.roots[0].n,retained+16);
        assert_eq!(s.game_stats[0].new_simulations,16);
    }
    #[test]
    fn web_mate_witness_is_exact_and_search_cutoffs_are_not_terminal_draws() {
        let config = Config {verify_mate:true,..Config::default()};
        let mut s = Session::new(vec![crate::presets::mate()],config).unwrap();
        ready(&mut s);
        let root = &s.roots[0];
        let i=root.mate.unwrap();
        let mate=crate::search_inspection::principal(root,&config,i,24);
        assert_eq!(mate["evaluation"]["value"],1.);
        assert_eq!(mate["evaluation"]["source"],"verified_mate");
        assert_eq!(mate["forced_from_root"],true);
        assert_eq!(mate["line_plies"],1);
        let mut black=crate::presets::classic();black.turn=Color::Black;
        let mut s=Session::new(vec![black],Config::default()).unwrap();
        ready(&mut s);
        let root=&mut s.roots[0];
        let mut child=Node::empty(root.position.after(root.actions[0].mv));
        child.n=2;child.w=1.4;
        root.insert_child(0,Box::new(child));
        let v=crate::search_inspection::principal(root,&Config::default(),0,24);
        assert!((v["evaluation"]["value"].as_f64().unwrap()+0.7).abs()<1e-12);
        assert_eq!(v["evaluation"]["side"],"black");
        let child=root.children[0].as_mut().unwrap();child.twofold=true;child.w=0.;
        let v=crate::search_inspection::principal(root,&Config::default(),0,24);
        assert_eq!(v["evaluation"]["source"],"twofold_heuristic");
        assert_eq!(v["terminal_scope"],serde_json::Value::Null);
        assert_eq!(v["forced_from_root"],false);
    }
    #[test]
    fn web_branch_lines_share_a_first_move_and_keep_endpoint_perspective() {
        let mut s = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        ready(&mut s);
        let config = *s.config();
        let root = &mut s.roots[0];
        let child_pos = root.position.after(root.actions[0].mv);
        let mut child_session = Session::new(vec![child_pos], Config::default()).unwrap();
        ready(&mut child_session);
        let mut child = child_session.roots.remove(0);
        child.n=20;
        for (i,n,v) in [(0,12,0.4),(1,8,-0.2)] {
            let mut leaf = Node::empty(child.position.after(child.actions[i].mv));
            leaf.n=n; leaf.w=v*n as f64;
            child.insert_child(i,Box::new(leaf));
        }
        root.insert_child(0,child);
        root.n=20;
        let before=(root.n,root.w);
        let page=crate::search_inspection::variations(root,&config,Some(0),"branches",3,24,0).unwrap();
        let lines=page["variations"].as_array().unwrap();
        assert_eq!(lines.len(),2);
        assert_eq!(lines[0]["root_action"],lines[1]["root_action"]);
        assert_eq!(lines[0]["moves"][0],lines[1]["moves"][0]);
        assert_ne!(lines[0]["moves"][1],lines[1]["moves"][1]);
        assert!((lines[0]["evaluation"]["value"].as_f64().unwrap()-0.4).abs()<1e-12);
        assert!((lines[1]["evaluation"]["value"].as_f64().unwrap()+0.2).abs()<1e-12);
        assert_eq!((root.n,root.w),before);
        let truncated=crate::search_inspection::variations(root,&config,Some(0),"branches",3,1,0).unwrap();
        assert_eq!(truncated["variations"].as_array().unwrap().len(),1);
        let first=crate::search_inspection::variations(root,&config,Some(0),"branches",1,24,0).unwrap();
        assert_eq!(first["next_offset"],1);
        let second=crate::search_inspection::variations(root,&config,Some(0),"branches",1,24,1).unwrap();
        assert_eq!(second["variations"][0]["moves"],lines[1]["moves"]);
        assert_eq!(second["principal_variation"],first["principal_variation"]);
        assert_eq!(crate::search_inspection::tree_stats(root)["tree_max_plies"],2);
    }
    #[test]
    fn audit_equal_visit_choices_use_draw_utility_and_verified_mate() {
        let mut s = Session::new(
            vec![crate::presets::classic()],
            Config {
                draw_score: -0.5,
                ..Config::default()
            },
        )
        .unwrap();
        ready(&mut s);
        s.active[0] = true;
        let root = &mut s.roots[0];
        for (i, w, draw) in [(0, 0., 1.), (1, 0.1, 0.)] {
            let mut child = Node::empty(root.position.after(root.actions[i].mv));
            (child.n, child.w, child.dsum) = (1, w, draw);
            root.insert_child(i, Box::new(child));
        }
        root.n = 2;
        let expected = root.actions[1].mv;
        assert_eq!(s.eval_results().unwrap()[0].mv, Some(expected));
        s.roots[0].mate = Some(0);
        assert_eq!(
            s.eval_results().unwrap()[0].mv,
            Some(s.roots[0].actions[0].mv)
        );
    }
    #[test]
    fn audit_reused_lazy_gumbel_root_releases_its_reservation() {
        let mut s = Session::new(
            vec![crate::presets::classic()],
            Config {
                gumbel: true,
                ..Config::default()
            },
        )
        .unwrap();
        (s.roots[0].n, s.roots[0].w, s.roots[0].msum) = (1, 0.2, 10.);
        let work = s.prepare().unwrap();
        answer(&mut s, work);
        assert_eq!(s.roots[0].reserved, 0);
        assert_eq!(s.roots[0].n, 1);
    }
    #[test]
    fn audit_repetition_invalidation_removes_zero_visit_expanded_children() {
        let config = Config {
            twofold_draw: false,
            ..Config::default()
        };
        let mut s = Session::new(vec![crate::presets::classic()], config).unwrap();
        ready(&mut s);
        let root = &mut s.roots[0];
        let mut child = Node::empty(root.position.after(root.actions[0].mv));
        (child.twofold, child.cycle, child.n, child.dsum) = (true, 4, 3, 3.);
        root.insert_child(0, Box::new(child));
        (root.n, root.dsum, root.msum) = (3, 3., 3.);
        revalidate_twofold(root, 0, &config);
        assert!(root.children[0].is_none());
        assert!(root.expanded.is_empty() && root.expanded_order.is_empty());
        assert_eq!((root.n, root.w, root.dsum, root.msum), (0, 0., 0., 0.));
    }
    #[test]
    fn audit_mate_correction_replaces_every_previous_cutoff_visit() {
        let mut root = Node::empty(crate::presets::classic());
        let mut child = Node::empty(root.position.clone());
        (child.n, child.w, child.dsum, child.msum) = (4, 0.8, 2., 40.);
        root.children = vec![Some(Box::new(child))];
        (root.n, root.w, root.dsum, root.msum) = (4, -0.8, 2., 44.);
        correct_backup(&mut root, &[0], 0.8, -9., -0.5);
        let child = root.children[0].as_ref().unwrap();
        assert!((child.w - 4.).abs() < 1e-12);
        assert_eq!((child.n, child.msum, child.dsum), (4, 4., 0.));
        assert!((root.w + 4.).abs() < 1e-12);
        assert_eq!((root.n, root.msum, root.dsum), (4, 8., 0.));
    }
    #[test]
    fn audit_verified_mate_has_a_winning_gumbel_policy_target() {
        let mut node = Node::empty(crate::presets::classic());
        node.mate = Some(1);
        node.priors = Arc::new(vec![0.95, 0.05]);
        node.children = vec![None, None];
        node.estimate = 1.;
        let policy = improved_policy(&Config::default(), &node, &node.priors);
        assert_eq!(policy, vec![0., 1.]);
    }
    #[test]
    fn independent_sessions_share_bounded_workers_and_close_releases_pool() {
        let p = crate::presets::classic();
        assert!(Session::new_with_threads(vec![p.clone()], Config::default(), 0).is_err());
        assert!(
            Session::new_with_threads(vec![p.clone()], Config::default(), MAX_SEARCH_THREADS + 1)
                .is_err()
        );
        let private = Session::new_with_pool(vec![p.clone()], Config::default(), 8, true).unwrap();
        let mut a = Session::new_with_threads(vec![p.clone()], Config::default(), 8).unwrap();
        let mut b = Session::new_with_threads(vec![p], Config::default(), 8).unwrap();
        assert_eq!(a.pool.as_ref().unwrap().current_num_threads(), 8);
        assert!(Arc::ptr_eq(
            a.pool.as_ref().unwrap(),
            b.pool.as_ref().unwrap()
        ));
        assert!(!Arc::ptr_eq(
            a.pool.as_ref().unwrap(),
            private.pool.as_ref().unwrap()
        ));
        a.close();
        assert!(a.pool.is_none());
        ready(&mut b);
        run(&mut b, 8);
        assert_eq!(b.roots[0].n, 8);
        b.close();
        assert!(b.pool.is_none());
    }

    #[test]
    fn cohort_capacity_is_independent_of_inference_chunking() {
        let p = crate::presets::all()
            .into_iter()
            .find(|p| p.id == "mate")
            .unwrap()
            .position;
        let mut session = Session::new(vec![p.clone(); MAX_GAMES], Config::default()).unwrap();
        assert_eq!(session.roots.len(), MAX_GAMES);
        ready(&mut session);
        assert!(session.roots.iter().all(|r| r.initialized));
        assert!(Session::new(vec![p; MAX_GAMES + 1], Config::default()).is_err());
        assert!(Session::new(vec![], Config::default()).is_err());
    }
    #[test]
    fn per_game_targets_preserve_scalar_search_and_retained_counts() {
        let p = crate::presets::all()
            .into_iter()
            .find(|p| p.id == "classical")
            .unwrap()
            .position;
        let starts = vec![p; 3];
        let mut s = Session::new(starts, Config::default()).unwrap();
        ready(&mut s);
        let priors = s.roots.iter().map(|r| r.priors.to_vec()).collect::<Vec<_>>();
        assert!(
            s.begin_active_targets(vec![32, 0, 128], priors.clone(), vec![true; 3])
                .is_err()
        );
        assert!(
            s.begin_active_targets(vec![32], priors.clone(), vec![true; 3])
                .is_err()
        );
        assert!(s.roots.iter().all(|r| r.n == 0));
        s.begin_active_targets(vec![32, 128, 64], priors.clone(), vec![true, true, false])
            .unwrap();
        loop {
            let w = s.advance().unwrap();
            let done = w.done;
            answer(&mut s, w);
            if done {
                break;
            }
        }
        assert_eq!(
            s.roots.iter().map(|r| r.n).collect::<Vec<_>>(),
            vec![32, 128, 0]
        );
        s.begin_active_targets(vec![16, 128, 64], priors, vec![true, true, true])
            .unwrap();
        loop {
            let w = s.advance().unwrap();
            let done = w.done;
            answer(&mut s, w);
            if done {
                break;
            }
        }
        assert_eq!(
            s.roots.iter().map(|r| r.n).collect::<Vec<_>>(),
            vec![32, 128, 64]
        );
        let input = s.export_value(0).unwrap();
        let full = s.export(0).unwrap();
        assert!(input.tensors.actions.is_empty() && input.tensors.destinations.is_empty());
        assert_eq!(input.tensors.global, full.tensors.global);
        assert_eq!(input.tensors.relations, full.tensors.relations);
    }
    fn answer(session: &mut Session, work: Work) {
        if !work.needs_response {
            return;
        }
        let predictions = work
            .action_counts
            .iter()
            .map(|&n| {
                (
                    if n == 0 {
                        vec![]
                    } else {
                        vec![1. / n as f64; n]
                    },
                    0.,
                    10.,
                    0.,
                )
            })
            .collect();
        session.submit(work.ticket, predictions).unwrap();
    }
    #[test]
    fn draw_score_changes_utility_only_through_the_draw_term() {
        let parent = Node::empty(crate::presets::classic());
        let mut child = Node::empty(crate::presets::classic());
        (child.n, child.w, child.dsum) = (10, -2., 5.);
        let zero = Config::default();
        assert_eq!(utility(&zero, &parent, &child), -child.mean());
        let averse = Config {
            draw_score: -0.1,
            ..Config::default()
        };
        assert!((utility(&averse, &parent, &child) - (0.2 - 0.1 * 0.5)).abs() < 1e-12);
    }
    #[test]
    fn twofold_draw_scores_history_and_tree_repetitions_below_root() {
        let mv = |a: (i64, i64), b: (i64, i64)| Move {
            from: Square { x: a.0, y: a.1 },
            to: Square { x: b.0, y: b.1 },
            promotion: None,
        };
        // Nf3 Nf6 Ng1: Black's Ng8 repeats the start, 4 plies back in game
        // history, so it is scored as a twofold draw at depth 1 (not at depth 0).
        let mut root = crate::presets::classic();
        for m in [mv((7, 1), (6, 3)), mv((7, 8), (6, 6)), mv((6, 3), (7, 1))] {
            root = root.play(m).unwrap();
        }
        let back = mv((6, 6), (7, 8));
        assert_eq!(repetition_cycle(&root.play(back).unwrap()), 4);
        let on = Config {
            twofold_draw: true,
            ..Config::default()
        };
        assert!(!twofold_applies(&on, 4, 0));
        assert!(twofold_applies(&on, 4, 1) && twofold_applies(&on, 4, 3));
        assert!(twofold_applies(&on, 4, 4) && twofold_applies(&on, 4, 7));
        assert!(!twofold_applies(&Config::default(), 4, 9) && !twofold_applies(&on, 0, 9));
        let mut session = Session::new(vec![root.clone()], on).unwrap();
        ready(&mut session);
        run(&mut session, 600);
        let r = &session.roots[0];
        let i = r.actions.iter().position(|a| a.mv == back).unwrap();
        let child = r.children[i]
            .as_ref()
            .expect("the repeating move was searched");
        assert_eq!(child.cycle, 4);
        assert!(child.twofold && (child.mean_draw() - 1.).abs() < 1e-12);
    }
    #[test]
    fn reuse_retains_descendant_twofold_and_clears_root_or_disabled_twofold() {
        let on = Config {
            twofold_draw: true,
            ..Config::default()
        };
        let off = Config {
            twofold_draw: false,
            ..Config::default()
        };
        // root -> a -> b; b was a twofold draw (cycle 2) at depth 2 with 3 visits.
        let base = crate::presets::classic();
        let mut b = Node::empty(base.clone());
        (b.cycle, b.twofold, b.n, b.w, b.dsum, b.msum) = (2, true, 3, 0., 3., 0.);
        let mut a = Node::empty(base.clone());
        (a.n, a.w, a.dsum, a.msum) = (5, 0.4, 3.5, 6.);
        a.children = vec![Some(Box::new(b))];
        let mut root = Node::empty(base);
        (root.n, root.w, root.dsum, root.msum) = (8, -0.1, 4., 15.);
        root.children = vec![Some(Box::new(a))];
        // At depth >= 1 with twofold_draw enabled: nothing changes.
        assert_eq!(revalidate_twofold(&mut root, 0, &on), (0, 0., 0., 0.));
        assert_eq!(root.n, 8);
        let mut a = *root.children[0].take().unwrap();
        assert_eq!(revalidate_twofold(&mut a, 0, &on), (0, 0., 0., 0.));
        assert_eq!(a.n, 5);
        // Promoted to root (depth 0), b loses its draw-only visits so it can search.
        let mut b_root = Node::empty(crate::presets::classic());
        (b_root.cycle, b_root.twofold, b_root.n, b_root.w, b_root.dsum, b_root.msum) =
            (2, true, 3, 0., 3., 0.);
        assert_eq!(revalidate_twofold(&mut b_root, 0, &on), (3, 0., 3., 0.));
        assert!(!b_root.twofold && b_root.n == 0);
        // Disabling twofold_draw removes b from a's children and ancestors.
        let removed = revalidate_twofold(&mut a, 0, &off);
        assert_eq!(removed, (3, 0., 3., 3.));
        assert!(a.children[0].is_none());
        assert_eq!((a.n, a.dsum, a.msum), (2, 0.5, 3.));
        assert!((a.w - 0.4).abs() < 1e-12);
    }
    #[test]
    fn several_leaves_per_wave_reach_the_target_and_release_in_flight_marks() {
        let p = crate::presets::classic();
        for k in [1, 4, 8] {
            let mut session = Session::new(vec![p.clone(), p.clone()], Config::default()).unwrap();
            ready(&mut session);
            let priors = session.roots.iter().map(|r| r.priors.to_vec()).collect();
            session
                .begin_active_leaves(vec![96, 24], priors, vec![true, true], vec![k, 1])
                .unwrap();
            let mut waves = 0;
            loop {
                let w = session.advance().unwrap();
                let done = w.done;
                waves += u32::from(w.needs_response);
                answer(&mut session, w);
                if done {
                    break;
                }
            }
            assert_eq!((session.roots[0].n, session.roots[1].n), (96, 24));
            fn clean(n: &Node) -> bool {
                n.inflight == 0
                    && n.pending.is_empty()
                    && !n.initializing
                    && n.children.iter().flatten().all(|c| clean(c))
            }
            assert!(session.roots.iter().all(|r| clean(r)));
            if k > 1 {
                assert!(waves < 96, "{k} leaves per wave took {waves} waves");
            }
        }
    }
    /// Two waves in flight keep every search invariant: exact visit targets, no leftover
    /// in-flight marks, consistent subtree counts, and results taken in wave order only.
    #[test]
    fn waves_selected_ahead_reach_the_target_and_keep_ticket_order() {
        fn clean(n: &Node) -> bool {
            n.inflight == 0
                && n.pending.is_empty()
                && !n.initializing
                && n.children.iter().flatten().map(|c| c.n).sum::<u64>() <= n.n
                && n.children.iter().flatten().all(|c| clean(c))
        }
        for lazy in [false, true] {
            for (leaves, threads) in [(1, 1), (4, 1), (16, 4)] {
                let config = Config { lazy, twofold_draw: true, verify_mate: true, ..Config::default() };
                let starts = vec![crate::presets::classic(), crate::presets::classic()];
                let mut session = Session::new_with_threads(starts, config, threads).unwrap();
                let first = session.prepare().unwrap();
                answer_hashed(&mut session, first);
                let priors = session.roots.iter().map(|r| r.priors.to_vec()).collect();
                session.begin_active_leaves(vec![300, 40], priors, vec![true, true], vec![leaves, 1]).unwrap();
                let (mut flying, mut ahead): (Option<Work>, u32) = (None, 0);
                loop {
                    let w = if flying.is_some() { session.advance_ahead() } else { session.advance() }.unwrap();
                    let done = w.done;
                    assert!(!(done && flying.is_some()));
                    let launched = w.needs_response.then_some(w);
                    if let (Some(_), Some(next)) = (&flying, &launched) {
                        ahead += 1;
                        assert!(session.advance().is_err() && session.advance_ahead().is_err());
                        assert!(session.submit(next.ticket, vec![]).is_err(), "newer ticket first");
                    }
                    if let Some(oldest) = flying.take() {
                        answer_hashed(&mut session, oldest);
                    }
                    flying = launched;
                    if done {
                        break;
                    }
                }
                assert!(ahead > 10, "{ahead} waves overlapped");
                assert_eq!((session.roots[0].n, session.roots[1].n), (300, 40));
                assert!(session.pending.is_empty() && session.roots.iter().all(|r| clean(r)));
                // A time limit: stop part-way, read the result, and search on from the same tree.
                let priors = session.roots.iter().map(|r| r.priors.to_vec()).collect();
                session.begin_active_leaves(vec![900, 40], priors, vec![true, true], vec![leaves, 1]).unwrap();
                let w = session.advance().unwrap();
                assert!(session.halt().is_err(), "a wave is outstanding");
                answer_hashed(&mut session, w);
                session.halt().unwrap();
                assert!(session.advance().is_err());
                let n = session.roots[0].n;
                assert!((300..=300 + u64::from(leaves)).contains(&n) && session.roots.iter().all(|r| clean(r)));
                assert!(session.eval_results().unwrap()[0].mv.is_some());
            }
        }
    }
    #[test]
    fn equal_visits_go_to_the_better_search_value() {
        // Regression: visits [1, 1], root-side Q [-0.9, +0.9] chose the first.
        let mut session = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        ready(&mut session);
        let root = &mut session.roots[0];
        for (j, w) in [(0, 0.9), (1, -0.9)] {
            let mut child = Node::empty(root.position.after(root.actions[j].mv));
            (child.n, child.w) = (1, w);
            root.insert_child(j, Box::new(child));
        }
        let better = root.actions[1].mv;
        session.active = vec![true];
        session.initial_visits = vec![0];
        session.game_stats = vec![Stats::default()];
        assert_eq!(session.eval_results().unwrap()[0].mv, Some(better));
    }
    fn ready(session: &mut Session) {
        let w = session.prepare().unwrap();
        answer(session, w);
    }
    fn run(session: &mut Session, target: u64) {
        let priors = session.roots.iter().map(|r| r.priors.to_vec()).collect();
        session.begin(target, priors).unwrap();
        loop {
            let w = session.advance().unwrap();
            let done = w.done;
            answer(session, w);
            if done {
                break;
            }
        }
    }
    #[test]
    fn response_validation_is_transactional_and_cancellable() {
        let mut session = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        let w = session.prepare().unwrap();
        let count = w.action_counts[0];
        assert!(session.advance().is_err());
        assert!(
            session
                .submit(
                    w.ticket + 1,
                    vec![(vec![1. / count as f64; count], 0., 0., 0.)]
                )
                .is_err()
        );
        assert!(
            session
                .submit(
                    w.ticket,
                    vec![(vec![1. / count as f64; count], f64::NAN, 0., 0.)]
                )
                .is_err()
        );
        assert!(
            session
                .submit(w.ticket, vec![(vec![1.; count], 0., 0., 0.)])
                .is_err()
        );
        assert!(!session.roots[0].initialized && session.roots[0].n == 0);
        answer(&mut session, w);
        run(&mut session, 8);
        assert_eq!(session.roots[0].n, 8);
        assert!(session.submit(1, vec![]).is_err());
        session.close();
        assert!(session.prepare().is_err());
        assert!(session.roots.is_empty());
    }
    #[test]
    fn exact_mate_sign_and_retained_total_budget() {
        let mut session = Session::new(
            vec![crate::presets::mate()],
            Config {
                verify_mate: true,
                ..Default::default()
            },
        )
        .unwrap();
        ready(&mut session);
        run(&mut session, 64);
        assert_eq!(session.roots[0].mean(), 1.);
        assert_eq!(session.stats.new_simulations, 64);
        run(&mut session, 64);
        assert_eq!(session.stats.new_simulations, 0);
        run(&mut session, 128);
        assert_eq!(session.stats.new_simulations, 64);
        let mate = session.roots[0].mate.unwrap();
        assert_eq!(
            session.roots[0].children[mate].as_ref().unwrap().mean(),
            -1.
        );
        session.promote(vec![Some(mate)]).unwrap();
        assert_eq!(session.roots[0].n, 128);
        assert_eq!(session.roots[0].terminal(), Some(-1.));
        run(&mut session, 256);
        assert_eq!(session.stats.new_simulations, 0);
    }
    #[test]
    fn deferred_policy_keeps_leaf_estimate_and_depth_limit() {
        let mut session = Session::new(
            vec![crate::presets::classic()],
            Config {
                max_depth: 1,
                ..Default::default()
            },
        )
        .unwrap();
        ready(&mut session);
        run(&mut session, 32);
        assert!(session.stats.depth_cutoffs > 0);
        assert!(session.stats.maximum_depth <= 1);
        let index = session.roots[0]
            .children
            .iter()
            .position(Option::is_some)
            .unwrap();
        let visits = session.roots[0].children[index].as_ref().unwrap().n;
        session.promote(vec![Some(index)]).unwrap();
        assert!(!session.roots[0].initialized);
        let w = session.prepare().unwrap();
        let count = w.action_counts[0];
        session
            .submit(
                w.ticket,
                vec![(vec![1. / count as f64; count], 0.75, 3., 0.)],
            )
            .unwrap();
        assert_eq!(session.roots[0].estimate, 0.);
        assert_eq!(session.roots[0].n, visits);
        run(&mut session, 64);
        assert_eq!(session.roots[0].n, 64);
        assert_eq!(session.stats.policy_expansions, 1);
    }
    #[test]
    fn masked_eval_moves_and_transactional_state_validation() {
        let start = crate::presets::classic();
        let mut session =
            Session::new(vec![start.clone(), start.clone()], Config::default()).unwrap();
        let w = session.prepare_active(vec![true, false]).unwrap();
        answer(&mut session, w);
        session.begin_eval(32, vec![true, false]).unwrap();
        loop {
            let w = session.advance().unwrap();
            let done = w.done;
            answer(&mut session, w);
            if done {
                break;
            }
        }
        let result = session.eval_results().unwrap();
        assert_eq!(result[0].root_visits, 32);
        assert_eq!(result[0].search.new_simulations, 32);
        assert_eq!(result[1].root_visits, 0);
        assert!(!session.roots[1].initialized);
        let mv = result[0].mv.unwrap();
        let after = start.after(mv);
        let bad = vec![
            Some(PlayedMove {
                before: start.clone(),
                mv,
                after: after.clone(),
            }),
            Some(PlayedMove {
                before: start.clone(),
                mv,
                after: start.clone(),
            }),
        ];
        assert!(session.accept_moves(bad, true).is_err());
        assert_eq!(session.roots[0].position, start);
        assert_eq!(session.roots[0].n, 32);
        let result = session
            .accept_moves(
                vec![
                    Some(PlayedMove {
                        before: start.clone(),
                        mv,
                        after: after.clone(),
                    }),
                    None,
                ],
                true,
            )
            .unwrap();
        assert!(result[0].as_ref().unwrap().reused);
        assert_eq!(session.roots[0].position, after);
        // A different history must discard the subtree even with an identical board.
        let mut different = after.clone();
        different.fullmove += 1;
        let mv = crate::actions::generate(&different, Default::default()).actions[0].mv;
        let next = different.after(mv);
        let result = session
            .accept_moves(
                vec![
                    Some(PlayedMove {
                        before: different,
                        mv,
                        after: next.clone(),
                    }),
                    None,
                ],
                true,
            )
            .unwrap();
        assert_eq!(
            result[0].as_ref().unwrap().reset_reason,
            Some("state_mismatch")
        );
        assert_eq!(session.roots[0].position, next);
        assert_eq!(session.roots[0].n, 0);
    }
    #[test]
    fn inactive_prepared_policy_counts_wait_for_their_own_search() {
        let start = crate::presets::classic();
        let mut session = Session::new(
            vec![start.clone(), start],
            Config {
                max_depth: 1,
                ..Default::default()
            },
        )
        .unwrap();
        ready(&mut session);
        run(&mut session, 32);
        let indices = session
            .roots
            .iter()
            .map(|r| Some(r.children.iter().position(Option::is_some).unwrap()))
            .collect();
        session.promote(indices).unwrap();
        assert!(session.roots.iter().all(|r| !r.initialized && r.n > 0));
        ready(&mut session);
        for active in [vec![true, false], vec![false, true]] {
            session.begin_eval(64, active.clone()).unwrap();
            assert_eq!(session.stats.policy_expansions, 1);
            for (enabled, stats) in active.iter().zip(&session.game_stats) {
                assert_eq!(stats.policy_expansions, u64::from(*enabled));
            }
            loop {
                let w = session.advance().unwrap();
                let done = w.done;
                answer(&mut session, w);
                if done {
                    break;
                }
            }
        }
        assert_eq!(session.prepared_expansions, 0);
        assert_eq!(session.prepared_by_game, vec![0, 0]);
    }
    #[test]
    fn fpu_widens_past_twenty_losing_moves_and_searches_deeper() {
        let start = crate::presets::classic();
        let mut fpu_session = Session::new(
            vec![start.clone()],
            Config {
                use_fpu: true,
                ..Default::default()
            },
        )
        .unwrap();
        let mut legacy_session = Session::new(
            vec![start],
            Config {
                use_fpu: false,
                ..Default::default()
            },
        )
        .unwrap();
        ready(&mut fpu_session);
        ready(&mut legacy_session);
        let count = fpu_session.roots[0].priors.len();
        assert!(count > 25);
        for session in [&mut fpu_session, &mut legacy_session] {
            let priors = vec![vec![1. / count as f64; count]];
            session.begin(32, priors).unwrap();
            loop {
                let w = session.advance().unwrap();
                let done = w.done;
                if w.needs_response {
                    let preds = w
                        .action_counts
                        .iter()
                        .map(|&n| {
                            (
                                if n == 0 {
                                    vec![]
                                } else {
                                    vec![1. / n as f64; n]
                                },
                                0.95,
                                0.,
                                0.,
                            )
                        })
                        .collect();
                    session.submit(w.ticket, preds).unwrap();
                }
                if done {
                    break;
                }
            }
        }
        let fpu_expanded = fpu_session.roots[0]
            .children
            .iter()
            .filter(|c| c.is_some())
            .count();
        let legacy_expanded = legacy_session.roots[0]
            .children
            .iter()
            .filter(|c| c.is_some())
            .count();
        assert!(
            fpu_expanded > 20,
            "FPU should widen past 20 when moves lose"
        );
        assert!(
            legacy_expanded <= 13,
            "Legacy widening is hard-capped at 32 visits"
        );
    }

    #[test]
    fn moves_left_utility_prefers_shorter_wins_and_longer_losses() {
        let p = crate::presets::classic();
        let mut parent = Node::empty(p.clone());
        let child = |w: f64, m: f64| {
            let mut c = Node::empty(p.clone());
            c.n = 10;
            c.w = 10. * w;
            c.msum = 10. * m;
            c
        };
        parent.n = 20;
        parent.msum = 20. * 41.;
        let config = Config {
            moves_left_slope: 0.002,
            moves_left_max: 0.05,
            moves_left_threshold: 0.75,
            ..Default::default()
        };
        // Child values are from the child's mover: -0.9 means winning for us.
        let short_win = child(-0.9, 10.);
        let long_win = child(-0.9, 70.);
        assert!(moves_left_bonus(&config, &parent, &short_win) > 0.);
        assert!(moves_left_bonus(&config, &parent, &long_win) < 0.);
        // 30 plies longer than average: 0.002 x 30 = 0.06, clamped to the 0.05 bound.
        assert_eq!(moves_left_bonus(&config, &parent, &long_win), -0.05);
        assert_eq!(moves_left_bonus(&config, &parent, &short_win), 0.05);
        let short_loss = child(0.9, 10.);
        let long_loss = child(0.9, 70.);
        assert!(
            moves_left_bonus(&config, &parent, &long_loss)
                > moves_left_bonus(&config, &parent, &short_loss)
        );
        let unclear = child(-0.2, 10.);
        assert_eq!(moves_left_bonus(&config, &parent, &unclear), 0.);
        parent.msum = 0.;
        assert_eq!(
            moves_left_bonus(&Config::default(), &parent, &short_win),
            0.
        );
    }

    fn gumbel_config(considered: usize) -> Config {
        Config {
            gumbel: true,
            gumbel_considered: considered,
            ..Default::default()
        }
    }
    /// Moves of the classical root (179 relative actions on the open board).
    fn classic_moves() -> usize {
        let mut session = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        ready(&mut session);
        session.roots[0].priors.len()
    }
    /// The classical root with `priors` and children visited `n` times at
    /// root-side utility `q`; the network value there is 0.
    fn bandit(priors: &[f64], visits: &[(usize, u64, f64)]) -> Node {
        let mut session = Session::new(vec![crate::presets::classic()], Config::default()).unwrap();
        ready(&mut session);
        let mut root = *std::mem::replace(
            &mut session.roots[0],
            Box::new(Node::empty(crate::presets::classic())),
        );
        root.priors = Arc::new(priors.to_vec());
        root.order = Arc::new(order(priors));
        for &(j, n, q) in visits {
            let mut child = Node::empty(root.position.after(root.actions[j].mv));
            (child.n, child.w) = (n, -q * n as f64);
            root.insert_child(j, Box::new(child));
        }
        root
    }
    fn normalised(weights: impl Iterator<Item = f64>) -> Vec<f64> {
        let w: Vec<f64> = weights.collect();
        let total: f64 = w.iter().sum();
        w.iter().map(|x| x / total).collect()
    }
    #[test]
    fn halving_schedule_matches_mctx() {
        // Expected sequences from mctx get_sequence_of_considered_visits.
        let visits = |m, n| {
            considered_visits(m, n)
                .iter()
                .map(|&(v, _)| v)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            visits(4, 16),
            [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
        );
        assert_eq!(visits(3, 7), [0, 0, 0, 1, 1, 2, 2]);
        assert_eq!(visits(1, 5), [0, 1, 2, 3, 4]);
        assert_eq!(visits(2, 6), [0, 0, 1, 1, 2, 2]);
        assert_eq!(visits(5, 9), [0, 0, 0, 0, 0, 1, 1, 2, 2]);
        // The phase changes only where the sampled set shrinks.
        let phases: Vec<u32> = considered_visits(4, 16).iter().map(|&(_, p)| p).collect();
        assert_eq!(phases, [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]);
        assert!(considered_visits(2, 6).iter().all(|&(_, p)| p == 0));
    }
    #[test]
    fn gumbel_search_allocates_the_halving_schedule_with_any_leaves_per_wave() {
        let p = crate::presets::classic();
        for (target, expected) in [
            (
                128,
                vec![30, 30, 14, 14, 6, 6, 6, 6, 2, 2, 2, 2, 2, 2, 2, 2],
            ),
            (
                512,
                vec![120, 120, 56, 56, 24, 24, 24, 24, 8, 8, 8, 8, 8, 8, 8, 8],
            ),
        ] {
            let mut chosen = None;
            for k in [1, 4, 16] {
                let mut s = Session::new(vec![p.clone()], gumbel_config(16)).unwrap();
                ready(&mut s);
                let priors = vec![s.roots[0].priors.to_vec()];
                let noise: Vec<f64> = (0..priors[0].len())
                    .map(|i| (i as f64 * 0.37).sin())
                    .collect();
                s.begin_active_gumbel(vec![target], priors, vec![true], vec![k], vec![Some(noise)])
                    .unwrap();
                loop {
                    let w = s.advance().unwrap();
                    let done = w.done;
                    answer(&mut s, w);
                    if done {
                        break;
                    }
                }
                let root = &s.roots[0];
                assert_eq!(root.n, target);
                let mut counts: Vec<u64> = root.children.iter().flatten().map(|c| c.n).collect();
                counts.sort_unstable_by(|a, b| b.cmp(a));
                assert_eq!(counts, expected, "{target} visits, {k} leaves per wave");
                fn clean(n: &Node) -> bool {
                    n.inflight == 0
                        && n.reserved == 0
                        && n.pending.is_empty()
                        && !n.initializing
                        && n.children.iter().flatten().all(|c| clean(c))
                }
                assert!(clean(root));
                let (policy, choice, considered) = s.gumbel_result(0).unwrap();
                assert_eq!((considered, policy.len()), (16, root.actions.len()));
                assert!((policy.iter().sum::<f64>() - 1.).abs() < 1e-9);
                let choice = choice.unwrap();
                assert_eq!(root.children[choice].as_ref().unwrap().n, expected[0]);
                // Equal values: the same move whatever the batching.
                assert_eq!(*chosen.get_or_insert(choice), choice);
                assert_eq!(
                    s.eval_results().unwrap()[0].mv,
                    Some(root.actions[choice].mv)
                );
            }
        }
    }
    #[test]
    fn gumbel_root_halves_only_on_backed_up_values_and_needs_fresh_roots() {
        let p = crate::presets::classic();
        let mut plain = Session::new(vec![p.clone()], Config::default()).unwrap();
        ready(&mut plain);
        let priors = plain.roots[0].priors.to_vec();
        let k = priors.len();
        let noise = vec![Some(vec![0.; k])];
        assert!(
            plain
                .begin_active_gumbel(
                    vec![8],
                    vec![priors.clone()],
                    vec![true],
                    vec![1],
                    noise.clone()
                )
                .is_err()
        );
        let mut s = Session::new(vec![p], gumbel_config(4)).unwrap();
        ready(&mut s);
        let short = vec![Some(vec![0.; 3])];
        assert!(
            s.begin_active_gumbel(vec![8], vec![priors.clone()], vec![true], vec![1], short)
                .is_err()
        );
        // m = 4, n = 16: the set halves at simulation 8.
        let g = GumbelRoot::new((0..k).map(|i| -(i as f64)).collect(), &priors, 4, 16).unwrap();
        assert_eq!(g.considered, [0, 1, 2, 3]);
        let config = s.config;
        let root = &mut s.roots[0];
        for j in 0..4 {
            let mut child = Node::empty(root.position.after(root.actions[j].mv));
            (child.n, child.w) = (2, 0.);
            root.insert_child(j, Box::new(child));
        }
        // Move 3's second visit (winning for the root) is still in flight.
        let last = root.children[3].as_mut().unwrap();
        (last.n, last.w, last.inflight) = (1, -1., 1);
        (root.n, root.inflight) = (7, 1);
        assert_eq!(gumbel_root_pick(&config, root, &g, &priors), None);
        let last = root.children[3].as_mut().unwrap();
        (last.n, last.w, last.inflight) = (2, -2., 0);
        (root.n, root.inflight) = (8, 0);
        assert_eq!(gumbel_root_pick(&config, root, &g, &priors), Some(3));
        assert!(
            s.begin_active_gumbel(vec![16], vec![priors], vec![true], vec![1], noise)
                .is_err(),
            "a root with visits is not fresh"
        );
    }
    #[test]
    fn improved_policy_keeps_unvisited_ratios_and_tilts_towards_better_moves() {
        let config = gumbel_config(16);
        let k = classic_moves();
        let priors = normalised((1..=k).map(|i| i as f64));
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-12);
        // Nothing visited, or every value equal to the network's: the prior.
        assert!(same(
            &improved_policy(&config, &bandit(&priors, &[]), &priors),
            &priors
        ));
        let flat = bandit(&priors, &[(0, 5, 0.), (7, 3, 0.)]);
        assert!(same(&improved_policy(&config, &flat, &priors), &priors));
        let mixed = bandit(&priors, &[(0, 5, 0.5), (7, 3, -0.5), (19, 2, 0.1)]);
        let pi = improved_policy(&config, &mixed, &priors);
        assert!((pi[3] / pi[4] - priors[3] / priors[4]).abs() < 1e-9);
        assert!(pi[0] > priors[0] && pi[7] < priors[7]);
        // Every move visited with exact values: the expected value improves.
        let q: Vec<f64> = (0..k).map(|j| ((j * 7 % 11) as f64 - 5.) / 6.).collect();
        let all: Vec<_> = (0..k).map(|j| (j, 4, q[j])).collect();
        let pi = improved_policy(&config, &bandit(&priors, &all), &priors);
        let expected = |p: &[f64]| p.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>();
        assert!(expected(&pi) > expected(&priors) + 0.1);
    }
    #[test]
    fn deterministic_selection_visits_in_proportion_to_the_improved_policy() {
        let config = Config {
            gumbel_c_scale: 0.05,
            ..gumbel_config(16)
        };
        let k = classic_moves();
        let priors = normalised((1..=k).map(|i| (i % 7 + 1) as f64));
        let q: Vec<f64> = (0..k).map(|j| ((j * 5 % 9) as f64 - 4.) / 5.).collect();
        let mut node = bandit(&priors, &[]);
        let order = order(&priors);
        for _ in 0..2000 {
            let i = gumbel_interior_pick(&config, &node, &priors, &order).unwrap();
            if node.children[i].is_none() {
                node.insert_child(
                    i,
                    Box::new(Node::empty(node.position.after(node.actions[i].mv))),
                );
            }
            let child = node.children[i].as_mut().unwrap();
            child.n += 1;
            child.w -= q[i];
        }
        let pi = improved_policy(&config, &node, &priors);
        let total: u64 = node.children.iter().flatten().map(|c| c.n).sum();
        for (i, p) in pi.iter().enumerate() {
            let visits = node.children[i].as_ref().map_or(0, |c| c.n);
            assert!(
                (visits as f64 / total as f64 - p).abs() < 0.002,
                "move {i}: {visits} visits, pi' {p:.4}"
            );
        }
    }

    /// A deterministic stand-in network: priors and values from a hash of each
    /// row's position features, so different positions get different values.
    fn answer_hashed(session: &mut Session, work: Work) {
        use std::hash::{Hash, Hasher};
        if !work.needs_response {
            return;
        }
        let predictions = work
            .tensors
            .iter()
            .zip(&work.action_counts)
            .map(|(t, &n)| {
                let mut h = std::collections::hash_map::DefaultHasher::new();
                t.pieces
                    .iter()
                    .flatten()
                    .for_each(|x| x.to_bits().hash(&mut h));
                t.relations.hash(&mut h);
                t.global.iter().for_each(|x| x.to_bits().hash(&mut h));
                let base = h.finish();
                let unit = |k: u64| {
                    let x = (base ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    (x >> 11) as f64 / (1u64 << 53) as f64
                };
                let weights: Vec<f64> = (0..n).map(|j| (3. * unit(j as u64 + 3)).exp()).collect();
                let total: f64 = weights.iter().sum();
                (
                    weights.iter().map(|w| w / total).collect(),
                    unit(1) - 0.5,
                    40. * unit(2),
                    0.3 * unit(0),
                )
            })
            .collect();
        session.submit(work.ticket, predictions).unwrap();
    }
    /// Answers that depend on every number the network is given: value, plies to the end and draw on the trunk's
    /// inputs, priors also on the policy's.
    fn answer_everything(session: &mut Session, work: Work, asked: &mut (usize, usize)) {
        use std::hash::{Hash, Hasher};
        if !work.needs_response {
            return;
        }
        let predictions = work.tensors.iter().zip(&work.action_counts).map(|(t, &n)| {
            asked.0 += usize::from(n == 0);
            asked.1 += usize::from(n > 0);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            t.pieces.iter().flatten().for_each(|x| x.to_bits().hash(&mut h));
            t.relations.hash(&mut h);
            t.proximity.iter().flatten().for_each(|x| x.to_bits().hash(&mut h));
            t.global.iter().for_each(|x| x.to_bits().hash(&mut h));
            let trunk = h.finish();
            t.from_indices.hash(&mut h);
            t.actions.iter().flatten().for_each(|x| x.to_bits().hash(&mut h));
            t.destinations.hash(&mut h);
            if let Some(l) = &t.lines {
                (&l.records, &l.lift, &l.lines, &l.capture, &l.contacts, &l.half).hash(&mut h);
            }
            let policy = h.finish();
            let unit = |base: u64, k: u64| {
                let x = (base ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                ((x ^ x >> 31) >> 11) as f64 / (1u64 << 53) as f64
            };
            let weights: Vec<f64> = (0..n).map(|j| (6. * unit(policy, j as u64 + 3)).exp()).collect();
            let total: f64 = weights.iter().sum();
            (weights.iter().map(|w| w / total).collect(), unit(trunk, 1) - 0.5, 40. * unit(trunk, 2), 0.3 * unit(trunk, 0))
        });
        let predictions = predictions.collect();
        session.submit(work.ticket, predictions).unwrap();
    }
    /// Many routes into the same squares: positions with one key must look the same to the network in every number.
    #[test]
    fn positions_with_one_key_look_the_same_to_the_network() {
        use std::collections::HashMap;
        let fens = ["7k/8/8/8/8/2n5/8/K1N3N1 w - - 0 1", "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1", "4k3/3p4/8/4P3/8/8/8/4K1N1 b - - 3 9",
                    "6k1/8/8/8/8/2N1N3/8/K6r w - - 4 20", "k7/8/8/8/3Q4/8/8/K7 w - - 96 80"];
        let whole = |p: &Position, cheap: bool| {
            let e = neural::encode_policy(p, actions::ActionConfig { seed: 7, describe: false, ..Default::default() }, cheap, true, true);
            let ids: Vec<_> = e.actions.iter().map(|a| (a.id.clone(), a.mv, a.gives_check, a.capture)).collect();
            format!("{:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {ids:?}", e.status, e.tensors.pieces, e.tensors.relations, e.tensors.proximity,
                    e.tensors.global, e.tensors.from_indices, e.tensors.lines, e.mate_in_one)
        };
        let mut rng = actions::Rng(20261222);
        let (mut values, mut policies) = (HashMap::<u128, String>::new(), HashMap::<u128, String>::new());
        let (mut routes, mut history_mattered) = (0, 0);
        let mut first_policy = HashMap::<u128, String>::new();
        for (g, fen) in fens.iter().enumerate() {
            let start = Position::from_fen(fen, false).unwrap();
            for _ in 0..700 {
                let mut p = start.clone();
                for _ in 0..7 {
                    // Short steps only, with a taste for going back: few squares, many routes.
                    let near = |m: &Move| (m.to.x - 4).abs() <= 5 && (m.to.y - 4).abs() <= 5;
                    let moves: Vec<Move> = actions::generate(&p, Default::default()).actions.iter().map(|a| a.mv).filter(near).collect();
                    let back: Vec<Move> = moves.iter().copied().filter(|m| p.history_squares.contains(&m.to)).collect();
                    let from = if !back.is_empty() && rng.unit() < 0.4 { &back } else { &moves };
                    if from.is_empty() || actions::status(&p).state != "playing" { break; }
                    p = p.after(from[(rng.next_u64() % (from.len().min(12)) as u64) as usize]);
                    let mut keys = Keys::new(&p);
                    // One game's answers are never another's.
                    (keys.value, keys.policy) = (keys.value ^ g as u128, keys.policy ^ g as u128);
                    let (value, policy) = (whole(&p, true), whole(&p, false));
                    if let Some(old) = values.get(&keys.value) {
                        routes += 1;
                        assert!(*old == value, "one value key, two inputs: {p:?}");
                    }
                    if let Some(old) = policies.get(&keys.policy) {
                        assert!(*old == policy, "one policy key, two inputs: {p:?}");
                    }
                    history_mattered += usize::from(first_policy.entry(keys.value).or_insert_with(|| policy.clone()) != &policy);
                    values.insert(keys.value, value);
                    policies.insert(keys.policy, policy);
                }
            }
        }
        println!("positions {} reached again {routes} times; moves depended on the route {history_mattered} times", values.len());
        assert!(routes > 1000 && history_mattered > 10);
    }
    #[test]
    fn kept_answers_change_nothing_but_the_number_of_requests() {
        fn walk(node: &Node, out: &mut Vec<u64>) {
            let key = Keys::new(&node.position).policy;
            out.extend([key as u64, (key >> 64) as u64, node.n, node.w.to_bits(), node.dsum.to_bits(), node.msum.to_bits(),
                        node.estimate.to_bits(), node.moves_left.to_bits(), node.draw.to_bits(), node.action_digest,
                        u64::from(node.initialized), u64::from(node.twofold), u64::from(node.cycle), node.mate.map_or(0, |m| m as u64 + 1),
                        node.inflight, node.reserved, node.pending.len() as u64]);
            out.extend(node.priors.iter().map(|p| p.to_bits()));
            out.extend(node.order.iter().map(|&i| i as u64));
            assert_eq!(node.actions.len(), node.priors.len());
            for (i, c) in node.children.iter().enumerate().filter_map(|(i, c)| c.as_ref().map(|c| (i, c))) {
                out.push(i as u64);
                walk(c, out);
            }
        }
        let fens = ["8/8/3k4/8/1n6/8/2R1K3/8 w - - 0 1", "6k1/5ppp/8/8/8/8/5PPP/R3K2R w KQ - 0 1",
                    "r3k3/pp3ppp/2n5/3pP3/8/2N2N2/PP3PPP/R3K2R w KQq d6 0 9", "7k/8/5K2/6Q1/8/8/8/8 w - - 90 80"];
        let mut starts = vec![crate::presets::classic()];
        starts.extend(fens.iter().map(|f| Position::from_fen(f, false).unwrap()));
        let games = starts.len();
        let play = |keep_answers: bool, line_policy: bool, threads: usize| {
            let config = Config { draw_score: -0.1, twofold_draw: true, verify_mate: true, line_policy, keep_answers, moves_left_slope: 0.002,
                                  gumbel_base_considered: 8, gumbel_piece_extra: 1, ..gumbel_config(16) };
            let mut s = Session::new_with_threads(starts.clone(), config, threads).unwrap();
            let (mut trees, mut asked, mut last) = (vec![], (0, 0), vec![None::<Move>; 2 * games]);
            for ply in 0..9 {
                let w = s.prepare().unwrap();
                answer_everything(&mut s, w, &mut asked);
                let priors: Vec<Vec<f64>> = s.roots.iter().map(|r| r.priors.to_vec()).collect();
                let playing: Vec<bool> = s.roots.iter().map(|r| r.terminal().is_none()).collect();
                let noise = priors.iter().map(|p| Some((0..p.len()).map(|i| ((i + ply) as f64 * 0.37).sin()).collect())).collect();
                s.begin_active_gumbel(vec![200; games], priors, playing.clone(), vec![4; games], noise).unwrap();
                loop {
                    let w = s.advance().unwrap();
                    let done = w.done;
                    answer_everything(&mut s, w, &mut asked);
                    if done { break; }
                }
                let mut tree = vec![];
                s.roots.iter().for_each(|r| walk(r, &mut tree));
                trees.push(tree);
                // Every other pair of plies takes the last move back where that is legal, so that positions repeat.
                let moves = (0..games).map(|g| playing[g].then(|| {
                    let root = &s.roots[g];
                    let back = last[2 * g + ply % 2].map(|m: Move| Move::new(m.to, m.from))
                        .filter(|&m| ply % 4 >= 2 && root.position.at(m.from).is_some_and(|p| p.color == root.position.turn) && root.position.legal(m));
                    let mv = back.unwrap_or_else(|| root.actions[s.gumbel_result(g).unwrap().1.unwrap()].mv);
                    last[2 * g + ply % 2] = Some(mv);
                    PlayedMove { before: root.position.clone(), mv, after: root.position.after(mv) }
                })).collect();
                s.accept_moves(moves, false).unwrap();
            }
            (trees, asked, s.answers_reused())
        };
        for line_policy in [true, false] {
            let (plain, all, none) = play(false, line_policy, 1);
            let (kept, fewer, reused) = play(true, line_policy, 3);
            assert_eq!(none, (0, 0));
            for (ply, (a, b)) in plain.iter().zip(&kept).enumerate() {
                assert!(a == b, "different trees at ply {ply}");
            }
            println!("requests (first visits, second visits): {all:?} -> {fewer:?}, reused {reused:?}");
            assert!(fewer.0 < all.0 && fewer.1 < all.1);
        }
    }
    #[test]
    fn gumbel_subtrees_are_identical_for_any_leaves_per_wave() {
        // One leaf in flight per sampled move: each subtree grows exactly as in the
        // one-leaf search, so trees, targets and the move match bit for bit.
        type Stats4 = (u64, u64, u64, u64);
        // Per-root-move subtree statistics, the improved policy and the move.
        type Outcome = (Vec<Vec<Stats4>>, Vec<f64>, Option<usize>);
        fn walk(node: &Node, out: &mut Vec<Stats4>) {
            assert_eq!(
                node.expanded,
                node.children
                    .iter()
                    .enumerate()
                    .filter_map(|(i, c)| c.as_ref().map(|_| i))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                node.expanded_order,
                node.order
                    .iter()
                    .copied()
                    .filter(|&i| node.children[i].is_some())
                    .collect::<Vec<_>>()
            );
            out.push((
                node.n,
                node.w.to_bits(),
                node.dsum.to_bits(),
                node.msum.to_bits(),
            ));
            for child in &node.children {
                match child {
                    Some(c) => walk(c, out),
                    None => out.push((u64::MAX, 0, 0, 0)),
                }
            }
        }
        let config = Config {
            draw_score: -0.1,
            twofold_draw: true,
            ..gumbel_config(16)
        };
        for target in [128, 512, 1000] {
            let mut reference: Option<Outcome> = None;
            for k in [1, 4, 16] {
                let mut s = Session::new(vec![crate::presets::classic()], config).unwrap();
                let w = s.prepare().unwrap();
                answer_hashed(&mut s, w);
                let priors = vec![s.roots[0].priors.to_vec()];
                let noise: Vec<f64> = (0..priors[0].len())
                    .map(|i| (i as f64 * 0.37).sin())
                    .collect();
                s.begin_active_gumbel(vec![target], priors, vec![true], vec![k], vec![Some(noise)])
                    .unwrap();
                let mut waves = 0;
                loop {
                    let w = s.advance().unwrap();
                    let done = w.done;
                    waves += u32::from(w.needs_response);
                    answer_hashed(&mut s, w);
                    if done {
                        break;
                    }
                }
                let root = &s.roots[0];
                assert_eq!(root.n, target);
                let subtrees = root
                    .children
                    .iter()
                    .map(|c| {
                        let mut out = vec![];
                        if let Some(c) = c {
                            walk(c, &mut out);
                        }
                        out
                    })
                    .collect();
                let (policy, choice, _) = s.gumbel_result(0).unwrap();
                match &reference {
                    None => reference = Some((subtrees, policy, choice)),
                    Some((t, p, c)) => {
                        assert!(
                            *t == subtrees,
                            "{target} visits, {k} leaves: subtrees differ"
                        );
                        assert_eq!((p, c), (&policy, &choice), "{target} visits, {k} leaves");
                        assert!(
                            waves < target as u32 / 2,
                            "{k} leaves took {waves} waves for {target}"
                        );
                    }
                }
            }
        }
    }
}
