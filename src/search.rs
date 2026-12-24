use crate::{
    actions::*,
    chess::*,
    features,
    network::{Model, softmax},
};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Searches cancelled by job id (the web UI's Stop). A search checks this
/// wherever it checks its deadline; job 0 is never cancelled.
fn cancelled_jobs() -> &'static Mutex<HashSet<u64>> {
    static JOBS: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    JOBS.get_or_init(Default::default)
}
pub fn cancel(job: u64) {
    if job != 0 {
        cancelled_jobs().lock().unwrap().insert(job);
    }
}
fn cancelled(job: u64) -> bool {
    job != 0 && cancelled_jobs().lock().unwrap().contains(&job)
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct SearchConfig {
    pub lazy_expansion: bool,
    pub simulations: usize,
    pub milliseconds: u64,
    pub cpuct: f32,
    pub widening_base: usize,
    pub widening_scale: f32,
    pub widening_exponent: f32,
    pub seed: u64,
    pub local_radius: i64,
    pub group: bool,
    pub exhaustive: bool,
    pub alpha_depth: usize,
    pub alpha_width: usize,
    pub mode: SearchMode,
    pub policy_source: PolicySource,
    pub value_source: ValueSource,
    pub cache_inference: bool,
    pub tactical_refinement: bool,
    pub sliding_refinement: bool,
    pub fast_slider_legality: bool,
    pub fast_mate_verification: bool,
    pub forcing_first: bool,
    /// Cancellation id (0: not cancellable).
    pub job: u64,
}
/// Auto uses the loaded network, falling back to the handcrafted baseline.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum PolicySource {
    #[default]
    Auto,
    Heuristic,
    Uniform,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum ValueSource {
    #[default]
    Auto,
    Heuristic,
}
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    Mcts,
    AlphaBeta,
}
impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            lazy_expansion: true,
            simulations: 400,
            milliseconds: 1000,
            cpuct: 1.5,
            widening_base: 4,
            widening_scale: 1.5,
            widening_exponent: 0.5,
            seed: 42,
            local_radius: 2,
            group: true,
            exhaustive: false,
            alpha_depth: 5,
            alpha_width: 24,
            mode: SearchMode::Mcts,
            policy_source: PolicySource::Auto,
            value_source: ValueSource::Auto,
            cache_inference: true,
            tactical_refinement: true,
            sliding_refinement: true,
            fast_slider_legality: true,
            fast_mate_verification: true,
            forcing_first: false,
            job: 0,
        }
    }
}
impl SearchConfig {
    pub fn sanitize(mut self) -> Self {
        self.simulations = self.simulations.clamp(1, 100_000);
        self.milliseconds = self.milliseconds.clamp(10, 30_000);
        self.cpuct = self.cpuct.clamp(0.1, 5.);
        self.widening_base = self.widening_base.clamp(1, 256);
        self.widening_scale = self.widening_scale.clamp(0.1, 16.);
        self.widening_exponent = self.widening_exponent.clamp(0., 1.);
        self.local_radius = self.local_radius.clamp(2, 8);
        self.alpha_depth = self.alpha_depth.clamp(1, 32);
        self.alpha_width = self.alpha_width.clamp(1, 2048);
        self
    }
    pub fn action_config(self) -> ActionConfig {
        ActionConfig {
            local_radius: self.local_radius,
            seed: self.seed,
            group: self.group,
            exhaustive: self.exhaustive,
            tactical_refinement: self.tactical_refinement,
            sliding_refinement: self.sliding_refinement,
            fast_slider_legality: self.fast_slider_legality,
            describe: true,
        }
    }
}
#[derive(Clone, Default, Debug, Serialize)]
pub struct SearchStats {
    pub action_schema: u8,
    pub policy_network_evaluations: usize,
    pub policy_cache_hits: usize,
    pub value_network_evaluations: usize,
    pub value_cache_hits: usize,
    pub full_expansions: usize,
    pub leaf_evaluations: usize,
    pub legality_ms: f64,
    pub simulations: usize,
    pub nodes: usize,
    pub generated_actions: usize,
    pub raw_representatives: usize,
    pub slider_safety_tests: usize,
    pub full_legality_tests: usize,
    pub legality_rejections: usize,
    pub mate_verifications: usize,
    pub mate_legal_witnesses: usize,
    pub mate_full_generations: usize,
    pub mate_generated_actions: usize,
    pub mate_raw_representatives: usize,
    pub mate_verification_ms: f64,
    pub root_actions: usize,
    pub root_expanded: usize,
    pub max_depth: usize,
    pub completed_depth: usize,
    pub candidate_ms: f64,
    pub ranking_ms: f64,
    pub elapsed_ms: f64,
    pub cutoffs: usize,
    pub tt_hits: usize,
    pub max_move_distance: String,
    pub root_coverage: f64,
    /// Stopped early by `cancel`; the result is then incomplete.
    pub cancelled: bool,
}
#[derive(Clone, Serialize)]
pub struct RankedAction {
    #[serde(flatten)]
    pub action: Action,
    pub visits: u32,
    pub prior: f32,
    pub value: f32,
}
#[derive(Clone, Serialize)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    pub best_action: Option<String>,
    pub value: f32,
    pub status: Status,
    pub stats: SearchStats,
    pub candidates: Vec<RankedAction>,
    pub principal_variation: Vec<Move>,
    pub evaluator: String,
    pub proof: Option<String>,
}
struct Node {
    pos: Position,
    actions: Vec<Action>,
    priors: Vec<f32>,
    children: Vec<Option<usize>>,
    visits: u32,
    sum: f32,
    terminal: Option<f32>,
    initialized: bool,
}

/// Reuse identical MLP inputs, without merging positions or search children.
/// Keys retain every input bit and live only for one immutable model/search.
#[derive(Default)]
struct InferenceCache {
    policy: HashMap<[u32; features::ACTION_DIM], f32>,
    value: HashMap<[u32; features::STATE_DIM], f32>,
}
impl InferenceCache {
    fn policy(&mut self, model: &Model, f: &[f32], enabled: bool, stats: &mut SearchStats) -> f32 {
        if !enabled {
            stats.policy_network_evaluations += 1;
            return model.policy(f);
        }
        let key = std::array::from_fn(|i| f[i].to_bits());
        if let Some(&v) = self.policy.get(&key) {
            stats.policy_cache_hits += 1;
            return v;
        }
        stats.policy_network_evaluations += 1;
        let v = model.policy(f);
        if self.policy.len() < 32_768 {
            self.policy.insert(key, v);
        }
        v
    }
    fn value(&mut self, model: &Model, f: &[f32], enabled: bool, stats: &mut SearchStats) -> f32 {
        if !enabled {
            stats.value_network_evaluations += 1;
            return model.value(f);
        }
        let key = std::array::from_fn(|i| f[i].to_bits());
        if let Some(&v) = self.value.get(&key) {
            stats.value_cache_hits += 1;
            return v;
        }
        stats.value_network_evaluations += 1;
        let v = model.value(f);
        if self.value.len() < 32_768 {
            self.value.insert(key, v);
        }
        v
    }
}

fn evaluate(
    pos: &Position,
    config: SearchConfig,
    model: Option<&Model>,
    cache: &mut InferenceCache,
    stats: &mut SearchStats,
) -> f32 {
    match (config.value_source, model) {
        (ValueSource::Auto, Some(m)) => {
            cache.value(m, &features::state(pos), config.cache_inference, stats)
        }
        _ => features::evaluate(pos),
    }
}

pub(crate) fn evaluator_label(config: SearchConfig, model: Option<&Model>) -> String {
    let policy = match (config.policy_source, model) {
        (PolicySource::Auto, Some(_)) => "MLP policy",
        (PolicySource::Uniform, _) => "uniform policy",
        _ => "handcrafted policy",
    };
    let value = match (config.value_source, model) {
        (ValueSource::Auto, Some(_)) => "MLP value",
        _ => "handcrafted value",
    };
    let mode = match config.mode {
        SearchMode::Mcts => "MCTS",
        SearchMode::AlphaBeta => "selective alpha-beta",
    };
    format!("{policy} + {value} / {mode}")
}
impl Node {
    fn new(pos: Position) -> Self {
        Self {
            pos,
            actions: vec![],
            priors: vec![],
            children: vec![],
            visits: 0,
            sum: 0.,
            terminal: None,
            initialized: false,
        }
    }
    fn mean(&self) -> f32 {
        if self.visits == 0 {
            0.
        } else {
            self.sum / self.visits as f32
        }
    }
}

fn prepare(
    pos: &Position,
    config: SearchConfig,
    model: Option<&Model>,
    cache: &mut InferenceCache,
    stats: &mut SearchStats,
) -> (Vec<Action>, Vec<f32>) {
    stats.full_expansions += 1;
    let set = generate(pos, config.action_config());
    stats.action_schema = set.stats.action_schema;
    stats.candidate_ms += set.stats.milliseconds;
    stats.generated_actions += set.actions.len();
    stats.raw_representatives += set.stats.raw_representatives;
    stats.slider_safety_tests += set.stats.slider_safety_tests;
    stats.full_legality_tests += set.stats.full_legality_tests;
    stats.legality_rejections += set.stats.legality_rejections;
    let now = Instant::now();
    let mut ranked: Vec<_> = set
        .actions
        .into_iter()
        .map(|a| {
            let logit = if config.policy_source == PolicySource::Uniform {
                0.
            } else {
                let f = features::action(pos, &a);
                match (config.policy_source, model) {
                    (PolicySource::Auto, Some(m)) => {
                        cache.policy(m, &f, config.cache_inference, stats)
                    }
                    _ => features::heuristic_policy(&f),
                }
            };
            (a, logit)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.id.cmp(&b.0.id)));
    let priors = softmax(&ranked.iter().map(|(_, s)| *s).collect::<Vec<_>>());
    if config.forcing_first && config.mode == SearchMode::Mcts && !pos.in_check(pos.turn) {
        // Reorder admission only. Preserve each action's original prior bits
        // and stable policy order inside both buckets. No actions are removed.
        let mut entries: Vec<_> = ranked.into_iter().map(|(a, _)| a).zip(priors).collect();
        entries.sort_by_key(|(a, _)| {
            !(a.capture.is_some() || a.gives_check || a.mv.promotion.is_some())
        });
        stats.ranking_ms += now.elapsed().as_secs_f64() * 1000.;
        return entries.into_iter().unzip();
    }
    stats.ranking_ms += now.elapsed().as_secs_f64() * 1000.;
    (ranked.into_iter().map(|(a, _)| a).collect(), priors)
}
fn initialize(
    node: &mut Node,
    config: SearchConfig,
    model: Option<&Model>,
    cache: &mut InferenceCache,
    stats: &mut SearchStats,
) -> f32 {
    let (actions, priors) = prepare(&node.pos, config, model, cache, stats);
    let status = node.pos.status_with_moves(!actions.is_empty());
    node.terminal = status.value(node.pos.turn);
    node.actions = actions;
    node.priors = priors;
    node.children = vec![None; node.actions.len()];
    node.initialized = true;
    node.terminal
        .unwrap_or_else(|| evaluate(&node.pos, config, model, cache, stats))
}
pub fn search(pos: &Position, config: SearchConfig, model: Option<&Model>) -> SearchResult {
    let config = config.sanitize();
    let mut result = if config.mode == SearchMode::AlphaBeta {
        alpha_beta(pos, config, model)
    } else {
        mcts(pos, config, model)
    };
    result.stats.cancelled = cancelled_jobs().lock().unwrap().remove(&config.job);
    result
}
fn mcts(pos: &Position, config: SearchConfig, model: Option<&Model>) -> SearchResult {
    let started = Instant::now();
    let deadline = started + Duration::from_millis(config.milliseconds);
    let mut stats = SearchStats::default();
    let mut cache = InferenceCache::default();
    let mut root = Node::new(pos.clone());
    let initial = initialize(&mut root, config, model, &mut cache, &mut stats);
    let root_status = pos.status_with_moves(!root.actions.is_empty());
    let mut arena = vec![root];
    let mut max_distance = 0i128;
    // A policy cutoff must never hide an immediate forced win already present
    // in the generated action set. Verify checking moves before widening.
    if root_status.state == "playing" {
        let mut winning = None;
        for (i, a) in arena[0]
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| a.gives_check)
        {
            let check_started = Instant::now();
            stats.mate_verifications += 1;
            let next = pos.after(a.mv);
            let has_reply = if config.fast_mate_verification && quick_legal_move(&next).is_some() {
                stats.mate_legal_witnesses += 1;
                true
            } else {
                let set = generate(&next, config.action_config());
                stats.mate_full_generations += 1;
                stats.mate_generated_actions += set.actions.len();
                stats.mate_raw_representatives += set.stats.raw_representatives;
                stats.candidate_ms += set.stats.milliseconds;
                stats.generated_actions += set.actions.len();
                stats.raw_representatives += set.stats.raw_representatives;
                stats.slider_safety_tests += set.stats.slider_safety_tests;
                stats.full_legality_tests += set.stats.full_legality_tests;
                stats.legality_rejections += set.stats.legality_rejections;
                !set.actions.is_empty()
            };
            stats.mate_verification_ms += check_started.elapsed().as_secs_f64() * 1000.;
            if !has_reply {
                winning = Some(i);
                break;
            }
        }
        if let Some(i) = winning {
            let best = arena[0].actions[i].clone();
            let candidates = arena[0]
                .actions
                .iter()
                .enumerate()
                .map(|(j, a)| RankedAction {
                    action: a.clone(),
                    visits: u32::from(j == i),
                    prior: arena[0].priors[j],
                    value: if j == i { 1. } else { 0. },
                })
                .collect();
            let mut candidates: Vec<RankedAction> = candidates;
            candidates.sort_by(|a, b| b.visits.cmp(&a.visits).then(b.prior.total_cmp(&a.prior)));
            stats.nodes = 1;
            stats.root_actions = arena[0].actions.len();
            stats.root_expanded = 1;
            stats.root_coverage = 1. / stats.root_actions as f64;
            stats.max_move_distance = best.mv.from.distance(best.mv.to).to_string();
            stats.elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
            return SearchResult {
                best_move: Some(best.mv),
                best_action: Some(best.id),
                value: 1.,
                status: root_status,
                stats,
                candidates,
                principal_variation: vec![best.mv],
                evaluator: evaluator_label(config, model),
                proof: Some("Verified mate in one within the generated actions".into()),
            };
        }
    }
    if arena[0].terminal.is_none() {
        for _ in 0..config.simulations {
            if (started.elapsed().as_millis() > config.milliseconds as u128
                || cancelled(config.job))
                && stats.simulations > 0
            {
                break;
            }
            let mut path = vec![0usize];
            let mut current = 0;
            let mut leaf_value;
            loop {
                if !arena[current].initialized && arena[current].terminal.is_none() {
                    initialize(&mut arena[current], config, model, &mut cache, &mut stats);
                }
                let node = &arena[current];
                if let Some(v) = node.terminal {
                    leaf_value = v;
                    break;
                }
                if path.len() > 128 {
                    leaf_value = evaluate(&node.pos, config, model, &mut cache, &mut stats);
                    break;
                }
                let width = (config.widening_base as f32
                    + config.widening_scale * (node.visits as f32).powf(config.widening_exponent))
                .floor() as usize;
                let allowed = width.max(1).min(node.actions.len());
                let sqrt = (node.visits.max(1) as f32).sqrt();
                let active_prior = node.priors[..allowed].iter().sum::<f32>().max(1e-9);
                let mut best = 0;
                let mut best_score = f32::NEG_INFINITY;
                for i in 0..allowed {
                    // Expand each newly admitted relative action once before
                    // allocating extra visits among the admitted children.
                    if node.children[i].is_none() {
                        best = i;
                        break;
                    }
                    let child = node.children[i].expect("unexpanded children were handled above");
                    let (q, n) = (-arena[child].mean(), arena[child].visits);
                    let score =
                        q + config.cpuct * (node.priors[i] / active_prior) * sqrt / (1 + n) as f32;
                    if score > best_score {
                        best_score = score;
                        best = i;
                    }
                }
                if let Some(child) = arena[current].children[best] {
                    current = child;
                    path.push(current);
                    continue;
                }
                let mv = arena[current].actions[best].mv;
                max_distance = max_distance.max(mv.from.distance(mv.to));
                let mut child = Node::new(arena[current].pos.after(mv));
                stats.leaf_evaluations += 1;
                if config.lazy_expansion {
                    let check_started = Instant::now();
                    child.terminal = child
                        .pos
                        .status_with_moves(has_legal_move(&child.pos))
                        .value(child.pos.turn);
                    stats.legality_ms += check_started.elapsed().as_secs_f64() * 1000.;
                    leaf_value = child.terminal.unwrap_or_else(|| {
                        evaluate(&child.pos, config, model, &mut cache, &mut stats)
                    });
                } else {
                    leaf_value = initialize(&mut child, config, model, &mut cache, &mut stats);
                }
                let child_id = arena.len();
                arena.push(child);
                arena[current].children[best] = Some(child_id);
                path.push(child_id);
                break;
            }
            stats.max_depth = stats.max_depth.max(path.len() - 1);
            for &i in path.iter().rev() {
                arena[i].visits += 1;
                arena[i].sum += leaf_value;
                leaf_value = -leaf_value;
            }
            stats.simulations += 1;
            if Instant::now() >= deadline || cancelled(config.job) {
                break;
            }
        }
    }
    let root = &arena[0];
    let mut candidates: Vec<_> = root
        .actions
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let (visits, value) =
                root.children[i].map_or((0, 0.), |c| (arena[c].visits, -arena[c].mean()));
            RankedAction {
                action: a.clone(),
                visits,
                prior: root.priors[i],
                value,
            }
        })
        .collect();
    candidates.sort_by(|a, b| {
        b.visits
            .cmp(&a.visits)
            .then(b.value.total_cmp(&a.value))
            .then(b.prior.total_cmp(&a.prior))
    });
    let mut pv = Vec::new();
    let mut n = 0;
    loop {
        let Some((index, child)) = arena[n]
            .children
            .iter()
            .enumerate()
            .filter_map(|(i, c)| c.map(|c| (i, c)))
            .max_by(|(ia, a), (ib, b)| {
                arena[*a]
                    .visits
                    .cmp(&arena[*b].visits)
                    .then((-arena[*a].mean()).total_cmp(&-arena[*b].mean()))
                    .then(arena[n].priors[*ia].total_cmp(&arena[n].priors[*ib]))
                    .then_with(|| ib.cmp(ia))
            })
        else {
            break;
        };
        pv.push(arena[n].actions[index].mv);
        n = child;
    }
    stats.root_actions = root.actions.len();
    stats.root_expanded = root.children.iter().filter(|c| c.is_some()).count();
    stats.root_coverage = stats.root_expanded as f64 / stats.root_actions.max(1) as f64;
    stats.nodes = arena.len();
    stats.max_move_distance = max_distance.to_string();
    stats.elapsed_ms = started.elapsed().as_secs_f64() * 1000.;
    let best = if root_status.state == "playing" {
        candidates.first()
    } else {
        None
    };
    SearchResult {
        best_move: best.map(|a| a.action.mv),
        best_action: best.map(|a| a.action.id.clone()),
        value: root.terminal.unwrap_or(if root.visits > 0 {
            root.mean()
        } else {
            initial
        }),
        status: root_status,
        stats,
        candidates,
        principal_variation: pv,
        evaluator: evaluator_label(config, model),
        proof: None,
    }
}

#[derive(Clone, Copy)]
struct Entry {
    depth: usize,
    value: f32,
    flag: u8,
    best: Option<Move>,
}
struct Alpha<'a> {
    config: SearchConfig,
    model: Option<&'a Model>,
    cache: InferenceCache,
    deadline: Instant,
    stats: SearchStats,
    table: HashMap<(u64, u16, u64), Entry>,
    stopped: bool,
    max_distance: i128,
    root_visits: HashMap<Move, u32>,
    root_values: HashMap<Move, f32>,
}
impl Alpha<'_> {
    fn value(&mut self, pos: &Position) -> f32 {
        evaluate(
            pos,
            self.config,
            self.model,
            &mut self.cache,
            &mut self.stats,
        )
    }
    fn negamax(
        &mut self,
        pos: &Position,
        depth: usize,
        mut alpha: f32,
        beta: f32,
        ply: usize,
    ) -> (f32, Vec<Move>) {
        self.stats.nodes += 1;
        self.stats.max_depth = self.stats.max_depth.max(ply);
        if self.stats.nodes >= self.config.simulations
            || Instant::now() >= self.deadline
            || cancelled(self.config.job)
        {
            self.stopped = true;
            return (self.value(pos), vec![]);
        }
        if depth == 0 {
            let check_started = Instant::now();
            let status = pos.status_with_moves(has_legal_move(pos));
            self.stats.legality_ms += check_started.elapsed().as_secs_f64() * 1000.;
            self.stats.leaf_evaluations += 1;
            return (
                status.value(pos.turn).unwrap_or_else(|| self.value(pos)),
                vec![],
            );
        }
        // Repetition history is part of this key. A board-only TT can otherwise
        // transfer a draw score into a different repetition context.
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        pos.history.hash(&mut h);
        let key = (pos.key(), pos.halfmove, h.finish());
        let original_alpha = alpha;
        let cached = self.table.get(&key).copied();
        if let Some(e) = cached
            && e.depth >= depth
        {
            self.stats.tt_hits += 1;
            if e.flag == 0 || e.flag == 1 && e.value >= beta || e.flag == 2 && e.value <= alpha {
                return (e.value, e.best.into_iter().collect());
            }
        }
        let (actions, _) = prepare(
            pos,
            self.config,
            self.model,
            &mut self.cache,
            &mut self.stats,
        );
        let status = pos.status_with_moves(!actions.is_empty());
        if let Some(v) = status.value(pos.turn) {
            return (v, vec![]);
        }
        let mut actions = actions;
        if let Some(m) = cached.and_then(|e| e.best)
            && let Some(index) = actions.iter().position(|a| a.mv == m)
        {
            actions.swap(0, index);
        }
        let in_check = pos.in_check(pos.turn);
        let mut best: f32 = -2.;
        let mut best_move = None;
        let mut pv = vec![];
        for (i, a) in actions.iter().enumerate() {
            // A practical beam over relative actions; forcing moves and all
            // evasions survive the width budget. This is intentionally selective.
            if i >= self.config.alpha_width
                && !in_check
                && a.capture.is_none()
                && !a.gives_check
                && a.mv.promotion.is_none()
            {
                continue;
            }
            self.max_distance = self.max_distance.max(a.mv.from.distance(a.mv.to));
            let (value, child_pv) =
                self.negamax(&pos.after(a.mv), depth - 1, -beta, -alpha, ply + 1);
            let value = -value;
            if self.stopped {
                return (best.max(value), pv);
            }
            if ply == 0 {
                *self.root_visits.entry(a.mv).or_default() += 1;
                self.root_values.insert(a.mv, value);
            }
            if value > best {
                best = value;
                best_move = Some(a.mv);
                pv = vec![a.mv];
                pv.extend(child_pv);
            }
            alpha = alpha.max(value);
            if alpha >= beta {
                self.stats.cutoffs += 1;
                break;
            }
        }
        let flag = if best <= original_alpha {
            2
        } else if best >= beta {
            1
        } else {
            0
        };
        if cached.is_none_or(|e| depth > e.depth || depth == e.depth && (flag == 0 || e.flag != 0))
        {
            self.table.insert(
                key,
                Entry {
                    depth,
                    value: best,
                    flag,
                    best: best_move,
                },
            );
        }
        (best, pv)
    }
}
fn alpha_beta(pos: &Position, config: SearchConfig, model: Option<&Model>) -> SearchResult {
    let now = Instant::now();
    let mut a = Alpha {
        config,
        model,
        cache: InferenceCache::default(),
        deadline: now + Duration::from_millis(config.milliseconds),
        stats: SearchStats::default(),
        table: HashMap::new(),
        stopped: false,
        max_distance: 0,
        root_visits: HashMap::new(),
        root_values: HashMap::new(),
    };
    let (actions, priors) = prepare(pos, config, model, &mut a.cache, &mut a.stats);
    let status = pos.status_with_moves(!actions.is_empty());
    let mut value = status.value(pos.turn).unwrap_or_else(|| a.value(pos));
    let mut pv = vec![];
    if status.state == "playing" {
        for depth in 1..=config.alpha_depth {
            let completed_visits = a.root_visits.clone();
            let completed_values = a.root_values.clone();
            let (v, path) = a.negamax(pos, depth, -2., 2., 0);
            if a.stopped {
                // An incomplete iteration must not leak partial child scores
                // into the candidates used as policy/value training targets.
                a.root_visits = completed_visits;
                a.root_values = completed_values;
                break;
            }
            value = v;
            pv = path;
            a.stats.completed_depth = depth;
            if value.abs() >= 0.999 {
                break;
            }
        }
    }
    let best = if status.state == "playing" {
        pv.first()
            .copied()
            .or_else(|| actions.first().map(|a| a.mv))
    } else {
        None
    };
    let best_id = best.and_then(|m| actions.iter().find(|a| a.mv == m).map(|a| a.id.clone()));
    let mut candidates: Vec<_> = actions
        .into_iter()
        .zip(priors)
        .map(|(action, prior)| RankedAction {
            visits: a.root_visits.get(&action.mv).copied().unwrap_or(0),
            value: a.root_values.get(&action.mv).copied().unwrap_or(0.),
            action,
            prior,
        })
        .collect();
    candidates.sort_by(|a, b| {
        (Some(b.action.mv) == best)
            .cmp(&(Some(a.action.mv) == best))
            .then(b.visits.cmp(&a.visits))
            .then(b.prior.total_cmp(&a.prior))
    });
    a.stats.root_actions = candidates.len();
    a.stats.root_expanded = a.root_visits.len();
    a.stats.root_coverage = a.stats.root_expanded as f64 / a.stats.root_actions.max(1) as f64;
    a.stats.elapsed_ms = now.elapsed().as_secs_f64() * 1000.;
    a.stats.max_move_distance = a.max_distance.to_string();
    SearchResult {
        best_move: best,
        best_action: best_id,
        value,
        status,
        stats: a.stats,
        candidates,
        principal_variation: pv,
        evaluator: evaluator_label(config, model),
        proof: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcts_continuation_follows_chosen_move_and_is_legal() {
        let position = crate::presets::classic();
        for seed in [0, 1, 9] {
            let result = search(
                &position,
                SearchConfig {
                    simulations: 64,
                    milliseconds: 10_000,
                    seed,
                    ..SearchConfig::default()
                },
                None,
            );
            assert_eq!(
                result.principal_variation.first().copied(),
                result.best_move
            );
            let mut current = position.clone();
            for mv in result.principal_variation {
                current = current
                    .play(mv)
                    .expect("searched continuation must remain legal");
            }
        }
    }

    #[test]
    fn cancelled_job_stops_early_and_reports_it() {
        let pos = crate::presets::all()
            .into_iter()
            .find(|p| p.id == "classical")
            .unwrap()
            .position;
        for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
            let job = 4_000_000_000 + mode as u64;
            let config = SearchConfig {
                mode,
                simulations: 100_000,
                milliseconds: 30_000,
                job,
                ..SearchConfig::default()
            };
            cancel(job);
            let started = Instant::now();
            let result = search(&pos, config, None);
            assert!(result.stats.cancelled, "{mode:?}");
            assert!(started.elapsed() < Duration::from_secs(5), "{mode:?}");
            assert!(!cancelled(job), "a finished job leaves no entry");
            let plain = search(
                &pos,
                SearchConfig {
                    simulations: 8,
                    ..config
                },
                None,
            );
            assert!(!plain.stats.cancelled && plain.stats.simulations + plain.stats.nodes > 0);
        }
    }

    fn alpha(simulations: usize) -> Alpha<'static> {
        Alpha {
            config: SearchConfig {
                simulations,
                alpha_width: 1,
                ..SearchConfig::default()
            },
            model: None,
            cache: InferenceCache::default(),
            deadline: Instant::now() + Duration::from_secs(60),
            stats: SearchStats::default(),
            table: HashMap::new(),
            stopped: false,
            max_distance: 0,
            root_visits: HashMap::new(),
            root_values: HashMap::new(),
        }
    }

    #[test]
    fn interrupted_child_never_becomes_a_root_target() {
        let mut a = alpha(2);
        a.negamax(&crate::presets::classic(), 1, -2., 2., 0);
        assert!(a.stopped);
        assert!(a.root_values.is_empty() && a.root_visits.is_empty());
    }

    #[test]
    fn incomplete_iteration_keeps_only_completed_root_statistics() {
        let p = crate::presets::classic();
        let first = alpha_beta(
            &p,
            SearchConfig {
                simulations: 10_000,
                milliseconds: 60_000,
                alpha_depth: 1,
                alpha_width: 1,
                ..SearchConfig::default()
            },
            None,
        );
        let interrupted = alpha_beta(
            &p,
            SearchConfig {
                simulations: first.stats.nodes + 3,
                milliseconds: 60_000,
                alpha_depth: 4,
                alpha_width: 1,
                ..SearchConfig::default()
            },
            None,
        );
        assert_eq!(interrupted.stats.completed_depth, 1);
        assert_eq!(first.best_move, interrupted.best_move);
        let targets = |r: &SearchResult| {
            r.candidates
                .iter()
                .map(|a| (a.action.mv, a.visits, a.value))
                .collect::<Vec<_>>()
        };
        assert_eq!(targets(&first), targets(&interrupted));
    }

    #[test]
    fn a_shallow_search_preserves_a_deeper_noncutting_tt_bound() {
        use std::hash::{Hash, Hasher};
        let p = crate::presets::classic();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        p.history.hash(&mut h);
        let key = (p.key(), p.halfmove, h.finish());
        let mut a = alpha(10000);
        a.table.insert(
            key,
            Entry {
                depth: 5,
                value: -1.5,
                flag: 1,
                best: None,
            },
        );
        a.negamax(&p, 1, -2., 2., 0);
        assert!(!a.stopped);
        assert_eq!(a.table[&key].depth, 5);
        assert_eq!(a.table[&key].value, -1.5);
    }
}
