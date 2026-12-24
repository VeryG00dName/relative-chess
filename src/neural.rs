//! Relative tensors for the separate CUDA transformer/self-play runner.
//! Dense attention receives piece tokens and clipped relative position features.
//! This is not a graph network or a claim of complete history encoding.
use crate::{actions, chess::*, features};
use serde::{Deserialize, Serialize};

// v4 adds floating-point non-slider proximity and signed action progress.
pub const SCHEMA: u8 = 5;
pub const RADIUS: i128 = 8;
pub const PIECE_DIM: usize = 18;
pub const RELATIVE_DIM: usize = 20;
pub const GLOBAL_DIM: usize = features::STATE_DIM + 4;

/// Contiguous rows, serialized as the same nested arrays as the tensor API.
/// Feature extraction and Python transport need no per-row heap allocations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rows<T> {
    data: Vec<T>,
    width: usize,
}
impl<T> Rows<T> {
    pub fn new(width: usize, data: Vec<T>) -> Self {
        assert!(width > 0 && data.len().is_multiple_of(width));
        Self { data, width }
    }
    pub fn len(&self) -> usize {
        self.data.len() / self.width
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    pub fn iter(&self) -> std::slice::Chunks<'_, T> {
        self.data.chunks(self.width)
    }
    pub fn into_flat(self) -> Vec<T> {
        self.data
    }
}
impl<T> std::ops::Index<usize> for Rows<T> {
    type Output = [T];
    fn index(&self, i: usize) -> &[T] {
        &self.data[i * self.width..(i + 1) * self.width]
    }
}
impl<T: Serialize> Serialize for Rows<T> {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(self.iter())
    }
}
impl<T: std::hash::Hash> std::hash::Hash for Rows<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.len().hash(h);
        for row in self.iter() {
            row.hash(h);
        }
    }
}

#[derive(Deserialize)]
pub struct Input {
    pub position: Position,
    #[serde(default)]
    pub mv: Option<Move>,
    #[serde(default)]
    pub value_only: bool,
    #[serde(default)]
    pub verify_mate: bool,
}

#[derive(Serialize)]
pub struct Tensors {
    pub schema: u8,
    pub pieces: Vec<[f32; PIECE_DIM]>,
    pub relations: Rows<[i8; RELATIVE_DIM]>,
    pub proximity: Rows<f32>,
    pub global: Vec<f32>,
    pub actions: Rows<f32>,
    pub from_indices: Vec<usize>,
    pub destinations: Rows<[i8; RELATIVE_DIM]>,
    pub destination_approach: Rows<[f32; 2]>,
    /// Line policy inputs; `actions` and the (action, piece) relations are then left empty.
    #[serde(skip)]
    pub lines: Option<Box<crate::line_policy::Lines>>,
}

#[derive(Serialize)]
pub struct Encoded {
    pub value_only: bool,
    pub mate_in_one: Option<usize>,
    pub mate_checks: usize,
    pub mate_check_ms: f64,
    pub position: Position,
    pub status: Status,
    pub actions: Vec<actions::Action>,
    pub tensors: Tensors,
    pub generation: actions::GenerationStats,
}

/// The 20 relation features: 16 from coordinate differences and direct attacks,
/// then 4 x-ray bits (`xray`, packed as in features::attack_scan: a x-rays b through
/// one blocker of a's own/the other side, b x-rays a through one of b's own/the other
/// side). Generic over i64 (exact when both squares are below 2^60, see
/// actions::small) and i128.
macro_rules! relation_features {
    ($t:ty, $a:expr, $b:expr, $forward:expr, $attacks:expr, $attacked:expr, $xray:expr) => {{
        let dx = $b.x as $t - $a.x as $t;
        let dy = ($b.y as $t - $a.y as $t) * $forward as $t;
        let r = RADIUS as $t;
        let clipped = |v: $t| v.clamp(-r, r) as i8;
        [
            dx.signum() as i8,
            dy.signum() as i8,
            (dx - dy).signum() as i8,
            (dx + dy).signum() as i8,
            i8::from(dx == 0),
            i8::from(dy == 0),
            i8::from(dx.abs() == dy.abs()),
            i8::from((dx + dy).rem_euclid(2) == 0),
            clipped(dx),
            clipped(dy),
            i8::from(dx.abs().max(dy.abs()) <= r),
            dx.abs().max(dy.abs()).min(r) as i8,
            clipped(dx - dy),
            clipped(dx + dy),
            i8::from($attacks),
            i8::from($attacked),
            ($xray & 1) as i8,
            (($xray >> 1) & 1) as i8,
            (($xray >> 2) & 1) as i8,
            (($xray >> 3) & 1) as i8,
        ]
    }};
}

fn relative(a: Square, b: Square, forward: i64, attacks: bool, attacked: bool, xray: u8) -> [i8; RELATIVE_DIM] {
    if actions::small(a) && actions::small(b) {
        relation_features!(i64, a, b, forward, attacks, attacked, xray)
    } else {
        relation_features!(i128, a, b, forward, attacks, attacked, xray)
    }
}

macro_rules! movement_distance_in {
    ($t:ty, $kind:expr, $from:expr, $to:expr) => {{
        let dx = ($to.x as $t - $from.x as $t).abs();
        let dy = ($to.y as $t - $from.y as $t).abs();
        let (x, y) = (dx.max(dy), dx.min(dy));
        match $kind {
            Kind::K => Some(x as i128),
            Kind::N => Some(match (x, y) {
                (1, 0) => 3,
                (2, 2) => 4,
                _ => {
                    let steps = ((x + 1) / 2).max((x + y + 2) / 3);
                    (steps + ((steps + x + y) & 1)) as i128
                }
            }),
            _ => None,
        }
    }};
}

/// Minimum empty-board moves, ignoring blockers/check. Pawns need a directed
/// definition; sliders retain their existing ray geometry. All arithmetic
/// before division stays integer, including differences across i64 extremes.
pub fn movement_distance(kind: Kind, from: Square, to: Square) -> Option<i128> {
    // Below 2^60 the same integer formula runs in i64, avoiding 128-bit division.
    if actions::small(from) && actions::small(to) {
        movement_distance_in!(i64, kind, from, to)
    } else {
        movement_distance_in!(i128, kind, from, to)
    }
}

pub fn proximity(kind: Kind, from: Square, to: Square) -> f32 {
    movement_distance(kind, from, to).map_or(0., |d| (1. / d.max(1) as f64) as f32)
}

pub fn approach(kind: Kind, from: Square, to: Square, target: Square) -> [f32; 2] {
    let Some(before) = movement_distance(kind, from, target) else { return [0.; 2] };
    let after = movement_distance(kind, to, target).unwrap();
    [(1. / after.max(1) as f64) as f32,
     ((before - after) as f64 / before.max(1) as f64) as f32]
}

pub fn encode(pos: &Position, config: actions::ActionConfig) -> Encoded {
    encode_mode(pos, config, false)
}

pub fn encode_mode(pos: &Position, config: actions::ActionConfig, value_only: bool) -> Encoded {
    encode_request(pos, config, value_only, false)
}

pub fn encode_request(
    pos: &Position,
    config: actions::ActionConfig,
    value_only: bool,
    verify_mate: bool,
) -> Encoded {
    encode_policy(pos, config, value_only, verify_mate, false)
}

/// `encode_request`, with the line policy head's inputs instead of the dense ones if `lines`.
pub fn encode_policy(
    pos: &Position,
    config: actions::ActionConfig,
    value_only: bool,
    verify_mate: bool,
    lines: bool,
) -> Encoded {
    // Generation, repetition adjudication and global features all need the same
    // position key. Attack features also provide the exact current-check flag.
    let position_key = (!value_only || !pos.history.is_empty()).then(|| pos.key());
    let (attack_map, xray_map) = features::attack_maps(pos);
    let mut set = if value_only {
        actions::ActionSet {
            actions: vec![],
            stats: actions::GenerationStats::default(),
        }
    } else {
        actions::generate_with_key(pos, config, position_key)
    };
    // A failed local probe is inconclusive; status() falls back to complete
    // legality, retaining distant-only evasions and exact draw adjudication.
    let has_legal = if value_only { actions::has_legal_move(pos) } else { !set.actions.is_empty() };
    let status = pos.status_with_context(has_legal, attack_map.in_check(pos, pos.turn), position_key);
    if status.state != "playing" {
        set.actions.clear();
    }
    encode_with_context(pos, set, status, value_only, verify_mate, (attack_map, xray_map), position_key, lines)
}

/// Encode an already generated, ordered action set without resolving it again.
/// Callers must supply the exact actions/status for this complete position.
pub fn encode_prepared(
    pos: &Position,
    set: actions::ActionSet,
    status: Status,
    value_only: bool,
    verify_mate: bool,
) -> Encoded {
    encode_with_context(pos, set, status, value_only, verify_mate,
                        features::attack_maps(pos), None, false)
}

#[allow(clippy::too_many_arguments)]
fn encode_with_context(
    pos: &Position,
    set: actions::ActionSet,
    status: Status,
    value_only: bool,
    verify_mate: bool,
    maps: (features::AttackMap, features::XrayMap),
    position_key: Option<u64>,
    lines: bool,
) -> Encoded {
    let (attack_map, xray_map) = maps;
    let mut mate_in_one = None;
    let mut mate_checks = 0;
    let started = std::time::Instant::now();
    if verify_mate && !value_only {
        for (index, action) in set
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| a.gives_check)
        {
            mate_checks += 1;
            let next = pos.after(action.mv);
            // has_legal_move never treats a failed local probe as mate: it
            // falls back to full generation, including distant-only evasions.
            if !actions::has_legal_move(&next) {
                mate_in_one = Some(index);
                break;
            }
        }
    }
    let mate_check_ms = if verify_mate && !value_only {
        started.elapsed().as_secs_f64() * 1000.
    } else {
        0.
    };
    let effective_ep = pos.effective_ep();
    let n = pos.pieces.len();
    let pieces = pos
        .pieces
        .iter()
        .enumerate()
        .map(|(index, p)| {
            let mut f = [0.; PIECE_DIM];
            f[p.kind.index()] = 1.;
            f[6] = if p.color == pos.turn { 1. } else { -1. };
            if p.kind == Kind::P {
                let distance = (pos.rules.promotion(p.color) as i128 - p.at.y as i128)
                    * p.color.forward() as i128;
                f[7] = distance.clamp(-RADIUS, RADIUS) as f32 / RADIUS as f32;
                f[8] = f32::from(p.at.y == if p.color == Color::White { 2 } else { 7 });
                f[10] = distance.clamp(-64, 64) as f32 / 64.;
                if let Some(ep_sq) = effective_ep {
                    if p.color == pos.turn && pos.legal_ep(p.at, ep_sq) {
                        f[11] = 1.;
                    } else if p.color != pos.turn
                        && Some(p.at) == ep_sq.offset(0, -pos.turn.forward())
                    {
                        f[11] = -1.;
                    }
                }
            }
            f[9] = 1.;
            let rank = if p.color == Color::White { 1 } else { 8 };
            let (k_flag, q_flag) = if p.color == Color::White {
                ('K', 'Q')
            } else {
                ('k', 'q')
            };
            if pos.castling.contains(k_flag)
                && ((p.kind == Kind::K && p.at == Square::new(5, rank))
                    || (p.kind == Kind::R && p.at == Square::new(8, rank)))
            {
                f[12] = 1.;
            }
            if pos.castling.contains(q_flag)
                && ((p.kind == Kind::K && p.at == Square::new(5, rank))
                    || (p.kind == Kind::R && p.at == Square::new(1, rank)))
            {
                f[13] = 1.;
            }
            f[14] = f32::from(attack_map.attacked(pos, index, p.color.other()));
            f[15] = f32::from(attack_map.attacked(pos, index, p.color));
            f[16] = f32::from(xray_map.pinned[index]);
            f[17] = f32::from(xray_map.skewered[index]);
            f
        })
        .collect();
    let relations = pos
        .pieces
        .iter()
        .enumerate()
        .flat_map(|(i, p)| {
            let (attack_map, xray_map) = (&attack_map, &xray_map);
            pos.pieces.iter().enumerate().map(move |(j, q)| {
                relative(
                    p.at,
                    q.at,
                    pos.turn.forward(),
                    attack_map.attacks(i, j),
                    attack_map.attacks(j, i),
                    xray_map.through(i, j) | (xray_map.through(j, i) << 2),
                )
            })
        })
        .collect();
    let mut proximity_features = Vec::with_capacity(n * n);
    for p in &pos.pieces {
        if matches!(p.kind, Kind::K | Kind::N) {
            proximity_features.extend(pos.pieces.iter().map(|q| {
                if p.id == q.id { 0. } else { proximity(p.kind, p.at, q.at) }
            }));
        } else {
            proximity_features.resize(proximity_features.len() + n, 0.);
        }
    }
    let mut global = features::state_with_attacks(pos, &attack_map);
    let position_key = if pos.history.is_empty() { 0 } else { position_key.unwrap_or_else(|| pos.key()) };
    global.push(
        pos.history
            .iter()
            .filter(|&&key| key == position_key)
            .count()
            .min(2) as f32
            / 2.,
    );
    global.push(pos.history.len().min(100) as f32 / 100.);
    global.push(f32::from(effective_ep.is_some()));
    let material: i32 = pos
        .pieces
        .iter()
        .map(|p| {
            let v = p.kind.value();
            if p.color == pos.turn { v } else { -v }
        })
        .sum();
    global.push((material as f32 / 900.).tanh());
    let from_indices: Vec<usize> = set
        .actions
        .iter()
        .map(|a| pos.pieces.iter().position(|p| p.id == a.piece_id).unwrap())
        .collect();
    // One post-move geometry and one attack scan per action feed both the action
    // features and the destination relations. Action generation still performs
    // its own legality/check probes; this eliminates duplicate feature work.
    let in_check_now = attack_map.in_check(pos, pos.turn);
    let kings = [pos.king(pos.turn.other()), pos.king(pos.turn)];
    let line_inputs = (lines && !value_only).then(|| {
        Box::new(crate::line_policy::encode(pos, &set.actions, &from_indices, in_check_now).expect("line inputs"))
    });
    let dense: &[actions::Action] = if lines { &[] } else { &set.actions };
    let mut action_features = Vec::with_capacity(dense.len() * features::ACTION_DIM);
    let mut destinations = Vec::with_capacity(dense.len() * n);
    let mut destination_approach = Vec::with_capacity(dense.len() * n);
    let mut next = Vec::with_capacity(pos.pieces.len());
    let mut attacks = Vec::with_capacity(n);
    for a in dense {
        let moving = pos.pieces.iter().find(|p| p.id == a.piece_id).unwrap();
        if matches!(moving.kind, Kind::K | Kind::N) {
            destination_approach.extend(pos.pieces.iter().map(|q| {
                if q.id == moving.id { [0.; 2] }
                else { approach(moving.kind, a.mv.from, a.mv.to, q.at) }
            }));
        } else {
            destination_approach.resize(destination_approach.len() + n, [0.; 2]);
        }
        let features =
            features::action_reusing(pos, a, in_check_now, kings, &mut next, &mut attacks);
        action_features.extend_from_slice(&features);
        // apply_unchecked keeps piece order (captures are only removed), so a
        // single forward cursor matches pieces by id; a captured piece has no
        // entry and therefore no attack in either direction.
        let mut cursor = 0;
        let row = pos.pieces.iter().map(|q| {
            let (attacks_q, attacked_by_q, xray) = if attacks.get(cursor).is_some_and(|e| e.0 == q.id) {
                cursor += 1;
                (attacks[cursor - 1].1, attacks[cursor - 1].2, attacks[cursor - 1].3)
            } else {
                (false, false, 0)
            };
            relative(a.mv.to, q.at, pos.turn.forward(), attacks_q, attacked_by_q, xray)
        });
        destinations.extend(row);
        debug_assert_eq!(cursor, attacks.len());
    }
    let tensors = Tensors {
        schema: SCHEMA,
        pieces,
        relations: Rows::new(n, relations),
        proximity: Rows::new(n, proximity_features),
        global,
        actions: Rows::new(features::ACTION_DIM, action_features),
        from_indices,
        destinations: Rows::new(n, destinations),
        destination_approach: Rows::new(n, destination_approach),
        lines: line_inputs,
    };
    Encoded {
        value_only,
        mate_in_one,
        mate_checks,
        mate_check_ms,
        position: pos.clone(),
        status,
        actions: set.actions,
        tensors,
        generation: set.stats,
    }
}

pub fn batch(items: Vec<Input>, config: actions::ActionConfig) -> Result<Vec<Encoded>, String> {
    if items.is_empty() || items.len() > 64 {
        return Err("Neural batch must contain 1..64 positions.".into());
    }
    items
        .into_iter()
        .map(|item| {
            item.position.validate()?;
            let pos = if let Some(mv) = item.mv {
                if actions::status(&item.position).state != "playing" {
                    return Err("Cannot move after a game has ended.".into());
                }
                item.position.play(mv)?
            } else {
                item.position
            };
            Ok(encode_request(
                &pos,
                config,
                item.value_only,
                item.verify_mate,
            ))
        })
        .collect()
}

/// FNV-1a (64-bit) over action ids, each followed by a newline. Replay rows
/// store this instead of tensors; re-encoding a position must reproduce it,
/// so a policy target can never be paired with a different action set.
pub fn action_digest<'a>(ids: impl IntoIterator<Item = &'a str>) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for id in ids {
        for &byte in id.as_bytes().iter().chain(b"\n") {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Encode replay positions for training: no batch-size limit, optionally in
/// parallel on the bounded native worker pool. Same encoder as search roots.
pub fn encode_rows(
    items: Vec<Input>,
    config: actions::ActionConfig,
    threads: usize,
) -> Result<Vec<Encoded>, String> {
    use rayon::prelude::*;
    let work = |item: Input| -> Result<Encoded, String> {
        item.position.validate()?;
        Ok(encode_request(
            &item.position,
            config,
            item.value_only,
            false,
        ))
    };
    match crate::batched_search::search_pool(threads)? {
        Some(pool) => pool.install(|| items.into_par_iter().map(work).collect()),
        None => items.into_iter().map(work).collect(),
    }
}
