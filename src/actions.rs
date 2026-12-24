//! Relative actions partition each legal sliding ray at changes in alignment,
//! ordering, parity, and exact local offsets. Search sees classes, not all squares.
//! Equality is exact for the partition signature at `local_radius`. The neural
//! encoder can use finer offsets on the sampled representative; neither all
//! neural tensors nor future continuations are constant within a class.
use crate::chess::*;
use crate::fast_hash::FastMap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::time::Instant;

pub const RESOLVER_VERSION: &str = "region-reservoir-v3-history";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionConfig {
    /// Radius for exact offsets in the partition signature (clamped to 2..=8).
    /// This is independent of neural::RADIUS; increasing it changes action classes.
    pub local_radius: i64,
    pub seed: u64,
    pub group: bool,
    pub exhaustive: bool,
    pub tactical_refinement: bool,
    pub sliding_refinement: bool,
    pub fast_slider_legality: bool,
    /// Human-readable labels/meanings, region lists and kept signatures. Search
    /// and training set this false: those fields are only for the UI/API, and
    /// they made each stored action ~1.2 KB instead of a few dozen bytes.
    pub describe: bool,
}
impl Default for ActionConfig {
    fn default() -> Self {
        Self {
            local_radius: 2,
            seed: 42,
            group: true,
            exhaustive: false,
            tactical_refinement: true,
            sliding_refinement: true,
            fast_slider_legality: true,
            describe: true,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Region {
    pub direction: [i64; 2],
    pub first_step: String,
    pub last_step: String,
    pub step_parity: u8,
}
#[derive(Clone, Debug, Serialize)]
pub struct Action {
    pub id: String,
    pub piece_id: u32,
    pub mv: Move,
    pub label: String,
    pub meaning: String,
    pub capture: Option<Kind>,
    pub gives_check: bool,
    pub regions: Vec<Region>,
    pub represented_squares: String,
    #[serde(skip)]
    pub signature: Vec<i8>,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct GenerationStats {
    pub action_schema: u8,
    pub raw_representatives: usize,
    pub relative_actions: usize,
    pub legal_actions: usize,
    pub slider_safety_tests: usize,
    pub full_legality_tests: usize,
    pub legality_rejections: usize,
    pub represented_squares: String,
    pub milliseconds: f64,
}
#[derive(Clone, Debug, Serialize)]
pub struct ActionSet {
    pub actions: Vec<Action>,
    pub stats: GenerationStats,
}

/// Constraints on nonking moves from checks and absolute pins. The ray
/// generator separately guarantees slider geometry, bounds and clear paths.
/// Kings, pawns (including en passant) and knights retain the full rule check.
struct SliderSafety {
    king: Option<Square>,
    checks: Vec<SafetyConstraint>,
    pins: FastMap<u32, Vec<SafetyConstraint>>,
}
#[derive(Clone, Copy)]
enum SafetyConstraint {
    Capture(Square),
    Ray { dx: i64, dy: i64, distance: i128 },
}
fn step_on_ray(from: Square, to: Square, dx: i64, dy: i64) -> Option<i128> {
    let rx = to.x as i128 - from.x as i128;
    let ry = to.y as i128 - from.y as i128;
    let t = if dx != 0 {
        rx * dx as i128
    } else {
        ry * dy as i128
    };
    (t > 0 && rx == t * dx as i128 && ry == t * dy as i128).then_some(t)
}
impl SliderSafety {
    fn new(pos: &Position, lines: &Lines) -> Self {
        let mut result = Self {
            king: pos.king(pos.turn),
            checks: vec![],
            pins: FastMap::default(),
        };
        let Some(king) = result.king else {
            return result;
        };
        for &enemy in pos.pieces.iter().filter(|p| p.color != pos.turn) {
            if enemy.kind.directions().is_empty() {
                if pos.attacks(enemy, king) {
                    result.checks.push(SafetyConstraint::Capture(enemy.at));
                }
                continue;
            }
            let rx = enemy.at.x as i128 - king.x as i128;
            let ry = enemy.at.y as i128 - king.y as i128;
            let dx = rx.signum() as i64;
            let dy = ry.signum() as i64;
            // Use unit directions rather than cross products: differences of
            // i64 extremes fit i128, but their products need not.
            if !enemy.kind.directions().contains(&(dx, dy))
                || step_on_ray(king, enemy.at, dx, dy).is_none()
            {
                continue;
            }
            let distance = king.distance(enemy.at);
            let Some((near, first)) = lines.blocker(king, dx, dy) else {
                continue;
            };
            let first = if first.id == enemy.id {
                None
            } else {
                if near >= distance
                    || !lines
                        .blocker(first.at, dx, dy)
                        .is_some_and(|(_, p)| p.id == enemy.id)
                {
                    continue;
                }
                Some(first)
            };
            let constraint = SafetyConstraint::Ray { dx, dy, distance };
            match first {
                None => result.checks.push(constraint),
                Some(p) if p.color == pos.turn => {
                    result.pins.entry(p.id).or_default().push(constraint)
                }
                _ => {}
            }
        }
        result
    }
    fn allows(&self, id: u32, to: Square) -> bool {
        self.checks
            .iter()
            .chain(self.pins.get(&id).into_iter().flatten())
            .all(|constraint| match *constraint {
                SafetyConstraint::Capture(at) => to == at,
                SafetyConstraint::Ray { dx, dy, distance } => self.king.is_some_and(|king| {
                    step_on_ray(king, to, dx, dy).is_some_and(|d| d <= distance)
                }),
            })
    }
}

/// Where a slider ray can satisfy the first check constraint.
enum CheckStep {
    /// Not in check: the whole partition applies.
    Unconstrained,
    /// The ray runs along the check line: no single step is singled out.
    Collinear,
    /// In check: at most this one step (if any) of the ray can be legal.
    At(Option<i128>),
}
impl SliderSafety {
    /// Every legal nonking move in check satisfies the first check constraint: it
    /// captures that checker, or lands on the king-checker segment. A ray meets the
    /// segment's line at most once unless it runs along it; from + t*(dx, dy) =
    /// king + s*(cx, cy) is solved exactly (the determinant is +-1 or +-2).
    fn check_step(&self, from: Square, dx: i64, dy: i64) -> CheckStep {
        let Some(&first) = self.checks.first() else {
            return CheckStep::Unconstrained;
        };
        match first {
            SafetyConstraint::Capture(at) => CheckStep::At(step_on_ray(from, at, dx, dy)),
            SafetyConstraint::Ray {
                dx: cx,
                dy: cy,
                distance,
            } => {
                let Some(king) = self.king else {
                    return CheckStep::Collinear;
                };
                let det = cx as i128 * dy as i128 - cy as i128 * dx as i128;
                if det == 0 {
                    return CheckStep::Collinear;
                }
                let rx = king.x as i128 - from.x as i128;
                let ry = king.y as i128 - from.y as i128;
                let (t, s) = (cx as i128 * ry - cy as i128 * rx, dx as i128 * ry - dy as i128 * rx);
                if t % det != 0 || s % det != 0 {
                    return CheckStep::At(None);
                }
                let (t, s) = (t / det, s / det);
                CheckStep::At((t >= 1 && (1..=distance).contains(&s)).then_some(t))
            }
        }
    }
}

pub struct Rng(pub u64);
impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }
}
pub fn signature(pos: &Position, mover: Piece, dest: Square, radius: i64) -> Vec<i8> {
    signature_with_config(
        pos,
        mover,
        dest,
        ActionConfig {
            local_radius: radius,
            ..ActionConfig::default()
        },
    )
}
pub fn signature_with_config(
    pos: &Position,
    mover: Piece,
    dest: Square,
    config: ActionConfig,
) -> Vec<i8> {
    let mut pieces: Vec<_> = pos.pieces.iter().filter(|p| p.id != mover.id).collect();
    pieces.sort_by_key(|p| p.id);
    let threats = config.tactical_refinement.then(|| ReplyThreats::new(pos));
    let local = king_landmarks(pos);
    let sliding = sliding_for_mover(&sliding_landmarks(pos, config), mover.id);
    let small = landmarks_small(pos, &local, &sliding);
    signature_sorted(
        pos,
        mover,
        dest,
        config.local_radius.clamp(2, 8),
        &pieces,
        &SignatureLandmarks {
            local: &local,
            sliding: &sliding,
            small,
            columns: None, // the reference path; generation uses the columns
        },
        threats.as_ref(),
    )
}

const KNIGHT_STEPS: [(i64, i64); 8] = [
    (1, 2),
    (2, 1),
    (-1, 2),
    (-2, 1),
    (1, -2),
    (2, -1),
    (-1, -2),
    (-2, -1),
];

/// Geometric destinations attacked after a possible enemy knight/pawn reply.
/// This is a conservative local refinement, not a search or a future-value proof.
struct ReplyThreats {
    points: FastMap<Square, Vec<u16>>,
    promotions: Vec<(Square, u16, Kind)>,
}
impl ReplyThreats {
    fn new(pos: &Position) -> Self {
        let mut result = Self {
            points: FastMap::default(),
            promotions: vec![],
        };
        let mut pieces: Vec<_> = pos.pieces.iter().collect();
        pieces.sort_by_key(|p| p.id);
        for (index, p) in pieces.into_iter().enumerate() {
            if p.color == pos.turn {
                continue;
            }
            let f = p.color.forward();
            let pawn_steps = [(0, f), (0, 2 * f), (1, f), (-1, f)];
            let steps: &[(i64, i64)] = match p.kind {
                Kind::N => &KNIGHT_STEPS,
                Kind::P => &pawn_steps,
                _ => continue,
            };
            for (i, &(dx, dy)) in steps.iter().enumerate() {
                if p.kind == Kind::P
                    && dy.abs() == 2
                    && p.at.y != if p.color == Color::White { 2 } else { 7 }
                {
                    continue;
                }
                let Some(at) = p.at.offset(dx, dy).filter(|&s| pos.rules.contains(s)) else {
                    continue;
                };
                // Canonical identity: sorted piece index, first-hop slot, and
                // promotion choice. 256 pieces x 8 hops x 4 choices fits u16.
                let code = (index * 32 + i * 4) as u16;
                if p.kind == Kind::P && at.y == pos.rules.promotion(p.color) {
                    for (j, kind) in [Kind::Q, Kind::R, Kind::B, Kind::N].into_iter().enumerate() {
                        if kind == Kind::N {
                            for (x, y) in KNIGHT_STEPS {
                                if let Some(target) = at.offset(x, y) {
                                    result
                                        .points
                                        .entry(target)
                                        .or_default()
                                        .push(code + j as u16);
                                }
                            }
                        } else {
                            result.promotions.push((at, code + j as u16, kind));
                        }
                    }
                } else {
                    let pawn_attacks = [(-1, p.color.forward()), (1, p.color.forward())];
                    let attacks: &[(i64, i64)] = if p.kind == Kind::N {
                        &KNIGHT_STEPS
                    } else {
                        &pawn_attacks
                    };
                    for &(x, y) in attacks {
                        if let Some(target) = at.offset(x, y) {
                            result.points.entry(target).or_default().push(code);
                        }
                    }
                }
            }
        }
        for codes in result.points.values_mut() {
            codes.sort_unstable();
            codes.dedup();
        }
        result
    }
    fn append(&self, dest: Square, sig: &mut Vec<i8>) {
        let base: &[u16] = self.points.get(&dest).map_or(&[], Vec::as_slice);
        if self.promotions.is_empty() {
            // `points` lists are already sorted and deduplicated.
            sig.extend((base.len() as u16).to_le_bytes().map(|b| b as i8));
            for code in base {
                sig.extend(code.to_le_bytes().map(|b| b as i8));
            }
            return;
        }
        let mut codes = base.to_vec();
        for &(at, code, kind) in &self.promotions {
            let dx = dest.x as i128 - at.x as i128;
            let dy = dest.y as i128 - at.y as i128;
            let orthogonal = dx == 0 || dy == 0;
            let diagonal = dx.abs() == dy.abs();
            if dest != at
                && match kind {
                    Kind::Q => orthogonal || diagonal,
                    Kind::R => orthogonal,
                    Kind::B => diagonal,
                    _ => false,
                }
            {
                codes.push(code);
            }
        }
        codes.sort_unstable();
        sig.extend((codes.len() as u16).to_le_bytes().map(|b| b as i8));
        for code in codes {
            sig.extend(code.to_le_bytes().map(|b| b as i8));
        }
    }
}
fn king_landmarks(pos: &Position) -> Vec<Square> {
    let mut squares = BTreeSet::new();
    for c in [Color::White, Color::Black] {
        if let Some(k) = pos.king(c) {
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if (dx != 0 || dy != 0)
                        && let Some(s) = k.offset(dx, dy)
                    {
                        squares.insert(s);
                    }
                }
            }
        }
    }
    squares.into_iter().collect()
}

/// (landmark square, stationary target id, line mask), sorted by square then target;
/// a square/target pair may repeat (its masks are OR-ed), as in a nested map.
type SlidingLandmarks = Vec<(Square, u32, u8)>;
/// One mover's landmarks in square order: the OR of each square's masks over the
/// targets other than the mover itself, where nonzero.
fn sliding_for_mover(points: &SlidingLandmarks, id: u32) -> Vec<(Square, u8)> {
    let mut out: Vec<(Square, u8)> = Vec::new();
    let mut current: Option<(Square, u8)> = None;
    for &(at, target, mask) in points {
        match current {
            Some((square, bits)) if square == at => {
                current = Some((square, if target != id { bits | mask } else { bits }))
            }
            _ => {
                if let Some(done) = current.filter(|&(_, bits)| bits != 0) {
                    out.push(done);
                }
                current = Some((at, if target != id { mask } else { 0 }));
            }
        }
    }
    if let Some(done) = current.filter(|&(_, bits)| bits != 0) {
        out.push(done);
    }
    out
}
fn sliding_landmarks(pos: &Position, config: ActionConfig) -> SlidingLandmarks {
    let mut result = SlidingLandmarks::new();
    if config.tactical_refinement && config.sliding_refinement {
        // A slider can fork a moved piece with a stationary target at the
        // intersection of its movement ray and an attack line through that
        // target. Keep these finite landmarks, including conservative blocked
        // or illegal replies, rather than enumerating destinations by distance.
        for enemy in pos.pieces.iter().filter(|p| p.color != pos.turn) {
            for target in pos.pieces.iter().filter(|p| p.color == pos.turn) {
                let rx = target.at.x as i128 - enemy.at.x as i128;
                let ry = target.at.y as i128 - enemy.at.y as i128;
                for &(ux, uy) in enemy.kind.directions() {
                    // Intersections use an unoriented target line: opposite
                    // axes produce the same point and mask. Keep all points,
                    // including s=0, so the partition itself stays identical.
                    for &(vx, vy) in enemy
                        .kind
                        .directions()
                        .iter()
                        .filter(|&&(x, y)| x > 0 || (x == 0 && y > 0))
                    {
                        let det = ux * vy - uy * vx;
                        if det == 0 {
                            continue;
                        }
                        let Some(t) = exact_step(rx * vy as i128 - ry * vx as i128, det) else {
                            continue;
                        };
                        if t > 0
                            && let Some(at) = enemy.at.ray(ux, uy, t)
                            && pos.rules.contains(at)
                        {
                            let mask = if enemy.kind == Kind::R {
                                1
                            } else if enemy.kind == Kind::B {
                                2
                            } else {
                                3
                            };
                            result.push((at, target.id, mask));
                        }
                    }
                }
            }
        }
    }
    // Square order, as the nested BTreeMap iterated; pairs need no merging here
    // because sliding_for_mover ORs every entry of a square.
    result.sort_unstable_by_key(|&(at, target, _)| (at, target));
    result
}
struct SignatureLandmarks<'a> {
    local: &'a [Square],
    sliding: &'a [(Square, u8)],
    /// Every piece and landmark lies within +-2^60, so relations to a small
    /// destination fit i64 exactly (see `small`).
    small: bool,
    columns: Option<Columns>,
}
const TINY: i64 = 1 << 28;
fn tiny(s: Square) -> bool {
    s.x > -TINY && s.x < TINY && s.y > -TINY && s.y < TINY
}
/// The same landmarks and targets as separate i32 columns, when all of them are within
/// +-2^28: differences and their sums then fit i32 exactly, and the loops vectorise.
struct Columns {
    sliding: [Vec<i32>; 3],
    x: Vec<i32>,
    y: Vec<i32>,
}
impl Columns {
    fn new(pieces: &[&Piece], local: &[Square], sliding: &[(Square, u8)]) -> Option<Self> {
        let targets = || pieces.iter().map(|p| p.at).chain(local.iter().copied());
        if !targets().all(tiny) || !sliding.iter().all(|&(s, _)| tiny(s)) {
            return None;
        }
        Some(Self {
            sliding: [
                sliding.iter().map(|&(s, _)| s.x as i32).collect(),
                sliding.iter().map(|&(s, _)| s.y as i32).collect(),
                sliding.iter().map(|&(_, mask)| i32::from(mask)).collect(),
            ],
            x: targets().map(|s| s.x as i32).collect(),
            y: targets().map(|s| s.y as i32).collect(),
        })
    }
    /// The bytes of sliding_byte! for every landmark, then of relation_bytes! for every target.
    fn append(&self, dest: Square, radius: i64, sig: &mut Vec<i8>) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2. Same integer code, wider registers.
            return unsafe { self.append_avx2(dest, radius, sig) };
        }
        self.append_portable(dest, radius, sig);
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn append_avx2(&self, dest: Square, radius: i64, sig: &mut Vec<i8>) {
        self.append_portable(dest, radius, sig);
    }
    #[inline(always)]
    fn append_portable(&self, dest: Square, radius: i64, sig: &mut Vec<i8>) {
        let (tx, ty) = (dest.x as i32, dest.y as i32);
        let [xs, ys, masks] = &self.sliding;
        let start = sig.len();
        sig.resize(start + xs.len(), 0);
        for (((out, &x), &y), &mask) in sig[start..].iter_mut().zip(xs).zip(ys).zip(masks) {
            let (dx, dy) = (tx - x, ty - y);
            let orthogonal = i32::from((dx == 0) | (dy == 0)) & mask;
            let diagonal = i32::from((dx == dy) | (dx == -dy)) & (mask >> 1);
            let ray = (i32::from(dx > 0) - i32::from(dx < 0) + 1) * 3 + i32::from(dy > 0) - i32::from(dy < 0) + 1;
            *out = (if (orthogonal | diagonal) & 1 != 0 { ray } else { 9 }) as i8;
        }
        let (r, near) = (radius.max(1) as i32, radius as i32);
        let start = sig.len();
        sig.resize(start + 7 * self.x.len(), 0);
        const LANES: usize = 16;
        let (mut low, mut high) = ([0u32; LANES], [0u32; LANES]);
        for ((out, xs), ys) in sig[start..].chunks_mut(7 * LANES).zip(self.x.chunks(LANES)).zip(self.y.chunks(LANES)) {
            for (((&x, &y), low), high) in xs.iter().zip(ys).zip(&mut low).zip(&mut high) {
                let (dx, dy) = (tx - x, ty - y);
                let clip = |d: i32| (d.clamp(-r, r) & 255) as u32;
                *low = clip(dx) | clip(dy) << 8 | clip(dx - dy) << 16 | clip(dx + dy) << 24;
                let close = (dx.abs() <= near) & (dy.abs() <= near);
                let local = |d: i32| (if close { d & 255 } else { 127 }) as u32;
                *high = ((dx + dy) & 1) as u32 | local(dx) << 8 | local(dy) << 16;
            }
            for ((out, low), high) in out.chunks_exact_mut(7).zip(low).zip(high) {
                out[..4].copy_from_slice(&low.to_le_bytes().map(|b| b as i8));
                out[4..].copy_from_slice(&[high as i8, (high >> 8) as i8, (high >> 16) as i8]);
            }
        }
    }
}
const SMALL: i64 = 1 << 60;
pub(crate) fn small(s: Square) -> bool {
    s.x > -SMALL && s.x < SMALL && s.y > -SMALL && s.y < SMALL
}
fn landmarks_small(pos: &Position, local: &[Square], sliding: &[(Square, u8)]) -> bool {
    pos.pieces.iter().all(|p| small(p.at))
        && local.iter().all(|&s| small(s))
        && sliding.iter().all(|&(s, _)| small(s))
}
/// Seven signature bytes for one target, from coordinate differences. Generic
/// over i64 (fast path, exact when |coordinates| < 2^60) and i128.
macro_rules! relation_bytes {
    ($t:ty, $dest:expr, $at:expr, $radius:expr) => {{
        let dx = $dest.x as $t - $at.x as $t;
        let dy = $dest.y as $t - $at.y as $t;
        let r = $radius.max(1) as $t;
        // One-square offsets from a line matter even when the piece is
        // millions of squares away along that line (e.g. a mating wall).
        let clip = |d: $t| d.clamp(-r, r) as i8;
        let near = dx.abs().max(dy.abs()) <= $radius as $t;
        [
            clip(dx),
            clip(dy),
            clip(dx - dy),
            clip(dx + dy),
            ((dx + dy).rem_euclid(2)) as i8,
            if near { dx as i8 } else { 127 },
            if near { dy as i8 } else { 127 },
        ]
    }};
}
macro_rules! sliding_byte {
    ($t:ty, $dest:expr, $at:expr, $mask:expr) => {{
        let dx = $dest.x as $t - $at.x as $t;
        let dy = $dest.y as $t - $at.y as $t;
        // Only incidence and ray direction matter here. Encoding local bands
        // around every reply intersection would split many irrelevant classes.
        if ($mask & 1 != 0 && (dx == 0 || dy == 0)) || ($mask & 2 != 0 && dx.abs() == dy.abs()) {
            ((dx.signum() + 1) * 3 + dy.signum() + 1) as i8
        } else {
            9
        }
    }};
}
fn signature_sorted(
    pos: &Position,
    mover: Piece,
    dest: Square,
    radius: i64,
    pieces: &[&Piece],
    landmarks: &SignatureLandmarks<'_>,
    threats: Option<&ReplyThreats>,
) -> Vec<i8> {
    let mut sig = Vec::with_capacity(
        (pos.pieces.len() + landmarks.local.len()) * 7 + landmarks.sliding.len() + 4,
    );
    signature_into(
        &mut sig, pos, mover, dest, radius, pieces, landmarks, threats,
    );
    sig
}
/// `signature_sorted` into a reused buffer (cleared first): generation builds
/// one signature per raw representative but keeps only one per class.
#[allow(clippy::too_many_arguments)]
fn signature_into(
    sig: &mut Vec<i8>,
    pos: &Position,
    mover: Piece,
    dest: Square,
    radius: i64,
    pieces: &[&Piece],
    landmarks: &SignatureLandmarks<'_>,
    threats: Option<&ReplyThreats>,
) {
    sig.clear();
    sig.reserve(landmarks.sliding.len() + (pieces.len() + landmarks.local.len()) * 7 + 16);
    let targets = pieces
        .iter()
        .map(|p| p.at)
        .chain(landmarks.local.iter().copied());
    if let Some(columns) = landmarks.columns.as_ref().filter(|_| tiny(dest)) {
        columns.append(dest, radius, sig);
    } else if landmarks.small && small(dest) {
        // Differences and their sums stay below 2^62: identical values in i64.
        sig.extend(
            landmarks
                .sliding
                .iter()
                .map(|&(at, mask)| sliding_byte!(i64, dest, at, mask)),
        );
        for at in targets {
            sig.extend_from_slice(&relation_bytes!(i64, dest, at, radius));
        }
    } else {
        sig.extend(
            landmarks
                .sliding
                .iter()
                .map(|&(at, mask)| sliding_byte!(i128, dest, at, mask)),
        );
        for at in targets {
            sig.extend_from_slice(&relation_bytes!(i128, dest, at, radius));
        }
    }
    // These are action relations to the departure point, which is no longer
    // occupied in the resulting state. Preserve the policy's movement bands.
    let travel = mover.at.distance(dest);
    sig.push((dest.x as i128 - mover.at.x as i128).signum() as i8);
    sig.push((dest.y as i128 - mover.at.y as i128).signum() as i8);
    sig.push(if travel <= 2 {
        travel as i8
    } else if travel <= 16 {
        3
    } else {
        4
    });
    // A pawn's distance to its promotion line is a rule-relevant local relation.
    if mover.kind == Kind::P {
        sig.push(
            (dest.y as i128 - pos.rules.promotion(mover.color) as i128).clamp(-126, 126) as i8,
        );
    }
    if let Some(threats) = threats {
        if travel <= radius as i128 {
            sig.push((dest.x as i128 - mover.at.x as i128) as i8);
            sig.push((dest.y as i128 - mover.at.y as i128) as i8);
        } else {
            sig.extend([127, 127]);
        }
        threats.append(dest, sig);
    }
    // Repetition status is a rule-level invariant independent of optional
    // tactical refinement: a move that repeats history (or draws by threefold
    // repetition) must never merge with an ongoing non-repeating move.
    sig.push(pos.repetition_count_after(Move::new(mover.at, dest)) as i8);
}
/// Cut steps of one target on a ray from `$from` in direction (`$dx`, `$dy`):
/// where the destination crosses the target's file, rank or either diagonal,
/// within +-`$band`. Each step t and t + 1 goes to `$add` as i128. Generic over
/// i64 (exact when every coordinate is below 2^60) and i128, like relation_bytes.
macro_rules! line_cuts {
    ($t:ty, $at:expr, $from:expr, $dx:expr, $dy:expr, $band:expr, $cuts:expr) => {{
        let rx = $at.x as $t - $from.x as $t;
        let ry = $at.y as $t - $from.y as $t;
        let (dx, dy) = ($dx as $t, $dy as $t);
        for (numerator, denominator) in [(rx, dx), (ry, dy), (rx - ry, dx - dy), (rx + ry, dx + dy)] {
            if denominator == 0 {
                continue;
            }
            // Euclidean floor works on both signs after normalisation.
            let (n, d) = if denominator < 0 {
                (-numerator, -denominator)
            } else {
                (numerator, denominator)
            };
            // Steps t(v) = v, or floor(v / 2) (d is 1 or 2; an arithmetic shift is
            // exact floor division), for v in n - band..=n + band are contiguous;
            // adding t and t + 1 for each is adding every step of one range.
            let step = |v: $t| if d == 1 { v } else { v >> 1 };
            $cuts.add_range(step(n - $band as $t) as i128, step(n + $band as $t) as i128 + 1);
        }
    }};
}
const NEAR_CUTS: i128 = 1024;
/// Cut points of one ray (steps where a destination's relations can change):
/// the same ordered set as inserting into a BTreeSet. Steps below NEAR_CUTS, nearly
/// all of them, are bits; the rest are collected with duplicates and sorted once.
struct Cuts {
    near: [u64; NEAR_CUTS as usize / 64],
    far: Vec<i128>,
    points: Vec<i128>,
    max: i128,
}
impl Cuts {
    fn new() -> Self {
        Self { near: [0; NEAR_CUTS as usize / 64], far: vec![], points: vec![], max: 0 }
    }
    fn reset(&mut self, max: i128) {
        self.near.fill(0);
        self.far.clear();
        self.max = max;
        self.put(1);
        self.put(max + 1);
    }
    fn put(&mut self, t: i128) {
        if t < NEAR_CUTS {
            self.near[t as usize / 64] |= 1 << (t % 64);
        } else {
            self.far.push(t);
        }
    }
    /// A change at step t splits the ray before t and before t + 1 (t in 1..=max).
    fn add(&mut self, t: i128) {
        if t >= 1 && t <= self.max {
            self.put(t);
            self.put(t + 1);
        }
    }
    /// `add(t)` for every t in lo..=hi.
    fn add_range(&mut self, lo: i128, hi: i128) {
        let (lo, hi) = (lo.max(1), hi.min(self.max));
        if lo <= hi {
            (lo..=hi + 1).for_each(|t| self.put(t));
        }
    }
    fn finish(&mut self) -> &[i128] {
        self.points.clear();
        for (word, &bits) in self.near.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                self.points.push(word as i128 * 64 + i128::from(bits.trailing_zeros()));
                bits &= bits - 1;
            }
        }
        self.far.sort_unstable();
        self.far.dedup();
        self.points.extend_from_slice(&self.far);
        &self.points
    }
}
/// n / d when d (a step component sum: -2..=2) is nonzero and divides n exactly,
/// without 128-bit division.
fn exact_step(n: i128, d: i64) -> Option<i128> {
    match d {
        1 => Some(n),
        -1 => Some(-n),
        2 | -2 if n & 1 == 0 => Some(if d > 0 { n >> 1 } else { -(n >> 1) }),
        _ => None,
    }
}
/// `{piece}-{hash:016x}` without the formatting machinery (byte-identical).
fn action_id(piece: u32, hash: u64) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digits = [0u8; 10];
    let (mut n, mut k) = (piece, digits.len());
    loop {
        k -= 1;
        digits[k] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    let mut id = String::with_capacity(digits.len() - k + 17);
    id.push_str(std::str::from_utf8(&digits[k..]).unwrap());
    id.push('-');
    for shift in (0..16).rev() {
        id.push(HEX[((hash >> (shift * 4)) & 15) as usize] as char);
    }
    id
}
/// Signature -> class index of one piece. The key is the whole signature: equal hashes are
/// confirmed on the bytes, so collisions cannot merge different geometric classes. The
/// bytes live in one buffer, and the hash is the one the action id needs anyway.
#[derive(Default)]
struct Classes {
    /// Open addressing: 0 is empty, otherwise entry + 1.
    slots: Vec<u32>,
    entries: Vec<(u64, usize, usize, usize)>, // hash, start, end, class index
    bytes: Vec<i8>,
}
impl Classes {
    fn clear(&mut self) {
        self.slots.clear();
        self.slots.resize(256, 0);
        self.entries.clear();
        self.bytes.clear();
    }
    fn get(&self, hash: u64, sig: &[i8]) -> Option<usize> {
        let mut at = hash as usize;
        loop {
            at &= self.slots.len() - 1;
            let slot = self.slots[at];
            if slot == 0 {
                return None;
            }
            let (h, start, end, index) = self.entries[slot as usize - 1];
            if h == hash && self.bytes[start..end] == *sig {
                return Some(index);
            }
            at += 1;
        }
    }
    /// `sig` must not be present (or its earlier class is meant to be hidden: no grouping).
    fn insert(&mut self, hash: u64, sig: &[i8], index: usize) {
        if self.entries.len() * 2 >= self.slots.len() {
            let size = self.slots.len() * 2;
            self.slots.clear();
            self.slots.resize(size, 0);
            for i in 0..self.entries.len() {
                self.place(self.entries[i].0, i as u32 + 1);
            }
        }
        let start = self.bytes.len();
        self.bytes.extend_from_slice(sig);
        self.entries.push((hash, start, self.bytes.len(), index));
        self.place(hash, self.entries.len() as u32);
    }
    fn place(&mut self, hash: u64, entry: u32) {
        let mask = self.slots.len() - 1;
        let mut at = hash as usize & mask;
        while self.slots[at] != 0 {
            at = (at + 1) & mask;
        }
        self.slots[at] = entry;
    }
}
fn sig_hash(sig: &[i8]) -> u64 {
    // Action IDs leave the process; keep them toolchain-independent.
    crate::stable_hash::i8_slice(sig)
}
fn ray_limit(pos: &Position, from: Square, dx: i64, dy: i64) -> i128 {
    let (min_x, max_x, min_y, max_y) = pos
        .rules
        .bounds
        .as_ref()
        .map_or((i64::MIN, i64::MAX, i64::MIN, i64::MAX), |b| {
            (b.min_x, b.max_x, b.min_y, b.max_y)
        });
    let x = if dx > 0 {
        max_x as i128 - from.x as i128
    } else if dx < 0 {
        from.x as i128 - min_x as i128
    } else {
        i128::MAX
    };
    let y = if dy > 0 {
        max_y as i128 - from.y as i128
    } else if dy < 0 {
        from.y as i128 - min_y as i128
    } else {
        i128::MAX
    };
    x.min(y)
}
fn sample(lo: i128, hi: i128, parity: i128, rng: &mut Rng, unbounded_tail: bool) -> Option<i128> {
    let first = lo + (parity - lo.rem_euclid(2)).rem_euclid(2);
    if first > hi {
        return None;
    }
    let count = (hi - first) / 2 + 1;
    let index = if unbounded_tail && count > 16 {
        // Every representable distance scale is reachable; no fictitious uniform
        // distribution over the mathematical infinite tail is assumed.
        let bits = 128 - (count as u128).leading_zeros();
        let exponent = (rng.next_u64() % bits as u64) as u32;
        ((1i128 << exponent) - 1 + (rng.next_u64() as i128 & ((1i128 << exponent) - 1)))
            .min(count - 1)
    } else {
        (rng.next_u64() as i128) % count
    };
    Some(first + 2 * index)
}
fn meanings(pos: &Position, p: Piece, to: Square, capture: Option<Kind>, check: bool) -> String {
    if let Some(k) = capture {
        return format!("Capture {k:?} on its square");
    }
    let distant = p.at.distance(to) > 16;
    let mut parts = Vec::new();
    if check {
        parts.push("check the enemy king".to_owned());
    }
    if let Some(king) = pos.king(p.color.other()) {
        let dx = to.x as i128 - king.x as i128;
        let dy = to.y as i128 - king.y as i128;
        if dx == 0 {
            parts.push("share the enemy king’s file".into());
        } else if dy == 0 {
            parts.push("share the enemy king’s rank".into());
        } else if dx.abs() == dy.abs() {
            parts.push("share an enemy-king diagonal".into());
        } else if dx.abs() == 1 || dy.abs() == 1 {
            parts.push("form a line beside the enemy king".into());
        }
    }
    if parts.is_empty() {
        parts.push(
            if distant {
                "enter a distant interaction region"
            } else {
                "change local piece relationships"
            }
            .into(),
        );
    }
    parts.join("; ")
}

/// The only stationary pieces that can check after a move already have the
/// required geometry toward the enemy king. Blockers may change, geometry does
/// not. Castling moves two friendly pieces and retains the full check probe.
struct CheckProbe {
    king: Option<Square>,
    candidates: Vec<Piece>,
}
impl CheckProbe {
    fn new(pos: &Position) -> Self {
        let king = pos.king(pos.turn.other());
        let candidates = pos.pieces.iter().copied().filter(|p| {
            p.color == pos.turn && king.is_some_and(|k| attacks_in(&[], *p, k))
        }).collect();
        Self { king, candidates }
    }
    fn gives_check(&self, pos: &Position, mv: Move, scratch: &mut Vec<Piece>) -> bool {
        let Some(king) = self.king else { return false };
        let mut moved = pos.at(mv.from).unwrap();
        if moved.kind == Kind::K && moved.at.x.abs_diff(mv.to.x) == 2 {
            return pos.gives_check_with(mv, scratch);
        }
        moved.at = mv.to;
        moved.kind = mv.promotion.unwrap_or(moved.kind);
        let direct = attacks_in(&[], moved, king);
        if !direct && self.candidates.iter().all(|p| p.id == moved.id) {
            return false;
        }
        pos.pieces_after(mv, scratch);
        (direct && attacks_in(scratch, moved, king)) || self.candidates.iter()
            .any(|p| p.id != moved.id && attacks_in(scratch, *p, king))
    }
}

pub fn generate(pos: &Position, config: ActionConfig) -> ActionSet {
    generate_with_key(pos, config, None)
}

/// The encoder shares this exact key with draw adjudication and global features.
pub(crate) fn generate_with_key(
    pos: &Position, config: ActionConfig, position_key: Option<u64>,
) -> ActionSet {
    let started = Instant::now();
    let mut stats = GenerationStats {
        action_schema: if !config.tactical_refinement {
            1
        } else if config.sliding_refinement {
            3
        } else {
            2
        },
        ..GenerationStats::default()
    };
    let radius = config.local_radius.clamp(2, 8);
    if config.exhaustive
        && pos.rules.bounds.as_ref().is_some_and(|b| {
            (b.max_x as i128 - b.min_x as i128) < 32 && (b.max_y as i128 - b.min_y as i128) < 32
        })
    {
        let mut actions = brute_moves(pos)
            .into_iter()
            .map(|mv| {
                let p = pos.at(mv.from).unwrap();
                let next = pos.after_geometry(mv);
                let cap = pos
                    .at(mv.to)
                    .map(|p| p.kind)
                    .or_else(|| (p.kind == Kind::P && mv.from.x != mv.to.x).then_some(Kind::P));
                let check = next.in_check(next.turn);
                Action {
                    id: format!("{}-{}-{}-{:?}", p.id, mv.to.x, mv.to.y, mv.promotion),
                    piece_id: p.id,
                    label: mv.label(),
                    meaning: meanings(pos, p, mv.to, cap, check),
                    capture: cap,
                    gives_check: check,
                    regions: vec![],
                    represented_squares: "1".into(),
                    signature: signature_with_config(pos, p, mv.to, config),
                    mv,
                }
            })
            .collect::<Vec<_>>();
        actions.sort_by(|a, b| a.piece_id.cmp(&b.piece_id).then(a.id.cmp(&b.id)));
        stats.raw_representatives = actions.len();
        stats.relative_actions = actions.len();
        stats.legal_actions = actions.len();
        stats.represented_squares = actions.len().to_string();
        stats.milliseconds = started.elapsed().as_secs_f64() * 1000.;
        return ActionSet { actions, stats };
    }
    let lines = Lines::new(pos);
    let safety = config
        .fast_slider_legality
        .then(|| SliderSafety::new(pos, &lines));
    let landmarks = king_landmarks(pos);
    let sliding = sliding_landmarks(pos, config);
    let threats = config.tactical_refinement.then(|| ReplyThreats::new(pos));
    let position_seed = position_key.unwrap_or_else(|| pos.key()).rotate_left(13);
    let mut actions: Vec<Action> = Vec::new();
    // Per-action bookkeeping finalised after generation (same index as actions).
    struct Pending {
        mover: Piece,
        count: u128,
        replaced: bool,
        regions: u64,
        // The id's signature hash: with grouping, ids sort exactly as (piece, hash).
        hash: u64,
    }
    let mut pending: Vec<Pending> = Vec::new();
    let mut represented = 0u128;
    // Reused across pieces/rays; only their contents are per piece/ray.
    let mut classes = Classes::default();
    let mut cuts = Cuts::new();
    for &p in pos.pieces.iter().filter(|p| p.color == pos.turn) {
        let sliding = sliding_for_mover(&sliding, p.id);
        let small = landmarks_small(pos, &landmarks, &sliding);
        let mut rng = Rng(config.seed ^ position_seed ^ p.id as u64);
        // Keep class resolution independent of the interval sampler's stream.
        let mut resolver_rng =
            Rng(config.seed ^ position_seed ^ p.id as u64 ^ 0xa5b3_17c9_82d4_60ef);
        let mut targets: Vec<_> = pos.pieces.iter().filter(|q| q.id != p.id).collect();
        targets.sort_by_key(|q| q.id);
        classes.clear();
        let marks = SignatureLandmarks {
            local: &landmarks,
            sliding: &sliding,
            small,
            columns: Columns::new(&targets, &landmarks, &sliding),
        };
        let mut sig = Vec::new();
        let mut scratch = Vec::with_capacity(pos.pieces.len());
        // The full signature, rather than its hash, is the map key: hash collisions
        // cannot silently merge different geometric classes.
        let describe_region = |(direction, lo, hi, parity): ([i64; 2], i128, i128, u8)| Region {
            direction,
            first_step: lo.to_string(),
            last_step: hi.to_string(),
            step_parity: parity,
        };
        // Returns the class a legal representative joined. `known`: a class whose
        // signature this move is known to share (see the interval loop below).
        let mut insert = |mv: Move,
                          region: Option<([i64; 2], i128, i128, u8)>,
                          count: u128,
                          known: Option<usize>|
         -> Option<usize> {
            stats.raw_representatives += 1;
            let legal = if !p.kind.directions().is_empty()
                && let Some(safety) = &safety
            {
                stats.slider_safety_tests += 1;
                let allowed = safety.allows(p.id, mv.to);
                debug_assert_eq!(allowed, pos.legal(mv));
                allowed
            } else {
                stats.full_legality_tests += 1;
                pos.legal_with(mv, &mut scratch)
            };
            if !legal {
                stats.legality_rejections += 1;
                return None;
            }
            // Release builds join a known class without recomputing the signature;
            // debug builds recompute it and check the claim.
            let mut hash = 0;
            let existing = match known.filter(|_| !cfg!(debug_assertions)) {
                Some(index) => Some(index),
                None => {
                    signature_into(
                        &mut sig,
                        pos,
                        p,
                        mv.to,
                        radius,
                        &targets,
                        &marks,
                        threats.as_ref(),
                    );
                    sig.push(mv.promotion.map_or(6, |k| k.index()) as i8);
                    hash = sig_hash(&sig);
                    let found = if config.group {
                        classes.get(hash, &sig)
                    } else {
                        None
                    };
                    debug_assert!(known.is_none() || found == known, "shared-signature shortcut changed a class");
                    found
                }
            };
            if let Some(index) = existing {
                let a = &mut actions[index];
                if let Some(r) = region {
                    pending[index].regions += 1;
                    if config.describe {
                        a.regions.push(describe_region(r));
                    }
                    // Reservoir sampling gives every contributing region an
                    // equal chance, instead of keeping the first fragment and
                    // discarding every later (including open-tail) candidate.
                    // Within a region, sample() retains its existing uniform or
                    // log-scale rule; this is not uniform over infinite space.
                    if resolver_rng
                        .next_u64()
                        .is_multiple_of(pending[index].regions)
                    {
                        // Label, meaning, capture and check describe only the
                        // final representative; they are filled in once below.
                        a.mv = mv;
                        pending[index].replaced = true;
                    }
                }
                pending[index].count += count;
                represented += count;
                return Some(index);
            }
            let id = if config.group {
                action_id(p.id, hash)
            } else {
                format!("{}-{:016x}-{}", p.id, hash, actions.len())
            };
            let index = actions.len();
            if config.group {
                classes.insert(hash, &sig, index);
            }
            let sig = if config.describe {
                sig.clone()
            } else {
                Vec::new()
            };
            actions.push(Action {
                id,
                piece_id: p.id,
                label: String::new(),
                meaning: String::new(),
                capture: None,
                gives_check: false,
                regions: if config.describe {
                    region.map(describe_region).into_iter().collect()
                } else {
                    vec![]
                },
                represented_squares: String::new(),
                signature: sig,
                mv,
            });
            pending.push(Pending {
                mover: p,
                count,
                replaced: false,
                regions: u64::from(region.is_some()),
                hash,
            });
            represented += count;
            Some(index)
        };
        if !p.kind.directions().is_empty() {
            for &(dx, dy) in p.kind.directions() {
                let world_limit = ray_limit(pos, p.at, dx, dy);
                let blocker = lines.blocker(p.at, dx, dy);
                let max = blocker
                    .map_or(world_limit, |(d, q)| {
                        if q.color != p.color && q.kind != Kind::K {
                            d
                        } else {
                            d - 1
                        }
                    })
                    .min(world_limit);
                if max < 1 {
                    continue;
                }
                // In check at most one square of this ray can be legal (check_step).
                // The partition would give it a stretch of its own, since it lies on
                // a line through the king or on the checker, both of which are cut
                // around their crossings: so it is inserted exactly as the partition
                // would insert it (same move, stretch, count; a one-square stretch's
                // sample does not depend on the sampler's state). Only the generation
                // counters change: the rejected samples are never drawn.
                if let Some(step) = safety.as_ref().map(|s| s.check_step(p.at, dx, dy))
                    && let CheckStep::At(step) = step
                {
                    if let Some(t) = step
                        && t <= max
                        && let Some(to) = p.at.ray(dx, dy, t)
                    {
                        insert(
                            Move::new(p.at, to),
                            Some(([dx, dy], t, t, t.rem_euclid(2) as u8)),
                            1,
                            None,
                        );
                    }
                    continue;
                }
                cuts.reset(max);
                for t in 1..=radius.max(2) as i128 {
                    cuts.add(t);
                }
                cuts.add(16);
                cuts.add(17);
                for &at in &pos.history_squares {
                    let rx = at.x as i128 - p.at.x as i128;
                    let ry = at.y as i128 - p.at.y as i128;
                    let t = if dx != 0 {
                        rx * dx as i128
                    } else {
                        ry * dy as i128
                    };
                    if t >= 1
                        && t <= max
                        && rx == t * dx as i128
                        && ry == t * dy as i128
                        && pos.repetition_count_after(Move::new(p.at, at)) > 0
                    {
                        cuts.add(t);
                    }
                }
                for (at, mask) in &sliding {
                    let rx = at.x as i128 - p.at.x as i128;
                    let ry = at.y as i128 - p.at.y as i128;
                    for (n, d, bit) in [
                        (rx, dx, 1),
                        (ry, dy, 1),
                        (rx - ry, dx - dy, 2),
                        (rx + ry, dx + dy, 2),
                    ] {
                        if mask & bit != 0
                            && let Some(t) = exact_step(n, d)
                        {
                            cuts.add(t);
                        }
                    }
                }
                if let Some(threats) = &threats {
                    for at in threats.points.keys() {
                        let rx = at.x as i128 - p.at.x as i128;
                        let ry = at.y as i128 - p.at.y as i128;
                        let t = if dx != 0 {
                            rx * dx as i128
                        } else {
                            ry * dy as i128
                        };
                        if t > 0 && rx == t * dx as i128 && ry == t * dy as i128 {
                            cuts.add(t);
                        }
                    }
                    for &(at, _, _) in &threats.promotions {
                        let rx = at.x as i128 - p.at.x as i128;
                        let ry = at.y as i128 - p.at.y as i128;
                        for (n, d) in [(rx, dx), (ry, dy), (rx - ry, dx - dy), (rx + ry, dx + dy)] {
                            if let Some(t) = exact_step(n, d) {
                                cuts.add(t);
                            }
                        }
                    }
                }
                for at in targets
                    .iter()
                    .map(|p| p.at)
                    .chain(landmarks.iter().copied())
                {
                    let rx = at.x as i128 - p.at.x as i128;
                    let ry = at.y as i128 - p.at.y as i128;
                    let near = if dx != 0 {
                        rx * dx as i128
                    } else {
                        ry * dy as i128
                    };
                    if small {
                        line_cuts!(i64, at, p.at, dx, dy, radius.max(1), cuts);
                        // Steps near..=near +- radius within Chebyshev distance radius of
                        // the target: per axis |t * d - r| <= radius, an interval in t.
                        // Every such square fits i64, so the ray below never fails here.
                        let r = radius as i128;
                        let (mut lo, mut hi) = (near - r, near + r);
                        for (d, offset) in [(dx, rx), (dy, ry)] {
                            if d == 0 {
                                if offset.abs() > r {
                                    hi = lo - 1;
                                }
                            } else {
                                let centre = offset * d as i128;
                                lo = lo.max(centre - r);
                                hi = hi.min(centre + r);
                            }
                        }
                        cuts.add_range(lo, hi);
                    } else {
                        line_cuts!(i128, at, p.at, dx, dy, radius.max(1), cuts);
                        for dt in -radius..=radius {
                            let t = near + dt as i128;
                            if let Some(s) = p.at.ray(dx, dy, t)
                                && s.distance(at) <= radius as i128
                            {
                                cuts.add(t);
                            }
                        }
                    }
                }
                for interval in cuts.finish().windows(2) {
                    let lo = interval[0];
                    let hi = interval[1] - 1;
                    // On a diagonal ray x + y moves in steps of two, and every other
                    // relation in a signature changes only at single-step cuts (bands,
                    // near squares, landmarks, threats, history, travel thresholds), as
                    // does legality. So inside a longer stretch both step parities
                    // share one signature: the second joins the first's class.
                    let shared = config.group && dx != 0 && dy != 0 && hi > lo;
                    let mut class = None;
                    for parity in 0..=1 {
                        let tail =
                            pos.rules.bounds.is_none() && hi == world_limit && blocker.is_none();
                        if let Some(t) = sample(lo, hi, parity, &mut rng, tail)
                            && let Some(to) = p.at.ray(dx, dy, t)
                        {
                            let first = lo + (parity - lo.rem_euclid(2)).rem_euclid(2);
                            let count = ((hi - first) / 2 + 1) as u128;
                            class = insert(
                                Move::new(p.at, to),
                                Some(([dx, dy], lo, hi, parity as u8)),
                                count,
                                if shared { class } else { None },
                            );
                        }
                    }
                }
            }
        } else {
            let f = p.color.forward();
            let pawn_steps = [(0, f), (0, 2 * f), (1, f), (-1, f)];
            let offsets: &[(i64, i64)] = match p.kind {
                Kind::K => &[
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                    (2, 0),
                    (-2, 0),
                ],
                Kind::N => &[
                    (1, 2),
                    (2, 1),
                    (-1, 2),
                    (-2, 1),
                    (1, -2),
                    (2, -1),
                    (-1, -2),
                    (-2, -1),
                ],
                Kind::P => &pawn_steps,
                _ => &[],
            };
            for &(dx, dy) in offsets {
                if let Some(to) = p.at.offset(dx, dy) {
                    if p.kind == Kind::P && to.y == pos.rules.promotion(p.color) {
                        for kind in [Kind::Q, Kind::R, Kind::B, Kind::N] {
                            insert(
                                Move {
                                    from: p.at,
                                    to,
                                    promotion: Some(kind),
                                },
                                None,
                                1,
                                None,
                            );
                        }
                    } else {
                        insert(Move::new(p.at, to), None, 1, None);
                    }
                }
            }
        }
    }
    // Describe each final representative once. A replaced (merged-region)
    // representative keeps the replacement path's capture rule, exactly as the
    // previous eager code did; the two rules only differ for pawn moves.
    let mut scratch = Vec::with_capacity(pos.pieces.len());
    let check_probe = CheckProbe::new(pos);
    for (a, info) in actions.iter_mut().zip(&pending) {
        let (p, mv) = (info.mover, a.mv);
        a.capture = if info.replaced {
            pos.at(mv.to).map(|q| q.kind)
        } else {
            pos.at(mv.to)
                .map(|q| q.kind)
                .or_else(|| (p.kind == Kind::P && mv.from.x != mv.to.x).then_some(Kind::P))
        };
        a.gives_check = check_probe.gives_check(pos, mv, &mut scratch);
        if config.describe {
            a.label = mv.label();
            a.meaning = meanings(pos, p, mv.to, a.capture, a.gives_check);
            a.represented_squares = info.count.to_string();
        } else {
            a.regions = Vec::new();
        }
    }
    if config.group {
        // Ids are "{piece}-{hash:016x}": for one piece, fixed-width hex orders as the
        // hash, so a stable (piece, hash) sort is the stable id-string sort.
        let mut order: Vec<usize> = (0..actions.len()).collect();
        order.sort_by_key(|&i| (actions[i].piece_id, pending[i].hash));
        let mut slots: Vec<Option<Action>> = actions.into_iter().map(Some).collect();
        actions = order.into_iter().map(|i| slots[i].take().unwrap()).collect();
    } else {
        actions.sort_by(|a, b| a.piece_id.cmp(&b.piece_id).then(a.id.cmp(&b.id)));
    }
    stats.relative_actions = actions.len();
    stats.legal_actions = actions.len();
    stats.represented_squares = represented.to_string();
    stats.milliseconds = started.elapsed().as_secs_f64() * 1000.;
    ActionSet { actions, stats }
}

pub fn status(pos: &Position) -> Status {
    pos.status_with_moves(has_legal_move(pos))
}

/// Find a concrete legal witness before paying for the full action partition.
/// False is returned only after the complete relative generator also found none.
pub fn has_legal_move(pos: &Position) -> bool {
    quick_legal_move(pos).is_some()
        || !generate(
            pos,
            ActionConfig {
                fast_slider_legality: false,
                ..ActionConfig::default()
            },
        )
        .actions
        .is_empty()
}

/// A concrete witness found with a small finite probe. None is inconclusive:
/// a distant block/capture may be the only legal move. Never infer mate here.
pub fn quick_legal_move(pos: &Position) -> Option<Move> {
    let mut scratch = Vec::with_capacity(pos.pieces.len());
    for p in pos.pieces.iter().filter(|p| p.color == pos.turn) {
        let offsets: &[(i64, i64)] = match p.kind {
            Kind::K => &[
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
                (2, 0),
                (-2, 0),
            ],
            Kind::N => &[
                (1, 2),
                (2, 1),
                (-1, 2),
                (-2, 1),
                (1, -2),
                (2, -1),
                (-1, -2),
                (-2, -1),
            ],
            Kind::P => &[(0, 1), (0, 2), (1, 1), (-1, 1)],
            k => k.directions(),
        };
        for &(dx, dy) in offsets {
            let dy = if p.kind == Kind::P {
                dy * p.color.forward()
            } else {
                dy
            };
            if let Some(to) = p.at.offset(dx, dy) {
                let promotion =
                    (p.kind == Kind::P && to.y == pos.rules.promotion(p.color)).then_some(Kind::Q);
                let mv = Move {
                    from: p.at,
                    to,
                    promotion,
                };
                if pos.legal_with(mv, &mut scratch) {
                    return Some(mv);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod safety_tests {
    use super::*;

    #[test]
    fn check_probe_matches_complete_post_move_attacks() {
        let mut starts: Vec<_> = crate::presets::all().into_iter().map(|p| p.position).collect();
        for fen in [
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
            "8/8/8/R2pP2k/8/8/8/4K3 w - d6 0 1",
            "k7/8/8/8/8/8/4R3/4K3 w - - 0 1",
        ] {
            starts.push(Position::from_fen(fen, false).unwrap());
        }
        let mut rng = Rng(85);
        let mut checked = 0;
        for mut pos in starts {
            for _ in 0..24 {
                let probe = CheckProbe::new(&pos);
                let set = generate(&pos, ActionConfig::default());
                let mut scratch = Vec::new();
                for a in &set.actions {
                    let expected = pos.after_geometry(a.mv).in_check(pos.turn.other());
                    assert_eq!(probe.gives_check(&pos, a.mv, &mut scratch), expected, "{:?}", a.mv);
                    assert_eq!(a.gives_check, expected);
                    checked += 1;
                }
                if set.actions.is_empty() || pos.status_with_moves(true).state != "playing" {
                    break;
                }
                pos = pos.after(set.actions[rng.next_u64() as usize % set.actions.len()].mv);
            }
        }
        assert!(checked > 10_000, "{checked}");
    }

    #[test]
    fn constraints_match_full_rules_for_pins_checks_and_captures() {
        let fens = [
            "k3r3/8/8/8/8/8/4R3/4K3 w - - 0 1",
            "k7/8/7b/8/8/4B3/8/2K5 w - - 0 1",
            "k7/8/8/8/8/5n2/8/4KR2 w - - 0 1",
            "k7/8/8/8/8/8/3p4/3RK3 w - - 0 1",
            "4r2k/8/8/8/1b6/8/R7/4K3 w - - 0 1",
            "k3r3/8/8/8/2R1n3/8/8/4K3 w - - 0 1",
            "k3r3/8/8/8/8/4B3/4R3/4K3 w - - 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen, true).unwrap();
            for _ in 0..2 {
                pos.validate().unwrap();
                let safety = SliderSafety::new(&pos, &Lines::new(&pos));
                let mut tested = 0;
                for p in pos
                    .pieces
                    .iter()
                    .filter(|p| p.color == pos.turn && !p.kind.directions().is_empty())
                {
                    for x in 1..=8 {
                        for y in 1..=8 {
                            let mv = Move::new(p.at, Square::new(x, y));
                            if pos.pseudo_legal(mv) {
                                assert_eq!(
                                    safety.allows(p.id, mv.to),
                                    pos.legal(mv),
                                    "{fen}: {}",
                                    mv.label()
                                );
                                tested += 1;
                            }
                        }
                    }
                }
                assert!(tested > 0);
                for p in &mut pos.pieces {
                    p.color = p.color.other();
                    p.at.y = 9 - p.at.y;
                }
                pos.turn = pos.turn.other();
            }
        }
    }

    #[test]
    fn giant_pin_does_not_overflow_or_allow_a_sideways_escape() {
        let mut pos = crate::presets::long_capture(1_000_000);
        pos.pieces[0].at = Square::new(i64::MIN + 4, 0);
        pos.pieces[1].at = Square::new(i64::MIN + 8, 0);
        pos.pieces[2].at = Square::new(i64::MAX - 8, 9);
        pos.pieces[3].at = Square::new(i64::MAX - 4, 0);
        pos.pieces[3].kind = Kind::R;
        pos.validate().unwrap();
        let safety = SliderSafety::new(&pos, &Lines::new(&pos));
        for (to, expected) in [
            (Square::new(i64::MIN + 5, 0), true),
            (Square::new(0, 0), true),
            (Square::new(i64::MAX - 4, 0), true),
            (Square::new(i64::MIN + 8, 1), false),
        ] {
            let mv = Move::new(pos.pieces[1].at, to);
            assert!(pos.pseudo_legal(mv));
            assert_eq!(pos.legal(mv), expected);
            assert_eq!(safety.allows(pos.pieces[1].id, to), expected);
        }
        let fast = generate(&pos, ActionConfig::default());
        let full = generate(
            &pos,
            ActionConfig {
                fast_slider_legality: false,
                ..ActionConfig::default()
            },
        );
        assert_eq!(
            serde_json::to_value(fast.actions).unwrap(),
            serde_json::to_value(full.actions).unwrap()
        );
    }
}

#[cfg(test)]
mod column_tests {
    use super::*;

    fn piece(id: u32, at: Square) -> Piece {
        Piece { id, kind: Kind::N, color: Color::White, at }
    }

    /// Every byte of the 32-bit columns equals the exact macros, including at the +-2^28 edge.
    #[test]
    fn columns_match_exact_relations() {
        let mut rng = Rng(7);
        let mut draw = |scale: u32| {
            let span = 1i64 << scale;
            let mut one = || ((rng.next_u64() % (2 * span as u64 - 1)) as i64 - span + 1).clamp(1 - TINY, TINY - 1);
            Square::new(one(), one())
        };
        for round in 0..4000u32 {
            let scale = 2 + round % 27;
            let edge = Square::new(TINY - 1, 1 - TINY);
            let mut pieces: Vec<Piece> = (0..round % 37).map(|i| piece(i, draw(scale))).collect();
            if round % 5 == 0 { pieces.push(piece(99, edge)); }
            let targets: Vec<&Piece> = pieces.iter().collect();
            let local: Vec<Square> = (0..round % 9).map(|_| draw(2 + round % 5)).collect();
            let sliding: Vec<(Square, u8)> = (0..round % 71).map(|i| (draw(scale), 1 + (i % 3) as u8)).collect();
            let columns = Columns::new(&targets, &local, &sliding).unwrap();
            // Near, aligned and distant destinations.
            for dest in [draw(2), draw(scale), Square::new(1 - TINY, TINY - 1),
                         local.first().copied().unwrap_or(edge), pieces.first().map_or(edge, |p| p.at)] {
                for radius in [1, 2, 8] {
                    let mut want: Vec<i8> = sliding.iter().map(|&(at, mask)| sliding_byte!(i128, dest, at, mask)).collect();
                    for at in pieces.iter().map(|p| p.at).chain(local.iter().copied()) {
                        want.extend(relation_bytes!(i128, dest, at, radius));
                    }
                    let mut got = vec![];
                    columns.append(dest, radius, &mut got);
                    assert_eq!(got, want);
                }
            }
        }
        assert!(Columns::new(&[&piece(0, Square::new(TINY, 0))], &[], &[]).is_none());
        assert!(!tiny(Square::new(0, -TINY)));
    }

    #[test]
    fn cuts_are_the_ordered_set_of_steps() {
        let mut rng = Rng(5);
        let mut cuts = Cuts::new();
        for round in 0..3000u32 {
            let max = 1 + i128::from(rng.next_u64() >> (4 + round % 60));
            cuts.reset(max);
            let mut want = BTreeSet::from([1, max + 1]);
            for _ in 0..round % 40 {
                let t = i128::from(rng.next_u64() >> (4 + rng.next_u64() % 60)) - 3;
                let width = i128::from(rng.next_u64() % 9) - 2;
                if width < 0 { cuts.add(t); } else { cuts.add_range(t, t + width); }
                for t in t..=t + width.max(0) {
                    if t >= 1 && t <= max { want.extend([t, t + 1]); }
                }
            }
            assert_eq!(cuts.finish(), want.into_iter().collect::<Vec<_>>());
        }
    }

    /// Generated actions carry the signature of the reference path, along random games near and far from the origin.
    #[test]
    fn generation_keeps_reference_signatures() {
        let config = ActionConfig::default();
        let mut rng = Rng(11);
        let mut checked = 0;
        for start in crate::presets::all() {
            for shift in [0, 1 << 27, 1 << 40] {
                let mut pos = start.position.clone();
                if shift != 0 && (pos.rules.bounds.is_some() || !pos.castling.is_empty()
                    || pos.pieces.iter().any(|p| p.kind == Kind::P)) {
                    continue; // moving pawns or castling rights would change the rules
                }
                pos.pieces.iter_mut().for_each(|p| p.at = p.at.offset(shift, -shift).unwrap());
                for _ in 0..12 {
                    let set = generate(&pos, config);
                    for a in &set.actions {
                        let mover = pos.at(a.mv.from).unwrap();
                        let want = signature_with_config(&pos, mover, a.mv.to, config);
                        assert_eq!(a.signature[..a.signature.len() - 1], want);
                        checked += 1;
                    }
                    if set.actions.is_empty() { break; }
                    pos = pos.after(set.actions[rng.next_u64() as usize % set.actions.len()].mv);
                }
            }
        }
        assert!(checked > 2000, "{checked}");
    }
}
