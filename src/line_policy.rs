//! Sparse per-action geometry for the line policy head: the first two occupants on
//! both sides of the four lines through each destination, read after the move
//! (mover lifted, capture removed, castling rook moved), with their distances and
//! exact attack bits, plus knight contacts and king-relative progress. Piece ids
//! are lookup indices (1-based, 0 = none). Replaces the (action, piece) relations.
use crate::{actions::Action, chess::*, features::{self, ACTION_DIM}};

pub const STEP_DIM: usize = 8;
pub const EXTRA_DIM: usize = 32;
/// Near slots: 1/d, adjacent, mover attacks it, it attacks the destination.
/// Far slots: 1/d, mover x-rays it, it x-rays the destination.
pub const SLOT_DIM: usize = 8 * 4 + 8 * 3;
pub const GEOMETRY_DIM: usize = STEP_DIM + EXTRA_DIM + SLOT_DIM;
/// Two most valuable enemies attacked, cheapest enemy attacker, cheapest defender.
pub const CONTACTS: usize = 4;

pub type Record = [u8; 4];
type Point = [i128; 4];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lines {
    /// Distinct ordered line records of this board; row 0 is the empty line.
    pub records: Vec<Record>,
    /// Per piece: records of its four lines with the piece itself lifted.
    pub lift: Vec<[u16; 4]>,
    /// Per action: records of the destination's four lines.
    pub lines: Vec<[u16; 4]>,
    pub capture: Vec<u8>,
    pub contacts: Vec<[u8; CONTACTS]>,
    pub geometry: Vec<[f32; GEOMETRY_DIM]>,
    /// The ordinary action features (features::action_reusing), without its attack scan.
    pub actions: Vec<[f32; ACTION_DIM]>,
    /// After `halve`: each action's `actions` then `geometry` as bfloat16 bits, row by row.
    pub half: Vec<i16>,
}
pub const FEATURE_DIM: usize = ACTION_DIM + GEOMETRY_DIM;
/// Round to nearest, ties to even, as the device's own float32 -> bfloat16 cast.
#[inline]
pub fn bf16(x: f32) -> i16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as i16
}
impl Lines {
    /// Replaces the float rows by the half-width rows that search sends to the device.
    pub fn halve(&mut self) {
        let mut half = vec![0; self.actions.len() * FEATURE_DIM];
        for ((out, a), g) in half.chunks_exact_mut(FEATURE_DIM).zip(&self.actions).zip(&self.geometry) {
            let (first, second) = out.split_at_mut(ACTION_DIM);
            first.iter_mut().zip(a).for_each(|(to, v)| *to = bf16(*v));
            second.iter_mut().zip(g).for_each(|(to, v)| *to = bf16(*v));
        }
        (self.half, self.actions, self.geometry) = (half, vec![], vec![]);
    }
}

fn xy(x: i128, y: i128) -> Point {
    [x, y, x - y, x + y]
}
fn distance(a: Point, b: Point) -> i128 {
    (a[0] - b[0]).abs().max((a[1] - b[1]).abs())
}

/// Order- and parity-preserving compressed coordinate along one line family.
struct Axis {
    anchors: Vec<i128>,
    codes: Vec<i128>,
}
impl Axis {
    fn new(board: &[Point], axis: usize) -> Self {
        let mut anchors: Vec<_> = board.iter().map(|p| p[axis]).collect();
        anchors.sort_unstable();
        anchors.dedup();
        let mut codes = vec![0];
        for pair in anchors.windows(2) {
            let d = pair[1] - pair[0];
            codes.push(codes.last().unwrap() + d.min(20 - d % 2));
        }
        Self { anchors, codes }
    }
    fn code(&self, x: i128) -> i128 {
        let i = self.anchors.partition_point(|&v| v < x);
        if i < self.anchors.len() && self.anchors[i] - x <= 8 {
            return self.codes[i] - (self.anchors[i] - x);
        }
        if i == 0 {
            return -10 + (self.anchors[0] - x) % 2;
        }
        let d = x - self.anchors[i - 1];
        self.codes[i - 1] + d.min(10 - d % 2)
    }
}

/// Does `kind` attack along `axis` (0 file, 1 rank, 2 and 3 diagonals) at distance
/// `d`? `forward` is the signed forward step from the attacker to the target.
fn attacks(kind: Kind, axis: usize, d: i128, forward: i128) -> bool {
    match kind {
        Kind::Q => true,
        Kind::R => axis < 2,
        Kind::B => axis >= 2,
        Kind::K => d == 1,
        Kind::P => axis >= 2 && d == 1 && forward == 1,
        Kind::N => false,
    }
}
fn slides(kind: Kind, axis: usize) -> bool {
    match kind {
        Kind::Q => true,
        Kind::R => axis < 2,
        Kind::B => axis >= 2,
        _ => false,
    }
}
fn worth(kind: Kind) -> i32 {
    if kind == Kind::K { 10_000 } else { kind.value() as i32 }
}

struct Records {
    /// Open-addressed map from a record to its row (few hundred entries at most).
    slots: Vec<u16>,
    rows: Vec<Record>,
}
impl Records {
    fn new() -> Self {
        Self { slots: vec![0; 1024], rows: vec![[0; 4]] }
    }
    fn add(&mut self, record: Record) -> u16 {
        if record == [0; 4] {
            return 0;
        }
        let mut at = (u32::from_le_bytes(record).wrapping_mul(0x9E37_79B1) >> 20) as usize;
        loop {
            at &= self.slots.len() - 1;
            match self.slots[at] {
                0 => {
                    if self.rows.len() * 2 >= self.slots.len() {
                        self.grow();
                        return self.add(record);
                    }
                    self.rows.push(record);
                    self.slots[at] = (self.rows.len() - 1) as u16;
                    return self.slots[at];
                }
                i if self.rows[i as usize] == record => return i,
                _ => at += 1,
            }
        }
    }
    fn grow(&mut self) {
        let size = self.slots.len() * 2;
        assert!(size <= 1 << 17, "line records exceed u16");
        self.slots = vec![0; size];
        for (i, r) in self.rows.iter().enumerate().skip(1) {
            let mut at = (u32::from_le_bytes(*r).wrapping_mul(0x9E37_79B1) >> 20) as usize & (size - 1);
            while self.slots[at] != 0 {
                at = (at + 1) & (size - 1);
            }
            self.slots[at] = i as u16;
        }
    }
}

/// The board as i32 columns when every coordinate is within +-2^28 (sums then fit exactly).
struct Columns {
    x: Vec<i32>,
    y: Vec<i32>,
}
const TINY: i128 = 1 << 28;
/// Marks of one destination: 1 = shares a line with the piece, 2 = a knight's move away.
type Marks = [u8; 256];
impl Columns {
    fn new(board: &[Point]) -> Option<Self> {
        board.iter().all(|p| p[0].abs() < TINY && p[1].abs() < TINY).then(|| Self {
            x: board.iter().map(|p| p[0] as i32).collect(),
            y: board.iter().map(|p| p[1] as i32).collect(),
        })
    }
    fn mark(&self, to: Point, marks: &mut Marks) -> bool {
        if to[0].abs() >= TINY || to[1].abs() >= TINY {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2. Same integer code, wider registers.
            unsafe { self.mark_avx2(to[0] as i32, to[1] as i32, marks) };
            return true;
        }
        self.mark_portable(to[0] as i32, to[1] as i32, marks);
        true
    }
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn mark_avx2(&self, tx: i32, ty: i32, marks: &mut Marks) {
        self.mark_portable(tx, ty, marks);
    }
    #[inline(always)]
    fn mark_portable(&self, tx: i32, ty: i32, marks: &mut Marks) {
        for ((mark, &x), &y) in marks.iter_mut().zip(&self.x).zip(&self.y) {
            let (dx, dy) = ((x - tx).abs(), (y - ty).abs());
            let line = (dx == 0) | (dy == 0) | (dx == dy);
            let knight = ((dx == 1) & (dy == 2)) | ((dx == 2) & (dy == 1));
            *mark = u8::from(line) | u8::from(knight) << 1;
        }
    }
}
/// Calls `f` for every marked piece in board order.
fn each_marked(marks: &Marks, count: usize, bit: u8, mut f: impl FnMut(usize)) {
    let wanted = u64::from_le_bytes([bit; 8]);
    for (word, bytes) in marks[..count.next_multiple_of(8)].chunks_exact(8).enumerate() {
        let mut hits = u64::from_le_bytes(bytes.try_into().unwrap()) & wanted;
        while hits != 0 {
            let j = word * 8 + hits.trailing_zeros() as usize / 8;
            if j < count {
                f(j);
            }
            hits &= hits - 1;
        }
    }
}

struct Near {
    ids: [Record; 4],
    distance: [[i128; 4]; 4],
}
/// Slots per line: near and far on the negative side, then on the positive side.
/// `marks` limits the scan to the pieces on these lines; a castling rook has moved, so then it is not used.
fn scan(point: Point, board: &[Point], skip: usize, taken: usize, rook: Option<(usize, Point)>, marks: Option<&Marks>) -> Near {
    let mut near = Near { ids: [[0; 4]; 4], distance: [[i128::MAX; 4]; 4] };
    let visit = |j: usize| {
        let before = board[j];
        if j == skip || j == taken {
            return;
        }
        let q = match rook {
            Some((id, to)) if id == j => to,
            _ => before,
        };
        let Some(axis) = (0..4).find(|&a| point[a] == q[a]) else {
            return;
        };
        let k = usize::from(axis == 0);
        let step = q[k] - point[k];
        let slot = 2 * usize::from(step > 0);
        let d = step.abs();
        let (ds, ids) = (&mut near.distance[axis], &mut near.ids[axis]);
        if d < ds[slot] {
            (ds[slot + 1], ids[slot + 1]) = (ds[slot], ids[slot]);
            (ds[slot], ids[slot]) = (d, j as u8 + 1);
        } else if d < ds[slot + 1] {
            (ds[slot + 1], ids[slot + 1]) = (d, j as u8 + 1);
        }
    };
    match marks.filter(|_| rook.is_none()) {
        Some(marks) => each_marked(marks, board.len(), 1, visit),
        None => (0..board.len()).for_each(visit),
    }
    near
}

pub fn encode(p: &Position, actions: &[Action], from: &[usize], in_check: bool) -> Result<Lines, String> {
    encode_with(p, actions, from, in_check, true)
}
/// `columns = false` keeps every scan on the exact 128-bit path (the reference for tests).
fn encode_with(p: &Position, actions: &[Action], from: &[usize], in_check: bool, columns: bool) -> Result<Lines, String> {
    if p.pieces.len() > 254 {
        return Err("line features support at most 254 pieces".into());
    }
    let fw = p.turn.forward() as i128;
    let point = |s: Square| xy(s.x as i128, s.y as i128 * fw);
    let board: Vec<_> = p.pieces.iter().map(|v| point(v.at)).collect();
    let axes: [Axis; 4] = std::array::from_fn(|a| Axis::new(&board, a));
    let code = |q: Point| -> Point { std::array::from_fn(|a| axes[a].code(q[a])) };
    let codes: Vec<_> = board.iter().copied().map(code).collect();
    let king = |c| p.pieces.iter().position(|v| v.kind == Kind::K && v.color == c).ok_or("missing king");
    let (own, enemy) = (king(p.turn)?, king(p.turn.other())?);
    let columns = columns.then(|| Columns::new(&board)).flatten();
    let mut marks: Marks = [0; 256];
    let mut table = Records::new();
    let mut out = Lines::default();
    for (i, &q) in board.iter().enumerate() {
        let near = scan(q, &board, i, usize::MAX, None, None);
        out.lift.push(std::array::from_fn(|a| table.add(near.ids[a])));
    }
    let n = actions.len();
    out.lines.reserve(n);
    out.capture.reserve(n);
    out.contacts.reserve(n);
    out.geometry.reserve(n);
    out.actions.reserve(n);
    let kings = [Some(p.pieces[enemy].at), Some(p.pieces[own].at)];
    for (act, &idx) in actions.iter().zip(from) {
        let (to, origin, mover) = (point(act.mv.to), board[idx], &p.pieces[idx]);
        let kind = act.mv.promotion.unwrap_or(mover.kind);
        let (dx, dy) = (to[0] - origin[0], to[1] - origin[1]);
        let d = distance(to, origin);
        let shift = d.ilog2().saturating_sub(7);
        let mut g = [0f32; GEOMETRY_DIM];
        g[..STEP_DIM].copy_from_slice(&[
            dx.signum() as f32,
            dy.signum() as f32,
            shift as f32 / 56.,
            (d >> shift) as f32 / 255.,
            (1. / d as f64) as f32,
            (d % 2) as f32,
            d.min(8) as f32 / 8.,
            ((d as f64).log2() / 16.) as f32,
        ]);
        let mut taken = board.iter().position(|&q| q == to);
        if mover.kind == Kind::P && dx != 0 && taken.is_none() {
            let passed = xy(to[0], to[1] - 1);
            taken = Some(board.iter().position(|&q| q == passed).ok_or("invalid en passant")?);
        }
        let rook = if mover.kind == Kind::K && dx.abs() == 2 {
            let corner = xy(if dx > 0 { 8 } else { 1 }, origin[1]);
            let id = board.iter().position(|&q| q == corner).ok_or("missing castling rook")?;
            Some((id, xy(if dx > 0 { 6 } else { 4 }, origin[1])))
        } else {
            None
        };
        let taken_at = taken.unwrap_or(usize::MAX);
        // Squares outside the 32-bit range take the exact path without marks.
        let marked = columns.as_ref().is_some_and(|c| c.mark(to, &mut marks));
        let near = scan(to, &board, idx, taken_at, rook, marked.then_some(&marks));
        let extra = &mut g[STEP_DIM..STEP_DIM + EXTRA_DIM];
        let c = code(to);
        for k in 0..4 {
            extra[k] = c[k] as f32 / 128.;
            extra[4 + k] = (c[k] - codes[idx][k]) as f32 / 64.;
        }
        for (offset, j) in [(8, own), (14, enemy)] {
            let d = distance(to, board[j]);
            for k in 0..4 {
                extra[offset + k] = (c[k] - codes[j][k]) as f32 / 64.;
            }
            extra[offset + 4] = (1. / (1 + d) as f64) as f32;
            extra[offset + 5] = (((1 + d) as f64).log2() / 16.) as f32;
        }
        // Contacts: (worth, id); targets descending, attackers and defenders ascending.
        let (mut first, mut second, mut attacker, mut defender) =
            ((0, 0u8), (0, 0u8), (i32::MAX, 0u8), (i32::MAX, 0u8));
        // Bit sets of the pieces the mover attacks and of those attacking its destination.
        let mut touched = [[0u64; 4]; 2];
        let mut contact = |j: usize, hits: bool, hit: bool| {
            touched[0][j / 64] |= u64::from(hits) << (j % 64);
            touched[1][j / 64] |= u64::from(hit) << (j % 64);
            let q = &p.pieces[j];
            let v = (worth(q.kind), j as u8 + 1);
            let foe = q.color != p.turn;
            if hits && foe {
                if v.0 > first.0 {
                    (second, first) = (first, v);
                } else if v.0 > second.0 {
                    second = v;
                }
            }
            if hit {
                let slot = if foe { &mut attacker } else { &mut defender };
                if v.0 < slot.0 {
                    *slot = v;
                }
            }
        };
        let mut jump = |j: usize| {
            let q = board[j];
            let (x, y) = ((q[0] - to[0]).abs(), (q[1] - to[1]).abs());
            if j != idx && j != taken_at && ((x == 1 && y == 2) || (x == 2 && y == 1)) {
                let q = &p.pieces[j];
                extra[20 + 6 * usize::from(q.color != p.turn) + q.kind.index()] += 1.;
                contact(j, kind == Kind::N, q.kind == Kind::N);
            }
        };
        if marked {
            each_marked(&marks, board.len(), 2, &mut jump);
        } else {
            (0..board.len()).for_each(&mut jump);
        }
        let slots = &mut g[STEP_DIM + EXTRA_DIM..];
        for axis in 0..4 {
            for side in 0..2 {
                let (at, id) = (2 * side, near.ids[axis][2 * side]);
                let base = (2 * axis + side) * 4;
                if id != 0 {
                    let (j, d) = (id as usize - 1, near.distance[axis][at]);
                    let q = &p.pieces[j];
                    let sign = if side == 1 { 1 } else { -1 };
                    // Forward step from the destination to this occupant (y grows forward
                    // for the mover; on diagonal x - y, x and y grow together).
                    let up = match axis { 0 | 2 => sign, 3 => -sign, _ => 0 };
                    let hits = attacks(kind, axis, d, up);
                    let hit = attacks(q.kind, axis, d, if q.color == p.turn { -up } else { up });
                    slots[base] = (1. / d as f64) as f32;
                    slots[base + 1] = f32::from(d == 1);
                    slots[base + 2] = f32::from(hits);
                    slots[base + 3] = f32::from(hit);
                    contact(j, hits, hit);
                }
                let far = near.ids[axis][at + 1];
                if far != 0 {
                    let base = 32 + (2 * axis + side) * 3;
                    slots[base] = (1. / near.distance[axis][at + 1] as f64) as f32;
                    slots[base + 1] = f32::from(slides(kind, axis));
                    slots[base + 2] = f32::from(slides(p.pieces[far as usize - 1].kind, axis));
                }
            }
        }
        out.lines.push(std::array::from_fn(|a| table.add(near.ids[a])));
        out.capture.push(taken.map_or(0, |j| j as u8 + 1));
        out.contacts.push([first.1, second.1, attacker.1, defender.1]);
        out.geometry.push(g);
        let mut f = features::action_base(p, act, *mover, in_check, kings);
        let mut contacts = features::Contacts::default();
        for word in 0..4 {
            let mut bits = touched[0][word] | touched[1][word];
            while bits != 0 {
                let (j, bit) = (word * 64 + bits.trailing_zeros() as usize, bits & bits.wrapping_neg());
                contacts.add(&p.pieces[j], p.turn, touched[0][word] & bit != 0, touched[1][word] & bit != 0);
                bits ^= bit;
            }
        }
        contacts.write(&mut f);
        out.actions.push(f);
    }
    out.records = table.rows;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::{ActionConfig, generate};

    /// The 32-bit scan gives exactly the 128-bit results along pseudo-random games, castling
    /// included, and on boards whose pieces straddle the +-2^28 limit.
    #[test]
    fn columns_match_the_exact_scan() {
        let mut state = 0x1234_5678_9abc_def1u64;
        let mut draw = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        let (mut checked, mut with_columns) = (0, 0);
        for start in crate::presets::all() {
            for spread in [1, 1 << 24, 1 << 27, 1 << 30] {
                let mut p = start.position.clone();
                if spread > 1 {
                    // Spread the pieces that no rule ties to a rank or file.
                    if p.rules.bounds.is_some() || !p.castling.is_empty() { continue; }
                    for q in p.pieces.iter_mut().filter(|q| q.kind != Kind::P && q.kind != Kind::K) {
                        q.at = Square::new(q.at.x * spread, q.at.y * spread);
                    }
                    if p.validate().is_err() || p.in_check(p.turn.other()) { continue; }
                }
                for _ in 0..30 {
                    let set = generate(&p, ActionConfig { describe: false, ..Default::default() });
                    if set.actions.is_empty() { break; }
                    let from: Vec<_> = set.actions.iter().map(|a| p.pieces.iter().position(|q| q.id == a.piece_id).unwrap()).collect();
                    let check = p.in_check(p.turn);
                    let fast = encode(&p, &set.actions, &from, check).unwrap();
                    assert_eq!(fast, encode_with(&p, &set.actions, &from, check, false).unwrap());
                    checked += from.len();
                    let fw = p.turn.forward() as i128;
                    let board: Vec<_> = p.pieces.iter().map(|v| xy(v.at.x as i128, v.at.y as i128 * fw)).collect();
                    with_columns += usize::from(Columns::new(&board).is_some()) * from.len();
                    p = p.after(set.actions[draw(set.actions.len())].mv);
                }
            }
        }
        assert!(with_columns > 10_000 && checked > with_columns, "{with_columns} of {checked}");
    }
}
