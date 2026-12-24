//! Transparent relative features for a small, CPU-trainable policy/value baseline.
//! The full pairwise relations are exported separately; these pooled features are a
//! deliberately compact learned baseline, not a lossless state encoding.
use crate::{actions::Action, chess::*};
use serde::Serialize;
pub const STATE_DIM: usize = 40;
pub const ACTION_DIM: usize = 36;

macro_rules! clear_distances_in {
    ($t:ty, $pieces:expr, $origin:expr) => {{
        let mut nearest = [<$t>::MAX; 9];
        for q in $pieces {
            let dx = q.at.x as $t - $origin.x as $t;
            let dy = q.at.y as $t - $origin.y as $t;
            if (dx != 0 || dy != 0) && (dx == 0 || dy == 0 || dx.abs() == dy.abs()) {
                let i = ((dx.signum() + 1) * 3 + dy.signum() + 1) as usize;
                nearest[i] = nearest[i].min(dx.abs().max(dy.abs()));
            }
        }
        nearest
    }};
}
/// `geometry_attacks` over i64 or i128 differences.
macro_rules! geometry_attacks_in {
    ($t:ty, $piece:expr, $dx:expr, $dy:expr, $clear:expr) => {{
        let (piece, dx, dy): (Piece, $t, $t) = ($piece, $dx, $dy);
        match piece.kind {
            Kind::P => dy == piece.color.forward() as $t && dx.abs() == 1,
            Kind::N => (dx.abs() == 1 && dy.abs() == 2) || (dx.abs() == 2 && dy.abs() == 1),
            Kind::K => dx.abs().max(dy.abs()) == 1,
            Kind::R => (dx == 0 || dy == 0) && $clear,
            Kind::B => dx.abs() == dy.abs() && $clear,
            Kind::Q => $clear,
        }
    }};
}
/// For every piece, whether the moved piece attacks it and it attacks the moved
/// piece (the mover itself records neither), from one nearest-blocker scan around
/// the destination, plus x-ray bits (`XrayMap::through` per direction, packed:
/// 1/2 the mover x-rays the piece through one blocker of its own/the other side,
/// 4/8 the piece x-rays the mover through one blocker of its own/the other side).
/// Generic over i64 (exact when every square is below 2^60, actions::small) and i128.
macro_rules! attack_scan {
    ($t:ty, $pieces:expr, $moved:expr, $out:expr) => {{
        let (pieces, moved): (&[Piece], Piece) = ($pieces, $moved);
        let mut nearest = [<$t>::MAX; 9];
        let mut second = [<$t>::MAX; 9];
        let mut blocker = [Color::White; 9];
        for q in pieces {
            let dx = q.at.x as $t - moved.at.x as $t;
            let dy = q.at.y as $t - moved.at.y as $t;
            if (dx != 0 || dy != 0) && (dx == 0 || dy == 0 || dx.abs() == dy.abs()) {
                let i = ((dx.signum() + 1) * 3 + dy.signum() + 1) as usize;
                let d = dx.abs().max(dy.abs());
                if d < nearest[i] {
                    second[i] = nearest[i];
                    nearest[i] = d;
                    blocker[i] = q.color;
                } else if d < second[i] {
                    second[i] = d;
                }
            }
        }
        for q in pieces {
            if q.id == moved.id {
                $out.push((q.id, false, false, 0));
                continue;
            }
            let dx = q.at.x as $t - moved.at.x as $t;
            let dy = q.at.y as $t - moved.at.y as $t;
            let d = dx.abs().max(dy.abs());
            let aligned = dx == 0 || dy == 0 || dx.abs() == dy.abs();
            let i = ((dx.signum() + 1) * 3 + (dy.signum() + 1)) as usize;
            let clear = aligned && d == nearest[i];
            let mut xray = 0u8;
            if aligned && d == second[i] {
                // Exactly one piece, the nearest in this direction, stands between them.
                if slider(moved.kind) && geometry_attacks_in!($t, moved, dx, dy, true) {
                    xray |= if blocker[i] == moved.color { 1 } else { 2 };
                }
                if slider(q.kind) && geometry_attacks_in!($t, *q, -dx, -dy, true) {
                    xray |= if blocker[i] == q.color { 4 } else { 8 };
                }
            }
            $out.push((
                q.id,
                geometry_attacks_in!($t, moved, dx, dy, clear),
                geometry_attacks_in!($t, *q, -dx, -dy, clear),
                xray,
            ));
        }
    }};
}
fn slider(kind: Kind) -> bool {
    matches!(kind, Kind::R | Kind::B | Kind::Q)
}
/// Exact attacks on occupied squares, one nearest-blocker scan per piece.
pub struct AttackMap {
    data: Vec<bool>,
    by_color: Vec<u8>,
    n: usize,
}
impl AttackMap {
    pub fn new(pos: &Position) -> Self {
        let n = pos.pieces.len();
        let mut data = Vec::with_capacity(n * n);
        let mut by_color = vec![0; n];
        macro_rules! fill {
            ($t:ty) => {
                for p in &pos.pieces {
                    let nearest = clear_distances_in!($t, &pos.pieces, p.at);
                    for (j, q) in pos.pieces.iter().enumerate() {
                        let dx = q.at.x as $t - p.at.x as $t;
                        let dy = q.at.y as $t - p.at.y as $t;
                        let clear = (dx == 0 || dy == 0 || dx.abs() == dy.abs())
                            && dx.abs().max(dy.abs())
                                == nearest[((dx.signum() + 1) * 3 + dy.signum() + 1) as usize];
                        let attacks = geometry_attacks_in!($t, *p, dx, dy, clear);
                        data.push(attacks);
                        if attacks { by_color[j] |= 1 << p.color.index(); }
                    }
                }
            };
        }
        // As in the action/destination scans, coordinates below 2^60 have
        // differences below 2^61; every intermediate is then exact in i64.
        if pos.pieces.iter().all(|p| crate::actions::small(p.at)) {
            fill!(i64);
        } else {
            fill!(i128);
        }
        Self { data, by_color, n }
    }
    pub fn attacks(&self, from: usize, to: usize) -> bool {
        self.data[from * self.n + to]
    }
    pub fn attacked(&self, _pos: &Position, to: usize, color: Color) -> bool {
        self.by_color[to] & (1 << color.index()) != 0
    }
    pub fn in_check(&self, pos: &Position, color: Color) -> bool {
        pos.pieces
            .iter()
            .position(|p| p.color == color && p.kind == Kind::K)
            .is_some_and(|i| self.attacked(pos, i, color.other()))
    }
}
/// Slider attacks through exactly one blocker ("x-rays"), and their king-line
/// consequences: a piece pinned to its own king (the only piece between it and an
/// enemy slider aimed at the king) and a piece behind its own king on a line an
/// enemy slider attacks (a skewer: the king must move, exposing it).
pub struct XrayMap {
    through: Vec<u8>,
    pub pinned: Vec<bool>,
    pub skewered: Vec<bool>,
    n: usize,
}
impl XrayMap {
    pub fn new(pos: &Position) -> Self {
        let n = pos.pieces.len();
        let mut through = vec![0u8; n * n];
        let (mut pinned, mut skewered) = (vec![false; n], vec![false; n]);
        macro_rules! fill {
            ($t:ty) => {{
                for (i, p) in pos.pieces.iter().enumerate() {
                    if !slider(p.kind) {
                        continue;
                    }
                    // Nearest and second-nearest piece along each line the slider moves on.
                    let mut first = [(<$t>::MAX, usize::MAX); 9];
                    let mut second = [(<$t>::MAX, usize::MAX); 9];
                    for (j, q) in pos.pieces.iter().enumerate() {
                        let dx = q.at.x as $t - p.at.x as $t;
                        let dy = q.at.y as $t - p.at.y as $t;
                        if (dx == 0 && dy == 0)
                            || !(dx == 0 || dy == 0 || dx.abs() == dy.abs())
                            || !geometry_attacks_in!($t, *p, dx, dy, true)
                        {
                            continue;
                        }
                        let k = ((dx.signum() + 1) * 3 + dy.signum() + 1) as usize;
                        let d = dx.abs().max(dy.abs());
                        if d < first[k].0 {
                            second[k] = first[k];
                            first[k] = (d, j);
                        } else if d < second[k].0 {
                            second[k] = (d, j);
                        }
                    }
                    for k in 0..9 {
                        let (b, t) = (first[k].1, second[k].1);
                        if t == usize::MAX {
                            continue;
                        }
                        let (blocker, target) = (&pos.pieces[b], &pos.pieces[t]);
                        through[i * n + t] = if blocker.color == p.color { 1 } else { 2 };
                        if blocker.color != p.color && target.color == blocker.color {
                            if blocker.kind == Kind::K {
                                skewered[t] = true;
                            }
                            if target.kind == Kind::K {
                                pinned[b] = true;
                            }
                        }
                    }
                }
            }};
        }
        if pos.pieces.iter().all(|p| crate::actions::small(p.at)) {
            fill!(i64);
        } else {
            fill!(i128);
        }
        Self { through, pinned, skewered, n }
    }
    /// 0: none; 1: `from` x-rays `to` through one blocker of its own side; 2: of the other side.
    pub fn through(&self, from: usize, to: usize) -> u8 {
        self.through[from * self.n + to]
    }
}

/// Both occupied-square maps from one nearest/second-nearest scan per piece.
/// The neural encoder always needs both, so it need not rediscover slider lines.
pub(crate) fn attack_maps(pos: &Position) -> (AttackMap, XrayMap) {
    let n = pos.pieces.len();
    let mut data = Vec::with_capacity(n * n);
    let mut by_color = vec![0; n];
    let mut through = vec![0; n * n];
    let (mut pinned, mut skewered) = (vec![false; n], vec![false; n]);
    macro_rules! fill {
        ($t:ty) => {{
            for (i, p) in pos.pieces.iter().enumerate() {
                let mut first = [(<$t>::MAX, usize::MAX); 9];
                let mut second = [<$t>::MAX; 9];
                for (j, q) in pos.pieces.iter().enumerate() {
                    let dx = q.at.x as $t - p.at.x as $t;
                    let dy = q.at.y as $t - p.at.y as $t;
                    if (dx != 0 || dy != 0) && (dx == 0 || dy == 0 || dx.abs() == dy.abs()) {
                        let k = ((dx.signum() + 1) * 3 + dy.signum() + 1) as usize;
                        let d = dx.abs().max(dy.abs());
                        if d < first[k].0 {
                            second[k] = first[k].0;
                            first[k] = (d, j);
                        } else if d < second[k] {
                            second[k] = d;
                        }
                    }
                }
                for (j, q) in pos.pieces.iter().enumerate() {
                    let dx = q.at.x as $t - p.at.x as $t;
                    let dy = q.at.y as $t - p.at.y as $t;
                    let d = dx.abs().max(dy.abs());
                    let aligned = dx == 0 || dy == 0 || dx.abs() == dy.abs();
                    let k = ((dx.signum() + 1) * 3 + dy.signum() + 1) as usize;
                    let clear = aligned && d == first[k].0;
                    let attacks = geometry_attacks_in!($t, *p, dx, dy, clear);
                    data.push(attacks);
                    if attacks { by_color[j] |= 1 << p.color.index(); }
                    if slider(p.kind) && aligned && d == second[k]
                        && geometry_attacks_in!($t, *p, dx, dy, true)
                    {
                        let b = first[k].1;
                        let blocker = &pos.pieces[b];
                        through[i * n + j] = if blocker.color == p.color { 1 } else { 2 };
                        if blocker.color != p.color && q.color == blocker.color {
                            if blocker.kind == Kind::K { skewered[j] = true; }
                            if q.kind == Kind::K { pinned[b] = true; }
                        }
                    }
                }
            }
        }};
    }
    if pos.pieces.iter().all(|p| crate::actions::small(p.at)) {
        fill!(i64);
    } else {
        fill!(i128);
    }
    (AttackMap { data, by_color, n }, XrayMap { through, pinned, skewered, n })
}

pub fn state(pos: &Position) -> Vec<f32> {
    state_with_attacks(pos, &AttackMap::new(pos))
}

pub fn state_with_attacks(pos: &Position, attacks: &AttackMap) -> Vec<f32> {
    let mut f = vec![0.; STATE_DIM];
    f[0] = 1.;
    for p in &pos.pieces {
        let side = if p.color == pos.turn { 0 } else { 1 };
        f[1 + side * 6 + p.kind.index()] += 0.125;
    }
    for side in 0..2 {
        let c = if side == 0 {
            pos.turn
        } else {
            pos.turn.other()
        };
        let base = 13 + side * 10;
        f[base] = if attacks.in_check(pos, c) { 1. } else { 0. };
        if let Some(k) = pos.king(c) {
            let mut escapes = 0.;
            let mut after = Vec::with_capacity(pos.pieces.len());
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    if let Some(s) = k.offset(dx, dy)
                        && pos.rules.contains(s)
                        && !pos.at(s).is_some_and(|p| p.color == c || p.kind == Kind::K)
                        // Vacate the origin and remove any captured piece before
                        // testing attacks: the king can otherwise hide an x-ray.
                        && {
                            pos.pieces_after(Move::new(k, s), &mut after);
                            !attacked_in(&after, s, c.other())
                        }
                    {
                        escapes += 1.;
                    }
                }
            }
            f[base + 1] = escapes / 8.;
            for p in pos.pieces.iter().filter(|p| p.kind != Kind::K) {
                let dx = p.at.x as i128 - k.x as i128;
                let dy = p.at.y as i128 - k.y as i128;
                let friendly = if p.color == c { 2 } else { 5 };
                if dx == 0 || dy == 0 {
                    f[base + friendly] += 0.125;
                }
                if dx.abs() == dy.abs() {
                    f[base + friendly + 1] += 0.125;
                }
                if dx.abs().max(dy.abs()) <= 2 {
                    f[base + friendly + 2] += 0.125;
                }
            }
            f[base + 8] = pos
                .pieces
                .iter()
                .filter(|p| p.color == c && p.kind == Kind::P)
                .map(|p| {
                    let d = (pos.rules.promotion(c) as i128 - p.at.y as i128) * c.forward() as i128;
                    if d >= 0 { 1. / (1. + d as f32) } else { 0. }
                })
                .sum::<f32>()
                / 8.;
            f[base + 9] = pos
                .pieces
                .iter()
                .enumerate()
                .filter(|(i, p)| {
                    p.color == c && p.kind != Kind::K && attacks.attacked(pos, *i, c.other())
                })
                .map(|(_, p)| p.kind.value() as f32 / 900.)
                .sum::<f32>()
                / 8.;
        }
    }
    f[33] = pos.halfmove.min(100) as f32 / 100.;
    for p in &pos.pieces {
        for q in &pos.pieces {
            if p.id >= q.id {
                continue;
            }
            let dx = p.at.x as i128 - q.at.x as i128;
            let dy = p.at.y as i128 - q.at.y as i128;
            f[34] += if dx == 0 || dy == 0 { 1. / 64. } else { 0. };
            f[35] += if dx.abs() == dy.abs() { 1. / 64. } else { 0. };
            f[36] += if dx.abs().max(dy.abs()) <= 2 {
                1. / 64.
            } else {
                0.
            };
        }
    }
    f[37] = if pos.rules.bounds.is_some() { 1. } else { 0. };
    f[38] = pos
        .castling
        .chars()
        .filter(|r| r.is_uppercase() == (pos.turn == Color::White))
        .count() as f32
        / 2.;
    f[39] = pos
        .castling
        .chars()
        .filter(|r| r.is_uppercase() != (pos.turn == Color::White))
        .count() as f32
        / 2.;
    f
}

pub fn action(pos: &Position, a: &Action) -> Vec<f32> {
    let turn = pos.turn;
    action_with_attacks(
        pos,
        a,
        pos.in_check(turn),
        [pos.king(turn.other()), pos.king(turn)],
    )
    .0
}

pub fn action_with_attacks(
    pos: &Position,
    a: &Action,
    in_check_now: bool,
    kings: [Option<Square>; 2],
) -> (Vec<f32>, Vec<(u32, bool, bool, u8)>) {
    action_with_attacks_into(pos, a, in_check_now, kings, &mut Vec::new())
}

/// `action_with_attacks` with a reused buffer for the post-move piece list,
/// instead of cloning a whole Position for every candidate action.
pub fn action_with_attacks_into(
    pos: &Position,
    a: &Action,
    in_check_now: bool,
    kings: [Option<Square>; 2],
    next: &mut Vec<Piece>,
) -> (Vec<f32>, Vec<(u32, bool, bool, u8)>) {
    let mut attacks = Vec::with_capacity(pos.pieces.len());
    let f = action_reusing(pos, a, in_check_now, kings, next, &mut attacks);
    (f.to_vec(), attacks)
}
pub fn action_reusing(
    pos: &Position,
    a: &Action,
    in_check_now: bool,
    kings: [Option<Square>; 2],
    next: &mut Vec<Piece>,
    piece_attacks: &mut Vec<(u32, bool, bool, u8)>,
) -> [f32; ACTION_DIM] {
    let p = pos.at(a.mv.from).unwrap();
    let mut f = action_base(pos, a, p, in_check_now, kings);
    piece_attacks.clear();
    // Apply once, then query the resulting geometry, rather than treating the
    // departure square as an accidental blocker of its own destination.
    pos.pieces_after(a.mv, next);
    let next: &[Piece] = next;
    let moved = *next.iter().find(|q| q.at == a.mv.to).unwrap();
    // The moved piece is at the destination; every other square is a piece's
    // current square (castling moves the rook next to the king).
    if crate::actions::small(a.mv.to) && next.iter().all(|q| crate::actions::small(q.at)) {
        attack_scan!(i64, next, moved, piece_attacks);
    } else {
        attack_scan!(i128, next, moved, piece_attacks);
    }
    let mut contacts = Contacts::default();
    for (q, &(_, mover_attacks_q, q_attacks_mover, _)) in next.iter().zip(piece_attacks.iter()) {
        if q.id == p.id {
            continue;
        }
        debug_assert_eq!(mover_attacks_q, attacks_in(next, moved, q.at));
        debug_assert_eq!(q_attacks_mover, attacks_in(next, *q, moved.at));
        contacts.add(q, p.color, mover_attacks_q, q_attacks_mover);
    }
    contacts.write(&mut f);
    f
}

/// Attack aggregates of a played move: features 13..=19. Pieces must be added in board order.
#[derive(Default)]
pub struct Contacts {
    attacked: bool,
    defended: bool,
    count: u32,
    best: i32,
    second: i32,
    own: f32,
}
impl Contacts {
    pub fn add(&mut self, q: &Piece, mover: Color, mover_attacks_q: bool, q_attacks_mover: bool) {
        if q_attacks_mover {
            self.attacked |= q.color != mover;
            self.defended |= q.color == mover;
        }
        if mover_attacks_q {
            let v = q.kind.value();
            if q.color == mover {
                self.own += v as f32 / 900.;
                return;
            }
            self.count += 1;
            if v > self.best {
                self.second = self.best;
                self.best = v;
            } else if v > self.second {
                self.second = v;
            }
        }
    }
    pub fn write(&self, f: &mut [f32; ACTION_DIM]) {
        f[13] = f32::from(self.attacked);
        f[14] = f32::from(self.defended);
        f[15] = self.best as f32 / 900.;
        f[16] = self.second as f32 / 900.;
        f[17] = self.count as f32 / 8.;
        f[18] = f32::from(self.count >= 2);
        f[19] = self.own;
    }
}

/// Action features that need no attack scan: all but 13..=19.
pub fn action_base(
    pos: &Position,
    a: &Action,
    p: Piece,
    in_check_now: bool,
    kings: [Option<Square>; 2],
) -> [f32; ACTION_DIM] {
    let mut f = [0.; ACTION_DIM];
    f[0] = 1.;
    f[1 + p.kind.index()] = 1.;
    f[7] = a.capture.map_or(0., |k| k.value() as f32 / 900.);
    f[8] = f32::from(a.capture.is_some());
    f[9] = f32::from(a.gives_check);
    f[10] = a.mv.promotion.map_or(0., |k| k.value() as f32 / 900.);
    let dist = a.mv.from.distance(a.mv.to);
    f[11] = f32::from(dist <= 2);
    f[12] = f32::from(dist > 16);
    f[20] = f32::from(in_check_now);
    for (i, k_opt) in kings.into_iter().enumerate() {
        if let Some(k) = k_opt {
            let dx = a.mv.to.x as i128 - k.x as i128;
            let dy = a.mv.to.y as i128 - k.y as i128;
            let b = 21 + i * 4;
            f[b] = f32::from(dx == 0 || dy == 0);
            f[b + 1] = f32::from(dx.abs() == dy.abs());
            f[b + 2] = f32::from(dx.abs() == 1 || dy.abs() == 1);
            f[b + 3] = 1. / (1. + dx.abs().max(dy.abs()).min(3) as f32);
        }
    }
    f[29] = p.kind.value() as f32 / 900.;
    f[30] = f32::from(a.mv.from.x == a.mv.to.x);
    f[31] = f32::from(a.mv.from.y == a.mv.to.y);
    let rep = pos.repetition_count_after(a.mv);
    let ep_capture = p.kind == Kind::P
        && pos.ep == Some(a.mv.to)
        && pos.at(a.mv.to).is_none()
        && a.mv.from.x != a.mv.to.x;
    let castling = p.kind == Kind::K && dist == 2;
    f[32] = f32::from(rep >= 1);
    f[33] = f32::from(rep >= 2);
    f[34] = f32::from(ep_capture);
    f[35] = f32::from(castling);
    f
}
pub fn heuristic_policy(f: &[f32]) -> f32 {
    3. * f[7] + 0.5 * f[8] + 1.2 * f[9] + 3. * f[10] - 2. * f[13] * f[29]
        + 0.2 * f[14]
        + 0.6 * f[15]
        + 0.8 * f[16]
        + 0.3 * f[22]
        + 0.15 * f[23]
}
pub fn evaluate(pos: &Position) -> f32 {
    let f = state(pos);
    let mut score = 0.;
    for p in &pos.pieces {
        let sign = if p.color == pos.turn { 1. } else { -1. };
        score += sign * p.kind.value() as f32;
        if p.kind != Kind::K && pos.attacked(p.at, p.color.other()) && !pos.attacked(p.at, p.color)
        {
            score -= sign * p.kind.value() as f32 * 0.12;
        }
    }
    score += 30. * (f[14] - f[24]) + 15. * (f[28] - f[18]) + 30. * (f[21] - f[31]);
    (score / 700.).tanh()
}

#[derive(Serialize)]
pub struct Relation {
    pub from: u32,
    pub to: u32,
    pub same_file: bool,
    pub same_rank: bool,
    pub diagonal: bool,
    pub direction: [i8; 2],
    pub diagonal_order: [i8; 2],
    pub local_offset: Option<[i64; 2]>,
    pub same_square_color: bool,
    pub attacks: bool,
}
pub fn relations(pos: &Position, radius: i64) -> Vec<Relation> {
    let mut result = Vec::new();
    for p in &pos.pieces {
        for q in &pos.pieces {
            if p.id == q.id {
                continue;
            }
            let dx = q.at.x as i128 - p.at.x as i128;
            let dy = q.at.y as i128 - p.at.y as i128;
            result.push(Relation {
                from: p.id,
                to: q.id,
                same_file: dx == 0,
                same_rank: dy == 0,
                diagonal: dx.abs() == dy.abs(),
                direction: [dx.signum() as i8, dy.signum() as i8],
                diagonal_order: [(dx - dy).signum() as i8, (dx + dy).signum() as i8],
                local_offset: (dx.abs().max(dy.abs()) <= radius as i128)
                    .then_some([dx as i64, dy as i64]),
                same_square_color: (dx + dy).rem_euclid(2) == 0,
                attacks: pos.attacks(*p, q.at),
            });
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_maps_match_rule_attacks_and_separate_xray_scans() {
        let mut starts: Vec<_> = crate::presets::all().into_iter().map(|p| p.position).collect();
        starts.push(crate::presets::long_capture(i64::MAX - 4));
        for x in [-(1 << 60), (1 << 60) - 1, 1 << 60] {
            let mut pos = crate::presets::long_capture(1000);
            for p in &mut pos.pieces { p.at.x += x; }
            starts.push(pos);
        }
        let mut rng = crate::actions::Rng(19);
        let mut checked = 0;
        for mut pos in starts {
            for _ in 0..24 {
                let (attacks, xrays) = attack_maps(&pos);
                let separate = XrayMap::new(&pos);
                assert_eq!(xrays.pinned, separate.pinned);
                assert_eq!(xrays.skewered, separate.skewered);
                for (i, p) in pos.pieces.iter().enumerate() {
                    for (j, q) in pos.pieces.iter().enumerate() {
                        assert_eq!(attacks.attacks(i, j), pos.attacks(*p, q.at));
                        assert_eq!(xrays.through(i, j), separate.through(i, j));
                        checked += 1;
                    }
                    for color in [Color::White, Color::Black] {
                        assert_eq!(attacks.attacked(&pos, i, color), pos.attacked(p.at, color));
                    }
                }
                let set = crate::actions::generate(&pos, Default::default());
                if set.actions.is_empty() || pos.status_with_moves(true).state != "playing" {
                    break;
                }
                pos = pos.after(set.actions[rng.next_u64() as usize % set.actions.len()].mv);
            }
        }
        assert!(checked > 20_000, "{checked}");
    }
}
