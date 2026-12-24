//! Conservative mating-material adjudication for this engine's ordinary pieces.
//!
//! These are material-class rules, not a search proving a particular position
//! drawn. An unrecognised class stays playable. No opponent code or scenario
//! database is linked or imported. See MATERIAL_RULES_V2.md for scope and checks.
use crate::chess::{Kind, Position};

// v3 retains ordinary-material-v2 adjudication and fixes legal EP promotion
// identity. Old replay must not be relabelled under the corrected rules.
pub const RULES_VERSION: &str = "ordinary-rules-v3";

#[derive(Clone, Copy, Default)]
struct Army {
    queens: usize,
    rooks: usize,
    knights: usize,
    bishops: [usize; 2],
    pawns: usize,
}
impl Army {
    fn bishops(self) -> usize {
        self.bishops[0] + self.bishops[1]
    }
    fn minors(self) -> usize {
        self.knights + self.bishops()
    }
    fn pieces(self) -> usize {
        self.queens + self.rooks + self.minors() + self.pawns
    }
    fn bishop_max(self) -> usize {
        self.bishops[0].max(self.bishops[1])
    }
    fn bishop_min(self) -> usize {
        self.bishops[0].min(self.bishops[1])
    }
    // A lone heavy piece's opposing blockers cannot produce mate with these
    // small minor-piece inventories. Two bishops on ONE colour are excluded.
    fn small_minors(self) -> bool {
        self.queens == 0 && self.rooks == 0 && self.minors() <= 2 && self.bishop_max() <= 1
    }
    fn lone_heavy_or_small_minors(self) -> bool {
        self.small_minors() || self.pieces() == 1 && self.queens + self.rooks == 1
    }
}

pub fn insufficient(pos: &Position) -> bool {
    let mut armies = [Army::default(); 2];
    for piece in &pos.pieces {
        let army = &mut armies[piece.color.index()];
        match piece.kind {
            Kind::K => {}
            Kind::Q => army.queens += 1,
            Kind::R => army.rooks += 1,
            Kind::N => army.knights += 1,
            // XOR of low bits avoids overflow at the coordinate limits.
            Kind::B => army.bishops[((piece.at.x ^ piece.at.y) & 1) as usize] += 1,
            Kind::P => army.pawns += 1,
        }
    }
    let [a, b] = armies;
    if pos.rules.bounds.is_some() {
        // Edges can supply escape-square coverage that an unbounded board lacks.
        if a.queens + b.queens + a.rooks + b.rooks + a.pawns + b.pawns != 0 {
            return false;
        }
        let knights = a.knights + b.knights;
        if a.bishops() + b.bishops() == 0 {
            return knights <= 1;
        }
        return knights == 0
            && ((a.bishops[0] + b.bishops[0] == 0) || (a.bishops[1] + b.bishops[1] == 0));
    }

    // Pawn promotion is part of mating potential, even when promotion is far
    // away. Never discard pawns or assume that all underpromotions are queens.
    // The accepted pawn classes remain dead for P/Q/R/N/B on either colour.
    match a.pawns + b.pawns {
        0 => {}
        1 => {
            let (pawn_side, other) = if a.pawns == 1 { (a, b) } else { (b, a) };
            return pawn_side.pieces() == 1 && other.lone_heavy_or_small_minors();
        }
        2 => return a.pawns == 1 && b.pawns == 1 && a.pieces() == 1 && b.pieces() == 1,
        _ => return false,
    }

    if a.queens + b.queens != 0 {
        let (queen_side, other) = if a.queens != 0 { (a, b) } else { (b, a) };
        return queen_side.queens == 1
            && queen_side.pieces() == 1
            && other.lone_heavy_or_small_minors();
    }
    if a.rooks + b.rooks != 0 {
        let (rook_side, other) = if a.rooks != 0 { (a, b) } else { (b, a) };
        if rook_side.rooks != 1 {
            return false;
        }
        return match rook_side.minors() {
            0 => other.lone_heavy_or_small_minors(),
            1 => other.rooks == 0 && other.bishops() == 0 && other.knights <= 1,
            _ => false,
        };
    }

    match (a.bishops(), b.bishops()) {
        (0, 0) => a.knights + b.knights <= 3,
        (0, _) => one_bishop_army(b, a),
        (_, 0) => one_bishop_army(a, b),
        (1, 1) => a.knights + b.knights <= 1,
        (2, 1) => a.bishop_max() == 1 && a.knights + b.knights == 0,
        (1, 2) => b.bishop_max() == 1 && a.knights + b.knights == 0,
        _ => false,
    }
}

fn one_bishop_army(bishops: Army, other: Army) -> bool {
    match (bishops.knights, other.knights) {
        (0, 0) => bishops.bishop_min() <= 1,
        (1, 0) => bishops.bishop_min() == 0 || bishops.bishop_max() <= 1,
        (2, 0) => bishops.bishops() <= 1,
        (0, 1) => bishops.bishop_max() <= 1,
        (1, 1) | (0, 2) => bishops.bishops() <= 1,
        _ => false,
    }
}
