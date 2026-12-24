use crate::fast_hash::FastMap;
use crate::stable_hash::SipHasher13;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub mod integer {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &i64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&v.to_string())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Number {
            Text(String),
            Int(i64),
        }
        match Number::deserialize(d)? {
            Number::Text(s) => s.parse().map_err(serde::de::Error::custom),
            Number::Int(n) => Ok(n),
        }
    }
}

pub mod hashes {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    pub fn serialize<S: Serializer>(values: &[u64], s: S) -> Result<S::Ok, S::Error> {
        values
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u64>, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Item {
            Text(String),
            Int(u64),
        }
        Vec::<Item>::deserialize(d)?
            .into_iter()
            .map(|v| match v {
                Item::Text(s) => s.parse().map_err(serde::de::Error::custom),
                Item::Int(v) => Ok(v),
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize, Ord, PartialOrd)]
pub struct Square {
    #[serde(with = "integer")]
    pub x: i64,
    #[serde(with = "integer")]
    pub y: i64,
}
impl Square {
    pub const fn new(x: i64, y: i64) -> Self {
        Self { x, y }
    }
    pub fn offset(self, dx: i64, dy: i64) -> Option<Self> {
        Some(Self::new(self.x.checked_add(dx)?, self.y.checked_add(dy)?))
    }
    pub fn ray(self, dx: i64, dy: i64, steps: i128) -> Option<Self> {
        Some(Self::new(
            (self.x as i128 + dx as i128 * steps).try_into().ok()?,
            (self.y as i128 + dy as i128 * steps).try_into().ok()?,
        ))
    }
    pub fn distance(self, b: Self) -> i128 {
        (self.x as i128 - b.x as i128)
            .abs()
            .max((self.y as i128 - b.y as i128).abs())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Color {
    White,
    Black,
}
impl Color {
    pub fn other(self) -> Self {
        match self {
            Self::White => Self::Black,
            Self::Black => Self::White,
        }
    }
    pub fn forward(self) -> i64 {
        if self == Self::White { 1 } else { -1 }
    }
    pub fn index(self) -> usize {
        if self == Self::White { 0 } else { 1 }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum Kind {
    K,
    Q,
    R,
    B,
    N,
    P,
}
impl Kind {
    pub fn value(self) -> i32 {
        match self {
            Self::K => 0,
            Self::Q => 900,
            Self::R => 500,
            Self::B => 330,
            Self::N => 320,
            Self::P => 100,
        }
    }
    pub fn index(self) -> usize {
        match self {
            Self::P => 0,
            Self::N => 1,
            Self::B => 2,
            Self::R => 3,
            Self::Q => 4,
            Self::K => 5,
        }
    }
    pub fn directions(self) -> &'static [(i64, i64)] {
        match self {
            Self::Q => &[
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (1, -1),
                (-1, 1),
                (-1, -1),
            ],
            Self::R => &[(1, 0), (-1, 0), (0, 1), (0, -1)],
            Self::B => &[(1, 1), (1, -1), (-1, 1), (-1, -1)],
            _ => &[],
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Piece {
    pub id: u32,
    pub color: Color,
    pub kind: Kind,
    pub at: Square,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Bounds {
    #[serde(with = "integer")]
    pub min_x: i64,
    #[serde(with = "integer")]
    pub max_x: i64,
    #[serde(with = "integer")]
    pub min_y: i64,
    #[serde(with = "integer")]
    pub max_y: i64,
}
#[derive(Clone, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    #[serde(with = "integer")]
    pub white_promotion: i64,
    #[serde(with = "integer")]
    pub black_promotion: i64,
    pub bounds: Option<Bounds>,
    pub fifty_move: bool,
}
impl Default for Rules {
    fn default() -> Self {
        Self {
            white_promotion: 8,
            black_promotion: 1,
            bounds: None,
            fifty_move: true,
        }
    }
}
impl Rules {
    pub fn contains(&self, s: Square) -> bool {
        self.bounds
            .as_ref()
            .is_none_or(|b| s.x >= b.min_x && s.x <= b.max_x && s.y >= b.min_y && s.y <= b.max_y)
    }
    pub fn promotion(&self, c: Color) -> i64 {
        if c == Color::White {
            self.white_promotion
        } else {
            self.black_promotion
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct Position {
    pub pieces: Vec<Piece>,
    pub turn: Color,
    #[serde(default)]
    pub castling: String,
    #[serde(default)]
    pub ep: Option<Square>,
    #[serde(default)]
    pub halfmove: u16,
    #[serde(default = "one")]
    pub fullmove: u32,
    #[serde(default)]
    pub rules: Rules,
    #[serde(default, with = "hashes")]
    pub history: Vec<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history_squares: Vec<Square>,
}
fn one() -> u32 {
    1
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promotion: Option<Kind>,
}
impl Move {
    pub fn new(from: Square, to: Square) -> Self {
        Self {
            from,
            to,
            promotion: None,
        }
    }
    pub fn label(self) -> String {
        format!(
            "({},{}) → ({},{}){}",
            self.from.x,
            self.from.y,
            self.to.x,
            self.to.y,
            self.promotion.map_or(String::new(), |k| format!("={k:?}"))
        )
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Status {
    pub state: String,
    pub in_check: bool,
    pub winner: Option<Color>,
    pub reason: Option<String>,
}
impl Status {
    pub fn ongoing(check: bool) -> Self {
        Self {
            state: "playing".into(),
            in_check: check,
            winner: None,
            reason: None,
        }
    }
    pub fn value(&self, turn: Color) -> Option<f32> {
        if self.state == "playing" {
            None
        } else {
            Some(self.winner.map_or(0., |w| if w == turn { 1. } else { -1. }))
        }
    }
}

impl Position {
    pub fn at(&self, s: Square) -> Option<Piece> {
        self.pieces.iter().find(|p| p.at == s).copied()
    }
    pub fn king(&self, c: Color) -> Option<Square> {
        self.pieces
            .iter()
            .find(|p| p.color == c && p.kind == Kind::K)
            .map(|p| p.at)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.history.len() > 1024 {
            return Err("Position history exceeds 1024 plies.".into());
        }
        if self.history_squares.len() != self.history.len() {
            return Err("Position history and history_squares must have equal length.".into());
        }
        if self.pieces.len() > 256 {
            return Err("This prototype supports at most 256 pieces.".into());
        }
        let mut occupied = HashSet::new();
        let mut ids = HashSet::new();
        for p in &self.pieces {
            if !occupied.insert(p.at) {
                return Err("Two pieces occupy the same square.".into());
            }
            if !ids.insert(p.id) {
                return Err("Piece IDs must be unique.".into());
            }
            if !self.rules.contains(p.at) {
                return Err("A piece is outside the configured board.".into());
            }
            if p.kind == Kind::P && p.at.y == self.rules.promotion(p.color) {
                return Err("A pawn on its promotion rank must be promoted.".into());
            }
        }
        for c in [Color::White, Color::Black] {
            if self
                .pieces
                .iter()
                .filter(|p| p.color == c && p.kind == Kind::K)
                .count()
                != 1
            {
                return Err("Exactly one king per side is required.".into());
            }
        }
        if self
            .king(Color::White)
            .unwrap()
            .distance(self.king(Color::Black).unwrap())
            <= 1
        {
            return Err("Kings cannot be adjacent.".into());
        }
        // The side that just moved can never be left in check. Without this, an
        // imported or curriculum start could grant the side to move a free tempo
        // (its king-capture is not a legal move), silently corrupting the game.
        if self.in_check(self.turn.other()) {
            return Err("The side not to move cannot be in check.".into());
        }
        if let Some(b) = &self.rules.bounds
            && (b.min_x > b.max_x || b.min_y > b.max_y)
        {
            return Err("Invalid board bounds.".into());
        }
        if self.castling.chars().any(|c| !"KQkq".contains(c)) {
            return Err("Castling rights must use KQkq.".into());
        }
        let canonical: String = "KQkq"
            .chars()
            .filter(|&c| self.castling.contains(c))
            .collect();
        if self.castling != canonical {
            return Err("Castling rights must be unique and ordered KQkq.".into());
        }
        for (right, color, rook_x) in [
            ('K', Color::White, 8),
            ('Q', Color::White, 1),
            ('k', Color::Black, 8),
            ('q', Color::Black, 1),
        ] {
            let rank = if color == Color::White { 1 } else { 8 };
            if self.castling.contains(right)
                && (!self
                    .at(Square::new(5, rank))
                    .is_some_and(|p| p.kind == Kind::K && p.color == color)
                    || !self
                        .at(Square::new(rook_x, rank))
                        .is_some_and(|p| p.kind == Kind::R && p.color == color))
            {
                return Err(
                    "Castling rights require the king and rook on their starting squares.".into(),
                );
            }
        }
        Ok(())
    }
    pub fn clear_path(&self, a: Square, b: Square) -> bool {
        clear_path_in(&self.pieces, a, b)
    }
    pub fn attacks(&self, p: Piece, target: Square) -> bool {
        attacks_in(&self.pieces, p, target)
    }
    pub fn attacked(&self, s: Square, by: Color) -> bool {
        attacked_in(&self.pieces, s, by)
    }
    pub fn in_check(&self, c: Color) -> bool {
        self.king(c).is_some_and(|s| self.attacked(s, c.other()))
    }

    pub fn pseudo_legal(&self, m: Move) -> bool {
        let Some(p) = self.at(m.from) else {
            return false;
        };
        if p.color != self.turn || m.from == m.to || !self.rules.contains(m.to) {
            return false;
        }
        if let Some(q) = self.at(m.to)
            && (q.color == p.color || q.kind == Kind::K)
        {
            return false;
        }
        let promotion = p.kind == Kind::P && m.to.y == self.rules.promotion(p.color);
        if promotion {
            if !matches!(m.promotion, Some(Kind::Q | Kind::R | Kind::B | Kind::N)) {
                return false;
            }
        } else if m.promotion.is_some() {
            return false;
        }
        let dx = m.to.x as i128 - m.from.x as i128;
        let dy = m.to.y as i128 - m.from.y as i128;
        if p.kind == Kind::P {
            let f = p.color.forward() as i128;
            if dx.abs() == 1 && dy == f {
                return self.at(m.to).is_some()
                    || (self.ep == Some(m.to)
                        && m.to
                            .offset(0, -p.color.forward())
                            .and_then(|s| self.at(s))
                            .is_some_and(|q| q.kind == Kind::P && q.color != p.color));
            }
            if dx != 0 || self.at(m.to).is_some() {
                return false;
            }
            if dy == f {
                return true;
            }
            let initial = if p.color == Color::White { 2 } else { 7 };
            return m.from.y == initial
                && dy == 2 * f
                && m.from
                    .offset(0, p.color.forward())
                    .is_some_and(|s| self.at(s).is_none());
        }
        if p.kind == Kind::K && dy == 0 && dx.abs() == 2 {
            return self.can_castle(p.color, dx > 0);
        }
        self.attacks(p, m.to)
    }
    pub fn can_castle(&self, c: Color, kingside: bool) -> bool {
        let rank = if c == Color::White { 1 } else { 8 };
        let right = match (c, kingside) {
            (Color::White, true) => 'K',
            (Color::White, false) => 'Q',
            (Color::Black, true) => 'k',
            (Color::Black, false) => 'q',
        };
        if !self.castling.contains(right) || self.in_check(c) {
            return false;
        }
        if !self
            .at(Square::new(5, rank))
            .is_some_and(|p| p.kind == Kind::K && p.color == c)
        {
            return false;
        }
        let rook_x = if kingside { 8 } else { 1 };
        if !self
            .at(Square::new(rook_x, rank))
            .is_some_and(|p| p.kind == Kind::R && p.color == c)
        {
            return false;
        }
        let empty: &[i64] = if kingside { &[6, 7] } else { &[2, 3, 4] };
        if empty
            .iter()
            .any(|&x| self.at(Square::new(x, rank)).is_some())
        {
            return false;
        }
        let travel: &[i64] = if kingside { &[6, 7] } else { &[4, 3] };
        let mut test = self.clone();
        travel.iter().all(|&x| {
            let sq = Square::new(x, rank);
            if !self.rules.contains(sq) {
                return false;
            }
            test.pieces
                .iter_mut()
                .find(|p| p.kind == Kind::K && p.color == c)
                .unwrap()
                .at = sq;
            !test.in_check(c)
        })
    }
    fn apply_unchecked(&self, m: Move) -> Self {
        let mut next = Self {
            pieces: self.pieces.clone(),
            turn: self.turn,
            castling: self.castling.clone(),
            ep: self.ep,
            halfmove: self.halfmove,
            fullmove: self.fullmove,
            rules: self.rules.clone(),
            history: vec![],
            history_squares: vec![],
        };
        let p = self.at(m.from).unwrap();
        let ep_capture = p.kind == Kind::P
            && self.ep == Some(m.to)
            && self.at(m.to).is_none()
            && m.from.x != m.to.x;
        let captured_square = if ep_capture {
            m.to.offset(0, -p.color.forward()).unwrap()
        } else {
            m.to
        };
        let captured = self.at(captured_square);
        next.pieces.retain(|q| q.at != captured_square);
        let mover = next.pieces.iter_mut().find(|q| q.id == p.id).unwrap();
        mover.at = m.to;
        mover.kind = m.promotion.unwrap_or(p.kind);
        if p.kind == Kind::K && (m.to.x as i128 - m.from.x as i128).abs() == 2 {
            let kingside = m.to.x > m.from.x;
            if let Some(rook) = next
                .pieces
                .iter_mut()
                .find(|q| q.at == Square::new(if kingside { 8 } else { 1 }, m.from.y))
            {
                rook.at.x = if kingside { 6 } else { 4 };
            }
        }
        next.castling.retain(|r| {
            let color = if r.is_uppercase() {
                Color::White
            } else {
                Color::Black
            };
            let rank = if color == Color::White { 1 } else { 8 };
            let rook_sq = Square::new(if r.eq_ignore_ascii_case(&'K') { 8 } else { 1 }, rank);
            !(p.color == color && p.kind == Kind::K
                || p.at == rook_sq
                || captured.is_some_and(|q| q.at == rook_sq))
        });
        next.ep = if p.kind == Kind::P && (m.to.y as i128 - m.from.y as i128).abs() == 2 {
            m.from.offset(0, p.color.forward())
        } else {
            None
        };
        next.halfmove = if p.kind == Kind::P || captured.is_some() {
            0
        } else {
            self.halfmove.saturating_add(1)
        };
        next.fullmove = self
            .fullmove
            .saturating_add(u32::from(self.turn == Color::Black));
        next.turn = self.turn.other();
        next
    }
    pub fn legal(&self, m: Move) -> bool {
        self.pseudo_legal(m) && !self.apply_unchecked(m).in_check(self.turn)
    }
    pub fn after(&self, m: Move) -> Self {
        debug_assert!(self.legal(m));
        let mut next = self.apply_unchecked(m);
        if next.halfmove != 0 {
            next.history = self.history.clone();
            next.history.push(self.key());
            next.history_squares = self.history_squares.clone();
            next.history_squares.push(m.from);
        }
        next
    }
    /// Geometry-only result for feature extraction; repetition history is not
    /// needed and should not be rehashed for every candidate-policy feature.
    pub fn after_geometry(&self, m: Move) -> Self {
        self.apply_unchecked(m)
    }
    /// The piece list `after_geometry(m)` would hold, in the same order, written
    /// into a reused buffer instead of allocating a whole Position. Feature and
    /// check tests call this once per candidate action.
    pub fn pieces_after(&self, m: Move, out: &mut Vec<Piece>) {
        out.clear();
        let p = self.at(m.from).expect("move origin holds a piece");
        let ep_capture = p.kind == Kind::P
            && self.ep == Some(m.to)
            && self.at(m.to).is_none()
            && m.from.x != m.to.x;
        let captured_square = if ep_capture {
            m.to.offset(0, -p.color.forward()).unwrap()
        } else {
            m.to
        };
        let castle = p.kind == Kind::K && (m.to.x as i128 - m.from.x as i128).abs() == 2;
        let kingside = m.to.x > m.from.x;
        let rook_from = Square::new(if kingside { 8 } else { 1 }, m.from.y);
        let mut rook_moved = false;
        for &q in &self.pieces {
            if q.at == captured_square {
                continue;
            }
            let mut q = q;
            if q.id == p.id {
                q.at = m.to;
                q.kind = m.promotion.unwrap_or(p.kind);
            } else if castle && !rook_moved && q.at == rook_from {
                // apply_unchecked moves the first piece found on the rook square.
                q.at.x = if kingside { 6 } else { 4 };
                rook_moved = true;
            }
            out.push(q);
        }
    }
    /// `self.legal(m)` without allocating; `scratch` is reused across calls.
    pub fn legal_with(&self, m: Move, scratch: &mut Vec<Piece>) -> bool {
        if !self.pseudo_legal(m) {
            return false;
        }
        self.pieces_after(m, scratch);
        let king = scratch
            .iter()
            .find(|q| q.color == self.turn && q.kind == Kind::K)
            .map(|q| q.at);
        !king.is_some_and(|k| attacked_in(scratch, k, self.turn.other()))
    }
    /// Whether `m` leaves the opponent in check, without allocating.
    pub fn gives_check_with(&self, m: Move, scratch: &mut Vec<Piece>) -> bool {
        self.pieces_after(m, scratch);
        let enemy = self.turn.other();
        let king = scratch
            .iter()
            .find(|q| q.color == enemy && q.kind == Kind::K)
            .map(|q| q.at);
        king.is_some_and(|k| attacked_in(scratch, k, self.turn))
    }
    pub fn play(&self, m: Move) -> Result<Self, String> {
        if !self.legal(m) {
            return Err("That move is illegal.".into());
        }
        Ok(self.after(m))
    }
    /// Repetition key. The byte stream is explicit (see `stable_hash`) so keys
    /// stay identical across toolchains and between the CLI and the extension.
    pub fn key(&self) -> u64 {
        let mut pieces: Vec<_> = self
            .pieces
            .iter()
            .map(|p| (p.at, p.kind.index(), p.color.index()))
            .collect();
        pieces.sort_unstable();
        let mut h = SipHasher13::new();
        h.write_word(pieces.len() as u64);
        for (at, kind, color) in pieces {
            h.write_i64(at.x);
            h.write_i64(at.y);
            h.write_word(kind as u64);
            h.write_word(color as u64);
        }
        h.write_word(self.turn.index() as u64);
        for r in ['K', 'Q', 'k', 'q'] {
            h.write_u8(u8::from(self.castling.contains(r)));
        }
        // An en-passant square affects repetition only if a legal capture exists.
        match self.effective_ep() {
            None => h.write_word(0),
            Some(s) => {
                h.write_word(1);
                h.write_i64(s.x);
                h.write_i64(s.y);
            }
        }
        h.write_i64(self.rules.white_promotion);
        h.write_i64(self.rules.black_promotion);
        match &self.rules.bounds {
            None => h.write_word(0),
            Some(b) => {
                h.write_word(1);
                for v in [b.min_x, b.max_x, b.min_y, b.max_y] {
                    h.write_i64(v);
                }
            }
        }
        h.write_u8(u8::from(self.rules.fifty_move));
        h.finish()
    }
    pub fn effective_ep(&self) -> Option<Square> {
        self.ep.filter(|&sq| {
            self.pieces
                .iter()
                .any(|p| p.color == self.turn && p.kind == Kind::P && self.legal_ep(p.at, sq))
        })
    }
    pub fn legal_ep(&self, from: Square, to: Square) -> bool {
        self.ep == Some(to)
            && from.x.abs_diff(to.x) == 1
            && to.y as i128 - from.y as i128 == self.turn.forward() as i128
            && self.at(to).is_none()
            && self
                .at(from)
                .is_some_and(|p| p.kind == Kind::P && p.color == self.turn)
            && self.legal(Move {
                from,
                to,
                promotion: (to.y == self.rules.promotion(self.turn)).then_some(Kind::Q),
            })
    }
    pub fn repetition_count_after(&self, m: Move) -> u8 {
        if self.history.is_empty() || !self.history_squares.contains(&m.to) {
            return 0;
        }
        let Some(p) = self.at(m.from) else {
            return 0;
        };
        if p.kind == Kind::P || self.at(m.to).is_some() {
            return 0;
        }
        let key = self.after_geometry(m).key();
        self.history.iter().filter(|&&h| h == key).count().min(2) as u8
    }
    pub fn draw_reason(&self) -> Option<&'static str> {
        self.draw_reason_with_key(None)
    }
    fn draw_reason_with_key(&self, position_key: Option<u64>) -> Option<&'static str> {
        if self.rules.fifty_move && self.halfmove >= 100 {
            return Some("50-move rule");
        }
        if self.history.len() >= 2 {
            let key = position_key.unwrap_or_else(|| self.key());
            if self.history.iter().filter(|&&h| h == key).count() >= 2 {
                return Some("threefold repetition");
            }
        }
        if self.pieces.len() == 2 {
            return Some("bare kings");
        }
        if crate::material::insufficient(self) {
            return Some("insufficient material");
        }
        None
    }
    pub fn status_with_moves(&self, has_legal: bool) -> Status {
        self.status_with_context(has_legal, self.in_check(self.turn), None)
    }
    /// Reuse exact per-position computations already made by the encoder.
    pub(crate) fn status_with_context(
        &self, has_legal: bool, check: bool, position_key: Option<u64>,
    ) -> Status {
        if !has_legal {
            return Status {
                state: if check { "checkmate" } else { "draw" }.into(),
                in_check: check,
                winner: check.then_some(self.turn.other()),
                reason: Some(if check { "checkmate" } else { "stalemate" }.into()),
            };
        }
        if let Some(reason) = self.draw_reason_with_key(position_key) {
            return Status {
                state: "draw".into(),
                in_check: check,
                winner: None,
                reason: Some(reason.into()),
            };
        }
        Status::ongoing(check)
    }
    pub fn from_fen(fen: &str, bounded: bool) -> Result<Self, String> {
        let fields: Vec<_> = fen.split_whitespace().collect();
        if fields.len() < 4 {
            return Err("FEN needs at least four fields.".into());
        }
        let mut pieces = Vec::new();
        let rows: Vec<_> = fields[0].split('/').collect();
        if rows.len() != 8 {
            return Err("FEN must contain eight ranks.".into());
        }
        for (i, row) in rows.iter().enumerate() {
            let mut x = 1;
            for ch in row.chars() {
                if let Some(n) = ch.to_digit(10) {
                    if !(1..=8).contains(&n) {
                        return Err("Invalid FEN gap.".into());
                    }
                    x += n as i64;
                    continue;
                }
                let kind = match ch.to_ascii_uppercase() {
                    'K' => Kind::K,
                    'Q' => Kind::Q,
                    'R' => Kind::R,
                    'B' => Kind::B,
                    'N' => Kind::N,
                    'P' => Kind::P,
                    _ => return Err("Invalid FEN piece.".into()),
                };
                pieces.push(Piece {
                    id: pieces.len() as u32,
                    color: if ch.is_uppercase() {
                        Color::White
                    } else {
                        Color::Black
                    },
                    kind,
                    at: Square::new(x, 8 - i as i64),
                });
                x += 1;
            }
            if x != 9 {
                return Err("Each FEN rank must contain eight squares.".into());
            }
        }
        let mut pos = Self {
            pieces,
            turn: match fields[1] {
                "w" => Color::White,
                "b" => Color::Black,
                _ => return Err("Invalid side to move.".into()),
            },
            castling: if fields[2] == "-" {
                String::new()
            } else {
                fields[2].into()
            },
            ep: None,
            halfmove: fields
                .get(4)
                .unwrap_or(&"0")
                .parse()
                .map_err(|_| "Invalid halfmove counter.")?,
            fullmove: fields
                .get(5)
                .unwrap_or(&"1")
                .parse()
                .map_err(|_| "Invalid move number.")?,
            rules: Rules::default(),
            history: vec![],
            history_squares: vec![],
        };
        if fields[3] != "-" {
            let b = fields[3].as_bytes();
            if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
                return Err("Invalid en-passant square.".into());
            }
            pos.ep = Some(Square::new((b[0] - b'a' + 1) as i64, (b[1] - b'0') as i64));
        }
        if bounded {
            pos.rules.bounds = Some(Bounds {
                min_x: 1,
                max_x: 8,
                min_y: 1,
                max_y: 8,
            });
        }
        pos.validate()?;
        Ok(pos)
    }
    pub fn to_icn(&self) -> String {
        let mut out = format!(
            "{} {}/{} {} ({};Q,R,B,N|{};Q,R,B,N) ",
            if self.turn == Color::White { "w" } else { "b" },
            self.halfmove,
            if self.rules.fifty_move { "100" } else { "-" },
            self.fullmove,
            self.rules.white_promotion,
            self.rules.black_promotion
        );
        out.push_str(
            &self
                .pieces
                .iter()
                .map(|p| {
                    let mut k = format!("{:?}", p.kind);
                    if p.color == Color::Black {
                        k = k.to_lowercase();
                    }
                    let special = p.kind == Kind::P
                        && p.at.y == if p.color == Color::White { 2 } else { 7 }
                        || p.kind == Kind::K
                            && p.at == Square::new(5, if p.color == Color::White { 1 } else { 8 })
                            && self
                                .castling
                                .chars()
                                .any(|r| r.is_uppercase() == (p.color == Color::White))
                        || p.kind == Kind::R
                            && self.castling.chars().any(|r| {
                                r.is_uppercase() == (p.color == Color::White)
                                    && p.at
                                        == Square::new(
                                            if r.eq_ignore_ascii_case(&'K') { 8 } else { 1 },
                                            if r.is_uppercase() { 1 } else { 8 },
                                        )
                            });
                    format!("{k}{},{}{}", p.at.x, p.at.y, if special { "+" } else { "" })
                })
                .collect::<Vec<_>>()
                .join("|"),
        );
        if let Some(ep) = self.ep {
            out.push_str(&format!(" {},{}", ep.x, ep.y));
        }
        out
    }
}

/// Path check over an arbitrary piece list (the board after a candidate move).
pub fn clear_path_in(pieces: &[Piece], a: Square, b: Square) -> bool {
    let dx = b.x as i128 - a.x as i128;
    let dy = b.y as i128 - a.y as i128;
    if dx != 0 && dy != 0 && dx.abs() != dy.abs() {
        return false;
    }
    let dist = dx.abs().max(dy.abs());
    pieces.iter().all(|p| {
        let px = p.at.x as i128 - a.x as i128;
        let py = p.at.y as i128 - a.y as i128;
        let along = if dx == 0 {
            px == 0 && py.signum() == dy.signum()
        } else if dy == 0 {
            py == 0 && px.signum() == dx.signum()
        } else {
            px.abs() == py.abs() && px.signum() == dx.signum() && py.signum() == dy.signum()
        };
        !along || px.abs().max(py.abs()) >= dist || p.at == a
    })
}
pub fn attacks_in(pieces: &[Piece], p: Piece, target: Square) -> bool {
    let dx = target.x as i128 - p.at.x as i128;
    let dy = target.y as i128 - p.at.y as i128;
    if dx == 0 && dy == 0 {
        return false;
    }
    match p.kind {
        Kind::P => dy == p.color.forward() as i128 && dx.abs() == 1,
        Kind::N => (dx.abs() == 1 && dy.abs() == 2) || (dx.abs() == 2 && dy.abs() == 1),
        Kind::K => dx.abs().max(dy.abs()) == 1,
        k => {
            let geometry = match k {
                Kind::R => dx == 0 || dy == 0,
                Kind::B => dx.abs() == dy.abs(),
                Kind::Q => dx == 0 || dy == 0 || dx.abs() == dy.abs(),
                _ => false,
            };
            geometry && clear_path_in(pieces, p.at, target)
        }
    }
}
pub fn attacked_in(pieces: &[Piece], s: Square, by: Color) -> bool {
    pieces
        .iter()
        .any(|&p| p.color == by && attacks_in(pieces, p, s))
}

pub fn brute_moves(pos: &Position) -> Vec<Move> {
    let b = pos
        .rules
        .bounds
        .as_ref()
        .expect("brute generation requires finite bounds");
    let mut moves = Vec::new();
    for p in pos.pieces.iter().filter(|p| p.color == pos.turn) {
        for x in b.min_x..=b.max_x {
            for y in b.min_y..=b.max_y {
                for promotion in if p.kind == Kind::P && y == pos.rules.promotion(p.color) {
                    vec![Some(Kind::Q), Some(Kind::R), Some(Kind::B), Some(Kind::N)]
                } else {
                    vec![None]
                } {
                    let m = Move {
                        from: p.at,
                        to: Square::new(x, y),
                        promotion,
                    };
                    if pos.legal(m) {
                        moves.push(m);
                    }
                }
            }
        }
    }
    moves
}
pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    brute_moves(pos)
        .into_iter()
        .map(|m| perft(&pos.after(m), depth - 1))
        .sum()
}

#[derive(Clone)]
pub struct Lines {
    pub rows: FastMap<i64, Vec<Piece>>,
    pub files: FastMap<i64, Vec<Piece>>,
    pub diag: FastMap<i128, Vec<Piece>>,
    pub anti: FastMap<i128, Vec<Piece>>,
}
impl Lines {
    pub fn new(pos: &Position) -> Self {
        let mut s = Self {
            rows: FastMap::default(),
            files: FastMap::default(),
            diag: FastMap::default(),
            anti: FastMap::default(),
        };
        for &p in &pos.pieces {
            s.rows.entry(p.at.y).or_default().push(p);
            s.files.entry(p.at.x).or_default().push(p);
            s.diag
                .entry(p.at.x as i128 - p.at.y as i128)
                .or_default()
                .push(p);
            s.anti
                .entry(p.at.x as i128 + p.at.y as i128)
                .or_default()
                .push(p);
        }
        s
    }
    pub fn blocker(&self, at: Square, dx: i64, dy: i64) -> Option<(i128, Piece)> {
        let line = if dx == 0 {
            self.files.get(&at.x)
        } else if dy == 0 {
            self.rows.get(&at.y)
        } else if dx == dy {
            self.diag.get(&(at.x as i128 - at.y as i128))
        } else {
            self.anti.get(&(at.x as i128 + at.y as i128))
        };
        line?
            .iter()
            .filter_map(|&p| {
                let d = if dx != 0 {
                    (p.at.x as i128 - at.x as i128) * dx as i128
                } else {
                    (p.at.y as i128 - at.y as i128) * dy as i128
                };
                (d > 0).then_some((d, p))
            })
            .min_by_key(|(d, _)| *d)
    }
}
