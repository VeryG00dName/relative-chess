//! Read-only reply audits independent of the grouped move generator.
//! Finite replies compare the same move; sliders compare available immediate
//! capture/attack effects, allowing the destination to vary with the first move.
use crate::{
    actions::{self, ActionConfig},
    chess::*,
    features,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub struct ReplyEffect {
    pub legal: bool,
    pub captures: Vec<u32>,
    pub attacks: Vec<u32>,
}
#[derive(Serialize)]
pub struct ReplyDifference {
    pub piece_id: u32,
    pub reply: Move,
    pub left: ReplyEffect,
    pub right: ReplyEffect,
}
#[derive(Serialize)]
pub struct ReplyComparison {
    pub same_signature: bool,
    pub same_successor_features: bool,
    pub replies: usize,
    pub legal_replies: usize,
    pub differences: Vec<ReplyDifference>,
    pub sliding: SlidingComparison,
}

#[derive(Serialize)]
pub struct ReplyWitness {
    pub reply: Move,
    pub effect: ReplyEffect,
}
#[derive(Serialize)]
pub struct SlidingDifference {
    pub piece_id: u32,
    pub left_only: Vec<ReplyWitness>,
    pub right_only: Vec<ReplyWitness>,
}
#[derive(Default, Serialize)]
pub struct SlidingComparison {
    pub candidates: usize,
    pub legal_candidates: usize,
    pub effects: usize,
    pub differences: Vec<SlidingDifference>,
}

/// Independent critical-point enumeration for immediate sliding reply effects.
/// Between these cuts, alignment/order with every occupied square is constant.
/// This does not use action signatures, random representatives, or move grouping.
pub fn sliding_replies(pos: &Position) -> Vec<(u32, Move)> {
    let mut replies = vec![];
    for p in pos.pieces.iter().filter(|p| p.color == pos.turn) {
        for &(dx, dy) in p.kind.directions() {
            let mut max = i128::MAX;
            for (v, d, lo, hi) in [
                (p.at.x, dx, i64::MIN, i64::MAX),
                (p.at.y, dy, i64::MIN, i64::MAX),
            ] {
                if d > 0 {
                    max = max.min(hi as i128 - v as i128);
                } else if d < 0 {
                    max = max.min(v as i128 - lo as i128);
                }
            }
            if let Some(b) = &pos.rules.bounds {
                for (v, d, lo, hi) in [
                    (p.at.x, dx, b.min_x, b.max_x),
                    (p.at.y, dy, b.min_y, b.max_y),
                ] {
                    if d > 0 {
                        max = max.min(hi as i128 - v as i128);
                    } else if d < 0 {
                        max = max.min(v as i128 - lo as i128);
                    }
                }
            }
            if max < 1 {
                continue;
            }
            let mut cuts = BTreeSet::from([1, max + 1]);
            for q in &pos.pieces {
                let rx = q.at.x as i128 - p.at.x as i128;
                let ry = q.at.y as i128 - p.at.y as i128;
                for (mut n, mut d) in [(rx, dx), (ry, dy), (rx - ry, dx - dy), (rx + ry, dx + dy)] {
                    if d == 0 {
                        continue;
                    }
                    if d < 0 {
                        n = -n;
                        d = -d;
                    }
                    let crossing = n.div_euclid(d as i128);
                    for t in [crossing, crossing + 1] {
                        if (1..=max).contains(&t) {
                            cuts.insert(t);
                            cuts.insert(t + 1);
                        }
                    }
                }
            }
            let cuts: Vec<_> = cuts.into_iter().collect();
            for interval in cuts.windows(2) {
                let to = p.at.ray(dx, dy, interval[0]).unwrap();
                replies.push((p.id, Move::new(p.at, to)));
            }
        }
    }
    replies
}

type Menu = BTreeMap<u32, BTreeMap<ReplyEffect, Move>>;
fn slider_menu(pos: &Position, ongoing: bool) -> (Menu, usize, usize) {
    let replies = sliding_replies(pos);
    let mut menu = Menu::new();
    let mut legal = 0;
    for &(id, mv) in &replies {
        let effect = effect(pos, ongoing, id, mv);
        if effect.legal {
            legal += 1;
            menu.entry(id).or_default().entry(effect).or_insert(mv);
        }
    }
    (menu, replies.len(), legal)
}

fn compare_sliding(left: &Position, right: &Position, a: bool, b: bool) -> SlidingComparison {
    let (left, ca, la) = slider_menu(left, a);
    let (right, cb, lb) = slider_menu(right, b);
    let mut result = SlidingComparison {
        candidates: ca + cb,
        legal_candidates: la + lb,
        effects: left.values().map(BTreeMap::len).sum::<usize>()
            + right.values().map(BTreeMap::len).sum::<usize>(),
        ..SlidingComparison::default()
    };
    let ids: BTreeSet<_> = left.keys().chain(right.keys()).copied().collect();
    for piece_id in ids {
        let empty = BTreeMap::new();
        let a = left.get(&piece_id).unwrap_or(&empty);
        let b = right.get(&piece_id).unwrap_or(&empty);
        let only = |a: &BTreeMap<ReplyEffect, Move>, b: &BTreeMap<ReplyEffect, Move>| {
            a.iter()
                .filter(|(effect, _)| !b.contains_key(*effect))
                .map(|(effect, &reply)| ReplyWitness {
                    reply,
                    effect: effect.clone(),
                })
                .collect::<Vec<_>>()
        };
        let left_only = only(a, b);
        let right_only = only(b, a);
        if !left_only.is_empty() || !right_only.is_empty() {
            result.differences.push(SlidingDifference {
                piece_id,
                left_only,
                right_only,
            });
        }
    }
    result
}
fn finite_replies(pos: &Position) -> Vec<(u32, Move)> {
    let mut result = vec![];
    for p in pos.pieces.iter().filter(|p| p.color == pos.turn) {
        let steps = match p.kind {
            Kind::N => vec![
                (1, 2),
                (2, 1),
                (-1, 2),
                (-2, 1),
                (1, -2),
                (2, -1),
                (-1, -2),
                (-2, -1),
            ],
            Kind::K => vec![
                (1, 0),
                (-1, 0),
                (0, 1),
                (0, -1),
                (1, 1),
                (-1, 1),
                (1, -1),
                (-1, -1),
                (2, 0),
                (-2, 0),
            ],
            Kind::P => {
                let f = p.color.forward();
                vec![(0, f), (0, 2 * f), (1, f), (-1, f)]
            }
            _ => continue,
        };
        for (dx, dy) in steps {
            if let Some(to) = p.at.offset(dx, dy) {
                for promotion in if p.kind == Kind::P && to.y == pos.rules.promotion(p.color) {
                    vec![Some(Kind::Q), Some(Kind::R), Some(Kind::B), Some(Kind::N)]
                } else {
                    vec![None]
                } {
                    result.push((
                        p.id,
                        Move {
                            from: p.at,
                            to,
                            promotion,
                        },
                    ));
                }
            }
        }
    }
    result
}
fn effect(pos: &Position, ongoing: bool, id: u32, mv: Move) -> ReplyEffect {
    if !ongoing || !pos.legal(mv) {
        return ReplyEffect {
            legal: false,
            captures: vec![],
            attacks: vec![],
        };
    }
    let next = pos.after_geometry(mv);
    let moved = next.at(mv.to).unwrap();
    let mut captures: Vec<_> = pos
        .pieces
        .iter()
        .filter(|p| !next.pieces.iter().any(|q| p.id == q.id))
        .map(|p| p.id)
        .collect();
    let mut attacks: Vec<_> = next
        .pieces
        .iter()
        .filter(|p| p.color != moved.color && next.attacks(moved, p.at))
        .map(|p| p.id)
        .collect();
    debug_assert_eq!(id, moved.id);
    captures.sort_unstable();
    attacks.sort_unstable();
    ReplyEffect {
        legal: true,
        captures,
        attacks,
    }
}
pub fn compare(
    pos: &Position,
    first: Move,
    second: Move,
    config: ActionConfig,
) -> Result<ReplyComparison, String> {
    if first.from != second.from || first.promotion != second.promotion {
        return Err("Compare two realizations of the same mover and promotion.".into());
    }
    if actions::status(pos).state != "playing" {
        return Err("The starting game has ended.".into());
    }
    let left = pos.play(first)?;
    let right = pos.play(second)?;
    let mover = pos.at(first.from).unwrap();
    let mut replies = finite_replies(&left);
    for item in finite_replies(&right) {
        if !replies.contains(&item) {
            replies.push(item);
        }
    }
    replies.sort_by_key(|(id, mv)| (*id, mv.to, mv.promotion.map(|k| k.index())));
    let left_ongoing = actions::status(&left).state == "playing";
    let right_ongoing = actions::status(&right).state == "playing";
    let mut differences = vec![];
    let mut legal_replies = 0;
    for &(piece_id, reply) in &replies {
        let a = effect(&left, left_ongoing, piece_id, reply);
        let b = effect(&right, right_ongoing, piece_id, reply);
        legal_replies += usize::from(a.legal || b.legal);
        if a != b {
            differences.push(ReplyDifference {
                piece_id,
                reply,
                left: a,
                right: b,
            });
        }
    }
    Ok(ReplyComparison {
        same_signature: actions::signature_with_config(pos, mover, first.to, config)
            == actions::signature_with_config(pos, mover, second.to, config),
        same_successor_features: features::state(&left) == features::state(&right),
        replies: replies.len(),
        legal_replies,
        differences,
        sliding: compare_sliding(&left, &right, left_ongoing, right_ongoing),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actions::Rng;

    fn keys(m: Menu) -> BTreeMap<u32, Vec<ReplyEffect>> {
        m.into_iter()
            .map(|(id, effects)| (id, effects.into_keys().collect()))
            .collect()
    }

    #[test]
    fn sliding_menus_preserve_effects_at_huge_coordinates() {
        let p: Position =
            serde_json::from_str(include_str!("../tests/fixtures/sliding-reply.json")).unwrap();
        let mut p = p
            .play(Move::new(Square::new(-3, 2), Square::new(-3, -14)))
            .unwrap();
        let expected = keys(slider_menu(&p, true).0);
        for piece in &mut p.pieces {
            piece.at = piece
                .at
                .offset(1_000_000_000_000_000_000, -1_000_000_000_000_000_000)
                .unwrap();
        }
        assert_eq!(expected, keys(slider_menu(&p, true).0));
    }

    #[test]
    fn sliding_effect_menus_match_exhaustive_bounded_moves() {
        // Independent full-square enumeration also covers check evasions,
        // blockers, pins, captures and the diagonal half-integer intersections.
        let mut rng = Rng(11837);
        let mut checked = 0;
        for _ in 0..400 {
            let mut pos = Position::from_fen("7k/8/8/8/8/8/8/K7 w - - 0 1", true).unwrap();
            for id in 2..10 {
                pos.pieces.push(Piece {
                    id,
                    color: if rng.next_u64().is_multiple_of(2) {
                        Color::White
                    } else {
                        Color::Black
                    },
                    kind: [Kind::R, Kind::B, Kind::Q, Kind::N, Kind::P]
                        [(rng.next_u64() % 5) as usize],
                    at: Square::new(
                        1 + (rng.next_u64() % 8) as i64,
                        1 + (rng.next_u64() % 8) as i64,
                    ),
                });
            }
            // Keep random setups valid under promotion-rank input checks.
            for p in &mut pos.pieces {
                if p.kind == Kind::P && p.at.y == pos.rules.promotion(p.color) {
                    p.kind = Kind::N;
                }
            }
            if pos.validate().is_err() {
                continue;
            }
            let (critical, _, _) = slider_menu(&pos, true);
            let mut exhaustive = Menu::new();
            for p in pos
                .pieces
                .iter()
                .filter(|p| p.color == pos.turn && !p.kind.directions().is_empty())
            {
                for x in 1..=8 {
                    for y in 1..=8 {
                        let mv = Move::new(p.at, Square::new(x, y));
                        let e = effect(&pos, true, p.id, mv);
                        if e.legal {
                            exhaustive.entry(p.id).or_default().insert(e, mv);
                        }
                    }
                }
            }
            assert_eq!(keys(critical), keys(exhaustive));
            checked += 1;
        }
        assert!(checked > 100, "only {checked} random setups validated");
    }
}
