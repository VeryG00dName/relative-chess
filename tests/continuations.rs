use relative_chess::{
    actions::{self, ActionConfig},
    audit,
    chess::*,
};

fn fixture() -> Position {
    serde_json::from_str(include_str!("fixtures/knight-reply.json")).unwrap()
}
fn legacy() -> ActionConfig {
    ActionConfig {
        tactical_refinement: false,
        ..ActionConfig::default()
    }
}
// Keep the geometry witnesses in playable games under the new material rules,
// including after the local mover is captured. Frozen fixture files stay intact.
fn mating_reserve(p: &mut Position) {
    for (id, x, y) in [(1000, 1_000_003, 2_000_009), (1001, 1_000_007, 3_000_011)] {
        p.pieces.push(Piece {
            id,
            color: Color::White,
            kind: Kind::R,
            at: Square::new(x, y),
        });
    }
}
fn assert_represented(pos: &Position, mv: Move) {
    let piece = pos.at(mv.from).unwrap();
    let expected = actions::signature(pos, piece, mv.to, 2);
    assert!(
        actions::generate(pos, ActionConfig::default())
            .actions
            .iter()
            .any(|a| a.piece_id == piece.id
                && actions::signature(pos, piece, a.mv.to, 2) == expected)
    );
}

#[test]
fn knight_fork_reply_separates_previously_equal_groups() {
    let p = fixture();
    p.validate().unwrap();
    let a = Move::new(Square::new(0, 1), Square::new(3, 1));
    let b = Move::new(Square::new(0, 1), Square::new(5, 1));
    let old = audit::compare(&p, a, b, legacy()).unwrap();
    assert!(old.same_signature && old.same_successor_features);
    let fork = old
        .differences
        .iter()
        .find(|d| d.reply == Move::new(Square::new(0, 0), Square::new(1, 2)))
        .unwrap();
    assert_eq!(fork.left.attacks, vec![1, 4]);
    assert_eq!(fork.right.attacks, vec![4]);
    assert!(
        !audit::compare(&p, a, b, ActionConfig::default())
            .unwrap()
            .same_signature
    );
    let set = actions::generate(&p, ActionConfig::default());
    for target in [a.to, b.to] {
        let piece = p.at(a.from).unwrap();
        let signature = actions::signature(&p, piece, target, 2);
        assert!(
            set.actions.iter().any(|a| a.piece_id == piece.id
                && actions::signature(&p, piece, a.mv.to, 2) == signature)
        );
    }
}

#[test]
fn exact_local_knight_offsets_are_not_merged() {
    let mut p = fixture();
    p.pieces.retain(|p| p.kind == Kind::K || p.kind == Kind::N);
    p.pieces
        .iter_mut()
        .find(|p| p.kind == Kind::N)
        .unwrap()
        .color = Color::White;
    let knight = p.at(Square::new(0, 0)).unwrap();
    let a = Square::new(1, 2);
    let b = Square::new(2, 1);
    assert_eq!(
        actions::signature_with_config(&p, knight, a, legacy()),
        actions::signature_with_config(&p, knight, b, legacy())
    );
    assert_ne!(
        actions::signature(&p, knight, a, 2),
        actions::signature(&p, knight, b, 2)
    );
    assert_eq!(
        actions::generate(&p, ActionConfig::default())
            .actions
            .iter()
            .filter(|a| a.piece_id == knight.id)
            .count(),
        8
    );
}

#[test]
fn pawn_double_step_and_custom_promotion_reply_threats_are_distinct() {
    for promotion in [false, true] {
        let mut p = fixture();
        p.pieces.retain(|p| p.id != 4);
        let pawn = p.pieces.iter_mut().find(|p| p.id == 3).unwrap();
        pawn.kind = Kind::P;
        pawn.at = Square::new(0, 7);
        let (from, a, b) = if promotion {
            p.rules.black_promotion = 5;
            (Square::new(10, 0), Square::new(10, 15), Square::new(10, 13))
        } else {
            (Square::new(1, -5), Square::new(1, 4), Square::new(1, 2))
        };
        p.pieces.iter_mut().find(|p| p.id == 1).unwrap().at = from;
        mating_reserve(&mut p);
        p.validate().unwrap();
        let old = audit::compare(&p, Move::new(from, a), Move::new(from, b), legacy()).unwrap();
        assert!(
            old.same_signature && old.same_successor_features,
            "promotion={promotion}"
        );
        assert!(!old.differences.is_empty());
        assert!(
            !audit::compare(
                &p,
                Move::new(from, a),
                Move::new(from, b),
                ActionConfig::default()
            )
            .unwrap()
            .same_signature
        );
        assert_represented(&p, Move::new(from, a));
        assert_represented(&p, Move::new(from, b));
    }
}

#[test]
fn sliding_check_and_rook_fork_separates_equal_local_reply_groups() {
    let mut p: Position =
        serde_json::from_str(include_str!("fixtures/sliding-reply.json")).unwrap();
    mating_reserve(&mut p);
    p.validate().unwrap();
    let a = Move::new(Square::new(-3, 2), Square::new(-3, -10));
    let b = Move::new(Square::new(-3, 2), Square::new(-3, -14));
    let local_only = ActionConfig {
        sliding_refinement: false,
        ..ActionConfig::default()
    };
    let old = audit::compare(&p, a, b, local_only).unwrap();
    assert!(old.same_signature && old.same_successor_features);
    assert!(old.differences.is_empty());
    let fork = old
        .sliding
        .differences
        .iter()
        .find(|d| d.piece_id == 7)
        .unwrap();
    assert!(fork.right_only.iter().any(|w| w.reply
        == Move::new(Square::new(7, 5), Square::new(7, -4))
        && w.effect.attacks == vec![0, 1]));
    assert!(
        !audit::compare(&p, a, b, ActionConfig::default())
            .unwrap()
            .same_signature
    );
    assert_represented(&p, a);
    assert_represented(&p, b);
}

#[test]
fn a_capture_can_change_destination_without_changing_the_slider_reply_menu() {
    let mut p: Position =
        serde_json::from_str(include_str!("fixtures/sliding-reply.json")).unwrap();
    mating_reserve(&mut p);
    // Both realizations can be captured by the queen on its diagonal. Compare
    // effects by piece identity, not by insisting on the same absolute reply.
    let a = Move::new(Square::new(-3, 2), Square::new(-3, -5));
    let b = Move::new(Square::new(-3, 2), Square::new(4, 2));
    let compared = audit::compare(&p, a, b, ActionConfig::default()).unwrap();
    assert!(compared.sliding.candidates > 0);
    let qa = p.play(a).unwrap();
    let qb = p.play(b).unwrap();
    let capture_a = Move::new(Square::new(7, 5), a.to);
    let capture_b = Move::new(Square::new(7, 5), b.to);
    assert!(qa.legal(capture_a) && qb.legal(capture_b));
    for difference in compared.sliding.differences {
        assert!(
            !difference
                .left_only
                .iter()
                .chain(&difference.right_only)
                .any(|w| w.effect.captures == vec![1])
        );
    }
}
