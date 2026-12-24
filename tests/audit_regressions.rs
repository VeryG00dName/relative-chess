use relative_chess::{
    actions::{self, ActionConfig},
    chess::*,
    features::AttackMap,
    neural, presets,
};

#[test]
fn ep_capture_promotion_changes_identity_and_has_neural_flags() {
    let mut p = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1", false).unwrap();
    // Keep this outside the project's adjudicated K+P versus K+P dead class.
    p.pieces.push(Piece {
        id: 99,
        color: Color::White,
        kind: Kind::R,
        at: Square::new(8, 2),
    });
    p.rules.white_promotion = 6;
    p.validate().unwrap();
    assert_eq!(p.effective_ep(), Some(Square::new(4, 6)));
    let mut without = p.clone();
    without.ep = None;
    assert_ne!(p.key(), without.key());
    let encoded = neural::encode_request(&p, ActionConfig::default(), false, false);
    let pawn = p
        .pieces
        .iter()
        .position(|x| x.at == Square::new(5, 5))
        .unwrap();
    assert_eq!(encoded.tensors.pieces[pawn][11], 1.);
    assert_eq!(encoded.tensors.global[42], 1.);
    let choices: Vec<_> = encoded
        .actions
        .iter()
        .filter(|a| a.mv.from == Square::new(5, 5) && a.mv.to == Square::new(4, 6))
        .collect();
    assert_eq!(choices.len(), 4);
    assert!(
        choices
            .iter()
            .all(|a| a.mv.promotion.is_some() && a.capture == Some(Kind::P))
    );
}

#[test]
fn custom_positions_reject_impossible_pawns_and_castling_flags() {
    for rights in ["KK", "QK"] {
        let mut p = presets::classic();
        p.castling = rights.into();
        assert!(p.validate().unwrap_err().contains("unique and ordered"));
    }
    let mut p = presets::classic();
    p.pieces.retain(|p| p.at != Square::new(8, 1));
    assert!(p.validate().unwrap_err().contains("starting squares"));
    let mut p = presets::classic();
    p.pieces.retain(|p| p.at != Square::new(1, 8));
    p.pieces
        .iter_mut()
        .find(|p| p.at == Square::new(1, 2))
        .unwrap()
        .at = Square::new(1, 8);
    assert!(p.validate().unwrap_err().contains("promotion rank"));
}

#[test]
fn exhaustive_action_order_is_stable_when_piece_storage_is_reordered() {
    let mut p = Position::from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        true,
    )
    .unwrap();
    let config = ActionConfig {
        exhaustive: true,
        ..ActionConfig::default()
    };
    let a = actions::generate(&p, config);
    p.pieces.reverse();
    let b = actions::generate(&p, config);
    let keys = |v: &actions::ActionSet| {
        v.actions
            .iter()
            .map(|a| (a.piece_id, a.id.clone()))
            .collect::<Vec<_>>()
    };
    assert_eq!(keys(&a), keys(&b));
    assert!(keys(&a).windows(2).all(|w| w[0] <= w[1]));
}

#[test]
fn attack_map_matches_independent_rule_queries_through_playouts_and_extreme_positions() {
    let mut starts: Vec<_> = presets::all().into_iter().map(|p| p.position).collect();
    starts.push(presets::long_capture(i64::MAX - 4));
    for mut p in starts {
        for step in 0..12 {
            let table = AttackMap::new(&p);
            for (i, a) in p.pieces.iter().enumerate() {
                for (j, b) in p.pieces.iter().enumerate() {
                    assert_eq!(table.attacks(i, j), p.attacks(*a, b.at));
                }
                for c in [Color::White, Color::Black] {
                    assert_eq!(table.attacked(&p, i, c), p.attacked(a.at, c));
                }
            }
            for c in [Color::White, Color::Black] {
                assert_eq!(table.in_check(&p, c), p.in_check(c));
            }
            let moves = actions::generate(&p, ActionConfig::default()).actions;
            if moves.is_empty() {
                break;
            }
            p = p.after(moves[(step * 7919 + 17) % moves.len()].mv);
        }
    }
}
