use relative_chess::{
    actions::Rng,
    chess::*,
    features,
    network::{Mlp, softmax},
    neural, presets,
};

fn pressure(slider: Kind) -> Position {
    let mut p = presets::long_capture(10);
    p.castling.clear();
    p.pieces = vec![
        Piece {
            id: 0,
            color: Color::White,
            kind: Kind::K,
            at: Square::new(0, 0),
        },
        Piece {
            id: 1,
            color: Color::White,
            kind: Kind::Q,
            at: Square::new(50, 60),
        },
        Piece {
            id: 2,
            color: Color::Black,
            kind: Kind::K,
            at: Square::new(40, 40),
        },
        Piece {
            id: 3,
            color: Color::Black,
            kind: slider,
            at: if slider == Kind::B {
                Square::new(-3, -3)
            } else {
                Square::new(-3, 0)
            },
        },
    ];
    p
}

#[test]
fn king_escape_features_match_legal_steps_after_vacating_the_origin() {
    for slider in [Kind::R, Kind::B, Kind::Q] {
        for flip in [false, true] {
            let mut p = pressure(slider);
            if flip {
                for piece in &mut p.pieces {
                    piece.color = piece.color.other();
                }
            }
            for (side, color) in [p.turn, p.turn.other()].into_iter().enumerate() {
                let mut mover = p.clone();
                mover.turn = color;
                let king = mover.king(color).unwrap();
                let legal = (-1..=1)
                    .flat_map(|dx| (-1..=1).map(move |dy| (dx, dy)))
                    .filter(|&(dx, dy)| (dx, dy) != (0, 0))
                    .filter_map(|(dx, dy)| king.offset(dx, dy))
                    .filter(|&to| mover.legal(Move::new(king, to)))
                    .count();
                assert_eq!(
                    features::state(&p)[14 + side * 10],
                    legal as f32 / 8.,
                    "{slider:?} {color:?}"
                );
                assert_eq!(
                    neural::encode_mode(&p, Default::default(), true)
                        .tensors
                        .global[14 + side * 10],
                    legal as f32 / 8.
                );
            }
        }
    }
}

#[test]
fn handcrafted_king_safety_rewards_our_escapes_and_enemy_king_pressure() {
    let p = pressure(Kind::R);
    // Equal king values cancel; Q-R=400. Our six escapes versus enemy's eight
    // cost7.5, and the enemy rook on our king's rank costs1.875.
    assert!((features::evaluate(&p) - (390.625_f32 / 700.).tanh()).abs() < 1e-6);
    let mut safer = p.clone();
    safer.pieces.iter_mut().find(|p| p.id == 3).unwrap().at = Square::new(-3, 2);
    assert!(features::evaluate(&safer) > features::evaluate(&p));
    let mut other = p.clone();
    other.turn = other.turn.other();
    assert!((features::evaluate(&p) + features::evaluate(&other)).abs() < 1e-6);
}

#[test]
fn icn_export_preserves_explicit_promotions_en_passant_and_piece_color_rights() {
    let mut p = pressure(Kind::R);
    p.pieces[0].at = Square::new(4, 1);
    p.pieces[3].at = Square::new(8, 1); // Black rook cannot inherit White's K right.
    p.castling = "K".into();
    p.rules.white_promotion = 400;
    p.rules.black_promotion = -5;
    p.halfmove = 42;
    p.fullmove = 17;
    p.ep = Some(Square::new(1_000_000, 20));
    let text = p.to_icn();
    assert!(
        text.starts_with("w 42/100 17 (400;Q,R,B,N|-5;Q,R,B,N) "),
        "{text}"
    );
    assert!(text.contains("K4,1|") && text.contains("r8,1 "), "{text}");
    assert!(text.ends_with(" 1000000,20"), "{text}");
    let classic = presets::classic().to_icn();
    for flag in ["K5,1+", "R1,1+", "R8,1+", "k5,8+", "r1,8+", "r8,8+"] {
        assert!(classic.contains(flag), "missing {flag}");
    }
}

fn weights(m: &Mlp) -> Vec<f32> {
    m.w1.iter()
        .chain(&m.b1)
        .chain(&m.w2)
        .chain(std::iter::once(&m.b2))
        .copied()
        .collect()
}
fn perturb(m: &mut Mlp, index: usize, delta: f32) {
    *m.w1
        .iter_mut()
        .chain(&mut m.b1)
        .chain(&mut m.w2)
        .chain(std::iter::once(&mut m.b2))
        .nth(index)
        .unwrap() += delta;
}

#[test]
fn softmax_update_matches_finite_difference_and_action_permutation() {
    let m = Mlp::new(2, 3, &mut Rng(8912));
    let x = [vec![1., 0.3], vec![-0.8, 1.], vec![0.4, -0.6]];
    let target = [0.1, 0.7, 0.2];
    let loss = |m: &Mlp| {
        softmax(&x.iter().map(|f| m.predict(f)).collect::<Vec<_>>())
            .iter()
            .zip(target)
            .map(|(p, t)| -t * p.ln())
            .sum::<f32>()
    };
    let probs = softmax(&x.iter().map(|f| m.predict(f)).collect::<Vec<_>>());
    let mut gradients: Vec<_> = x
        .iter()
        .zip(probs)
        .zip(target)
        .map(|((f, p), t)| (f.as_slice(), p - t))
        .collect();
    let mut trained = m.clone();
    trained.update_batch(&gradients, 0.1);
    for (i, (before, after)) in weights(&m).into_iter().zip(weights(&trained)).enumerate() {
        let mut plus = m.clone();
        perturb(&mut plus, i, 0.001);
        let mut minus = m.clone();
        perturb(&mut minus, i, -0.001);
        let numerical = (loss(&plus) - loss(&minus)) / 0.002;
        assert!(
            ((before - after) / 0.1 - numerical).abs() < 0.0003,
            "parameter {i}"
        );
    }
    gradients.reverse();
    let mut reversed = m.clone();
    reversed.update_batch(&gradients, 0.1);
    assert!(
        weights(&trained)
            .iter()
            .zip(weights(&reversed))
            .all(|(a, b)| (a - b).abs() < 1e-7)
    );
    assert!(loss(&trained) < loss(&m));
    // A shared softmax logit bias has exactly zero cross-entropy gradient.
    assert!((trained.b2 - m.b2).abs() < 1e-7);
}

#[test]
fn merged_relative_actions_can_resolve_into_their_distant_tail() {
    use relative_chess::actions::{self, ActionConfig};
    let p = presets::long_capture(1_000_000);
    let mut merged_tails = 0;
    let mut chosen_tails = 0;
    for seed in 0..64 {
        let set = actions::generate(
            &p,
            ActionConfig {
                seed,
                ..ActionConfig::default()
            },
        );
        for a in set.actions {
            assert!(p.legal(a.mv));
            if a.regions.len() > 1
                && a.regions
                    .iter()
                    .any(|r| r.last_step.parse::<i128>().unwrap() > 1_000_000_000_000)
            {
                merged_tails += 1;
                if a.mv.from.distance(a.mv.to) > 1_000_000_000_000 {
                    chosen_tails += 1;
                }
            }
        }
    }
    assert!(merged_tails > 0, "fixture must exercise a merged open tail");
    assert!(
        chosen_tails > 0,
        "all merged tail candidates were discarded across 64 seeds"
    );
}

#[test]
fn history_refinement_separates_repetition_draws_even_without_tactical_refinement() {
    use relative_chess::actions::{self, ActionConfig};
    let mut p = presets::long_capture(1_000_000);
    p.pieces.iter_mut().find(|p| p.id == 1).unwrap().at = Square::new(50, 0);
    p.turn = Color::Black;
    let cycle = [
        Move::new(Square::new(5, 5), Square::new(5, 6)),
        Move::new(Square::new(50, 0), Square::new(0, 0)),
        Move::new(Square::new(5, 6), Square::new(5, 5)),
        Move::new(Square::new(0, 0), Square::new(50, 0)),
    ];
    for mv in cycle.into_iter().chain(cycle.into_iter().take(3)) {
        assert!(p.legal(mv));
        assert_eq!(actions::status(&p).state, "playing");
        p = p.after(mv);
    }
    p.validate().unwrap();
    let repeat = Move::new(Square::new(0, 0), Square::new(50, 0));
    let other = Move::new(Square::new(0, 0), Square::new(60, 0));
    assert!(p.legal(repeat) && p.legal(other));
    let piece = p.at(repeat.from).unwrap();
    for tactical_refinement in [true, false] {
        let cfg = ActionConfig {
            tactical_refinement,
            ..ActionConfig::default()
        };
        assert_ne!(
            actions::signature_with_config(&p, piece, repeat.to, cfg),
            actions::signature_with_config(&p, piece, other.to, cfg)
        );
        let set = actions::generate(&p, cfg);
        let repeat_action = set
            .actions
            .iter()
            .find(|a| a.mv == repeat)
            .expect("repeating square must be cut into its own action");
        assert_eq!(repeat_action.represented_squares, "1");
        let f_repeat = features::action(&p, repeat_action);
        assert_eq!(f_repeat[32], 1.0);
        assert_eq!(f_repeat[33], 1.0);
    }
    assert_eq!(
        actions::status(&p.after(repeat)).reason.as_deref(),
        Some("threefold repetition")
    );
    assert_eq!(actions::status(&p.after(other)).state, "playing");
    let mut incomplete = p.clone();
    incomplete.history_squares.pop();
    assert!(incomplete.validate().is_err());
}
