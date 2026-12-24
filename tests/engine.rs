use relative_chess::{
    actions::{self, ActionConfig, Rng},
    chess::*,
    features,
    network::Model,
    presets,
    search::{self, SearchConfig, SearchMode},
};
use std::collections::HashSet;

#[test]
fn orthodox_start_perft() {
    let p = Position::from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        true,
    )
    .unwrap();
    assert_eq!(perft(&p, 1), 20);
    assert_eq!(perft(&p, 2), 400);
    assert_eq!(perft(&p, 3), 8902);
}
#[test]
fn castling_kiwipete_perft() {
    let p = Position::from_fen(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        true,
    )
    .unwrap();
    assert_eq!(perft(&p, 1), 48);
    assert_eq!(perft(&p, 2), 2039);
}
#[test]
fn en_passant_cannot_expose_king() {
    let p = Position::from_fen("k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", true).unwrap();
    assert!(!p.legal(Move::new(Square::new(5, 5), Square::new(4, 6))));
    let q = Position::from_fen("k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1", true).unwrap();
    let q = q
        .play(Move::new(Square::new(5, 5), Square::new(4, 6)))
        .unwrap();
    assert!(q.at(Square::new(4, 5)).is_none());
    assert_eq!(q.pieces.len(), 3);
}
#[test]
fn no_castling_through_attack() {
    let p = Position::from_fen("k4r2/8/8/8/8/8/8/4K2R w K - 0 1", true).unwrap();
    assert!(!p.can_castle(Color::White, true));
}
#[test]
fn promotion_has_four_legal_choices() {
    let p = Position::from_fen("7k/P7/8/8/8/8/8/7K w - - 0 1", false).unwrap();
    let moves = actions::generate(&p, ActionConfig::default()).actions;
    assert_eq!(
        moves
            .iter()
            .filter(|a| a.mv.from == Square::new(1, 7))
            .count(),
        4
    );
}
#[test]
fn giant_capture_and_blocker() {
    for distance in [1000, 1_000_000, 1_000_000_000_000, i64::MAX - 4] {
        let mut p = presets::long_capture(distance);
        let m = Move::new(Square::new(0, 0), Square::new(0, distance));
        assert!(p.legal(m));
        assert!(
            actions::generate(&p, ActionConfig::default())
                .actions
                .iter()
                .any(|a| a.mv == m)
        );
        p.pieces.push(Piece {
            id: 50,
            color: Color::White,
            kind: Kind::P,
            at: Square::new(0, 100),
        });
        assert!(!p.legal(m));
    }
}
#[test]
fn all_presets_validate() {
    for p in presets::all() {
        p.position
            .validate()
            .unwrap_or_else(|e| panic!("{}: {e}", p.id));
        assert!(
            !p.position.in_check(p.position.turn.other()),
            "{} has the nonmoving king in check",
            p.id
        );
    }
}
#[test]
fn checkmate_in_one_has_no_edge() {
    let p = presets::mate();
    let m = Move::new(Square::new(3, 1), Square::new(0, 1));
    assert!(p.legal(m));
    let next = p.after(m);
    let status = actions::status(&next);
    assert_eq!(status.state, "checkmate");
    assert_eq!(status.winner, Some(Color::White));
}
#[test]
fn mcts_finds_giant_capture() {
    let p = presets::long_capture(1_000_000);
    let result = search::search(
        &p,
        SearchConfig {
            simulations: 96,
            milliseconds: 5000,
            ..SearchConfig::default()
        },
        None,
    );
    assert_eq!(result.best_move.unwrap().to, Square::new(0, 1_000_000));
    assert!(result.stats.root_expanded < result.stats.root_actions);
}
#[test]
fn search_finds_mate() {
    for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
        let p = presets::mate();
        let result = search::search(
            &p,
            SearchConfig {
                simulations: 1000,
                milliseconds: 5000,
                mode,
                alpha_depth: 3,
                ..SearchConfig::default()
            },
            None,
        );
        let status = actions::status(&p.after(result.best_move.unwrap()));
        assert_eq!(status.state, "checkmate", "{mode:?}");
    }
}
#[test]
fn repetition_ignores_irrelevant_en_passant_and_piece_ids() {
    let mut p = Position::from_fen("k7/8/8/8/4P3/8/8/7K b - e3 0 1", false).unwrap();
    let k = p.key();
    p.ep = None;
    assert_eq!(p.key(), k);
    for piece in &mut p.pieces {
        piece.id += 20;
    }
    assert_eq!(p.key(), k);
}
#[test]
fn fifty_move_and_repetition() {
    let mut p = presets::long_capture(1000);
    p.halfmove = 100;
    assert_eq!(actions::status(&p).reason.as_deref(), Some("50-move rule"));
    p.halfmove = 0;
    p.history = vec![p.key(), p.key()];
    assert_eq!(
        actions::status(&p).reason.as_deref(),
        Some("threefold repetition")
    );
}
#[test]
fn exact_integer_roundtrip() {
    let mut p = presets::long_capture(i64::MAX - 4);
    p.pieces[0].at.x = i64::MIN + 4;
    let text = serde_json::to_string(&p).unwrap();
    assert!(text.contains("9223372036854775803"));
    let q: Position = serde_json::from_str(&text).unwrap();
    assert_eq!(p.key(), q.key());
    let _ = actions::generate(&q, ActionConfig::default());
}
#[test]
fn fresh_network_can_learn_and_reload() {
    let mut m = Model::new(42);
    let f = features::state(&presets::classic());
    let initial = m.value(&f);
    for _ in 0..100 {
        let v = m.value(&f);
        m.value.update(&f, 2. * (v - 1.) * (1. - v * v), 0.01);
    }
    assert!(m.value(&f) > initial + 0.5);
    let path = std::env::temp_dir().join(format!(
        "relative-chess-network-{}.json",
        std::process::id()
    ));
    m.save(path.to_str().unwrap()).unwrap();
    let n = Model::load(path.to_str().unwrap()).unwrap();
    assert_eq!(m.value(&f), n.value(&f));
    std::fs::remove_file(path).unwrap();
}
#[test]
fn relative_actions_cover_every_bounded_signature() {
    let mut rng = Rng(7123);
    for _ in 0..60 {
        let mut p = presets::long_capture(6);
        p.rules.bounds = Some(Bounds {
            min_x: -8,
            max_x: 8,
            min_y: -8,
            max_y: 8,
        });
        p.castling.clear();
        p.pieces[0].at = Square::new(-7, -7);
        p.pieces[2].at = Square::new(7, 7);
        p.pieces[1].at = Square::new(
            (rng.next_u64() % 9) as i64 - 4,
            (rng.next_u64() % 9) as i64 - 4,
        );
        p.pieces[3].at = Square::new(
            (rng.next_u64() % 9) as i64 - 4,
            (rng.next_u64() % 9) as i64 - 4,
        );
        if p.validate().is_err() {
            continue;
        }
        let generated = actions::generate(&p, ActionConfig::default());
        let mut actual = HashSet::new();
        for a in &generated.actions {
            assert!(p.legal(a.mv));
            let piece = p.at(a.mv.from).unwrap();
            actual.insert((
                piece.id,
                actions::signature(&p, piece, a.mv.to, 2),
                a.mv.promotion,
            ));
        }
        for m in brute_moves(&p) {
            let piece = p.at(m.from).unwrap();
            assert!(
                actual.contains(&(
                    piece.id,
                    actions::signature(&p, piece, m.to, 2),
                    m.promotion
                )),
                "Missing bounded signature for {}",
                m.label()
            );
        }
    }
}
#[test]
fn resolver_regions_preserve_signature_and_legality() {
    for preset in presets::all() {
        let p = &preset.position;
        let set = actions::generate(p, ActionConfig::default());
        for a in set.actions {
            let piece = p.at(a.mv.from).unwrap();
            let reference = actions::signature(p, piece, a.mv.to, 2);
            for region in &a.regions {
                let lo = region.first_step.parse::<i128>().unwrap();
                let hi = region.last_step.parse::<i128>().unwrap();
                for mut t in [lo, hi, lo + (hi - lo) / 2] {
                    t += (region.step_parity as i128 - t.rem_euclid(2)).rem_euclid(2);
                    if t > hi {
                        continue;
                    }
                    let to = piece
                        .at
                        .ray(region.direction[0], region.direction[1], t)
                        .unwrap();
                    assert_eq!(
                        reference,
                        actions::signature(p, piece, to, 2),
                        "{} {} region at {t}",
                        preset.id,
                        a.id
                    );
                    assert!(p.legal(Move::new(piece.at, to)));
                    let mut sample = a.clone();
                    sample.mv.to = to;
                    assert_eq!(
                        features::action(p, &a),
                        features::action(p, &sample),
                        "Action features changed within {}",
                        a.id
                    );
                    assert_eq!(
                        features::state(&p.after_geometry(a.mv)),
                        features::state(&p.after_geometry(sample.mv)),
                        "Value features changed within {}",
                        a.id
                    );
                }
            }
        }
    }
}

#[test]
fn distant_adjacent_lines_are_distinct() {
    let mut p = presets::long_capture(1_000_000);
    p.pieces[2].at = Square::new(1_000_000, 1_000_000);
    let mover = p.at(Square::new(0, 0)).unwrap();
    assert_ne!(
        actions::signature(&p, mover, Square::new(999_999, 0), 2),
        actions::signature(&p, mover, Square::new(999_000, 0), 2)
    );
}

#[test]
fn history_serializes_as_exact_strings() {
    let mut p = presets::classic();
    p.history = vec![u64::MAX, 9_007_199_254_740_993];
    let text = serde_json::to_string(&p).unwrap();
    assert!(text.contains("\"18446744073709551615\""));
    let q: Position = serde_json::from_str(&text).unwrap();
    assert_eq!(p.history, q.history);
}

#[test]
fn lazy_expansion_preserves_search_decisions() {
    for name in ["classical", "million", "open", "check"] {
        let p = presets::all()
            .into_iter()
            .find(|p| p.id == name)
            .unwrap()
            .position;
        let cfg = SearchConfig {
            simulations: 128,
            milliseconds: 10000,
            ..SearchConfig::default()
        };
        let lazy = search::search(&p, cfg, None);
        let eager = search::search(
            &p,
            SearchConfig {
                lazy_expansion: false,
                ..cfg
            },
            None,
        );
        assert_eq!(lazy.best_move, eager.best_move, "{name}");
        assert_eq!(lazy.value, eager.value, "{name}");
        assert_eq!(lazy.stats.simulations, eager.stats.simulations);
        assert!(lazy.stats.full_expansions < eager.stats.full_expansions);
        assert_eq!(
            lazy.candidates.iter().map(|a| a.visits).collect::<Vec<_>>(),
            eager
                .candidates
                .iter()
                .map(|a| a.visits)
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn evaluator_head_ablation_isolates_unused_weights() {
    use search::{PolicySource, ValueSource};
    let p = presets::classic();
    let model = Model::new(8271);
    let mut changed_value = model.clone();
    changed_value.value.w2.fill(0.);
    changed_value.value.b2 = -8.;
    let mut changed_policy = model.clone();
    changed_policy.policy.w2.fill(0.);
    changed_policy.policy.b2 = 8.;
    // Ignore wall-clock profiling; compare actual choices, priors and values.
    let fingerprint = |r: search::SearchResult| {
        (
            r.best_move,
            r.value,
            r.candidates
                .into_iter()
                .map(|a| (a.action.id, a.visits, a.prior, a.value))
                .collect::<Vec<_>>(),
        )
    };
    for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
        let cfg = SearchConfig {
            simulations: 64,
            milliseconds: 10000,
            mode,
            ..SearchConfig::default()
        };
        let baseline = fingerprint(search::search(&p, cfg, None));
        let bypass = SearchConfig {
            policy_source: PolicySource::Heuristic,
            value_source: ValueSource::Heuristic,
            ..cfg
        };
        assert_eq!(
            baseline,
            fingerprint(search::search(&p, bypass, Some(&model)))
        );
        let policy_only = SearchConfig {
            value_source: ValueSource::Heuristic,
            ..cfg
        };
        assert_eq!(
            fingerprint(search::search(&p, policy_only, Some(&model))),
            fingerprint(search::search(&p, policy_only, Some(&changed_value)))
        );
        let value_only = SearchConfig {
            policy_source: PolicySource::Heuristic,
            ..cfg
        };
        assert_eq!(
            fingerprint(search::search(&p, value_only, Some(&model))),
            fingerprint(search::search(&p, value_only, Some(&changed_policy)))
        );
        let uniform = search::search(
            &p,
            SearchConfig {
                policy_source: PolicySource::Uniform,
                ..cfg
            },
            Some(&model),
        );
        let prior = 1. / uniform.candidates.len() as f32;
        assert!(uniform.candidates.iter().all(|a| a.prior == prior));
        assert!(uniform.evaluator.contains("uniform policy + MLP value"));
    }
    let legacy: SearchConfig = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy.policy_source, PolicySource::Auto);
    assert_eq!(legacy.value_source, ValueSource::Auto);
}

#[test]
fn exact_input_cache_preserves_neural_search() {
    let model = Model::new(11837);
    for preset in presets::all().into_iter().filter(|p| p.id != "mate") {
        for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
            let cfg = SearchConfig {
                simulations: 128,
                milliseconds: 10000,
                mode,
                ..SearchConfig::default()
            };
            let cached = search::search(&preset.position, cfg, Some(&model));
            let direct = search::search(
                &preset.position,
                SearchConfig {
                    cache_inference: false,
                    ..cfg
                },
                Some(&model),
            );
            assert_eq!(cached.best_move, direct.best_move, "{} {mode:?}", preset.id);
            assert_eq!(cached.value, direct.value);
            assert_eq!(cached.principal_variation, direct.principal_variation);
            assert_eq!(cached.stats.nodes, direct.stats.nodes);
            assert_eq!(cached.stats.full_expansions, direct.stats.full_expansions);
            for (a, b) in cached.candidates.iter().zip(&direct.candidates) {
                assert_eq!(a.action.id, b.action.id);
                assert_eq!((a.prior, a.visits, a.value), (b.prior, b.visits, b.value));
            }
            assert_eq!(direct.stats.policy_cache_hits, 0);
            assert_eq!(direct.stats.value_cache_hits, 0);
            assert!(cached.stats.policy_cache_hits > 0);
            assert_eq!(
                cached.stats.policy_cache_hits + cached.stats.policy_network_evaluations,
                direct.stats.policy_network_evaluations,
            );
            assert_eq!(
                cached.stats.value_cache_hits + cached.stats.value_network_evaluations,
                direct.stats.value_network_evaluations,
            );
        }
    }
}
