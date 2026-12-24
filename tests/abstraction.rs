use relative_chess::{
    actions::{self, ActionConfig, Rng},
    chess::*,
    features, presets,
};
use std::collections::HashSet;

#[test]
fn seeded_mixed_positions_keep_legal_witnesses_and_relative_coverage() {
    let mut rng = Rng(11837);
    let mut checked = 0;
    for _ in 0..150 {
        let mut p = presets::long_capture(6);
        p.rules.bounds = Some(Bounds {
            min_x: -8,
            max_x: 8,
            min_y: -8,
            max_y: 8,
        });
        p.pieces[0].at = Square::new(-7, -7);
        p.pieces[2].at = Square::new(7, 7);
        p.pieces.retain(|piece| piece.kind == Kind::K);
        for id in 10..16 {
            let kinds = [Kind::Q, Kind::R, Kind::B, Kind::N, Kind::P];
            p.pieces.push(Piece {
                id,
                color: if id % 2 == 0 {
                    Color::White
                } else {
                    Color::Black
                },
                kind: kinds[(rng.next_u64() % 5) as usize],
                at: Square::new(
                    (rng.next_u64() % 11) as i64 - 5,
                    (rng.next_u64() % 11) as i64 - 5,
                ),
            });
        }
        if p.validate().is_err() || p.in_check(p.turn.other()) {
            continue;
        }
        checked += 1;
        let full = brute_moves(&p);
        let set = actions::generate(&p, ActionConfig::default());
        let reference = actions::generate(
            &p,
            ActionConfig {
                fast_slider_legality: false,
                ..ActionConfig::default()
            },
        );
        assert_eq!(
            serde_json::to_value(&set.actions).unwrap(),
            serde_json::to_value(reference.actions).unwrap()
        );
        // In check the fast path draws only each ray's one possible candidate
        // (SliderSafety::check_step): fewer draws, exactly the same legal ones.
        let legal_draws = |s: &actions::GenerationStats| s.raw_representatives - s.legality_rejections;
        assert_eq!(legal_draws(&set.stats), legal_draws(&reference.stats));
        assert!(set.stats.raw_representatives <= reference.stats.raw_representatives);
        if !p.in_check(p.turn) {
            assert_eq!(set.stats.raw_representatives, reference.stats.raw_representatives);
        }
        assert_eq!(actions::has_legal_move(&p), !full.is_empty());
        let signatures: HashSet<_> = set
            .actions
            .iter()
            .map(|a| {
                let piece = p.at(a.mv.from).unwrap();
                (
                    piece.id,
                    actions::signature(&p, piece, a.mv.to, 2),
                    a.mv.promotion,
                )
            })
            .collect();
        for mv in full {
            let piece = p.at(mv.from).unwrap();
            assert!(
                signatures.contains(&(
                    piece.id,
                    actions::signature(&p, piece, mv.to, 2),
                    mv.promotion
                )),
                "Lost {}",
                mv.label()
            );
        }
        for action in &set.actions {
            let reference = features::action(&p, action);
            let piece = p.at(action.mv.from).unwrap();
            for region in action.regions.iter().take(2) {
                let mut t = region.last_step.parse::<i128>().unwrap();
                if t.rem_euclid(2) != region.step_parity as i128 {
                    t -= 1;
                }
                if t < region.first_step.parse::<i128>().unwrap() {
                    continue;
                }
                let mut sample = action.clone();
                sample.mv.to = piece
                    .at
                    .ray(region.direction[0], region.direction[1], t)
                    .unwrap();
                assert!(p.legal(sample.mv));
                assert_eq!(reference, features::action(&p, &sample));
            }
        }
    }
    assert!(
        checked >= 50,
        "Too few independently valid positions: {checked}"
    );
}

#[test]
fn slider_legality_optimization_preserves_search_with_both_evaluators_and_modes() {
    use relative_chess::{
        network::Model,
        search::{self, SearchConfig, SearchMode},
    };
    let model = Model::new(11837);
    for preset in presets::all() {
        for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
            for evaluator in [None, Some(&model)] {
                let config = SearchConfig {
                    simulations: 128,
                    milliseconds: 10000,
                    mode,
                    ..SearchConfig::default()
                };
                let fast = search::search(&preset.position, config, evaluator);
                let full = search::search(
                    &preset.position,
                    SearchConfig {
                        fast_slider_legality: false,
                        ..config
                    },
                    evaluator,
                );
                let fingerprint = |mut r: search::SearchResult| {
                    r.stats = search::SearchStats::default();
                    serde_json::to_value(r).unwrap()
                };
                assert_eq!(fast.stats.nodes, full.stats.nodes);
                assert_eq!(fast.stats.generated_actions, full.stats.generated_actions);
                assert_eq!(fast.stats.full_expansions, full.stats.full_expansions);
                // In check the fast path draws only each ray's one possible
                // candidate: fewer draws and tests, exactly the same legal ones.
                assert_eq!(
                    fast.stats.raw_representatives - fast.stats.legality_rejections,
                    full.stats.raw_representatives - full.stats.legality_rejections
                );
                assert!(fast.stats.raw_representatives <= full.stats.raw_representatives);
                assert_eq!(
                    fast.stats.slider_safety_tests + fast.stats.full_legality_tests,
                    fast.stats.raw_representatives
                );
                assert_eq!(full.stats.full_legality_tests, full.stats.raw_representatives);
                assert_eq!(
                    fingerprint(fast),
                    fingerprint(full),
                    "{} {mode:?}",
                    preset.id
                );
            }
        }
    }
}

#[test]
fn seeds_change_coordinates_without_changing_relative_choices() {
    let p = presets::long_capture(1_000_000);
    let a = actions::generate(
        &p,
        ActionConfig {
            seed: 42,
            ..ActionConfig::default()
        },
    );
    let b = actions::generate(
        &p,
        ActionConfig {
            seed: 43,
            ..ActionConfig::default()
        },
    );
    assert_eq!(
        a.actions.iter().map(|a| &a.id).collect::<Vec<_>>(),
        b.actions.iter().map(|a| &a.id).collect::<Vec<_>>()
    );
    assert!(a.actions.iter().zip(&b.actions).any(|(a, b)| a.mv != b.mv));
    for (a, b) in a.actions.iter().zip(&b.actions) {
        assert_eq!(a.signature, b.signature);
    }
}

#[test]
fn distant_gap_size_does_not_increase_the_number_of_actions() {
    let counts: Vec<_> = [
        1000,
        1_000_000,
        1_000_000_000_000,
        1_000_000_000_000_000_000,
    ]
    .into_iter()
    .map(|d| {
        actions::generate(&presets::long_capture(d), ActionConfig::default())
            .actions
            .len()
    })
    .collect();
    assert!(counts.iter().all(|&n| n == counts[0]), "{counts:?}");
}
