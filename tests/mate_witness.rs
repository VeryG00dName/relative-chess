use relative_chess::{
    actions::{self, ActionConfig},
    chess::*,
    network::Model,
    presets,
    search::{self, SearchConfig},
};

fn distant_evasion() -> Position {
    serde_json::from_str(include_str!("fixtures/distant-only-evasion.json")).unwrap()
}
#[test]
fn an_inconclusive_local_probe_does_not_hide_a_distant_only_evasion() {
    let p = distant_evasion();
    p.validate().unwrap();
    assert!(p.in_check(p.turn));
    assert_eq!(actions::quick_legal_move(&p), None);
    let set = actions::generate(&p, ActionConfig::default());
    assert_eq!(set.actions.len(), 1);
    assert_eq!(
        set.actions[0].mv,
        Move::new(Square::new(1000, 5), Square::new(0, 5))
    );
    assert!(actions::has_legal_move(&p));
    let mut root = p.clone();
    root.turn = Color::Black;
    root.pieces.iter_mut().find(|p| p.id == 10).unwrap().at.x = 5;
    root.validate().unwrap();
    let result = search::search(
        &root,
        SearchConfig {
            simulations: 8,
            milliseconds: 10000,
            ..SearchConfig::default()
        },
        None,
    );
    assert!(result.stats.mate_full_generations > 0);
    assert!(result.proof.is_none());
    let mut mate = p;
    mate.pieces.retain(|p| p.id != 8);
    assert_eq!(actions::quick_legal_move(&mate), None);
    assert!(!actions::has_legal_move(&mate));
    assert_eq!(actions::status(&mate).state, "checkmate");
}

#[test]
fn a_local_witness_is_an_exact_legal_reply_including_custom_promotion() {
    let mut p = presets::long_capture(1000);
    p = p
        .play(Move::new(Square::new(0, 0), Square::new(0, 5)))
        .unwrap();
    assert!(p.in_check(p.turn));
    assert!(p.legal(actions::quick_legal_move(&p).unwrap()));
    let mut p = distant_evasion();
    p.pieces.push(Piece {
        id: 11,
        color: Color::White,
        kind: Kind::P,
        at: Square::new(1, 2),
    });
    p.pieces.iter_mut().find(|p| p.id == 10).unwrap().at = Square::new(0, 3);
    p.rules.white_promotion = 3;
    p.validate().unwrap();
    let mv = actions::quick_legal_move(&p).unwrap();
    assert!(p.legal(mv));
    assert_eq!(mv.promotion, Some(Kind::Q));
    assert_eq!(mv.to, Square::new(0, 3));
}

#[test]
fn witness_verification_preserves_complete_search_results_and_actual_mates() {
    let model = Model::new(11837);
    let mut positions: Vec<_> = presets::all().into_iter().map(|p| p.position).collect();
    positions.push(serde_json::from_str(include_str!("fixtures/check-heavy.json")).unwrap());
    for p in positions {
        p.validate().unwrap();
        for evaluator in [None, Some(&model)] {
            let cfg = SearchConfig {
                simulations: 128,
                milliseconds: 10000,
                ..SearchConfig::default()
            };
            let fast = search::search(&p, cfg, evaluator);
            let full = search::search(
                &p,
                SearchConfig {
                    fast_mate_verification: false,
                    ..cfg
                },
                evaluator,
            );
            assert_eq!(fast.stats.nodes, full.stats.nodes);
            assert_eq!(fast.stats.simulations, full.stats.simulations);
            assert_eq!(fast.stats.full_expansions, full.stats.full_expansions);
            assert_eq!(fast.stats.mate_verifications, full.stats.mate_verifications);
            assert_eq!(
                fast.stats.mate_legal_witnesses + fast.stats.mate_full_generations,
                full.stats.mate_full_generations
            );
            let fingerprint = |mut r: search::SearchResult| {
                r.stats = search::SearchStats::default();
                serde_json::to_value(r).unwrap()
            };
            assert_eq!(fingerprint(fast), fingerprint(full));
        }
    }
}
