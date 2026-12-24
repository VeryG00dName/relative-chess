use relative_chess::{
    chess::Position,
    network::Model,
    presets,
    search::{self, PolicySource, SearchConfig, SearchMode},
};
use std::collections::BTreeMap;

#[test]
fn forcing_admission_preserves_actions_and_priors_and_admits_a_low_ranked_capture() {
    let pos = presets::long_capture(1000);
    let cfg = SearchConfig {
        simulations: 8,
        milliseconds: 10000,
        policy_source: PolicySource::Uniform,
        ..SearchConfig::default()
    };
    let default = search::search(&pos, cfg, None);
    let forcing = search::search(
        &pos,
        SearchConfig {
            forcing_first: true,
            ..cfg
        },
        None,
    );
    let entries = |r: &search::SearchResult| {
        r.candidates
            .iter()
            .map(|a| {
                (
                    a.action.id.clone(),
                    (serde_json::to_value(&a.action).unwrap(), a.prior.to_bits()),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(entries(&default), entries(&forcing));
    let capture = |r: &search::SearchResult| {
        r.candidates
            .iter()
            .find(|a| a.action.capture.is_some())
            .unwrap()
            .visits
    };
    assert_eq!(capture(&default), 0);
    assert!(capture(&forcing) > 0);
    assert_eq!(default.stats.simulations, forcing.stats.simulations);
    let legacy: SearchConfig = serde_json::from_str("{}").unwrap();
    assert!(!legacy.forcing_first);
}

#[test]
fn forcing_admission_leaves_root_evasions_and_alpha_beta_unchanged() {
    let model = Model::new(11837);
    let checked = Position::from_fen("k7/8/8/8/8/5n2/8/4KR2 w - - 0 1", false).unwrap();
    let open = presets::all()
        .into_iter()
        .find(|p| p.id == "open")
        .unwrap()
        .position;
    // One visit isolates root admission. After an evasion, deeper unchecked
    // nodes may legitimately change under the optional admission order.
    for (pos, mode, simulations, policy_source) in [
        (checked, SearchMode::Mcts, 1, PolicySource::Uniform),
        (open, SearchMode::AlphaBeta, 128, PolicySource::Auto),
    ] {
        let cfg = SearchConfig {
            simulations,
            policy_source,
            milliseconds: 10000,
            mode,
            ..SearchConfig::default()
        };
        let a = search::search(&pos, cfg, Some(&model));
        let b = search::search(
            &pos,
            SearchConfig {
                forcing_first: true,
                ..cfg
            },
            Some(&model),
        );
        let fingerprint = |mut r: search::SearchResult| {
            r.stats = search::SearchStats::default();
            serde_json::to_value(r).unwrap()
        };
        assert_eq!(a.stats.nodes, b.stats.nodes);
        assert_eq!(a.stats.full_expansions, b.stats.full_expansions);
        assert_eq!(fingerprint(a), fingerprint(b));
    }
}
