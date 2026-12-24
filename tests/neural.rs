use relative_chess::{
    actions::{self, ActionConfig},
    chess::*,
    neural, presets,
};

#[test]
fn neural_actions_align_and_relative_inputs_survive_translation() {
    let mut pos = presets::long_capture(1_000_000_000_000_000_000);
    let config = ActionConfig::default();
    let encoded = neural::encode(&pos, config);
    let actions = actions::generate(&pos, config).actions;
    assert_eq!(encoded.tensors.pieces.len(), pos.pieces.len());
    assert_eq!(encoded.tensors.global.len(), neural::GLOBAL_DIM);
    for (i, a) in encoded.actions.iter().enumerate() {
        assert_eq!(a.mv, actions[i].mv);
        assert_eq!(pos.pieces[encoded.tensors.from_indices[i]].id, a.piece_id);
        assert_eq!(encoded.tensors.destinations[i].len(), pos.pieces.len());
    }
    // Pawn-free setup, no castling/EP, translation with the exact same RNG.
    // Generation salts its seed with the absolute position key. Compensate that
    // salt to actually hold the resolver RNG fixed, rather than relying on two
    // different random representatives happening to have equal tensors.
    let resolver_salt = pos.key().rotate_left(13);
    for p in &mut pos.pieces {
        p.at.x += 1_000_000;
        p.at.y -= 1_000_000;
    }
    let moved = neural::encode(
        &pos,
        ActionConfig {
            seed: config.seed ^ resolver_salt ^ pos.key().rotate_left(13),
            ..config
        },
    );
    assert_eq!(
        serde_json::to_value(encoded.tensors).unwrap(),
        serde_json::to_value(moved.tensors).unwrap()
    );
}

#[test]
fn neural_terminal_rows_and_batched_transitions_use_exact_rules() {
    let pos = presets::mate();
    let mv = Move::new(Square::new(3, 1), Square::new(0, 1));
    let direct = pos.play(mv).unwrap();
    let mut batch = neural::batch(
        vec![neural::Input {
            position: pos,
            mv: Some(mv),
            value_only: false,
            verify_mate: false,
        }],
        ActionConfig::default(),
    )
    .unwrap();
    let result = batch.pop().unwrap();
    assert_eq!(result.position.key(), direct.key());
    assert_eq!(result.status.state, "checkmate");
    assert_eq!(result.status.winner, Some(Color::White));
    assert!(result.actions.is_empty());
    assert!(result.tensors.actions.is_empty());
    assert!(neural::batch(vec![], ActionConfig::default()).is_err());
    assert!(
        neural::batch(
            vec![neural::Input {
                position: direct,
                mv: Some(mv),
                value_only: false,
                verify_mate: false,
            }],
            ActionConfig::default()
        )
        .is_err()
    );
}

#[test]
fn neural_mate_witness_is_exact_and_preserves_policy_features() {
    let config = ActionConfig::default();
    for pos in presets::all().into_iter().map(|p| p.position) {
        let plain = neural::encode(&pos, config);
        let checked = neural::encode_request(&pos, config, false, true);
        assert_eq!(
            serde_json::to_value(&plain.tensors).unwrap(),
            serde_json::to_value(&checked.tensors).unwrap()
        );
        let expected = checked.actions.iter().position(|a| {
            a.gives_check && actions::status(&pos.play(a.mv).unwrap()).state == "checkmate"
        });
        assert_eq!(checked.mate_in_one, expected);
        if let Some(index) = checked.mate_in_one {
            assert_eq!(
                actions::status(&pos.play(checked.actions[index].mv).unwrap()).winner,
                Some(pos.turn)
            );
        }
        let cheap = neural::encode_request(&pos, config, true, true);
        assert!(cheap.mate_in_one.is_none() && cheap.mate_checks == 0);
    }
}

#[test]
fn value_only_neural_inputs_preserve_state_and_exact_terminal_checks() {
    let mut positions: Vec<_> = presets::all().into_iter().map(|p| p.position).collect();
    positions
        .push(serde_json::from_str(include_str!("fixtures/distant-only-evasion.json")).unwrap());
    let mate = presets::mate()
        .play(Move::new(Square::new(3, 1), Square::new(0, 1)))
        .unwrap();
    positions.push(mate);
    let mut fifty = presets::long_capture(1000);
    fifty.halfmove = 100;
    positions.push(fifty);
    for pos in positions {
        let full = neural::encode(&pos, ActionConfig::default());
        let cheap = neural::encode_mode(&pos, ActionConfig::default(), true);
        assert_eq!(
            serde_json::to_value(&full.status).unwrap(),
            serde_json::to_value(&cheap.status).unwrap()
        );
        assert_eq!(full.tensors.pieces, cheap.tensors.pieces);
        assert_eq!(full.tensors.relations, cheap.tensors.relations);
        assert_eq!(full.tensors.proximity, cheap.tensors.proximity);
        assert_eq!(full.tensors.global, cheap.tensors.global);
        assert!(cheap.value_only && cheap.actions.is_empty() && cheap.tensors.actions.is_empty());
        assert_eq!(cheap.generation.raw_representatives, 0);
    }
}

#[test]
fn knight_movement_distance_matches_independent_breadth_first_paths() {
    use std::collections::{HashMap, VecDeque};
    let mut distance = HashMap::from([((0i64, 0i64), 0i128)]);
    let mut queue = VecDeque::from([(0, 0)]);
    let steps = [(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)];
    while let Some((x,y)) = queue.pop_front() {
        let d = distance[&(x,y)];
        if d == 25 { continue; }
        for (dx,dy) in steps {
            let next = (x+dx,y+dy);
            if let std::collections::hash_map::Entry::Vacant(e) = distance.entry(next) {
                e.insert(d+1);queue.push_back(next);
            }
        }
    }
    for x in -32..=32 { for y in -32..=32 {
        assert_eq!(neural::movement_distance(Kind::N, Square::new(0,0), Square::new(x,y)), Some(distance[&(x,y)]));
    }}
}

#[test]
fn fractional_features_keep_signed_progress_and_huge_coordinate_differences() {
    let origin = Square::new(-20,40);
    let target = Square::new(8,-7);
    assert_eq!(neural::movement_distance(Kind::N,origin,target),Some(25));
    assert_eq!(neural::approach(Kind::N,origin,Square::new(-19,38),target),[1./24., 0.04]);
    assert_eq!(neural::approach(Kind::N,origin,Square::new(-22,41),target),[1./26., -0.04]);
    let near_min = Square::new(i64::MIN,0);
    let near_max = Square::new(i64::MAX,0);
    let progress = neural::approach(Kind::K,near_min,Square::new(i64::MIN+1,0),near_max)[1];
    assert!(progress.is_finite() && progress > 0.);
    for kind in [Kind::Q,Kind::R,Kind::B,Kind::P] {
        assert_eq!(neural::proximity(kind,origin,target),0.);
        assert_eq!(neural::approach(kind,origin,Square::new(-19,38),target),[0.;2]);
    }
}

#[test]
fn distant_knight_inputs_now_distinguish_approach_and_retreat() {
    let data: serde_json::Value = serde_json::from_str(include_str!("../eval/endgame-user-regressions-v1.json")).unwrap();
    let mut pos: Position = serde_json::from_value(data["cases"][1]["position"].clone()).unwrap();
    let knight = pos.pieces.iter().position(|p| p.kind == Kind::N).unwrap();
    pos.pieces[knight].at = Square::new(-20,40);
    let king = pos.pieces.iter().position(|p| p.kind == Kind::K && p.color != pos.pieces[knight].color).unwrap();
    let encoded = neural::encode(&pos,ActionConfig::default());
    assert_eq!(encoded.tensors.proximity[knight][knight],0.);
    assert_eq!(encoded.tensors.proximity[knight][king],0.04);
    let mut seen = vec![];
    for (i,_) in encoded.actions.iter().enumerate().filter(|(_,a)| a.piece_id == pos.pieces[knight].id) {
        assert_eq!(encoded.tensors.destination_approach[i][knight],[0.;2]);
        seen.push(encoded.tensors.destination_approach[i][king][1]);
    }
    assert_eq!(seen.len(),8);
    assert!(seen.iter().any(|&x| x>0.) && seen.iter().any(|&x| x<0.));
    let toward = pos.play(Move::new(Square::new(-20,40),Square::new(-19,38))).unwrap();
    let away = pos.play(Move::new(Square::new(-20,40),Square::new(-22,41))).unwrap();
    let a = neural::encode_mode(&toward,ActionConfig::default(),true);
    let b = neural::encode_mode(&away,ActionConfig::default(),true);
    assert_ne!(a.tensors.proximity,b.tensors.proximity);
}

#[test]
fn xray_relations_mark_pins_skewers_batteries_and_skewering_moves() {
    let config = ActionConfig::default();
    let at = |pos: &Position, x, y| pos.pieces.iter().position(|p| p.at == Square::new(x, y)).unwrap();
    // Pin: the e1 rook x-rays the e8 king through the e5 knight, which is pinned.
    let pin = Position::from_fen("4k3/8/8/4n3/8/8/8/4R1K1 w - - 0 1", false).unwrap();
    let e = neural::encode(&pin, config);
    let (rook, knight, king) = (at(&pin, 5, 1), at(&pin, 5, 5), at(&pin, 5, 8));
    assert_eq!(e.tensors.relations[rook][king][16..], [0, 1, 0, 0]);
    assert_eq!(e.tensors.relations[king][rook][16..], [0, 0, 0, 1]);
    assert_eq!(e.tensors.pieces[knight][16..], [1., 0.]);
    assert_eq!(e.tensors.pieces[king][16..], [0., 0.]);
    // Skewer: the b5 bishop checks the d7 king; the e8 queen behind it is exposed,
    // and it x-rays the bishop back through its own king.
    let skewer = Position::from_fen("4q3/3k4/8/1B6/8/8/8/7K b - - 0 1", false).unwrap();
    let e = neural::encode(&skewer, config);
    let (bishop, queen) = (at(&skewer, 2, 5), at(&skewer, 5, 8));
    assert_eq!(e.tensors.relations[bishop][queen][16..], [0, 1, 1, 0]);
    assert_eq!(e.tensors.pieces[queen][16..], [0., 1.]);
    // Battery: the d1 queen x-rays the d8 rook through its own d4 rook; the d8 rook
    // x-rays the queen through an enemy blocker. Neither is a pin or skewer.
    let battery = Position::from_fen("3r2k1/8/8/8/3R4/8/8/3QK3 w - - 0 1", false).unwrap();
    let e = neural::encode(&battery, config);
    let (queen, rook) = (at(&battery, 4, 1), at(&battery, 4, 8));
    assert_eq!(e.tensors.relations[queen][rook][16..], [1, 0, 0, 1]);
    assert!(e.tensors.pieces.iter().all(|f| f[16..] == [0., 0.]));
    // Moves that create a skewer (Qa6-c8+ and Qa6-a10+ x-ray the f5 queen through the
    // d7 king) carry the bit in their destination relations; nothing else does. (The
    // pawns keep the position from being a dead draw.)
    let before = Position::from_fen("8/3k3p/Q7/5q2/8/8/7P/4K3 w - - 0 1", false).unwrap();
    let e = neural::encode(&before, config);
    let target = at(&before, 6, 5);
    let skewering: Vec<_> = e
        .actions
        .iter()
        .enumerate()
        .filter(|(i, _)| e.tensors.destinations[*i][target][17] == 1)
        .map(|(_, a)| a.mv.to)
        .collect();
    assert!(skewering.contains(&Square::new(3, 8)) && skewering.contains(&Square::new(1, 10)), "{skewering:?}");
    for (i, a) in e.actions.iter().enumerate() {
        if e.tensors.destinations[i][target][17] == 1 {
            assert!(a.gives_check && a.mv.from == Square::new(1, 6));
        }
    }
}
