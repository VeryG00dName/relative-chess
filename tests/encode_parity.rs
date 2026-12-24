//! The single-pass action/destination encoder must be bit-identical to the
//! original per-feature implementation, retained here as an independent oracle.
use relative_chess::{
    actions::{self, Action, ActionConfig},
    chess::*,
    features, neural, presets,
};

fn reference_action(pos: &Position, a: &Action) -> Vec<f32> {
    let mut f = vec![0.; features::ACTION_DIM];
    let p = pos.at(a.mv.from).unwrap();
    f[0] = 1.;
    f[1 + p.kind.index()] = 1.;
    f[7] = a.capture.map_or(0., |k| k.value() as f32 / 900.);
    f[8] = f32::from(a.capture.is_some());
    f[9] = f32::from(a.gives_check);
    f[10] = a.mv.promotion.map_or(0., |k| k.value() as f32 / 900.);
    let dist = a.mv.from.distance(a.mv.to);
    f[11] = f32::from(dist <= 2);
    f[12] = f32::from(dist > 16);
    let next = pos.after_geometry(a.mv);
    f[13] = f32::from(next.attacked(a.mv.to, p.color.other()));
    f[14] = f32::from(next.attacked(a.mv.to, p.color));
    let moved = next.at(a.mv.to).unwrap();
    let mut attacked = Vec::new();
    for q in next.pieces.iter().filter(|q| q.id != p.id) {
        if next.attacks(moved, q.at) {
            if q.color != p.color {
                attacked.push(q.kind.value());
            } else {
                f[19] += q.kind.value() as f32 / 900.;
            }
        }
    }
    attacked.sort_by(|a, b| b.cmp(a));
    f[15] = attacked.first().copied().unwrap_or(0) as f32 / 900.;
    f[16] = attacked.get(1).copied().unwrap_or(0) as f32 / 900.;
    f[17] = attacked.len() as f32 / 8.;
    f[18] = f32::from(attacked.len() >= 2);
    f[20] = f32::from(pos.in_check(pos.turn));
    for (i, c) in [p.color.other(), p.color].into_iter().enumerate() {
        if let Some(k) = pos.king(c) {
            let dx = a.mv.to.x as i128 - k.x as i128;
            let dy = a.mv.to.y as i128 - k.y as i128;
            let b = 21 + i * 4;
            f[b] = f32::from(dx == 0 || dy == 0);
            f[b + 1] = f32::from(dx.abs() == dy.abs());
            f[b + 2] = f32::from(dx.abs() == 1 || dy.abs() == 1);
            f[b + 3] = 1. / (1. + dx.abs().max(dy.abs()).min(3) as f32);
        }
    }
    f[29] = p.kind.value() as f32 / 900.;
    f[30] = f32::from(a.mv.from.x == a.mv.to.x);
    f[31] = f32::from(a.mv.from.y == a.mv.to.y);
    let rep = pos.repetition_count_after(a.mv);
    let ep_capture = p.kind == Kind::P
        && pos.ep == Some(a.mv.to)
        && pos.at(a.mv.to).is_none()
        && a.mv.from.x != a.mv.to.x;
    f[32] = f32::from(rep >= 1);
    f[33] = f32::from(rep >= 2);
    f[34] = f32::from(ep_capture);
    f[35] = f32::from(p.kind == Kind::K && dist == 2);
    f
}

/// (attacks, attacked) flags exactly as the original destination encoder.
fn reference_destination_flags(pos: &Position, a: &Action) -> Vec<(bool, bool)> {
    let next = pos.after_geometry(a.mv);
    let mover = next.at(a.mv.to).unwrap();
    pos.pieces
        .iter()
        .map(|q| {
            let target = next.pieces.iter().find(|p| p.id == q.id);
            (
                target.is_some_and(|p| next.attacks(mover, p.at)),
                target.is_some_and(|p| next.attacks(*p, mover.at)),
            )
        })
        .collect()
}

fn check(pos: &Position, config: ActionConfig) -> usize {
    let encoded = neural::encode(pos, config);
    for (i, a) in encoded.actions.iter().enumerate() {
        assert_eq!(
            encoded.tensors.actions[i]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            reference_action(pos, a)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "action features differ for {:?}",
            a.mv
        );
        let flags = reference_destination_flags(pos, a);
        for (row, (attacks, attacked)) in encoded.tensors.destinations[i].iter().zip(flags) {
            assert_eq!(
                (row[14] != 0, row[15] != 0),
                (attacks, attacked),
                "{:?}",
                a.mv
            );
        }
    }
    encoded.actions.len()
}

#[test]
fn single_pass_encoder_matches_reference_on_random_playouts() {
    let mut starts: Vec<Position> = presets::all().into_iter().map(|p| p.position).collect();
    starts.extend(
        serde_json::from_str::<Vec<Position>>(include_str!(
            "../curricula/diverse-mates-v3/starts.json"
        ))
        .unwrap(),
    );
    let config = ActionConfig::default();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let (mut positions, mut actions_checked) = (0, 0);
    for start in starts {
        let mut pos = start;
        for _ in 0..24 {
            actions_checked += check(&pos, config);
            positions += 1;
            let legal = actions::generate(&pos, config).actions;
            if legal.is_empty() || actions::status(&pos).state != "playing" {
                break;
            }
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let mv = legal[(state >> 33) as usize % legal.len()].mv;
            pos = pos.after(mv);
        }
    }
    assert!(
        positions > 100 && actions_checked > 10_000,
        "{positions} {actions_checked}"
    );
}

#[test]
fn single_pass_encoder_preserves_special_moves_and_extreme_coordinates() {
    for fen in [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "k7/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "7k/P7/8/8/8/8/8/7K w - - 0 1",
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",
    ] {
        let mut pos = Position::from_fen(fen, false).unwrap();
        // Identity matching cannot depend on sorted IDs or coordinate order.
        pos.pieces.reverse();
        check(&pos, ActionConfig::default());
    }
    for distance in [1_000_000, i64::MAX - 4] {
        check(&presets::long_capture(distance), ActionConfig::default());
    }
}
