use relative_chess::{
    chess::*,
    features,
    network::Model,
    presets,
    search::SearchConfig,
    training::{self, Sample, SelfPlayOptions},
};
use std::{fs, path::PathBuf};

fn path(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("relative-chess-{name}-{}", std::process::id()))
}
fn read(path: &PathBuf) -> Vec<Sample> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}
fn write(path: &PathBuf, data: &[Sample]) {
    let lines: Vec<_> = data
        .iter()
        .map(|s| serde_json::to_string(s).unwrap())
        .collect();
    fs::write(path, lines.join("\n") + "\n").unwrap();
}

#[test]
fn policy_training_is_invariant_to_action_order() {
    let data = path("policy-order.jsonl");
    let output = path("policy-order-model.json");
    let mut sample = Sample {
        game: 0,
        ply: 0,
        state: vec![0.; features::STATE_DIM],
        actions: (0..4)
            .map(|i| {
                (0..features::ACTION_DIM)
                    .map(|j| ((i * 13 + j * 7) % 19) as f32 / 10. - 0.9)
                    .collect()
            })
            .collect(),
        policy: vec![0.05, 0.7, 0.2, 0.05],
        value: None,
        termination: "test cap".into(),
        terminal: false,
        terminal_position: None,
    };
    let model = Model::new(731);
    write(&data, &[sample.clone()]);
    training::train(
        data.to_str().unwrap(),
        model.clone(),
        1,
        0.2,
        output.to_str().unwrap(),
        42,
    )
    .unwrap();
    let forward = Model::load(output.to_str().unwrap()).unwrap();
    sample.actions.reverse();
    sample.policy.reverse();
    write(&data, &[sample]);
    training::train(
        data.to_str().unwrap(),
        model,
        1,
        0.2,
        output.to_str().unwrap(),
        42,
    )
    .unwrap();
    let reverse = Model::load(output.to_str().unwrap()).unwrap();
    for (a, b) in forward
        .policy
        .w1
        .iter()
        .chain(&forward.policy.b1)
        .chain(&forward.policy.w2)
        .chain(std::iter::once(&forward.policy.b2))
        .zip(
            reverse
                .policy
                .w1
                .iter()
                .chain(&reverse.policy.b1)
                .chain(&reverse.policy.w2)
                .chain(std::iter::once(&reverse.policy.b2)),
        )
    {
        assert!((a - b).abs() < 1e-7, "action ordering changed a gradient");
    }
    fs::remove_file(data).unwrap();
    fs::remove_file(output).unwrap();
}

#[test]
fn selfplay_retains_actual_terminal_outcomes_without_labeling_truncations() {
    let retained = path("terminal-retained.jsonl");
    let omitted = path("terminal-omitted.jsonl");
    let mut kings = presets::long_capture(1000);
    kings.pieces.retain(|p| p.kind == Kind::K);
    let starts = vec![presets::mate(), presets::classic(), kings];
    let config = SearchConfig {
        simulations: 16,
        milliseconds: 10000,
        ..SearchConfig::default()
    };
    for (retain_terminal, output) in [(true, &retained), (false, &omitted)] {
        let report = training::self_play(
            config,
            SelfPlayOptions {
                games: 3,
                max_plies: 1,
                seed: 8271,
                starts: starts.clone(),
                retain_terminal,
            },
            output.to_str().unwrap(),
            None,
        )
        .unwrap();
        assert_eq!(
            (report.wins_white, report.draws, report.truncated),
            (1, 1, 1)
        );
        assert_eq!(report.policy_samples, 2);
        assert_eq!(
            report.terminal_value_samples,
            if retain_terminal { 2 } else { 0 }
        );
    }
    let full = read(&retained);
    let old = read(&omitted);
    let without_terminal: Vec<_> = full.iter().filter(|s| !s.terminal).collect();
    assert_eq!(
        serde_json::to_value(without_terminal).unwrap(),
        serde_json::to_value(old).unwrap()
    );
    let mate: Vec<_> = full.iter().filter(|s| s.game == 0).collect();
    assert_eq!(mate.len(), 2);
    assert_eq!(mate[0].value, Some(1.));
    assert_eq!(mate[1].value, Some(-1.));
    assert!(mate[1].terminal && mate[1].actions.is_empty() && mate[1].policy.is_empty());
    assert_eq!(mate[1].ply, 1);
    assert!(
        full.iter()
            .filter(|s| s.game == 1)
            .all(|s| s.value.is_none() && !s.terminal)
    );
    let draw = full.iter().find(|s| s.game == 2).unwrap();
    assert!(draw.terminal && draw.value == Some(0.));
    let model = Model::new(42);
    let a = training::evaluate(retained.to_str().unwrap(), &model).unwrap();
    let b = training::evaluate(omitted.to_str().unwrap(), &model).unwrap();
    // Adding value-only rows must not make policy cross-entropy look smaller.
    assert_eq!(a.policy_loss, b.policy_loss);
    assert_eq!(a.value_negative.samples, 1);
    fs::remove_file(retained).unwrap();
    fs::remove_file(omitted).unwrap();
}

#[test]
fn terminal_samples_train_only_the_value_head_and_validate_targets() {
    let data = path("value-only.jsonl");
    let output = path("value-only-model.json");
    let terminal = presets::mate().after(Move::new(Square::new(3, 1), Square::new(0, 1)));
    assert_eq!(
        relative_chess::actions::status(&terminal).state,
        "checkmate"
    );
    let mut sample = Sample {
        game: 0,
        ply: 1,
        state: features::state(&terminal),
        actions: vec![],
        policy: vec![],
        value: Some(-1.),
        termination: "checkmate".into(),
        terminal: true,
        terminal_position: Some(terminal),
    };
    write(&data, &[sample.clone()]);
    let model = Model::new(11837);
    let initial = model.value(&sample.state);
    let report = training::train(
        data.to_str().unwrap(),
        model.clone(),
        100,
        0.02,
        output.to_str().unwrap(),
        42,
    )
    .unwrap();
    let trained = Model::load(output.to_str().unwrap()).unwrap();
    assert_eq!(report.policy_samples, 0);
    assert_eq!(report.terminal_value_samples, 1);
    assert_eq!(report.value_targets_negative, 1);
    assert_eq!(report.initial_policy_loss, 0.);
    assert_eq!(report.final_policy_loss, 0.);
    assert_eq!(
        serde_json::to_value(&model.policy).unwrap(),
        serde_json::to_value(&trained.policy).unwrap()
    );
    assert!(trained.value(&sample.state) < initial - 0.5);
    sample.value = Some(1.);
    write(&data, &[sample.clone()]);
    assert!(training::evaluate(data.to_str().unwrap(), &trained).is_err());
    sample.value = Some(-1.);
    sample.state[0] += 1.;
    write(&data, &[sample.clone()]);
    assert!(training::evaluate(data.to_str().unwrap(), &trained).is_err());
    sample.value = None;
    write(&data, &[sample.clone()]);
    assert!(training::evaluate(data.to_str().unwrap(), &trained).is_err());
    sample.terminal = false;
    sample.value = Some(-1.);
    write(&data, &[sample]);
    assert!(training::evaluate(data.to_str().unwrap(), &trained).is_err());
    fs::remove_file(data).unwrap();
    fs::remove_file(output).unwrap();
}
