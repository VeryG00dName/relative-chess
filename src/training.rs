use crate::{
    actions::Rng,
    chess::*,
    features,
    network::{Model, softmax},
    search::*,
};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::time::Instant;

#[derive(Clone, Serialize, Deserialize)]
pub struct Sample {
    pub game: usize,
    pub ply: usize,
    pub state: Vec<f32>,
    pub actions: Vec<Vec<f32>>,
    pub policy: Vec<f32>,
    pub value: Option<f32>,
    pub termination: String,
    /// Exact terminal states train the value head without a fabricated policy.
    #[serde(default)]
    pub terminal: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terminal_position: Option<Position>,
}
pub struct SelfPlayOptions {
    pub games: usize,
    pub max_plies: usize,
    pub seed: u64,
    pub starts: Vec<Position>,
    pub retain_terminal: bool,
}
#[derive(Serialize)]
pub struct SelfPlayReport {
    pub games: usize,
    pub samples: usize,
    pub policy_samples: usize,
    pub terminal_value_samples: usize,
    pub wins_white: usize,
    pub wins_black: usize,
    pub draws: usize,
    pub truncated: usize,
    pub elapsed_seconds: f64,
    pub dataset: String,
    pub evaluator: String,
}

pub fn self_play(
    config: SearchConfig,
    options: SelfPlayOptions,
    path: &str,
    model: Option<&Model>,
) -> Result<SelfPlayReport, String> {
    let start = Instant::now();
    if options.starts.is_empty() {
        return Err("Self-play requires at least one starting position.".into());
    }
    for pos in &options.starts {
        pos.validate()?;
        if pos.in_check(pos.turn.other()) {
            return Err("A self-play start has the nonmoving king in check.".into());
        }
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    let mut rng = Rng(options.seed);
    let mut report = SelfPlayReport {
        games: options.games,
        samples: 0,
        policy_samples: 0,
        terminal_value_samples: 0,
        wins_white: 0,
        wins_black: 0,
        draws: 0,
        truncated: 0,
        elapsed_seconds: 0.,
        dataset: path.into(),
        evaluator: evaluator_label(config, model),
    };
    for game in 0..options.games {
        let mut pos = options.starts[game % options.starts.len()].clone();
        // Translation in x preserves the site's fixed promotion ranks and rights
        // only for setups without castling. Keep classical openings canonical.
        if pos.castling.is_empty()
            && pos.rules.bounds.is_none()
            && pos.ep.is_none()
            && pos.history.is_empty()
        {
            let shift = (rng.next_u64() % 10_000) as i64 - 5_000;
            if pos
                .pieces
                .iter()
                .all(|p| p.at.x.checked_add(shift).is_some())
            {
                for p in &mut pos.pieces {
                    p.at.x += shift;
                }
            }
        }
        let mut samples: Vec<(Color, Sample)> = vec![];
        let mut final_status = None;
        for ply in 0..options.max_plies {
            let mut cfg = config;
            cfg.seed = rng.next_u64();
            let result = search(&pos, cfg, model);
            if result.status.state != "playing" {
                final_status = Some(result.status);
                break;
            }
            if result.candidates.is_empty() {
                return Err("Search returned no action for an ongoing game.".into());
            }
            let visits: Vec<_> = result.candidates.iter().map(|a| a.visits as f32).collect();
            let sum = visits.iter().sum::<f32>();
            let policy: Vec<_> = if sum > 0. {
                visits.iter().map(|v| v / sum).collect()
            } else {
                let mut p = vec![0.; visits.len()];
                p[0] = 1.;
                p
            };
            samples.push((
                pos.turn,
                Sample {
                    game,
                    ply,
                    state: features::state(&pos),
                    actions: result
                        .candidates
                        .iter()
                        .map(|a| features::action(&pos, &a.action))
                        .collect(),
                    policy: policy.clone(),
                    value: None,
                    termination: String::new(),
                    terminal: false,
                    terminal_position: None,
                },
            ));
            let index = if ply < 12 {
                // Root visit sampling explores semantic actions, not a fixed
                // board window. Concrete coordinates were resolved by the engine.
                let target = rng.unit();
                let mut cumulative = 0.;
                let mut selected = policy.len() - 1;
                for (i, p) in policy.iter().enumerate() {
                    cumulative += p;
                    if cumulative >= target {
                        selected = i;
                        break;
                    }
                }
                selected
            } else {
                0
            };
            pos = pos.after(result.candidates[index].action.mv);
        }
        if final_status.is_none() {
            let status = crate::actions::status(&pos);
            if status.state != "playing" {
                final_status = Some(status);
            }
        }
        let termination = if let Some(status) = &final_status {
            match status.winner {
                Some(Color::White) => report.wins_white += 1,
                Some(Color::Black) => report.wins_black += 1,
                None => report.draws += 1,
            };
            status.reason.clone().unwrap_or(status.state.clone())
        } else {
            report.truncated += 1;
            "ply limit (value target omitted)".into()
        };
        if options.retain_terminal
            && let Some(status) = &final_status
        {
            samples.push((
                pos.turn,
                Sample {
                    game,
                    ply: samples.len(),
                    state: features::state(&pos),
                    actions: vec![],
                    policy: vec![],
                    value: status.value(pos.turn),
                    termination: termination.clone(),
                    terminal: true,
                    terminal_position: Some(pos.clone()),
                },
            ));
        }
        for (turn, mut sample) in samples {
            sample.termination = termination.clone();
            sample.value = final_status.as_ref().and_then(|s| s.value(turn));
            serde_json::to_writer(&mut file, &sample).map_err(|e| e.to_string())?;
            writeln!(&mut file).map_err(|e| e.to_string())?;
            report.samples += 1;
            report.policy_samples += usize::from(!sample.actions.is_empty());
            report.terminal_value_samples += usize::from(sample.terminal);
        }
        file.flush().map_err(|e| e.to_string())?;
        eprintln!(
            "self-play game {}/{}: {}",
            game + 1,
            options.games,
            termination
        );
    }
    report.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(report)
}

#[derive(Serialize)]
pub struct TrainingReport {
    pub samples: usize,
    pub policy_samples: usize,
    pub terminal_value_samples: usize,
    pub value_samples: usize,
    pub value_targets_positive: usize,
    pub value_targets_zero: usize,
    pub value_targets_negative: usize,
    pub value_targets_omitted: usize,
    pub zero_predictor_value_mse: Option<f64>,
    pub epochs: usize,
    pub initial_policy_loss: f64,
    pub final_policy_loss: f64,
    pub initial_value_loss: f64,
    pub final_value_loss: f64,
    pub elapsed_seconds: f64,
    pub output: String,
}
fn losses(model: &Model, data: &[Sample]) -> (f64, f64) {
    let mut pl = 0.;
    let mut vl = 0.;
    let mut vn = 0;
    for s in data {
        let probs = softmax(
            &s.actions
                .iter()
                .map(|f| model.policy(f))
                .collect::<Vec<_>>(),
        );
        for (p, t) in probs.iter().zip(&s.policy) {
            if *t > 0. {
                pl -= *t as f64 * (*p as f64).max(1e-12).ln();
            }
        }
        if let Some(v) = s.value {
            vl += (model.value(&s.state) - v).powi(2) as f64;
            vn += 1;
        }
    }
    let pn = data.iter().filter(|s| !s.actions.is_empty()).count();
    (pl / pn.max(1) as f64, vl / vn.max(1) as f64)
}
fn load_samples(data_path: &str) -> Result<Vec<Sample>, String> {
    let file = std::fs::File::open(data_path).map_err(|e| e.to_string())?;
    let mut data = vec![];
    for line in BufReader::new(file).lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let sample: Sample = serde_json::from_str(&line).map_err(|e| e.to_string())?;
        if sample.state.len() != features::STATE_DIM
            || sample.terminal != sample.actions.is_empty()
            || sample.terminal && sample.value.is_none()
            || sample.actions.len() != sample.policy.len()
            || sample
                .actions
                .iter()
                .any(|f| f.len() != features::ACTION_DIM)
        {
            return Err("Invalid training sample dimensions.".into());
        }
        if sample
            .state
            .iter()
            .chain(sample.actions.iter().flatten())
            .chain(sample.policy.iter())
            .any(|v| !v.is_finite())
            || sample.value.is_some_and(|v| !v.is_finite() || v.abs() > 1.)
            || sample.policy.iter().any(|v| *v < 0.)
            || !sample.terminal && (sample.policy.iter().sum::<f32>() - 1.).abs() > 0.01
        {
            return Err("Invalid training targets or nonfinite features.".into());
        }
        if sample.terminal {
            let pos = sample
                .terminal_position
                .as_ref()
                .ok_or("Terminal sample requires its exact position.")?;
            pos.validate()?;
            let status = crate::actions::status(pos);
            if status.state == "playing"
                || status.value(pos.turn) != sample.value
                || features::state(pos) != sample.state
            {
                return Err("Terminal position, features, and outcome do not match.".into());
            }
        } else if sample.terminal_position.is_some() {
            return Err("Nonterminal sample has a terminal position.".into());
        }
        data.push(sample);
    }
    if data.is_empty() {
        return Err("Training data is empty.".into());
    }
    Ok(data)
}

#[derive(Serialize)]
pub struct ValueBin {
    pub samples: usize,
    pub mean_prediction: Option<f64>,
    pub mse: Option<f64>,
}
#[derive(Serialize)]
pub struct EvaluationReport {
    pub samples: usize,
    pub policy_samples: usize,
    pub terminal_value_samples: usize,
    pub policy_loss: Option<f64>,
    pub value_loss: Option<f64>,
    pub value_positive: ValueBin,
    pub value_zero: ValueBin,
    pub value_negative: ValueBin,
    pub value_omitted: usize,
}
/// Read-only dataset evaluation. Unlike an overall MSE, bins expose collapse
/// toward the dominant outcome. This remains prediction fit, not playing strength.
pub fn evaluate(data_path: &str, model: &Model) -> Result<EvaluationReport, String> {
    let data = load_samples(data_path)?;
    let (policy_loss, value_loss) = losses(model, &data);
    let mut counts = [0usize; 3];
    let mut sums = [0f64; 3];
    let mut errors = [0f64; 3];
    for s in &data {
        if let Some(target) = s.value {
            let bin = if target > 0. {
                0
            } else if target < 0. {
                2
            } else {
                1
            };
            let prediction = model.value(&s.state);
            counts[bin] += 1;
            sums[bin] += prediction as f64;
            errors[bin] += (prediction - target).powi(2) as f64;
        }
    }
    let bin = |i: usize| ValueBin {
        samples: counts[i],
        mean_prediction: (counts[i] > 0).then(|| sums[i] / counts[i] as f64),
        mse: (counts[i] > 0).then(|| errors[i] / counts[i] as f64),
    };
    Ok(EvaluationReport {
        samples: data.len(),
        policy_samples: data.iter().filter(|s| !s.actions.is_empty()).count(),
        terminal_value_samples: data.iter().filter(|s| s.terminal).count(),
        policy_loss: data
            .iter()
            .any(|s| !s.actions.is_empty())
            .then_some(policy_loss),
        value_loss: data.iter().any(|s| s.value.is_some()).then_some(value_loss),
        value_positive: bin(0),
        value_zero: bin(1),
        value_negative: bin(2),
        value_omitted: data.iter().filter(|s| s.value.is_none()).count(),
    })
}

pub fn train(
    data_path: &str,
    mut model: Model,
    epochs: usize,
    rate: f32,
    output: &str,
    seed: u64,
) -> Result<TrainingReport, String> {
    let started = Instant::now();
    let mut data = load_samples(data_path)?;
    let initial = losses(&model, &data);
    let mut rng = Rng(seed);
    for epoch in 0..epochs {
        for i in (1..data.len()).rev() {
            let j = (rng.next_u64() % (i + 1) as u64) as usize;
            data.swap(i, j);
        }
        for s in &data {
            let probs = softmax(
                &s.actions
                    .iter()
                    .map(|f| model.policy(f))
                    .collect::<Vec<_>>(),
            );
            let gradients: Vec<_> = s
                .actions
                .iter()
                .zip(probs)
                .zip(&s.policy)
                .map(|((f, p), target)| (f.as_slice(), p - target))
                .collect();
            model.policy.update_batch(&gradients, rate);
            if let Some(target) = s.value {
                let value = model.value(&s.state);
                model
                    .value
                    .update(&s.state, 2. * (value - target) * (1. - value * value), rate);
            }
            model.training_steps += 1;
        }
        if (epoch + 1) % 5 == 0 || epoch + 1 == epochs {
            let l = losses(&model, &data);
            eprintln!("epoch {} policy {:.4}, value {:.4}", epoch + 1, l.0, l.1);
        }
    }
    model.description="CPU policy/value network trained on relative-action search visits and completed-game outcomes; truncated games provide policy targets only".into();
    let final_loss = losses(&model, &data);
    model.save(output)?;
    let value_samples = data.iter().filter(|s| s.value.is_some()).count();
    Ok(TrainingReport {
        samples: data.len(),
        policy_samples: data.iter().filter(|s| !s.actions.is_empty()).count(),
        terminal_value_samples: data.iter().filter(|s| s.terminal).count(),
        value_samples,
        value_targets_positive: data
            .iter()
            .filter(|s| s.value.is_some_and(|v| v > 0.))
            .count(),
        value_targets_zero: data.iter().filter(|s| s.value == Some(0.)).count(),
        value_targets_negative: data
            .iter()
            .filter(|s| s.value.is_some_and(|v| v < 0.))
            .count(),
        value_targets_omitted: data.len() - value_samples,
        zero_predictor_value_mse: (value_samples > 0).then(|| {
            data.iter()
                .filter_map(|s| s.value)
                .map(|v| (v * v) as f64)
                .sum::<f64>()
                / value_samples as f64
        }),
        epochs,
        initial_policy_loss: initial.0,
        final_policy_loss: final_loss.0,
        initial_value_loss: initial.1,
        final_value_loss: final_loss.1,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        output: output.into(),
    })
}
