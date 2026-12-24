use relative_chess::{
    actions::{self},
    chess::*,
    features,
    network::Model,
    presets,
    search::{self, SearchConfig, SearchMode},
    training,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{BufRead, Read};

fn flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}
fn option(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}
fn number<T: std::str::FromStr>(args: &[String], key: &str, default: T) -> T {
    option(args, key)
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}
fn cfg(args: &[String]) -> Result<SearchConfig, String> {
    Ok(SearchConfig {
        lazy_expansion: !flag(args, "--eager"),
        cache_inference: !flag(args, "--no-inference-cache"),
        tactical_refinement: !flag(args, "--legacy-groups"),
        sliding_refinement: !flag(args, "--local-reply-groups"),
        fast_slider_legality: !flag(args, "--full-slider-legality"),
        fast_mate_verification: !flag(args, "--full-mate-verification"),
        forcing_first: flag(args, "--forcing-first"),
        simulations: number(args, "--nodes", 400),
        milliseconds: number(args, "--ms", 1000),
        seed: number(args, "--seed", 42),
        local_radius: number(args, "--radius", 2),
        group: !flag(args, "--ungrouped"),
        exhaustive: flag(args, "--exhaustive"),
        widening_base: number(args, "--base", 4),
        widening_scale: number(args, "--widen", 1.5),
        widening_exponent: number(args, "--exponent", 0.5),
        alpha_depth: number(args, "--depth", 5),
        alpha_width: number(args, "--width", 24),
        mode: if option(args, "--mode").as_deref() == Some("alpha_beta") {
            SearchMode::AlphaBeta
        } else {
            SearchMode::Mcts
        },
        policy_source: serde_json::from_value(json!(
            option(args, "--policy").unwrap_or("auto".into())
        ))
        .map_err(|_| "--policy must be auto, heuristic, or uniform")?,
        value_source: serde_json::from_value(json!(
            option(args, "--value").unwrap_or("auto".into())
        ))
        .map_err(|_| "--value must be auto or heuristic")?,
        ..SearchConfig::default()
    })
}
fn position(args: &[String]) -> Result<Position, String> {
    if let Some(path) = option(args, "--position") {
        let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let pos: Position = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        pos.validate()?;
        return Ok(pos);
    }
    if let Some(fen) = option(args, "--fen") {
        return Position::from_fen(&fen, flag(args, "--bounded"));
    }
    let name = option(args, "--preset").unwrap_or("classical".into());
    presets::all()
        .into_iter()
        .find(|p| p.id == name)
        .map(|p| p.position)
        .ok_or_else(|| format!("Unknown preset {name}"))
}
fn selfplay_options(args: &[String]) -> Result<training::SelfPlayOptions, String> {
    let starts = if let Some(path) = option(args, "--starts") {
        serde_json::from_str(&std::fs::read_to_string(path).map_err(|e| e.to_string())?)
            .map_err(|e| format!("Invalid self-play starts: {e}"))?
    } else if flag(args, "--classical-only") {
        vec![presets::classic()]
    } else {
        presets::all().into_iter().map(|p| p.position).collect()
    };
    Ok(training::SelfPlayOptions {
        games: number(args, "--games", 8),
        max_plies: number(args, "--plies", 64),
        seed: number(args, "--seed", 42),
        starts,
        retain_terminal: !flag(args, "--omit-terminal-values"),
    })
}
fn print(value: impl serde::Serialize) -> Result<(), String> {
    println!(
        "{}",
        serde_json::to_string(&value).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[derive(Deserialize)]
struct Request {
    position: Option<Position>,
    #[serde(default)]
    items: Vec<relative_chess::neural::Input>,
    #[serde(default)]
    value_only: bool,
    #[serde(default)]
    verify_mate: bool,
    #[serde(default)]
    config: SearchConfig,
    #[serde(default)]
    mv: Option<Move>,
    #[serde(default)]
    other_move: Option<Move>,
    #[serde(default)]
    action_id: Option<String>,
    #[serde(default)]
    fen: Option<String>,
    #[serde(default)]
    bounded: bool,
}
/// Evaluation reports under `runs/` (read-only), newest first. Only reports
/// with replayable games (initial position + concrete moves) are listed.
fn eval_reports() -> Result<Value, String> {
    let root = std::fs::canonicalize("runs").map_err(|e| format!("No runs directory: {e}"))?;
    let mut found = vec![];
    let mut pending = vec![(root.clone(), 0usize)];
    while let Some((dir, depth)) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && depth < 3 && !path.ends_with("orphans") {
                pending.push((path, depth + 1));
            } else if path.file_name().is_some_and(|n| n == "report.json")
                && path
                    .parent()
                    .and_then(|d| d.file_name())
                    .is_some_and(|n| n.to_string_lossy().starts_with("eval"))
            {
                found.push(path);
            }
        }
    }
    let mut reports = vec![];
    for path in found {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(report) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        let Some(games) = report["games"].as_array() else {
            continue;
        };
        if !games
            .iter()
            .all(|g| g.get("initial_position").is_some() && g["moves"].is_array())
        {
            continue;
        }
        let modified = std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        let relative = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .to_string_lossy()
            .to_string();
        reports.push(json!({"path": relative, "modified": modified, "state": report["state"],
            "level": report["configuration"]["level"], "checkpoint": report["configuration"]["checkpoint"],
            "visits": report["configuration"]["visits"], "summary": report["summary"],
            "requested_games": report["requested_games"],
            "games": games.iter().enumerate().map(|(i, g)| json!({"index": i, "case": g["case"],
                "relative_color": g["relative_color"], "outcome": g["outcome"],
                "termination": g["termination"], "plies": g["plies"]})).collect::<Vec<_>>()}));
    }
    reports.sort_by_key(|r| std::cmp::Reverse(r["modified"].as_u64().unwrap_or(0)));
    Ok(json!({"reports": reports}))
}

/// One evaluation game as a record: its fresh base position, the fixed opening
/// prefix and every played move with the stored search metadata. Positions are
/// derived by `/api/replay`, so the page validates the game through the referee.
fn eval_game(value: &Value) -> Result<Value, String> {
    let root = std::fs::canonicalize("runs").map_err(|e| e.to_string())?;
    let relative = value["path"].as_str().ok_or("Missing report path")?;
    let path = std::fs::canonicalize(root.join(relative)).map_err(|e| e.to_string())?;
    if !path.starts_with(&root) || path.file_name().is_none_or(|n| n != "report.json") {
        return Err("Only evaluation reports under runs/ can be read.".into());
    }
    let report: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let index = value["game"].as_u64().ok_or("Missing game index")? as usize;
    let game = report["games"].get(index).ok_or("No such game")?;
    // Older reports lack the base position; their start is then the position
    // after the prefix, and the prefix is not part of the record.
    let (start, prefix) = if game["base_position"].is_object() {
        (game["base_position"].clone(), game["prefix"].clone())
    } else {
        (game["initial_position"].clone(), json!([]))
    };
    let config = &report["configuration"];
    let moves: Vec<Value> = game["moves"]
        .as_array()
        .ok_or("Malformed game")?
        .iter()
        .map(|m| {
            json!({"player": m["player"], "mv": m["move"], "model_key": m["model_key"],
                "root_visits": m["root_visits"], "retained_visits": m["retained_visits"],
                "wall_seconds": m["wall_seconds"], "reported_elapsed_ms": m["reported_elapsed_ms"],
                "new_simulations": m["search"]["new_simulations"]})
        })
        .collect();
    Ok(
        json!({"path": relative, "index": index, "case": game["case"],
        "relative_color": game["relative_color"], "outcome": game["outcome"],
        "termination": game["termination"], "plies": game["plies"], "error": game["error"],
        "start": start, "prefix": prefix, "moves": moves,
        "configuration": config,
        "versions": {"rules": report["rules_version"], "tensor": report["tensor_schema"],
                     "resolver": report["resolver_version"]},
        "opponent_commit": report["opponent"]["commit"]}),
    )
}

/// A game from its start through the exact referee: every position and its
/// status. A move the rules reject, or one after the game ended, names its ply.
fn replay(value: &Value) -> Result<Value, String> {
    let mut position: Position = serde_json::from_value(value["start"].clone())
        .map_err(|e| format!("Start position: {e}"))?;
    position.validate()?;
    let moves: Vec<Move> =
        serde_json::from_value(value["moves"].clone()).map_err(|e| format!("Moves: {e}"))?;
    let mut status = actions::status(&position);
    let (mut positions, mut statuses) = (vec![position.clone()], vec![status.clone()]);
    for (ply, mv) in moves.into_iter().enumerate() {
        if status.state != "playing" {
            return Err(format!(
                "Move {} comes after the game ended ({})",
                ply + 1,
                status.state
            ));
        }
        position = position
            .play(mv)
            .map_err(|e| format!("Move {} does not replay: {e}", ply + 1))?;
        status = actions::status(&position);
        positions.push(position.clone());
        statuses.push(status.clone());
    }
    Ok(json!({"positions": positions, "statuses": statuses}))
}

fn api(path: &str, value: Value, model: Option<&Model>) -> Result<Value, String> {
    if path == "/api/evals" {
        return eval_reports();
    }
    if path == "/api/eval-game" {
        return eval_game(&value);
    }
    if path == "/api/replay" {
        return replay(&value);
    }
    if path == "/api/cancel" {
        search::cancel(value["job"].as_u64().ok_or("Missing job")?);
        return Ok(json!({"cancelled": true}));
    }
    if path == "/api/presets" {
        return Ok(
            json!({"presets":presets::all(),"rules_version":relative_chess::material::RULES_VERSION,"tensor_schema":relative_chess::neural::SCHEMA,"resolver_version":relative_chess::actions::RESOLVER_VERSION,"model":model.map(|m|json!({"description":m.description,"steps":m.training_steps}))}),
        );
    }
    let req: Request = serde_json::from_value(value).map_err(|e| e.to_string())?;
    if path == "/api/fen" {
        return Ok(
            json!({"position":Position::from_fen(req.fen.as_deref().ok_or("Missing FEN")?,req.bounded)?}),
        );
    }
    if path == "/api/neural-batch" {
        return Ok(
            json!({"items":relative_chess::neural::batch(req.items, req.config.sanitize().action_config())?}),
        );
    }
    if path == "/api/play-batch" {
        let mut results = Vec::with_capacity(req.items.len());
        for item in req.items {
            item.position.validate()?;
            if actions::status(&item.position).state != "playing" {
                return Err("This game has ended. Load a new position or undo.".into());
            }
            let next = item.position.play(item.mv.ok_or("Missing mv")?)?;
            results.push(json!({"status":actions::status(&next),"position":next}));
        }
        return Ok(json!({"items":results}));
    }
    let pos = req.position.ok_or("Missing position")?;
    pos.validate()?;
    let config = req.config.sanitize();
    match path {
        "/api/material" => Ok(
            json!({"insufficient_material":relative_chess::material::insufficient(&pos),
            "rules_version":relative_chess::material::RULES_VERSION}),
        ),
        "/api/neural" => Ok(serde_json::to_value(relative_chess::neural::encode_request(
            &pos,
            config.action_config(),
            req.value_only,
            req.verify_mate,
        ))
        .unwrap()),
        "/api/analyze" => Ok(serde_json::to_value(search::search(&pos, config, model)).unwrap()),
        "/api/moves" => Ok(
            json!({"set":actions::generate(&pos,config.action_config()),"status":actions::status(&pos)}),
        ),
        "/api/relations" => Ok(
            json!({"relations":features::relations(&pos,config.local_radius),"features":features::state(&pos),"icn":pos.to_icn()}),
        ),
        "/api/compare-replies" => Ok(serde_json::to_value(relative_chess::audit::compare(
            &pos,
            req.mv.ok_or("Missing mv")?,
            req.other_move.ok_or("Missing other_move")?,
            config.action_config(),
        )?)
        .unwrap()),
        "/api/resolve" => {
            let set = actions::generate(&pos, config.action_config());
            let id = req.action_id.ok_or("Missing action_id")?;
            Ok(
                json!({"action":set.actions.into_iter().find(|a|a.id==id).ok_or("Unknown relative action")?}),
            )
        }
        "/api/play" => {
            if actions::status(&pos).state != "playing" {
                return Err("This game has ended. Load a new position or undo.".into());
            }
            let next = pos.play(req.mv.ok_or("Missing mv")?)?;
            Ok(json!({"status":actions::status(&next),"position":next}))
        }
        _ => Err("Unknown endpoint".into()),
    }
}
fn serve(port: u16, model: Option<Model>) -> Result<(), String> {
    let server = tiny_http::Server::http(format!("127.0.0.1:{port}")).map_err(|e| e.to_string())?;
    eprintln!("Relative Chess: http://localhost:{port} (CPU only; one thread per request)");
    // A long analysis must not block rules, replay or cancellation requests.
    let model = std::sync::Arc::new(model);
    for req in server.incoming_requests() {
        let model = model.clone();
        std::thread::spawn(move || respond(req, port, model.as_ref().as_ref()));
    }
    Ok(())
}
fn web_asset(name: &str, bundled: &str) -> String {
    // Explicit local development assets; packaged binaries keep bundled files.
    std::env::var_os("RELATIVE_CHESS_WEB_ROOT")
        .and_then(|root| std::fs::read_to_string(std::path::Path::new(&root).join(name)).ok())
        .unwrap_or_else(|| bundled.to_owned())
}
fn respond(mut req: tiny_http::Request, port: u16, model: Option<&Model>) {
    {
        let path = req.url().split('?').next().unwrap_or("/").to_owned();
        let (body, mime, code) = if path.starts_with("/api/") {
            let origin = req
                .headers()
                .iter()
                .find(|h| h.field.equiv("Origin"))
                .map(|h| h.value.as_str());
            if origin.is_some_and(|o| {
                o != format!("http://localhost:{port}") && o != format!("http://127.0.0.1:{port}")
            }) {
                (
                    json!({"error":"Cross-origin API requests are refused."}).to_string(),
                    "application/json",
                    403,
                )
            } else {
                let mut input = String::new();
                let read = req.as_reader().take(2_000_001).read_to_string(&mut input);
                let result = if read.is_err() || input.len() > 2_000_000 {
                    Err("Request body exceeds limit.".into())
                } else {
                    serde_json::from_str(if input.is_empty() { "{}" } else { &input })
                        .map_err(|e| e.to_string())
                        .and_then(|v| api(&path, v, model))
                };
                match result {
                    Ok(v) => (v.to_string(), "application/json", 200),
                    Err(e) => (json!({"error":e}).to_string(), "application/json", 400),
                }
            }
        } else {
            match path.as_str() {
                "/" | "/index.html" => (
                    web_asset("index.html", include_str!("../web/index.html")),
                    "text/html; charset=utf-8",
                    200,
                ),
                "/app.js" => (
                    web_asset("app.js", include_str!("../web/app.js")),
                    "text/javascript; charset=utf-8",
                    200,
                ),
                "/game.js" => (
                    web_asset("game.js", include_str!("../web/game.js")),
                    "text/javascript; charset=utf-8",
                    200,
                ),
                "/storage.js" => (
                    web_asset("storage.js", include_str!("../web/storage.js")),
                    "application/javascript; charset=utf-8",
                    200,
                ),
                "/style.css" => (
                    web_asset("style.css", include_str!("../web/style.css")),
                    "text/css; charset=utf-8",
                    200,
                ),
                _ => ("Not found".into(), "text/plain", 404),
            }
        };
        let response = tiny_http::Response::from_string(body)
            .with_status_code(code)
            .with_header(tiny_http::Header::from_bytes("Content-Type", mime).unwrap())
            .with_header(tiny_http::Header::from_bytes("Cache-Control", "no-store").unwrap());
        let _ = req.respond(response);
    }
}
fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("help");
    let model = if let Some(path) = option(&args, "--model") {
        Some(if path == "fresh" {
            Model::new(number(&args, "--seed", 42))
        } else {
            Model::load(&path)?
        })
    } else {
        None
    };
    match command {
        "serve" => serve(number(&args, "--port", 8787), model),
        "presets" => print(presets::all()),
        "analyze" => {
            let pos = position(&args)?;
            print(search::search(&pos, cfg(&args)?, model.as_ref()))
        }
        "actions" => {
            let pos = position(&args)?;
            print(actions::generate(&pos, cfg(&args)?.action_config()))
        }
        "relations" => {
            let pos = position(&args)?;
            print(features::relations(&pos, number(&args, "--radius", 2)))
        }
        "perft" => {
            let pos = position(&args)?;
            if pos.rules.bounds.is_none() {
                return Err("Use --bounded and --fen for exhaustive perft.".into());
            }
            let depth = number(&args, "--depth", 3);
            print(json!({"depth":depth,"nodes":perft(&pos,depth)}))
        }
        "selfplay" => print(training::self_play(
            cfg(&args)?,
            selfplay_options(&args)?,
            &option(&args, "--output").unwrap_or("runs/selfplay.jsonl".into()),
            model.as_ref(),
        )?),
        "train" => print(training::train(
            &option(&args, "--data").ok_or("train requires --data")?,
            model.unwrap_or_else(|| Model::new(number(&args, "--seed", 42))),
            number(&args, "--epochs", 20),
            number(&args, "--rate", 0.003),
            &option(&args, "--output").unwrap_or("models/latest.json".into()),
            number(&args, "--seed", 42),
        )?),
        "evaluate-model" => print(training::evaluate(
            &option(&args, "--data").ok_or("evaluate-model requires --data")?,
            model.as_ref().ok_or("evaluate-model requires --model")?,
        )?),
        "init-model" => {
            let output = option(&args, "--output").unwrap_or("models/initial.json".into());
            Model::new(number(&args, "--seed", 42)).save(&output)?;
            print(json!({"model":output}))
        }
        "bench" => {
            let mut reports = vec![];
            for preset in presets::all() {
                for mode in [SearchMode::Mcts, SearchMode::AlphaBeta] {
                    let mut config = cfg(&args)?;
                    config.mode = mode;
                    let result = search::search(&preset.position, config, model.as_ref());
                    reports.push(json!({"preset":preset.id,"mode":mode,"result":result}));
                }
            }
            for distance in [10, 1000, 1_000_000, 1_000_000_000_000i64] {
                let pos = presets::long_capture(distance);
                let result = search::search(&pos, cfg(&args)?, model.as_ref());
                reports.push(json!({"preset":"distance_scaling","distance":distance.to_string(),"result":result}));
            }
            print(reports)
        }
        "protocol" => {
            for line in std::io::stdin().lock().lines() {
                let line = line.map_err(|e| e.to_string())?;
                let answer = serde_json::from_str::<Value>(&line)
                    .map_err(|e| e.to_string())
                    .and_then(|v| {
                        let path = v
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or("/api/analyze")
                            .to_string();
                        api(&path, v, model.as_ref())
                    });
                match answer {
                    Ok(v) => print(v)?,
                    Err(e) => print(json!({"error":e}))?,
                }
            }
            Ok(())
        }
        _ => {
            eprintln!(
                "Relative Chess\n\nCommands: serve, analyze, actions, relations, presets, perft, bench, init-model, selfplay, train, evaluate-model, protocol\n\nSelection: --preset classical|million|trillion|mate|open|check, --position FILE, --fen FEN [--bounded]\nSearch: --mode mcts|alpha_beta --nodes 400 --ms 1000 --width 24 --depth 5\nAbstraction: --radius 2 --seed 42 --ungrouped --exhaustive\nWidening: --base 4 --widen 1.5 --exponent 0.5\nModel: --model fresh|FILE (omitted = explicitly handcrafted baseline)\nAblations: --policy auto|heuristic|uniform --value auto|heuristic --no-inference-cache\nTraining: selfplay --games 8 --plies 64 --output runs/selfplay.jsonl; train --data FILE --epochs 20 --output models/latest.json\nSelf-play data: --starts FILE (JSON array of positions), --omit-terminal-values\nRead-only evaluation: evaluate-model --model FILE --data FILE\nAll computation is CPU-only. Coordinates are signed 64-bit integers, serialized as strings."
            );
            Ok(())
        }
    }
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mv(from: (i64, i64), to: (i64, i64), promotion: Option<&str>) -> Value {
        let square = |(x, y): (i64, i64)| json!({"x": x.to_string(), "y": y.to_string()});
        let mut m = json!({"from": square(from), "to": square(to)});
        if let Some(p) = promotion {
            m["promotion"] = json!(p);
        }
        m
    }

    fn sequential(start: &Position, moves: &[Value]) -> Vec<Value> {
        let mut position = start.clone();
        let mut out = vec![serde_json::to_value(&position).unwrap()];
        for m in moves {
            position = position
                .play(serde_json::from_value(m.clone()).unwrap())
                .unwrap();
            out.push(serde_json::to_value(&position).unwrap());
        }
        out
    }

    #[test]
    fn replay_matches_sequential_play_and_rejects_bad_games() {
        let far = 9_000_000_000_000_000_000_i64;
        let cases = [
            // castling both sides, then rooks to coordinates near the i64 limit
            // (pawns keep the material sufficient on an unbounded board)
            (
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
                vec![
                    mv((5, 1), (7, 1), None),
                    mv((5, 8), (3, 8), None),
                    mv((1, 1), (-far, 1), None),
                    mv((8, 8), (far, 8), None),
                ],
            ),
            (
                "4k3/pp6/8/3pP3/8/8/PP6/4K3 w - d6 0 1",
                vec![mv((5, 5), (4, 6), None)],
            ),
            (
                "4k3/P6p/8/8/8/8/PP5P/4K3 w - - 0 1",
                vec![mv((1, 7), (1, 8), Some("Q"))],
            ),
        ];
        for (fen, moves) in &cases {
            let start = Position::from_fen(fen, false).unwrap();
            let out = replay(&json!({"start": start, "moves": moves})).unwrap();
            assert_eq!(
                out["positions"].as_array().unwrap(),
                &sequential(&start, moves),
                "{fen}"
            );
            assert_eq!(out["statuses"].as_array().unwrap().len(), moves.len() + 1);
        }
        let text = replay(
            &json!({"start": Position::from_fen(cases[0].0, false).unwrap(),
                                   "moves": cases[0].1}),
        )
        .unwrap()
        .to_string();
        assert!(
            text.contains(&format!("\"{}\"", -far)) && text.contains(&format!("\"{far}\"")),
            "huge coordinates stay exact strings"
        );
        assert_eq!(
            serde_json::from_str::<Value>(&text).unwrap()["statuses"][3]["in_check"],
            json!(false)
        );

        // Promotion gives check along the back rank.
        let promoted = replay(
            &json!({"start": Position::from_fen(cases[2].0, false).unwrap(),
                                       "moves": cases[2].1}),
        )
        .unwrap();
        assert_eq!(promoted["statuses"][1]["in_check"], json!(true));

        // Threefold repetition ends the game; a further move is refused.
        let classical = presets::all()
            .into_iter()
            .find(|p| p.id == "classical")
            .unwrap()
            .position;
        let shuffle = [
            mv((7, 1), (6, 3), None),
            mv((7, 8), (6, 6), None),
            mv((6, 3), (7, 1), None),
            mv((6, 6), (7, 8), None),
        ];
        let moves: Vec<Value> = shuffle.iter().chain(&shuffle).cloned().collect();
        let out = replay(&json!({"start": classical, "moves": moves})).unwrap();
        assert_eq!(out["statuses"][8]["state"], json!("draw"));
        let mut more = moves.clone();
        more.push(shuffle[0].clone());
        let error = replay(&json!({"start": classical, "moves": more})).unwrap_err();
        assert!(
            error.starts_with("Move 9 comes after the game ended"),
            "{error}"
        );

        // An illegal move names its ply; malformed input is refused.
        let error =
            replay(&json!({"start": classical, "moves": [mv((7, 1), (7, 3), None)]})).unwrap_err();
        assert!(error.starts_with("Move 1 does not replay"), "{error}");
        assert!(replay(&json!({"start": classical, "moves": [{"from": {"x": 1.5}}]})).is_err());
    }
}
