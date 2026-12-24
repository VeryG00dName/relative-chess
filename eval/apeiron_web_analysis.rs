// SPDX-License-Identifier: GPL-3.0-only
// Local, display-only client of the pinned clean Apeiron library. Does not
// replace its evaluation binary or write replay, labels, rewards or curricula.
use apeiron::{Engine, Variant, compression, moves, search};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn current_line(engine: &mut Engine, plies: usize) -> Vec<moves::Move> {
    // The public native PV string is in the engine's (possibly compressed)
    // coordinates. Recover canonical moves before lifting the entire line.
    let text = engine.current_pv_native(plies);
    let mut game = engine.game_mut().clone();
    let mut line = vec![];
    for token in text.split_whitespace() {
        let Some((from, to)) = token.split_once("->") else {
            break;
        };
        let split = to
            .find(|c: char| c.is_ascii_alphabetic())
            .unwrap_or(to.len());
        let promotion = (!to[split..].is_empty())
            .then(|| apeiron::board::PieceType::from_site_code(&to[split..]));
        let square = |s: &str| -> Option<apeiron::board::Coordinate> {
            let (x, y) = s.split_once(',')?;
            Some(apeiron::board::Coordinate::new(
                x.parse().ok()?,
                y.parse().ok()?,
            ))
        };
        let (Some(from), Some(to)) = (square(from), square(&to[..split])) else {
            break;
        };
        let Some(mv) = game
            .get_pseudo_legal_moves()
            .iter()
            .find(|m| m.from == from && m.to == to && m.promotion == promotion)
            .copied()
        else {
            break;
        };
        game.make_move(&mv);
        line.push(mv);
    }
    line
}

fn analyze(req: &Value) -> Value {
    let icn = req["icn"].as_str().expect("icn");
    let level = req["strength"].as_u64().unwrap_or(8) as u32;
    let ms = req["fixed_time"].as_u64().unwrap_or(1000) as u32;
    let depth = req["max_depth"].as_u64().map(|v| v as usize);
    let multi = req["multipv"].as_u64().unwrap_or(1) as usize;
    let plies = match req["pv_plies"].as_u64().unwrap_or(24) {
        0 => 256,
        n => n as usize,
    };
    let seed = req["seed"].as_u64().unwrap_or(0);
    let prepared = compression::prepare(icn, &compression::Big::from(moves::PLAY_BORDER_CAP))
        .expect("compression");
    let mut engine = Engine::from_icn_native(icn, Some(level));
    engine.set_clock(0, 0, 0, 0);
    engine.game_mut().variant = Some(Variant::Classical);
    let started = Instant::now();
    let (best, score, stats, mut lines) = if level == 8 && multi != 1 {
        search::set_global_params(seed, Some(0));
        let result = search::get_best_moves_multipv(
            engine.game_mut(),
            depth.unwrap_or(50),
            ms as u128,
            ms as u128,
            if multi == 0 { usize::MAX } else { multi },
            true,
            true,
        );
        let Some(first) = result.lines.first() else {
            return json!({"bestmove":null});
        };
        (first.mv, first.score, result.stats, result.lines)
    } else {
        let Some((mv, score, stats)) = engine.search_native(ms, depth, true, Some(0), Some(seed))
        else {
            return json!({"bestmove":null});
        };
        // Read one extra ply so an explicit display limit is reported honestly.
        let pv = current_line(&mut engine, plies.saturating_add(1));
        let pv = if pv.first() == Some(&mv) {
            pv
        } else {
            vec![mv]
        };
        (
            mv,
            score,
            stats,
            vec![search::PVLine {
                mv,
                score,
                depth: search::get_completed_depth(),
                pv,
            }],
        )
    };
    let variations: Vec<_> = lines
        .iter_mut()
        .map(|line| {
            let original = line.pv.len();
            line.pv.truncate(plies);
            let tokens = match &prepared {
                Some(p) => p.lifter.lift_line(&line.pv),
                None => line
                    .pv
                    .iter()
                    .filter_map(|m| engine.move_token(m))
                    .collect(),
            };
            json!({"moves":tokens, "score":line.score, "depth":line.depth,
            "stop":if tokens.len() < line.pv.len() {"coordinate_frontier"}
                   else if original > plies {"display_limit"} else {"searched_frontier"}})
        })
        .collect();
    json!({"bestmove_token":engine.move_token(&best),"score":score,
        "elapsed_ms":started.elapsed().as_millis(),"depth":search::get_completed_depth(),
        "nodes":stats.nodes,"tt_capacity":stats.tt_capacity,"tt_used":stats.tt_used,
        "multipv":if level == 8 {multi} else {1},"variations":variations,
        "client":"pinned_library_web_analysis"})
}

fn main() {
    let mut stdout = io::stdout();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim() == "quit" {
            break;
        }
        let result = std::panic::catch_unwind(|| {
            analyze(&serde_json::from_str::<Value>(&line).expect("request JSON"))
        })
        .unwrap_or_else(|_| json!({"panic":"Apeiron analysis failed"}));
        if writeln!(stdout, "{result}").is_err() || stdout.flush().is_err() {
            break;
        }
    }
}
