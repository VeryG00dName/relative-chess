// SPDX-License-Identifier: GPL-3.0-only
// Separate evaluation-only client of the pinned GPL Apeiron library.
// No search, scores, model inference, training outputs or copied rule tables.
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let icn = line.expect("ICN input");
        if icn.trim().is_empty() {
            continue;
        }
        let mut engine = apeiron::Engine::from_icn_native(&icn, Some(1));
        let game = engine.game_mut();
        game.variant = Some(apeiron::Variant::Classical);
        let dead = apeiron::evaluation::insufficient_material::is_dead_draw(game);
        let handler =
            apeiron::evaluation::insufficient_material::evaluate_insufficient_material_game_handler(
                game,
            );
        let in_check = game.is_in_check();
        let legal_evasion = if in_check {
            Some(game.has_legal_evasions())
        } else {
            None
        };
        let fifty = game.is_fifty();
        // A concrete legal witness rules out stalemate. Failure to find one in
        // this finite generator is deliberately not a complete no-move proof.
        let candidates = game.get_pseudo_legal_moves();
        let mut found_legal = false;
        for mv in &candidates {
            let undo = game.make_move(mv);
            let legal = !game.is_move_illegal();
            game.undo_move(mv, undo);
            if legal {
                found_legal = true;
                break;
            }
        }
        println!(
            "{{\"dead_draw\":{dead},\"material_game_handler_draw\":{handler},\"in_check\":{in_check},\"fifty_move_draw\":{fifty},\"concrete_legal_move_found\":{found_legal},\"legal_evasion_exists\":{},\"white_pieces\":{},\"black_pieces\":{}}}",
            legal_evasion.map_or("null", |exists| if exists { "true" } else { "false" }),
            game.white_piece_count, game.black_piece_count
        );
    }
}
