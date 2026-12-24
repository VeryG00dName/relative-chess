// SPDX-License-Identifier: GPL-3.0-only
// Separate evaluation-only timing client; does not replace the pinned opponent.
// Arguments: strength, fixed milliseconds, seed. One ICN per stdin line.
use std::io::{self, BufRead};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 4);
    let strength: u32 = args[1].parse().unwrap();
    let milliseconds: u32 = args[2].parse().unwrap();
    let seed: u64 = args[3].parse().unwrap();
    assert!((1..=8).contains(&strength) && milliseconds > 0);
    for line in io::stdin().lock().lines() {
        let icn = line.expect("ICN input");
        let parse_start = Instant::now();
        let mut engine = apeiron::Engine::from_icn_native(&icn, Some(strength));
        engine.set_clock(0, 0, 0, 0);
        engine.game_mut().variant = Some(apeiron::Variant::Classical);
        let parse_seconds = parse_start.elapsed().as_secs_f64();
        let start = Instant::now();
        let result = engine.search_native(milliseconds, None, true, Some(0), Some(seed));
        let search_seconds = start.elapsed().as_secs_f64();
        let nodes = result.as_ref().map_or(0, |(_, _, stats)| stats.nodes);
        println!(
            "{{\"move_found\":{},\"nodes\":{nodes},\"search_seconds\":{search_seconds},\"parse_seconds\":{parse_seconds}}}",
            result.is_some()
        );
    }
}
