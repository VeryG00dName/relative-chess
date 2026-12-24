//! The explicit hash must reproduce the values the old DefaultHasher code
//! produced, so stored histories, action IDs and resolver seeds are unchanged.
use relative_chess::actions::{self, ActionConfig, Rng};
use relative_chess::chess::*;
use relative_chess::{presets, stable_hash};
use std::hash::{Hash, Hasher};

// Captured from the DefaultHasher implementation (rustc 1.92) before the switch.
const GOLDEN: [(&str, u64, &str, usize); 6] = [
    (
        "classical",
        16712594667988238566,
        "16-b403aef67e1d28a3",
        179,
    ),
    ("million", 10683358119959830774, "0-0369fe1301d9319b", 229),
    ("trillion", 6520851745588829074, "0-0369fe1301d9319b", 229),
    ("mate", 10746898975276129459, "0-1e39816a9358f325", 63),
    ("open", 13185168729626508831, "0-5b83bdacc9ea9817", 297),
    ("check", 13094398239307738988, "0-4e8b0d95fac8eea3", 7),
];

#[test]
fn preset_keys_and_action_ids_match_golden_values() {
    for p in presets::all() {
        let (_, key, first_id, count) = GOLDEN.iter().find(|g| g.0 == p.id).unwrap();
        assert_eq!(p.position.key(), *key, "{}", p.id);
        let set = actions::generate(&p.position, ActionConfig::default());
        assert_eq!(set.actions.len(), *count, "{}", p.id);
        assert_eq!(&set.actions[0].id, first_id, "{}", p.id);
    }
}

/// The previous implementation, verbatim, for cross-checking on this toolchain.
fn derive_key(pos: &Position) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut pieces: Vec<_> = pos
        .pieces
        .iter()
        .map(|p| (p.at, p.kind.index(), p.color.index()))
        .collect();
    pieces.sort();
    pieces.hash(&mut h);
    pos.turn.hash(&mut h);
    for r in ['K', 'Q', 'k', 'q'] {
        pos.castling.contains(r).hash(&mut h);
    }
    pos.effective_ep().hash(&mut h);
    pos.rules.hash(&mut h);
    h.finish()
}

#[test]
fn explicit_encoding_matches_the_derive_stream_on_random_positions() {
    // If this fails on a future toolchain, DefaultHasher or derive(Hash) changed;
    // the golden test above is the one that protects stored data.
    let mut rng = Rng(7);
    let mut checked = 0;
    for start in presets::all().into_iter().map(|p| p.position) {
        let mut variants = vec![start.clone()];
        let mut bounded = start.clone();
        bounded.rules.bounds = Some(Bounds {
            min_x: -40,
            max_x: 40,
            min_y: -40,
            max_y: 40,
        });
        bounded.rules.fifty_move = false;
        if bounded.validate().is_ok() {
            variants.push(bounded);
        }
        for mut pos in variants {
            for _ in 0..60 {
                assert_eq!(pos.key(), derive_key(&pos));
                checked += 1;
                let set = actions::generate(&pos, ActionConfig::default());
                if set.actions.is_empty() || actions::status(&pos).state != "playing" {
                    break;
                }
                for a in set.actions.iter().take(8) {
                    let mut h = std::collections::hash_map::DefaultHasher::new();
                    a.signature.hash(&mut h);
                    assert_eq!(stable_hash::i8_slice(&a.signature), h.finish());
                }
                let a = &set.actions[(rng.next_u64() % set.actions.len() as u64) as usize];
                pos = pos.play(a.mv).unwrap();
            }
        }
    }
    assert!(checked > 300);
}

#[test]
fn streaming_writes_are_split_invariant() {
    let data: Vec<u8> = (0..200u32).map(|i| (i * 37 % 251) as u8).collect();
    let mut whole = stable_hash::SipHasher13::new();
    whole.write(&data);
    for split in [0, 1, 3, 7, 8, 9, 63, 64, 65, 199] {
        let mut parts = stable_hash::SipHasher13::new();
        parts.write(&data[..split]);
        parts.write(&data[split..]);
        assert_eq!(parts.finish(), whole.finish(), "split {split}");
    }
}
