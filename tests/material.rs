use relative_chess::{actions, chess::*, material};

// B/b denote opposite bishop square colours, independently of player colour.
fn inventory(white: &str, black: &str, bounded: bool) -> Position {
    let mut p = Position::from_fen("7k/8/8/8/8/8/8/K7 w - - 0 1", false).unwrap();
    p.pieces.clear();
    p.pieces.push(Piece {
        id: 0,
        color: Color::White,
        kind: Kind::K,
        // Off every file, rank and diagonal used by the inventory squares below,
        // so no fixture leaves the side not to move in check (now rejected).
        at: Square::new(-90, -99),
    });
    p.pieces.push(Piece {
        id: 1,
        color: Color::Black,
        kind: Kind::K,
        at: Square::new(90, 97),
    });
    for (color, symbols) in [(Color::White, white), (Color::Black, black)] {
        for symbol in symbols.chars() {
            let id = p.pieces.len() as u32;
            let kind = match symbol {
                'Q' => Kind::Q,
                'R' => Kind::R,
                'B' | 'b' => Kind::B,
                'N' => Kind::N,
                'P' => Kind::P,
                _ => panic!("bad inventory"),
            };
            p.pieces.push(Piece {
                id,
                color,
                kind,
                at: Square::new(i64::from(id) * 4, if symbol == 'b' { 5 } else { 4 }),
            });
        }
    }
    if bounded {
        p.rules.bounds = Some(Bounds {
            min_x: -100,
            max_x: 100,
            min_y: -100,
            max_y: 100,
        });
    }
    p.validate().unwrap();
    p
}

#[test]
fn unbounded_dead_material_families_and_colour_swap() {
    for (white, black) in [
        ("", ""),
        ("Q", ""),
        ("R", "Q"),
        ("Q", "BN"),
        ("Q", "Bb"),
        ("R", "BN"),
        ("RN", "N"),
        ("RB", "N"),
        ("N", "N"),
        ("NNN", ""),
        ("NN", "N"),
        ("BBBBBBBB", ""),
        ("BBBBBBb", ""),
        ("BBBBBBN", ""),
        ("BbN", ""),
        ("BNN", ""),
        ("Bb", "N"),
        ("BN", "B"),
        ("BN", "b"),
        ("BN", "N"),
        ("Bb", "B"),
        ("P", ""),
        ("P", "P"),
        ("P", "Q"),
        ("P", "R"),
        ("P", "BN"),
        ("P", "Bb"),
        ("P", "NN"),
    ] {
        for (a, b) in [(white, black), (black, white)] {
            assert!(
                material::insufficient(&inventory(a, b, false)),
                "{a} versus {b}"
            );
        }
    }
}

#[test]
fn extra_resources_and_promotions_are_not_declared_dead() {
    for (white, black) in [
        ("QQ", ""),
        ("QR", ""),
        ("QB", ""),
        ("QN", ""),
        ("RR", ""),
        ("Q", "BB"),
        ("R", "BB"),
        ("RN", "B"),
        ("RB", "B"),
        ("NNNN", ""),
        ("NN", "NN"),
        ("NNN", "N"),
        ("BBbb", ""),
        ("BBbN", ""),
        ("BNN", "N"),
        ("BB", "B"),
        ("Bb", "Bb"),
        ("P", "NQ"),
        ("PP", ""),
        ("PN", ""),
        ("P", "BB"),
        ("PP", "P"),
    ] {
        for (a, b) in [(white, black), (black, white)] {
            assert!(
                !material::insufficient(&inventory(a, b, false)),
                "{a} versus {b}"
            );
        }
    }
}

#[test]
fn board_edges_change_which_material_is_dead() {
    for (a, b, dead) in [
        ("Q", "", false),
        ("R", "", false),
        ("N", "", true),
        ("N", "N", false),
        ("BB", "B", true),
        ("B", "b", false),
        ("BN", "", false),
        ("P", "", false),
    ] {
        assert_eq!(
            material::insufficient(&inventory(a, b, true)),
            dead,
            "{a}/{b}"
        );
    }
}

#[test]
fn bishop_parity_is_preserved_at_extreme_and_translated_coordinates() {
    let p = inventory("Q", "Bb", false);
    assert!(material::insufficient(&p));
    for shift in [(-1_000_001, 1_000_000), (1_000_000_000_000, -2)] {
        let mut shifted = p.clone();
        for piece in &mut shifted.pieces {
            piece.at = piece.at.offset(shift.0, shift.1).unwrap();
        }
        assert!(material::insufficient(&shifted));
    }
    let mut extreme = p;
    let bishops: Vec<_> = extreme
        .pieces
        .iter_mut()
        .filter(|p| p.kind == Kind::B)
        .collect();
    for (i, bishop) in bishops.into_iter().enumerate() {
        bishop.at = Square::new(i64::MAX, i64::MIN + i as i64);
    }
    assert!(material::insufficient(&extreme));
}

fn local_mate(white_bishop: bool, black_blockers: bool) -> Position {
    let mut p = inventory("", "", false);
    p.pieces[0].at = Square::new(2, 0);
    p.pieces[1].at = Square::new(0, 0);
    p.turn = Color::Black;
    p.pieces.push(Piece {
        id: 2,
        color: Color::White,
        kind: Kind::Q,
        at: Square::new(1, 0),
    });
    if white_bishop {
        p.pieces.push(Piece {
            id: 3,
            color: Color::White,
            kind: Kind::B,
            at: Square::new(-2, 0),
        });
    }
    if black_blockers {
        for y in [-1, 1] {
            p.pieces.push(Piece {
                id: p.pieces.len() as u32,
                color: Color::Black,
                kind: Kind::B,
                at: Square::new(-1, y),
            });
        }
    }
    p.validate().unwrap();
    p
}

#[test]
fn actual_mates_and_defender_blockers_are_not_lost() {
    for p in [local_mate(true, false), local_mate(false, true)] {
        assert!(!material::insufficient(&p));
        assert_eq!(actions::status(&p).state, "checkmate");
    }
    let p = local_mate(false, false);
    let status = actions::status(&p);
    assert!(status.in_check);
    assert!(actions::has_legal_move(&p));
    assert_eq!(status.state, "draw");
    assert_eq!(status.reason.as_deref(), Some("insufficient material"));
    assert_eq!(status.value(p.turn), Some(0.));
}
