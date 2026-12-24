use crate::chess::*;
use serde::Serialize;

#[derive(Clone, Serialize)]
pub struct Preset {
    pub id: String,
    pub name: String,
    pub description: String,
    pub position: Position,
}
fn position(items: &[(Color, Kind, i64, i64)], turn: Color) -> Position {
    Position {
        pieces: items
            .iter()
            .enumerate()
            .map(|(i, &(color, kind, x, y))| Piece {
                id: i as u32,
                color,
                kind,
                at: Square::new(x, y),
            })
            .collect(),
        turn,
        castling: String::new(),
        ep: None,
        halfmove: 0,
        fullmove: 1,
        rules: Rules::default(),
        history: vec![],
        history_squares: vec![],
    }
}
pub fn classic() -> Position {
    Position::from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        false,
    )
    .unwrap()
}
pub fn long_capture(distance: i64) -> Position {
    use Color::*;
    use Kind::*;
    position(
        &[
            (White, K, -3, -3),
            (White, R, 0, 0),
            (Black, K, 5, 5),
            (Black, Q, 0, distance),
            // Two rooks can still mate after the distant capture. The old
            // rook-versus-queen inventory is a dead unbounded material class.
            (White, R, -6, -4),
        ],
        White,
    )
}
pub fn mate() -> Position {
    use Color::*;
    use Kind::*;
    // Q(0,1)# is supported by the king. Black's own pawns close the
    // opposite escape rank; there are no artificial board boundaries.
    position(
        &[
            (White, K, 0, 0),
            (White, Q, 3, 1),
            (Black, K, 0, 2),
            (Black, P, -1, 3),
            (Black, P, 0, 3),
            (Black, P, 1, 3),
        ],
        White,
    )
}
pub fn all() -> Vec<Preset> {
    use Color::*;
    use Kind::*;
    vec![
        Preset {
            id: "classical".into(),
            name: "Classical, without edges".into(),
            description: "Standard pieces and promotion ranks on an open plane.".into(),
            position: classic(),
        },
        Preset {
            id: "million".into(),
            name: "A million-square capture".into(),
            description: "The rook can capture the distant queen in one move.".into(),
            position: long_capture(1_000_000),
        },
        Preset {
            id: "trillion".into(),
            name: "A trillion-square capture".into(),
            description: "The same interaction at a much larger separation.".into(),
            position: long_capture(1_000_000_000_000),
        },
        Preset {
            id: "mate".into(),
            name: "Checkmate without an edge".into(),
            description: "Use the defender’s own pawns and a supported queen to close the net."
                .into(),
            position: mate(),
        },
        Preset {
            id: "open".into(),
            name: "Open middle game".into(),
            description: "Scattered pieces expose the remaining relative branching factor.".into(),
            position: position(
                &[
                    (White, K, -5, -4),
                    (White, Q, -3, 2),
                    (White, R, 1, -2),
                    (White, B, -1, -1),
                    (White, N, 3, 1),
                    (White, P, 0, 3),
                    (Black, K, 9, 10),
                    (Black, Q, 7, 5),
                    (Black, R, 3, 9),
                    (Black, B, 5, 7),
                    (Black, N, 6, 2),
                    (Black, P, 4, 6),
                ],
                White,
            ),
        },
        Preset {
            id: "check".into(),
            name: "A distant check".into(),
            description: "Find legal evasions when a checking rook is far off screen.".into(),
            position: position(
                &[
                    (White, K, 0, 0),
                    (White, B, 2, 2),
                    (White, R, -2, 1),
                    (Black, K, 7, 6),
                    (Black, R, 0, 1_000_000),
                    (Black, N, 2, 3),
                ],
                White,
            ),
        },
    ]
}
