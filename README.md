# Relative Chess

An experimental engine for [infinite chess](https://www.infinitechess.org): ordinary chess pieces on a board without edges.

On an infinite board, a rook can have infinitely many moves. Relative Chess handles that by looking only at **relationships between pieces**, never
at absolute squares. Moves that lead to the same relationships form one group, and the engine searches those groups.

- **Rules and search in Rust:** exact coordinates of any size, legal moves, move groups, PUCT and Gumbel tree search.
- **A small relative transformer** (about 5.9 million parameters) that judges positions and ranks moves. It uses no absolute positions and no graph
  neural network.
- **Self-play training** in PyTorch. The network learns only from its own games, without human games or another engine's moves or scores.
- **A local web page** to play against the engine, watch engines play each other, and look through its analysis.

This is a research project under heavy development. It isn't yet as strong as [Apeiron](https://github.com/FirePlank/infinite-chess-engine), the
engine it is measured against. Out of the box you play against the built-in search; a trained network is a separate download on the
[releases page](https://github.com/VeryG00dName/relative-chess/releases).

## Play in your browser

You need [Rust](https://rustup.rs) 1.88 or newer, on Linux or in WSL.

```bash
bash scripts/run.sh
```

Then open http://localhost:8787. The server only listens on your own computer. On Windows with Ubuntu in WSL, `.\run.ps1` does the same.

## Play against a trained network

This needs Python 3.12 and works best with an NVIDIA GPU.

```bash
mkdir -p runs/release
curl -L -o runs/release/model-1070.pt https://github.com/VeryG00dName/relative-chess/releases/download/student-1070/model-1070.pt
python3.12 -m venv ~/.cache/relative-chess/gpu-env
~/.cache/relative-chess/gpu-env/bin/pip install -r requirements-gpu.txt
bash scripts/build_native.sh
bash scripts/setup_apeiron.sh
~/.cache/relative-chess/gpu-env/bin/python scripts/run_web_engine.py
```

Keep the page from the first step running beside it. Networks under `runs/` named `model-<number>.pt` appear in the page's
engine list.
`setup_apeiron.sh` downloads and builds a fixed version of Apeiron, which the page offers as an opponent.

## How it works

1. **Positions are finite.** Pieces are stored as a list with exact integer coordinates, so an empty board of any size costs nothing.
2. **Moves are grouped by what they change.** Each sliding ray is split where a relationship to another piece changes: a shared file, rank or
   diagonal, the order of pieces, nearby offsets, squares around the kings, and possible replies. One real square stands for each group.
3. **The network sees only relations.** Its input is how pieces stand to each other. It predicts win, draw or loss, and a probability for each group.
4. **Tree search uses the network.** PUCT is used in matches and on the page, Gumbel search in self-play.
5. **Training counts in games, not positions.** Each round takes a few hundred finished games and trains on a window of the newest ones, so that
   no single result is memorised.

Grouping has limits: two squares in one group look the same to the engine now, but that doesn't prove that they stay equal for the rest of the game.

## Where things are

| Folder | What it holds |
|---|---|
| `src/` | Rules, move groups, search and the web server (Rust) |
| `bindings/python/` | The Python extension around the search |
| `scripts/` | Network, self-play, training, matches and the engine service |
| `experiments/by_games/` | The current training loop (`loop.py`) |
| `web/` | The local page |
| `eval/` | Fixed openings and the pinned Apeiron versions |
| `tests/` | Tests for Rust, Python and the page |

The training scripts grew out of experiments on one RTX 3090, so expect rough edges and options that only made sense for one run.

## Tests

```bash
cargo test --release
node --test tests/web/*.test.js
```

## Apeiron

Apeiron is only an opponent for measuring strength. Nothing it produces is used for training, and none of its code is in this repository.
Three small clients in `eval/apeiron_*.rs` link to it when you build it, so those files are GPL-3.0-only, like Apeiron itself.

## License

[MIT](LICENSE), except for the three GPL-3.0-only files named above.
