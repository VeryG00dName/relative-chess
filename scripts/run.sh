#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/relative-chess-rust-eval-target}"  # same CLI build the trainer/evaluator use (study.binary_path)
export CARGO_BUILD_JOBS=2
cd "$task_root"
exec cargo run --release -- serve "$@"
