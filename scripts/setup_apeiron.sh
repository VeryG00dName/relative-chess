#!/usr/bin/env bash
# Build the pinned external evaluation process without changing its source.
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
# APEIRON_MANIFEST selects another pinned version (default: the evaluation series pin).
manifest="${APEIRON_MANIFEST:-$project_root/eval/apeiron.json}"
field() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2], sys.argv[3]))' "$manifest" "$@"; }
opponent_cache="${RELATIVE_CHESS_CACHE:-$HOME/.cache/relative-chess}"
opponent_source="$opponent_cache/opponents/$(field cache_directory apeiron)"
opponent_target="${APEIRON_TARGET_DIR:-$(field target_directory /tmp/relative-chess-apeiron-target)}"
opponent_commit="$(field commit '')"
opponent_toolchain="$(field toolchain nightly-2025-11-15)"
opponent_features="$(python3 -c 'import json,sys; print(",".join(json.load(open(sys.argv[1])).get("cargo_features", ["sprt"])))' "$manifest")"
opponent_lock="$project_root/$(field dependency_lock eval/apeiron.Cargo.lock)"
mkdir -p "$opponent_cache/opponents"
if [[ ! -d "$opponent_source" ]]; then
  git init "$opponent_source"
  git -C "$opponent_source" remote add origin https://github.com/FirePlank/infinite-chess-engine.git
  git -C "$opponent_source" fetch --depth 1 origin "$opponent_commit"
  git -C "$opponent_source" checkout --detach FETCH_HEAD
fi
lock_expected="$(field dependency_lock_sha256 '')"
lock_observed="$(sha256sum "$opponent_lock" | cut -d ' ' -f 1)"
if [[ "$lock_observed" != "$lock_expected" ]]; then
  echo "The dependency lock does not match the pinned manifest." >&2
  exit 1
fi
if [[ "$(git -C "$opponent_source" rev-parse HEAD)" != "$opponent_commit" ]] ||
   [[ -n "$(git -C "$opponent_source" status --porcelain --untracked-files=no)" ]]; then
  echo "The opponent cache must contain the pinned clean source; refusing to reset it." >&2
  exit 1
fi
if [[ -f "$opponent_source/Cargo.lock" ]] &&
   ! cmp -s "$opponent_lock" "$opponent_source/Cargo.lock"; then
  echo "The opponent cache has a different dependency lock; refusing to overwrite it." >&2
  exit 1
fi
cp "$opponent_lock" "$opponent_source/Cargo.lock"
if [[ -f "$HOME/.cargo/env" ]]; then source "$HOME/.cargo/env"; fi
rustup toolchain install "$opponent_toolchain" --profile minimal
# Build outside the checkout so its browser-only build-std settings do not apply.
cd "$opponent_cache/opponents"
CARGO_TARGET_DIR="$opponent_target" CARGO_BUILD_JOBS=2 cargo "+$opponent_toolchain" build \
  --manifest-path "$opponent_source/Cargo.toml" --locked --release \
  --no-default-features --features "$opponent_features" --bin sprt
"$opponent_target/release/sprt" commit-info
