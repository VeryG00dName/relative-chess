#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -f "$HOME/.cargo/env" ]]; then source "$HOME/.cargo/env"; fi
native_python="${RELATIVE_CHESS_PYTHON:-$HOME/.cache/relative-chess/gpu-env/bin/python}"
"$native_python" - "$project_root" <<'PY'
import json
from pathlib import Path
import sys
import os
project_path=Path(sys.argv[1]).resolve()
GPU_PREFIXES=('gpu_','eval_','material_native_check','material_eval_check','material_train_smoke',
              'selfplay_','cuda_graph_','bench_','tune_search','target_scale_offline','model_bench',
              'engine_server','paper_muon','learner_sweep','guarded_gpu','overnight_python','finish_review_only')
# Any run controller (old overnight or current league/watchdog layouts) with a
# live controller or child process blocks installation beneath it.
def alive(pid):
    if not pid:return False
    try:
        p=Path('/proc',str(pid))
        names={Path(a).name for a in p.joinpath('cmdline').read_bytes().decode().split('\0')}
        return p.joinpath('cwd').resolve()==project_path and any(n.endswith('.py') and n.startswith(GPU_PREFIXES) for n in names)
    except (OSError,UnicodeError):return False
for state_path in sorted(project_path.glob('runs/**/state.json')):
    try: state=json.loads(state_path.read_text())
    except (OSError,ValueError): continue
    if alive(state.get('child_pid')):
        raise SystemExit(f'Native install refused: {state_path} has a live child worker.')
    if alive(state.get('controller_pid')):
        raise SystemExit(f'Native install refused: {state_path} has a live controller. Build a wheel separately while training.')
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name)==os.getpid(): continue
    try:
        if proc.joinpath('cwd').resolve()!=project_path: continue
        names={Path(a).name for a in proc.joinpath('cmdline').read_bytes().decode().split('\0')}
    except (OSError,UnicodeError): continue
    scripts={n for n in names if n.endswith('.py')}
    if any(n.startswith(GPU_PREFIXES) for n in scripts):
        raise SystemExit('Live project GPU/evaluation process found; native install refused')
PY
"$native_python" -m pip install --no-deps numpy==2.3.4 maturin==1.9.6
export VIRTUAL_ENV="$(dirname "$(dirname "$native_python")")"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export CARGO_TARGET_DIR="${NATIVE_TARGET_DIR:-/tmp/relative-chess-python-rust-eval-target}"
export CARGO_BUILD_JOBS=2
cd "$project_root/bindings/python"
"$native_python" -m maturin develop --release --locked
