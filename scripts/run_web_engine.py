#!/usr/bin/env python3
"""Start the local web engine with its isolated inspectors; training stays intact.

python scripts/run_web_engine.py --gpu-policy share
Remaining arguments are passed to engine_server.py. Builds use two CPU compile
jobs and never install or replace the native module used by training.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
manifest=Path(subprocess.check_output([sys.executable,str(ROOT/'scripts/build_web_engines.py')],text=True).strip())
config=json.loads(manifest.read_text())
env=dict(os.environ,PYTHONPATH=config['native_dir']+os.pathsep+os.environ.get('PYTHONPATH',''),
         RELATIVE_CHESS_APEIRON_WEB=config['apeiron_binary'])
os.execve(sys.executable,[sys.executable,str(ROOT/'scripts/engine_server.py'),*sys.argv[1:]],env)
