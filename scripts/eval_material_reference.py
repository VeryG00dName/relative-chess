"""Separate, evaluation-only official material-rules reference process.

The core referee/trainer never imports this module or asks this process for
training outcomes. Upstream source is cached externally and checked by SHA-256.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

from study import ROOT

COMMIT = '67b26918e6c401d5fbfe151137a6e2a8bbce2d31'
SOURCE_SHA256 = '54c625716072f76b38b2b5206b87b5b1f4e1cc9a9968e16443f8a3622d156b1b'
SOURCE_URL = f'https://raw.githubusercontent.com/Infinite-Chess/infinitechess.org/{COMMIT}/src/shared/chess/logic/insufficientmaterial.ts'


def host_home():
    return next((p for p in ROOT.parents if p.parent.name == 'Users'), Path.home())


def node_runtime():
    explicit = os.environ.get('RELATIVE_CHESS_NODE')
    if explicit:
        node = shutil.which(explicit)
        if not node:
            raise FileNotFoundError(f'RELATIVE_CHESS_NODE is not executable: {explicit}')
        return node
    node = shutil.which('node') or shutil.which('nodejs')
    if node:
        return node
    # Noninteractive controllers do not source nvm.sh. Discover an installed
    # native runtime without initializing a shell or inventing a Windows path.
    nvm = Path(os.environ.get('NVM_DIR', str(Path.home() / '.nvm')))
    candidates = []
    for path in (nvm / 'versions/node').glob('*/bin/node'):
        match = re.fullmatch(r'v(\d+)\.(\d+)\.(\d+)', path.parent.parent.name)
        if match and path.is_file() and os.access(path, os.X_OK):
            candidates.append((tuple(map(int, match.groups())), path))
    if candidates:
        return str(max(candidates)[1])
    runtime = host_home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin'
    for name in ('node', 'node.exe'):
        path = runtime / name
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError('Node.js is required for the evaluation material reference. '
                            'Install a runtime supporting stripTypeScriptTypes, or set RELATIVE_CHESS_NODE.')


def source_path():
    return Path(os.environ.get('RELATIVE_CHESS_OFFICIAL_MATERIAL_SOURCE',
                str(host_home() / f'.cache/relative-chess/official-material/{COMMIT}.ts')))


def fetch_reference_source():
    """Explicit, operator-run download of the pinned source (hash-checked)."""
    source = source_path()
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(SOURCE_URL, timeout=30).read()
        if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
            raise ValueError('Wrong official material source')
        source.write_bytes(data)
    return source


def reference_paths():
    """Resolve the pinned reference. Never downloads from inside a controller:
    a missing cache fails fast with the command that fetches it."""
    node = node_runtime()
    source = source_path()
    if not source.exists():
        raise FileNotFoundError(
            f'Pinned material reference {source} is not cached. Fetch it once, explicitly, with '
            f'`python scripts/eval_material_reference.py --fetch` (hash-checked against {SOURCE_SHA256[:12]}).')
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError('Cached official material source hash changed')
    return node, source


def node_argument(path, node):
    if os.name == 'posix' and str(node).endswith('.exe'):
        return subprocess.check_output(['wslpath', '-w', str(path)], text=True).strip()
    return str(path)


def inventory_counts(position):
    counts = [0] * 12
    kinds = {'Q': 0, 'R': 1, 'N': 2, 'B': 3, 'P': 5}
    for piece in position['pieces']:
        if piece['kind'] == 'K':
            continue
        kind = kinds[piece['kind']]
        if piece['kind'] == 'B':
            kind += (int(piece['at']['x']) + int(piece['at']['y'])) % 2
        counts[(0 if piece['color'] == 'white' else 6) + kind] += 1
    return counts


class OfficialMaterialProbe:
    def __init__(self):
        node, source = reference_paths()
        self.runtime, self.source = node, source
        script = ROOT / 'eval/official_material_probe.mjs'
        self.process = subprocess.Popen([node, node_argument(script, node), node_argument(source, node)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8')

    def counts(self, counts, bounded=False):
        self.process.stdin.write(json.dumps({'counts': counts, 'bounded': bounded}) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Official material reference process exited')
        answer = json.loads(line)
        if answer['source_sha256'] != SOURCE_SHA256:
            raise RuntimeError('Material reference process reported a different source hash')
        return answer

    def request(self, position):
        return self.counts(inventory_counts(position), position['rules']['bounds'] is not None)

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)


def material_reference_preflight():
    """Exercise actual pinned code before spending time on training/evaluation."""
    probe = OfficialMaterialProbe()
    try:
        if not probe.counts([0] * 12)['dead_draw']:
            raise RuntimeError('Bare-kings material control failed')
        queens = [2] + [0] * 11
        if probe.counts(queens)['dead_draw']:
            raise RuntimeError('Two-queens material control failed')
        return dict(passed=True, node=probe.runtime, source=str(probe.source),
                    source_sha256=SOURCE_SHA256, controls=['bare_kings_draw', 'two_queens_not_draw'])
    finally:
        probe.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Download and hash-check the pinned source')
    args = parser.parse_args()
    if args.fetch:
        print(fetch_reference_source())
    print(json.dumps(material_reference_preflight()))
