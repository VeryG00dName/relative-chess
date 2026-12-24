"""Code identity for checkpoints and reports.

A checkpoint used to record only its CLI arguments, so nothing tied it to the
code, native extension or referee binary that produced it. This records the git
commit, whether the tree was dirty (with a hash of the uncommitted diff), and
SHA-256 of the CLI binary and loaded native extension. Values are plain strings
and bools so `torch.load(weights_only=True)` can still read checkpoints.
"""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def _git(*args):
    try:
        return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def file_sha256(path):
    try:
        with open(path, 'rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    except OSError:
        return None


def native_extension_path():
    module = sys.modules.get('relative_chess_native')
    if module is None:
        try:
            import relative_chess_native as module
        except ImportError:
            return None
    path = Path(module.__file__)
    if path.suffix != '.so':
        path = next(path.parent.glob('relative_chess_native*.so'), path)
    return path


def provenance(cli_binary=None):
    head = _git('rev-parse', 'HEAD')
    # Run outputs live under runs/ (ignored); only source changes make a tree dirty.
    status = _git('status', '--porcelain', '--untracked-files=normal')
    diff = _git('diff', 'HEAD')
    native = native_extension_path()
    return {
        'git_commit': head.decode().strip() if head else None,
        'git_dirty': bool(status.strip()) if status is not None else None,
        'git_uncommitted_diff_sha256': hashlib.sha256(diff).hexdigest() if diff else None,
        'git_untracked': sorted(line[3:] for line in status.decode().splitlines()
                                if line.startswith('??'))[:200] if status else [],
        'native_extension': str(native) if native else None,
        'native_extension_sha256': file_sha256(native) if native else None,
        'cli_binary': str(cli_binary) if cli_binary else None,
        'cli_binary_sha256': file_sha256(cli_binary) if cli_binary else None,
        'python': sys.version.split()[0],
    }
