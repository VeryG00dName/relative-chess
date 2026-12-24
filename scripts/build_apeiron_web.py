#!/usr/bin/env python3
"""Build the web analysis adapter (eval/apeiron_web_analysis.rs) against another
pinned Apeiron manifest (e.g. eval/apeiron-v8.3.json), for the local page only.

The series pin's adapter comes from build_web_engines.py; this builds the same
display-only adapter for a manifest that names its own source cache and target
directory, into <target_directory>-web, where scripts/engine_server.py looks for
it. The pinned source, its lock and its match binary are only read. CPU only.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    args = p.parse_args()
    pinned = json.loads((ROOT / args.manifest).read_text())
    source = Path.home() / '.cache/relative-chess/opponents' / pinned['cache_directory']
    git = lambda *a: subprocess.check_output(['git', '-C', str(source), *a], text=True).strip()
    assert git('rev-parse', 'HEAD') == pinned['commit'], 'opponent cache is not at the pinned commit'
    assert not git('status', '--porcelain', '--untracked-files=no'), 'opponent cache has local changes'
    lock = ROOT / pinned['dependency_lock']
    assert hashlib.sha256(lock.read_bytes()).hexdigest() == pinned['dependency_lock_sha256']
    match = Path(pinned['target_directory']) / 'release/sprt'
    match_before = hashlib.sha256(match.read_bytes()).hexdigest()
    client = ROOT / 'runs/web-engine-builds' / (f"apeiron-{pinned['upstream_version']}-{pinned['commit'][:12]}" + (f"-{pinned['threads']}threads" if pinned.get('threads', 1) > 1 else ''))
    client.mkdir(parents=True, exist_ok=True)
    (client / 'Cargo.toml').write_text(
        '[package]\nname="relative-chess-apeiron-web"\nversion="0.1.0"\nedition="2024"\nlicense="GPL-3.0-only"\n'
        '[[bin]]\nname="relative-chess-apeiron-web"\npath=' + json.dumps(str(ROOT / 'eval/apeiron_web_analysis.rs')) + '\n'
        '[dependencies]\nserde_json="1"\napeiron={path=' + json.dumps(str(source)) +
        ',default-features=false,features=' + json.dumps(pinned.get('cargo_features', ['sprt'])) + '}\n')
    (client / 'Cargo.lock').write_bytes(lock.read_bytes())
    target = pinned['target_directory'] + '-web'
    env = dict(os.environ, CARGO_BUILD_JOBS='2', CARGO_TARGET_DIR=target)
    subprocess.run(['cargo', f"+{pinned['toolchain']}", 'build', '--offline', '--release', '--manifest-path',
                    str(client / 'Cargo.toml')], env=env, check=True)
    # Every resolved package is the pinned one; nothing was upgraded for the adapter.
    key = lambda p: (p['name'], p['version'], p.get('source'))
    lookup = {key(p): p for p in tomllib.loads(lock.read_text())['package']}
    for package in tomllib.loads((client / 'Cargo.lock').read_text())['package']:
        if package['name'] != 'relative-chess-apeiron-web':
            original = lookup[key(package)]
            assert {k: v for k, v in package.items() if k != 'dependencies'} == \
                   {k: v for k, v in original.items() if k != 'dependencies'}
    assert hashlib.sha256(match.read_bytes()).hexdigest() == match_before
    assert not git('status', '--porcelain', '--untracked-files=no')
    binary = Path(target) / 'release/relative-chess-apeiron-web'
    (client / 'build.json').write_text(json.dumps(dict(manifest=args.manifest, commit=pinned['commit'],
                                                       binary=str(binary), match_sha256=match_before), indent=1) + '\n')
    print(binary)


if __name__ == '__main__':
    main()
