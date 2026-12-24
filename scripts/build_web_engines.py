#!/usr/bin/env python3
"""Build isolated web inspectors without installing beneath training workers.

Prints the manifest path. Run the web service with PYTHONPATH set to its
native_dir and RELATIVE_CHESS_APEIRON_WEB set to its apeiron_binary. At most
two compile jobs, sequential builds. The pinned opponent source and actual
match binary are never modified. No CUDA work.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import zipfile
import sysconfig
import tomllib

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = Path.home() / '.cache/relative-chess/opponents/apeiron'
    pinned = json.loads((ROOT/'eval/apeiron.json').read_text())
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip() == pinned['commit']
    assert not subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    inputs = sorted((ROOT/'src').glob('*.rs')) + sorted((ROOT/'bindings/python/src').glob('*.rs'))
    inputs += [ROOT/'eval/apeiron_web_analysis.rs', ROOT/'Cargo.lock', ROOT/'bindings/python/Cargo.lock',
               ROOT/'Cargo.toml',ROOT/'bindings/python/Cargo.toml',ROOT/'bindings/python/pyproject.toml',
               ROOT/'eval/apeiron.json',ROOT/'eval/apeiron.Cargo.lock',Path(__file__)]
    fingerprint = hashlib.sha256(b''.join(p.read_bytes() for p in inputs)).hexdigest()
    out = ROOT/'runs/web-engine-builds'/fingerprint[:16]
    out.mkdir(parents=True,exist_ok=True)
    manifest = out/'manifest.json'
    if manifest.exists():
        print(manifest);return
    live = next((Path(sysconfig.get_paths()['platlib'])/'relative_chess_native').glob('*.so'))
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    before = digest(live)
    match = Path('/tmp/relative-chess-apeiron-target/release/sprt')
    match_before = digest(match)
    env = dict(os.environ,CARGO_BUILD_JOBS='2',CARGO_TARGET_DIR='/tmp/relative-chess-web-native-target')
    subprocess.run([sys.executable,'-m','maturin','build','--release','--locked','--manifest-path',str(ROOT/'bindings/python/Cargo.toml'),
                    '--interpreter',sys.executable,'--out',str(out/'wheels')],env=env,check=True,stdout=sys.stderr)
    native_dir = out/'python';native_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(next((out/'wheels').glob('*.whl'))) as wheel:wheel.extractall(native_dir)
    client = out/'apeiron';client.mkdir(exist_ok=True)
    (client/'Cargo.toml').write_text('[package]\nname="relative-chess-apeiron-web"\nversion="0.1.0"\nedition="2024"\nlicense="GPL-3.0-only"\n'
        '[[bin]]\nname="relative-chess-apeiron-web"\npath='+json.dumps(str(ROOT/'eval/apeiron_web_analysis.rs'))+'\n'
        '[dependencies]\nserde_json="1"\napeiron={path='+json.dumps(str(source))+',default-features=false,features=["sprt"]}\n')
    (client/'Cargo.lock').write_bytes((ROOT/'eval/apeiron.Cargo.lock').read_bytes())
    env['CARGO_TARGET_DIR']='/tmp/relative-chess-apeiron-web-target'
    subprocess.run(['cargo','+nightly-2025-11-15','build','--offline','--release','--manifest-path',str(client/'Cargo.toml')],
                   env=env,check=True,stdout=sys.stderr)
    pinned_packages=tomllib.loads((ROOT/'eval/apeiron.Cargo.lock').read_text())['package']
    built_packages=tomllib.loads((client/'Cargo.lock').read_text())['package']
    key=lambda p:(p['name'],p['version'],p.get('source'))
    lookup={key(p):p for p in pinned_packages}
    for p in built_packages:
        if p['name']=='relative-chess-apeiron-web':continue
        original=lookup[key(p)]
        assert {k:v for k,v in p.items() if k!='dependencies'}=={k:v for k,v in original.items() if k!='dependencies'}
        assert set(p.get('dependencies',[])) <= set(original.get('dependencies',[]))
    assert digest(live)==before and digest(match)==match_before
    assert not subprocess.check_output(['git','-C',str(source),'status','--porcelain','--untracked-files=no'],text=True).strip()
    web_binary = out / 'relative-chess-apeiron-web'
    shutil.copy2('/tmp/relative-chess-apeiron-web-target/release/relative-chess-apeiron-web', web_binary)
    data=dict(native_dir=str(native_dir),apeiron_binary=str(web_binary),
              source_sha256=fingerprint,training_native=str(live),training_native_sha256=before,
              pinned_apeiron_commit=pinned['commit'],pinned_match_sha256=match_before)
    manifest.write_text(json.dumps(data,indent=2)+'\n')
    print(manifest)


if __name__=='__main__':main()
