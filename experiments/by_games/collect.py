#!/usr/bin/env python3
"""Every usable self-play game as segments of one store (scripts/game_store.py): ordinary games under the current rules with
1,024-visit searches, v3f to v8, the newest played on the TPU. Safe to run again: it adds what is missing.

  collect.py --store runs/games-20261222 [--workers 5] [--sets]     --sets: also TPU sets no committed round has used"""
import argparse, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / 'runs'
CORPUS = ('v3f-sweep-20261026', 'v3g-20261027', 'v3h-distance-20261027', 'v3i-random-knights-20261028',
          'v3j-proved-knights-20261028', 'v3k-certified-knights-20261028', 'v3l-carried-replay-20261028')
RUNS = dict(v4='rebuild-v4-from-corpus-20261029', v5a2='rebuild-v5a2-noteacher-20261031', v5b='rebuild-v5b-teacher40m-20261031',
            v5d='rebuild-v5d-fastloop-retry1-20261103', v6='rebuild-v6-diverse-curriculum-staged-20261103',
            v6b='rebuild-v6b-diverse-curriculum-archived-v2-20261104', control='default-only-ablation-20261105/control',
            plain='default-only-ablation-20261105/plain', v7='rebuild-v7-lines-values-20261221', v8='rebuild-v8-tpu-games')


def sources(sets):
    """(name, shard, seed, mirror file or None), oldest first. Only rounds whose checkpoint was written."""
    corpus = ROOT / 'corpus-20261029'  # checksummed copies of these runs' committed rounds, with reflected copies of `train`
    for run in CORPUS:
        for split in ('train', 'heldout'):
            for f in sorted((corpus / split).glob(f'rebuild-{run}--*.rows.pt')):
                mirror = ROOT / 'corpus-20261029-mirror' / f.name.replace('.rows.pt', '.mirror.pt')
                number = re.search(r'selfplay-(\d+)', f.name)[1]
                yield f'{run.split("-")[0]}-{number}-{split}', f, 0, mirror if split == 'train' and mirror.exists() else None
    for name, run in RUNS.items():
        training = ROOT / run / 'training'
        report = json.loads((training / 'report.json').read_text())
        for r in report['rounds']:
            shard = training / f'selfplay-{r["iteration"]:04}.rows.pt'
            if not shard.exists() or Path(r['replay']).resolve() != shard.resolve():
                continue  # a round inherited from the run it continues
            sha = json.loads(Path(f'{shard}.json').read_text())['sha256']
            mirror = training / 'mirror' / f'selfplay-{r["iteration"]:04}-{sha[:16]}.mirror.pt'
            yield f'{name}-{r["iteration"]:04}', shard, report['configuration']['seed'], mirror if mirror.exists() else None
    if sets:
        used = {f for r in json.loads((ROOT / RUNS['v8'] / 'training/report.json').read_text())['rounds']
                for f in r.get('external_games', {}).get('files', ())}
        for ready in sorted((ROOT / 'tpu-games').glob('*.ready.json')):
            name = ready.name[:-len('.ready.json')]
            if name not in used:
                yield f'tpu-{name}', ready.with_name(f'{name}.rows.pt'), json.loads(ready.read_text())['seed'], None


def one(task):
    from game_store import add_shard
    store, name, shard, seed, mirror = task
    try:
        return add_shard(store, name, shard, seed, mirror, make_mirror=mirror is None)
    except OSError:  # another process (this script beside loop.py) has just written the same games
        if not (store / name / 'meta.json').exists():
            raise
        return dict(rows=0, games=0, mirrored=0, left_out=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--sets', action='store_true')
    p.add_argument('--only', default='', help='Names that start with this')
    a = p.parse_args()
    from carry_replay import source_rows
    from game_store import make_dictionary
    tasks = [(a.store, n, f, s, m) for n, f, s, m in sources(a.sets) if n.startswith(a.only) and not (a.store / n).exists()]
    if not (a.store / 'positions.dict').exists():  # from recent games, before the workers start
        make_dictionary(a.store, source_rows(ROOT / RUNS['v7'] / 'training/selfplay-0060.rows.pt')[0])
    # Shards without reflected copies cost the most: first, so that no worker ends alone on one.
    tasks.sort(key=lambda t: (t[4] is not None, -os.path.getsize(t[2])))
    print(json.dumps(dict(shards=len(tasks), without_mirror=sum(t[4] is None for t in tasks))), flush=True)
    start, total = time.time(), dict(rows=0, games=0, mirrored=0, left_out=0)
    with ProcessPoolExecutor(a.workers) as pool:
        for k, counts in enumerate(pool.map(one, tasks)):
            for key in total:
                total[key] += counts[key]
            if k % 20 == 19 or k == len(tasks) - 1:
                print(json.dumps(dict(done=k + 1, seconds=round(time.time() - start), **total)), flush=True)


if __name__ == '__main__':
    main()
