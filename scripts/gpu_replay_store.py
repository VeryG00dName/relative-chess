"""Compact replay rows: positions + targets, no tensors (format relative-replay-v2).

Training re-encodes each row's exact position natively (deterministic, same
encoder and seed as the search root); `action_digest` and `action_count` prove
the re-derived action set is the one the policy target was recorded against.
A random-play position has ~850 grouped moves, so stored tensors cost ~225 KB
per row; this format costs a few KB (position JSON + float32 visit targets).

Files are written atomically with a SHA-256 manifest and refuse to load under
a different tensor schema, resolver or rules version.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import torch

from gpu_rules import RULES_VERSION
from gpu_schema import RESOLVER_VERSION, SCHEMA
from file_cache import release_file_cache

FORMAT = 'relative-replay-v2'


def _digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save_rows(target, rows, compresslevel=1):
    start = time.perf_counter()
    target = Path(target)
    manifest = Path(str(target) + '.json')
    lengths = [len(r['policy']) for r in rows]
    parts = [torch.as_tensor(r['policy'], dtype=torch.float32).reshape(-1) for r in rows]
    policy = torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)
    # 'mirror': in-memory reflection annotations (replay_mirror.py), never stored.
    metadata = [{k: v for k, v in r.items() if k not in ('policy', 'input', 'mirror')} for r in rows]
    payload = {'format': FORMAT, 'schema': SCHEMA, 'resolver': RESOLVER_VERSION, 'rules': RULES_VERSION,
               'metadata_gz': gzip.compress(json.dumps(metadata, separators=(',', ':')).encode(), compresslevel),
               'policy': policy, 'policy_lengths': torch.tensor(lengths, dtype=torch.long)}
    temporary = []
    try:
        for dest in (target, manifest):
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name + '.', suffix='.tmp',
                                             delete=False) as stream:
                temporary.append(Path(stream.name))
        torch.save(payload, temporary[0])
        record = dict(format=FORMAT, schema=SCHEMA, resolver=RESOLVER_VERSION, rules=RULES_VERSION,
                      rows=len(rows), bytes=temporary[0].stat().st_size, sha256=_digest(temporary[0]))
        temporary[1].write_text(json.dumps(record))
        os.replace(temporary[0], target)
        os.replace(temporary[1], manifest)
        release_file_cache(target, written=True)
        return dict(seconds=time.perf_counter() - start, bytes=record['bytes'], rows=len(rows))
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


def load_rows(source, *, tail=None):
    source = Path(source)
    record = json.loads(Path(str(source) + '.json').read_text())
    identity = (FORMAT, SCHEMA, RESOLVER_VERSION, RULES_VERSION)
    if (record['format'], record['schema'], record['resolver'], record['rules']) != identity:
        raise ValueError(f'{source}: replay was written for a different format/schema/resolver/rules')
    if source.stat().st_size != record['bytes'] or _digest(source) != record['sha256']:
        raise ValueError(f'{source}: replay checksum mismatch')
    payload = torch.load(source, map_location='cpu', weights_only=True)
    release_file_cache(source)
    if (payload['format'], payload['schema'], payload['resolver'], payload['rules']) != identity:
        raise ValueError(f'{source}: replay payload identity mismatch')
    rows = json.loads(gzip.decompress(payload['metadata_gz']))
    lengths = payload['policy_lengths'].tolist()
    if len(lengths) != len(rows) or sum(lengths) != payload['policy'].numel():
        raise ValueError(f'{source}: malformed replay policy columns')
    if tail is not None:
        if tail < 0:raise ValueError('Replay tail must be nonnegative')
        skip=max(0,len(rows)-tail)
        if skip:
            # One compact column for the surviving tail, rather than one clone
            # per row or views pinning the discarded head of a whole shard.
            payload['policy']=payload['policy'][sum(lengths[:skip]):].clone()
            rows,lengths=rows[skip:],lengths[skip:]
    offset = 0
    for row, n in zip(rows, lengths):
        # A float32 view into the file's policy column (cheap to keep in RAM).
        row['policy'] = payload['policy'][offset:offset + n]
        offset += n
    return rows


def retained_files(files, capacity):
    used, count=[],0
    for path in reversed(files):
        used.append(path)
        count+=json.loads(Path(str(path)+'.json').read_text())['rows']
        if count>=capacity:break
    return list(reversed(used))


def compact_policy_views(rows):
    """Release unused shard storage after FIFO eviction, one copy per column."""
    groups={}
    for row in rows:
        tensor=row['policy']
        storage=tensor.untyped_storage()
        if storage.nbytes()>tensor.numel()*tensor.element_size():
            groups.setdefault((storage.data_ptr(),tensor.dtype),[]).append(row)
    for group in groups.values():
        first=group[0]['policy'];storage=first.untyped_storage()
        lo=min(r['policy'].storage_offset() for r in group)
        hi=max(r['policy'].storage_offset()+r['policy'].numel() for r in group)
        if lo==0 and hi*first.element_size()==storage.nbytes():continue
        column=torch.empty(0,dtype=first.dtype).set_(storage,lo,(hi-lo,),(1,)).clone()
        for row in group:
            tensor=row['policy'];start=tensor.storage_offset()-lo
            row['policy']=column[start:start+tensor.numel()]
