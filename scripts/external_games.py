"""Rounds whose games were played on another machine.

When more are waiting than a round may take, it takes an even spread of them, not the oldest: the first games to finish on a
new machine are the short ones, few of them draws.

A folder receives file sets NAME.rows.pt(.json), NAME.games.json and, last, NAME.ready.json with their checksums
(relative-chess-tpu/selfplay/play.py writes them). A round waits until enough finished positions are there and takes
them; the committed round record names them, so a crashed round takes the same sets again and none is used twice.
The run's own unfinished games and game numbering pass through untouched."""
import json
import time
from array import array
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from gpu_replay_store import load_rows
from gpu_rules import RULES_VERSION
from file_cache import sha256


def choose(sets, target, limit):
    """Sets (oldest first) for a round of `target` to `limit` positions: all, or an even spread when more are waiting."""
    size, waiting = lambda r: r['policy_positions'], sum(r['policy_positions'] for r in sets)
    spread, due, before = [], 0., 0
    for record in sets:
        before += size(record)
        if waiting <= limit or before > due:  # every (waiting / limit)-th position of the queue
            spread.append(record)
            due += size(record) * waiting / limit
    chosen, taken = [], 0
    for record in spread + [r for r in sets if r not in spread]:
        if taken >= target and taken + size(record) > limit:
            break
        chosen.append(record)
        taken += size(record)
    return chosen


class ExternalGames:
    def __init__(self, folder, rounds, maximum_positions=0):
        """`rounds`: the run's committed round records (the live list, so later rounds count too)."""
        self.folder, self.rounds, self.maximum = Path(folder), rounds, maximum_positions
        self.verified = {}

    def ready(self, seed):
        """Manifests of complete, unused sets, oldest first."""
        used = {name for r in self.rounds for name in r.get('external_games', {}).get('files', ())}
        found = []
        for path in self.folder.glob('*.ready.json'):
            name = path.name[:-len('.ready.json')]
            if name in used:
                continue
            if name not in self.verified:
                record = json.loads(path.read_text())
                if (record['rules_version'], record['seed']) != (RULES_VERSION, seed):
                    raise ValueError(f'{path}: played under other rules or another seed')
                parts = {self.folder / (name + suffix): wanted for suffix, wanted in record['sha256'].items()}
                if not all(p.exists() and sha256(p) == wanted for p, wanted in parts.items()):
                    continue  # still being copied
                self.verified[name] = dict(record, name=name)
            found.append(self.verified[name])
        return sorted(found, key=lambda r: (r['written_at'], r['name']))

    def collect(self, starts, rules, evaluator, *, carried, next_index, target_positions, round_number, seed,
                progress=None, stop=None, poll_seconds=5., progress_seconds=30., **_):
        """The interface of gpu_stream.collect; search options do not apply here."""
        started, last = time.monotonic(), float('-inf')
        while True:
            sets = self.ready(seed)
            positions = sum(r['policy_positions'] for r in sets)
            if stop and stop():
                raise KeyboardInterrupt
            if progress and time.monotonic() - last >= progress_seconds:
                last = time.monotonic()
                progress(dict(external_games=str(self.folder), admitted_policy_positions=positions,
                              target_positions=target_positions, seconds=last - started))
            if positions >= target_positions:
                break
            time.sleep(poll_seconds)
        chosen = choose(sets, target_positions, max(self.maximum, target_positions))
        taken = sum(r['policy_positions'] for r in chosen)
        finished, newest = [], 0
        for record in chosen:
            stem = str(self.folder / record['name'])
            rows = {}
            for row in load_rows(stem + '.rows.pt'):
                row['policy'] = array('f', row['policy'].numpy().tobytes())
                rows.setdefault(row['game'], []).append(row)
            games = json.loads(Path(stem + '.games.json').read_text())
            if [g['game'] for g in games] != record['game_indices'] or set(rows) != set(record['game_indices']):
                raise ValueError(f'{stem}: rows and games do not match')
            finished += [(SimpleNamespace(index=g['game'], rows=rows[g['game']], data_source=None), g) for g in games]
        rows = [r for g, _ in finished for r in g.rows]
        newest = max((r['generated_round'] for r in rows if r['policy']), default=0)
        if newest > round_number:
            raise ValueError(f'Round {round_number} was given games by model {newest - 1}, which it has not trained yet')
        finished.sort(key=lambda item: item[0].index)
        capped = sum(r['capped'] for _, r in finished)
        reasons = Counter(f"draw: {r['status']['reason']}" for _, r in finished if r['status']['state'] == 'draw')
        counters = dict(
            admitted_policy_positions=sum(bool(r['policy']) for r in rows), admitted_rows=len(rows),
            finished_games=len(finished), completed_games=len(finished) - capped, capped_games=capped,
            carried_out_games=len(carried), pending_rows=sum(len(g.rows) for g in carried), started_new_games=0,
            resumed_games=0, new_simulations=0, generated_policy_positions=0, native_session_seconds=0.,
            collection_seconds=time.monotonic() - started, diagnostics=dict(games=len(finished), **reasons),
            external_games=dict(folder=str(self.folder), files=[r['name'] for r in chosen], newest_round=newest,
                                left_positions=positions - taken))
        return finished, carried, next_index, counters
