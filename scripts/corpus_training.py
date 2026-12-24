"""Training on a frozen corpus (scripts/build_corpus.py) for either architecture.

Rows are held compactly (one position-JSON buffer, one float32 policy column, small
arrays), because Python row dicts cost ~12 KB each and a corpus has over a million.
Encoding, digest checks and the objective follow the self-play trainer
(gpu_train.Encoder, gpu_model.grouped_loss); the only difference is that a model
whose value reads legal moves gets full encodings for its value rows too.
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
import relative_chess_native as native

from gpu_model import collate, loss, wdl_targets
from gpu_model_v2 import reads_moves
from carry_replay import source_rows
from gpu_schema import SCHEMA
from gpu_targets import has_moves_left_target, policy_target, value_target

STATE_KEYS = ('schema', 'pieces', 'relations', 'proximity', 'global')


class CompactCorpus:
    """All rows of some corpus shards. Value targets already include certified
    proofs, policy targets certified hints (gpu_targets)."""

    def __init__(self, files, mirror=None):
        positions, policies, digests, episode_ids, file_rows = [], [], [], {}, []
        values, moves_left, episodes, plies, seeds, endgame, terminal = [], [], [], [], [], [], []
        for path in files:
            file_rows.append(len(positions))
            # Rows keep positions and targets, not tensors: any tensor schema of the
            # same rules/resolver re-encodes exactly (recorded seeds; digests checked).
            for row in source_rows(path)[0]:
                positions.append(json.dumps(row['position'], separators=(',', ':')).encode())
                policies.append(torch.as_tensor(policy_target(row), dtype=torch.float32).reshape(-1))
                target = value_target(row)
                values.append(math.nan if target is None else target)
                moves_left.append(float(row['moves_left']) if has_moves_left_target(row) else math.nan)
                episodes.append(episode_ids.setdefault(row['episode_id'], len(episode_ids)))
                plies.append(row['ply'])
                seeds.append(row['resolver_seed'])
                digests.append(row.get('action_digest') or '')
                endgame.append(row.get('data_source') == 'endgame')
                terminal.append(bool(row.get('terminal', False)))
        self.position_offsets = np.cumsum([0] + [len(p) for p in positions])
        self.positions = b''.join(positions)
        self.policy_offsets = np.cumsum([0] + [len(p) for p in policies])
        self.policy = torch.cat(policies) if policies else torch.empty(0)
        self.value = np.asarray(values, np.float32)
        self.moves_left = np.asarray(moves_left, np.float32)
        self.episode = np.asarray(episodes, np.int64)
        self.ply = np.asarray(plies, np.int64)
        self.seed = np.asarray(seeds, np.int64)
        self.digest = digests
        self.endgame = np.asarray(endgame, bool)
        self.terminal = np.asarray(terminal, bool)
        self.episode_names = list(episode_ids)
        lengths = np.diff(self.policy_offsets)
        self.policy_rows = np.flatnonzero(lengths > 0)
        self.value_rows = np.flatnonzero(~np.isnan(self.value))
        # Labelled rows grouped by episode, for episode-weighted value sampling.
        order = self.value_rows[np.argsort(self.episode[self.value_rows], kind='stable')]
        starts = np.flatnonzero(np.r_[True, np.diff(self.episode[order]) != 0])
        self.value_order, self.value_starts = order, np.r_[starts, len(order)]
        self.mirror_start = np.full(len(values), -1, np.int64)
        if mirror:
            self.load_mirror(mirror, files, file_rows)

    def load_mirror(self, directory, files, file_rows):
        """Reflected copies (scripts/mirror_corpus.py): per qualifying row, the mirrored
        action digest and the permutation of its policy target."""
        from mirror_corpus import mirror_file
        digests, perms, offset = {}, [], 0
        for path, first in zip(files, file_rows):
            saved = torch.load(mirror_file(directory, path), map_location='cpu', weights_only=True)
            starts = saved['perm_offsets'][:-1].numpy() + offset
            for local, start, digest in zip(saved['rows'].tolist(), starts, saved['digests']):
                self.mirror_start[first + local] = start
                digests[first + local] = digest
            perms.append(saved['perm'])
            offset += len(saved['perm'])
        self.mirror_perm = torch.cat(perms) if perms else torch.empty(0, dtype=torch.int32)
        self.mirror_digest = digests

    def __len__(self):
        return len(self.value)

    def row(self, i, mirrored=False):
        """A row in the self-play trainer's shape (gpu_model.loss reads these keys);
        `mirrored` gives its file-reflected copy when it has one."""
        a, b = self.policy_offsets[i], self.policy_offsets[i + 1]
        value = None if math.isnan(self.value[i]) else float(self.value[i])
        moves = None if math.isnan(self.moves_left[i]) else float(self.moves_left[i])
        position, policy, digest = self.positions[self.position_offsets[i]:self.position_offsets[i + 1]], \
            self.policy[a:b], self.digest[i]
        mirrored = bool(mirrored and self.mirror_start[i] >= 0)
        if mirrored:
            from mirror_corpus import mirror_position
            position = json.dumps(mirror_position(json.loads(position)), separators=(',', ':')).encode()
            start = self.mirror_start[i]
            policy, digest = policy[self.mirror_perm[start:start + len(policy)].long()], self.mirror_digest[int(i)]
        return dict(position_json=position, policy=policy, value=value, moves_left=moves,
                    episode_id=int(self.episode[i]), ply=int(self.ply[i]), resolver_seed=int(self.seed[i]),
                    action_digest=digest, terminal=bool(self.terminal[i]),
                    data_source='endgame' if self.endgame[i] else 'normal', index=int(i), mirrored=mirrored)

    def value_sample(self, size, rng):
        """sqrt sampling (gpu_replay.ReplaySampler 'sqrt'): an episode with probability
        proportional to sqrt(its labelled rows), then one of its rows uniformly."""
        lengths = np.diff(self.value_starts)
        weights = np.sqrt(lengths)
        chosen = rng.choice(len(lengths), size=size, p=weights / weights.sum())
        offsets = (rng.random(size) * lengths[chosen]).astype(np.int64)
        return self.value_order[self.value_starts[chosen] + offsets]

    def policy_order(self, update, size, seed):
        """Rows of update `update`: consecutive slices of seeded per-epoch permutations,
        so every policy row is used once per epoch and a resume reproduces the stream."""
        n = len(self.policy_rows)
        start, out = update * size, []
        while len(out) < size:
            epoch, offset = divmod(start + len(out), n)
            permutation = np.random.default_rng([seed, epoch]).permutation(n)
            out.extend(permutation[offset:offset + size - len(out)])
        return self.policy_rows[np.asarray(out)]


def encode(rows, full, threads, lines=False):
    """Native tensors per row, each with its recorded resolver seed. A row whose
    actions are encoded must reproduce its recorded action digest."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['resolver_seed']].append(i)
    flag = b'false' if full else b'true'
    encoded = [None] * len(rows)
    for seed, indices in groups.items():
        requests = b'[' + b','.join(b'{"position":' + rows[i]['position_json'] + b',"value_only":' + flag + b'}'
                                    for i in indices) + b']'
        for i, result in zip(indices, native.encode_rows(requests.decode(), seed, threads, **(dict(lines=True) if lines else {}))):
            encoded[i] = result
    out = []
    for row, (digest, count, arrays) in zip(rows, encoded):
        # Policy rows must match exactly (gpu_train.Encoder); other rows when they recorded a digest.
        if full and (len(row['policy']) or row['action_digest']) and (
                digest != row['action_digest'] or (len(row['policy']) and count != len(row['policy']))):
            raise ValueError(f'Re-encoded actions differ from the recorded target (row {row["index"]}); '
                             'the encoder or resolver changed')
        item = {k: torch.from_numpy(v) for k, v in arrays.items()}
        item.update(schema=SCHEMA, _packed=True)
        out.append(dict(row, input=item))
    return out


def value_inputs(model, rows):
    """A value row's tensors: the full encoding when the model's value reads moves."""
    if reads_moves(model):
        return [r['input'] for r in rows]
    return [{k: v for k, v in r['input'].items() if k in STATE_KEYS} | {'actions': [], 'destinations': [],
                                                                        'from_indices': []} for r in rows]


def grouped_loss(model, rows, device, amp, value_rows, size, backward=False, value_weight=1., moves_left_weight=0.):
    """gpu_model.grouped_loss for either architecture (identical for the current one)."""
    from gpu_model import _moves_left_terms, _value_terms
    if size < 1 or value_rows is None:  # an empty value batch (no finished games yet) is allowed
        raise ValueError('Shape grouping requires separate policy/value batches')
    # Micro-batches pad to their longest row: order by what the model's cost scales with
    # (pieces, or every token for models with move tokens in the trunk).
    tokens = getattr(model, 'sorts_by_tokens', False)
    size_key = ((lambda pieces, moves: (pieces + moves, pieces)) if tokens else (lambda pieces, moves: (pieces, moves)))
    policy_rows = sorted([r for r in rows if len(r['policy'])],
                         key=lambda r: size_key(len(r['input']['pieces']), len(r['policy'])))
    if not policy_rows:
        raise ValueError('Empty policy batch')
    policy_total = None
    for i in range(0, len(policy_rows), size):
        part = policy_rows[i:i + size]
        subtotal, _ = loss(model, part, device, amp, value_rows=[], policy_only=True, return_metrics=False)
        term = subtotal * (len(part) / len(policy_rows))
        if backward:
            term.backward()
            term = term.detach()
        policy_total = term if policy_total is None else policy_total + term
    value_total = policy_total * 0
    moves_total_gpu = policy_total * 0
    ordered = sorted(value_rows, key=lambda r: size_key(len(r['input']['pieces']), len(r['input']['actions'])))
    labelled = max(1, sum(has_moves_left_target(r) for r in ordered))
    for i in range(0, len(ordered), size):
        part = ordered[i:i + size]
        if any(r['value'] is None or not -1 <= r['value'] <= 1 for r in part):
            raise ValueError('Invalid completed-game value target')
        batch = collate(value_inputs(model, part), device, getattr(model, 'token_multiple', 0))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            _, predicted, raw_value, moves = model(batch, value_only=True, return_wdl_logits=True,
                                                   return_moves_left=True)
        if 'wdl_target' in part[0]:  # distillation (apply_teacher)
            target = torch.stack([r['wdl_target'] for r in part]).to(device)
            v_terms = -(target * raw_value.log_softmax(dim=-1)).sum(dim=-1)
        else:
            target = torch.tensor([value_target(r) for r in part], device=device)
            v_terms = _value_terms(model, predicted, raw_value, target)
        v_term = v_terms.sum() / len(ordered) * value_weight
        if moves_left_weight:
            terms, _ = _moves_left_terms(moves, part, device)
            m_term = terms.sum() / labelled
            moves_total_gpu = moves_total_gpu + m_term.detach()
            v_term = v_term + moves_left_weight * m_term
        if backward:
            v_term.backward()
            v_term = v_term.detach()
        value_total = value_total + v_term
    moves_total = moves_total_gpu.item() if (moves_left_weight and ordered) else 0.
    value_only_total = value_total.detach().item() - moves_left_weight * moves_total
    return policy_total + value_total, {
        'policy': policy_total.detach().item(), 'value': value_only_total / value_weight if value_weight else 0.,
        'moves_left': moves_total, 'policy_rows': len(policy_rows), 'value_rows': len(value_rows)}


@torch.no_grad()
def apply_teacher(teacher, rows, value_rows, device, micro, policy_weight, value_weight, temperature=1.):
    """Distillation targets from a frozen teacher: each policy row's target becomes
    (1 - policy_weight) * search target + policy_weight * softmax(teacher logits / temperature),
    and each value row gets the WDL target (1 - value_weight) * outcome + value_weight * teacher WDL.
    New tensors on the sampled rows (corpus targets are views); moves-left keeps its recorded target,
    and the held-out evaluation the recorded targets. Value rows need full encodings for a teacher
    that reads moves."""
    teacher.eval()
    amp = device == 'cuda'
    tokens = getattr(teacher, 'sorts_by_tokens', False)
    order = sorted((i for i in range(len(rows)) if len(rows[i]['policy'])),
                   key=lambda i: len(rows[i]['input']['pieces']) + (len(rows[i]['policy']) if tokens else 0))
    for s in range(0, len(order) if policy_weight else 0, micro):
        part = [rows[i] for i in order[s:s + micro]]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits, _ = teacher(collate([r['input'] for r in part], device))
        probs = (logits.float() / temperature).softmax(-1).cpu()
        for j, row in enumerate(part):
            row['policy'] = (1 - policy_weight) * row['policy'].float() + policy_weight * probs[j, :len(row['policy'])]
    if not value_weight:
        return
    order = sorted(range(len(value_rows)), key=lambda i: len(value_rows[i]['input']['pieces']))
    for s in range(0, len(order), micro):
        part = [value_rows[i] for i in order[s:s + micro]]
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            _, _, logits = teacher(collate(value_inputs(teacher, part), device), value_only=True, return_wdl_logits=True)
        probs = logits.float().softmax(-1).cpu()
        outcomes = wdl_targets(torch.tensor([value_target(r) for r in part], dtype=torch.float32))
        for j, row in enumerate(part):
            row['wdl_target'] = (1 - value_weight) * outcomes[j] + value_weight * probs[j]


def heldout_rows(corpus, seed, games=512, per_game=8, source=None):
    """Fixed evaluation rows: up to `per_game` policy and value rows from each of
    `games` seeded-random episodes, optionally only ordinary ('normal') or
    curriculum ('endgame') ones. Held-out episodes are mostly short curriculum
    games, so the unfiltered default (kept for runs that used it) over-represents
    curriculum positions."""
    rng = np.random.default_rng(seed)
    episodes = np.arange(len(corpus.episode_names))
    if source is not None:
        endgame = np.zeros(len(episodes), bool)
        endgame[corpus.episode[corpus.endgame]] = True
        episodes = episodes[endgame == (source == 'endgame')]
    chosen = episodes[rng.permutation(len(episodes))[:games]]
    wanted = set(chosen.tolist())
    by_episode = defaultdict(lambda: ([], []))
    for i in corpus.policy_rows:
        if corpus.episode[i] in wanted:
            by_episode[corpus.episode[i]][0].append(i)
    for i in corpus.value_rows:
        if corpus.episode[i] in wanted:
            by_episode[corpus.episode[i]][1].append(i)
    policy, value = [], []
    for episode in chosen:
        p, v = by_episode[episode]
        policy.extend(rng.permutation(p)[:per_game].tolist() if p else [])
        value.extend(rng.permutation(v)[:per_game].tolist() if v else [])
    return policy, value


@torch.no_grad()
def evaluate(model, corpus, policy, values, device, micro=32, threads=8):
    """Per-game means of policy KL/CE to the search target and of value WDL
    cross-entropy/Brier, then the mean over games (gpu: bf16 autocast)."""
    model.eval()
    amp = device == 'cuda'
    by_game = defaultdict(lambda: defaultdict(list))
    for i in range(0, len(policy), micro):
        part = encode([corpus.row(j) for j in policy[i:i + micro]], True, threads)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            logits, _ = model(collate([r['input'] for r in part], device))
        log_probs = logits.float().log_softmax(-1).cpu()
        for j, row in enumerate(part):
            target = row['policy'].double()
            count = len(target)
            lp = log_probs[j, :count].double()
            ce = -(target * lp).sum().item()
            entropy = -(target * target.clamp_min(1e-30).log()).sum().item()
            game = by_game[row['episode_id']]
            game['policy_ce'].append(ce)
            game['policy_kl'].append(ce - entropy)
            game['policy_top1'].append(float(lp.argmax().item() == target.argmax().item()))
    for i in range(0, len(values), micro):
        part = encode([corpus.row(j) for j in values[i:i + micro]], reads_moves(model), threads)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
            _, _, logits = model(collate(value_inputs(model, part), device), value_only=True,
                                 return_wdl_logits=True)
        logits = logits.float().cpu()
        target = wdl_targets(torch.tensor([r['value'] for r in part]))
        ce = -(target * logits.log_softmax(-1)).sum(-1)
        probs = logits.softmax(-1)
        brier = (probs - target).square().sum(-1)
        for j, row in enumerate(part):
            game = by_game[row['episode_id']]
            game['wdl_ce'].append(ce[j].item())
            game['brier'].append(brier[j].item())
            game['predicted_draw'].append(probs[j, 1].item())
            game['actual_draw'].append(float(row['value'] == 0))
    means = {g: {k: sum(v) / len(v) for k, v in metrics.items()} for g, metrics in by_game.items()}
    keys = {k for game in means.values() for k in game}
    result = {k: sum(g[k] for g in means.values() if k in g) / sum(k in g for g in means.values()) for k in keys}
    if not all(math.isfinite(v) for v in result.values()):
        raise RuntimeError('Nonfinite held-out metric')
    return dict(metrics=result, by_game={str(corpus.episode_names[g]): m for g, m in means.items()},
                policy_rows=len(policy), value_rows=len(values), games=len(means))


def corpus_files(corpus, split):
    return sorted(str(p) for p in (Path(corpus) / split).glob('*.rows.pt'))
