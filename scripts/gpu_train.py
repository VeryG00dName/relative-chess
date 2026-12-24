#!/usr/bin/env python3
"""Self-play RL: continuous carry-over collection, relational transformer, CUDA.

Each round collects games with the EMA (actor) weights until a target number of
policy positions from FINISHED games is admitted (scripts/gpu_stream.py), then
trains on a FIFO replay window and saves one atomic checkpoint. Games still in
progress are saved with that checkpoint and resume first next round, so every
game reaches its real result (or a distant safety cap). The checkpoint write is
the commit point: outputs of a round without its checkpoint are moved to
`orphans/` on restart and the round is played again from the last checkpoint.

Replay rows store exact positions and targets, not tensors (~850 grouped
moves per random-play position made stored tensors ~225 KB/row). Training
re-encodes each sampled position natively on a background thread while the
GPU trains on the previous batch, and checks the action digest so every policy
target pairs with exactly the action set it was recorded against.

Ordinary replay uses observed WDL outcomes and search-improved policies. An
optional independently verified endgame curriculum stores proof-backed hints
separately, preserving the observed outcomes and original search targets.
External opponent data never enters training.
"""
import argparse
from array import array
from collections import deque, Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import statistics
import time

# Direct controller launches must honor the same pre-CUDA stop gate as the
# optional overnight router. An already-running round has passed this point.
if __name__ == '__main__':
    from overnight_python import stop_before_training
    if stop_before_training([__file__, *sys.argv[1:]]):
        raise SystemExit(0)

import torch
import relative_chess_native as native

from gpu_model import EMA, Evaluator, ModelConfig, RelativeTransformer, configure, initial_weights, loss
from gpu_model_v2 import ARCHITECTURE as MOVES_ARCHITECTURE, load_any, reads_moves
from gpu_native import NativeRules
from gpu_replay import ReplaySampler, value_sample_exposure
from gpu_replay_store import load_rows, save_rows, retained_files, compact_policy_views
from file_cache import release_file_cache, sha256 as file_sha256
from replay_mirror import reflect
from gpu_rules import RULES_VERSION, require_engine_version
from gpu_schema import RESOLVER_VERSION, SCHEMA
from gpu_stream import Game, collect
from gpu_training_options import learning_rate, make_optimizer, parse_schedule, scheduled, update_budget, visits_for_round
from provenance import provenance
from study import Engine, binary_path, write

ROUND_OUTPUTS = ('model-{:04}.pt', 'selfplay-{:04}.rows.pt', 'selfplay-{:04}.rows.pt.json',
                 'inflight-{:04}.rows.pt', 'inflight-{:04}.rows.pt.json', 'inflight-{:04}.json',
                 'games-{:04}.json', 'optimizer-{:04}.json', 'solver-proofs-{:04}.json', 'teacher-{:04}.pt',
                 'memory-{:04}.json', 'archive-starts-{:04}.json', 'alternatives-{:04}.json')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--minimum-free-gib', type=float, default=0.,
                   help='Disk reserve checked between rounds in a persistent worker (0: controller only)')
    p.add_argument('--starts', required=True, help='JSON array of start positions (games cycle through it)')
    p.add_argument('--rounds', type=int, default=1)
    p.add_argument('--resume', help='Checkpoint of this run (model, EMA, optimizer, RNG, in-flight games)')
    p.add_argument('--init-training-state', help='Fresh output: preserve this checkpoint\'s online model, EMA, optimizer '
                   'and update counters, with fresh replay/games and local round numbers. Ignored on --resume')
    p.add_argument('--init-teacher-state', action='store_true',
                   help='Also carry the teacher record and complete teacher state from --init-training-state')
    p.add_argument('--binary', default=binary_path())
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--policy-cells', type=int, default=0,
                   help='Native policy-group cell budget for self-play (0: eval_native.POLICY_CELLS, 2^20). Smaller '
                        'budgets split a wave into groups of similar move counts (less padding, more launches)')
    p.add_argument('--teacher-compile', action='store_true',
                   help='torch.compile the in-loop teacher (training step and labelling; dynamic shapes)')
    p.add_argument('--teacher-compile-scope', choices=('model', 'blocks'), default='model',
                   help='Compile the full teacher or share compiled transformer blocks across layers and calls')
    p.add_argument('--teacher-label-micro-batch-size', type=int, default=0,
                   help='Teacher labelling micro-batch (0: --teacher-micro-batch-size); labelling keeps no gradients')
    p.add_argument('--teacher-token-multiple', type=int, default=0,
                   help='Pad teacher batches with masked moves so the token count is a multiple of this (0: off)')
    p.add_argument('--training-expandable-segments', action='store_true',
                   help='Use expandable segments during training, then switch back before self-play; '
                        'retain actor graphs and compiled models across rounds')
    p.add_argument('--memory-diagnostics', action='store_true',
                   help='Record per-phase host, CUDA, graph-cache and native allocation accounting')
    p.add_argument('--persistent-native-workers', action='store_true',
                   help='Keep native search and replay-encoding worker pools across phases and rounds')
    p.add_argument('--cuda-memory-gib', type=float, default=0.,
                   help='Cap the CUDA caching allocator (0: none). On WSL the driver lets the cache grow past the '
                        'card into shared system memory instead of failing; under a cap it releases cached blocks '
                        'and retries first')
    p.add_argument('--no-amp', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--model-config', default='{}', help='JSON ModelConfig overrides (new runs only)')
    p.add_argument('--init-weights', help='New runs: start from this checkpoint\'s weights (warm start) with a fresh '
                   'optimizer, EMA, replay and RNG; --model-config overrides its config. Ignored on --resume')
    p.add_argument('--init-from', choices=('ema', 'online'), default='ema', help='Which weights --init-weights takes')
    # collection
    p.add_argument('--round-positions', type=int, default=30000,
                   help='Round ends once this many policy positions from finished games are admitted')
    p.add_argument('--teacher-keep-every', type=int, default=0,
                   help='Keep the complete teacher state of every Nth round and the last one only (0: of every round)')
    p.add_argument('--external-games', default='',
                   help='Train on finished games that arrive in this folder instead of playing (external_games.py)')
    p.add_argument('--external-maximum-positions', type=int, default=0,
                   help='A round takes waiting external games up to this many positions (0: the round target)')
    p.add_argument('--slots', type=int, default=256, help='Live game slots, summed over lanes')
    p.add_argument('--lanes', type=int, choices=range(1, 9), default=4)
    p.add_argument('--simulations', type=int, default=256, help='Root visits per move (total, incl. retained)')
    p.add_argument('--simulations-schedule', default='', help="'11:512,21:800': visits from those rounds on")
    p.add_argument('--max-plies', type=int, default=1000, help='Safety cap per game (over all rounds)')
    p.add_argument('--noise', type=float, default=.25)
    p.add_argument('--noise-alpha-scale', type=float, default=10.83)
    p.add_argument('--temperature-start', type=float, default=1.)
    p.add_argument('--temperature-end', type=float, default=.3)
    p.add_argument('--temperature-plies', type=int, default=30)
    p.add_argument('--temperature-final', type=float, default=.3,
                   help='Temperature after --temperature-plies (0 = argmax); a floor breaks repetition shuffles')
    p.add_argument('--temperature-visit-offset', type=float, default=1.)
    p.add_argument('--inference-batch-size', type=int, default=128)
    p.add_argument('--search-threads', type=int, choices=range(1, 17), default=4, help='Native search workers per lane')
    p.add_argument('--private-pools', action=argparse.BooleanOptionalAction, default=True,
                   help='One native worker pool per lane; --no-private-pools shares one pool across lanes')
    p.add_argument('--inference-runtime', choices=('eager', 'cuda-graph'), default='cuda-graph')
    p.add_argument('--compile-trunk', action=argparse.BooleanOptionalAction, default=True)
    # Self-play inference speed options (CUDA graphs only).
    p.add_argument('--inference-pinned-mib', type=int, default=0,
                   help='Stage each wave\'s uploads in a page-locked arena of this size (0: pageable uploads)')
    p.add_argument('--policy-graphs', action=argparse.BooleanOptionalAction, default=False,
                   help='Replay the policy head from CUDA graphs of padded shape buckets')
    p.add_argument('--pipelined-inference', action=argparse.BooleanOptionalAction, default=False,
                   help='Hold the inference lock only while enqueueing a wave (needs the two options above)')
    p.add_argument('--prestage-uploads', action='store_true',
                   help='Pipelined only: each lane copies its wave into its own pinned arena before taking the lock')
    p.add_argument('--mate-preflight', action=argparse.BooleanOptionalAction, default=True)
    # training
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--value-batch-size', type=int, default=1024)
    p.add_argument('--value-sampling', choices=('episode','sqrt','row'), default='episode',
                   help='Value episode weights: uniform, sqrt(retained length), or retained length')
    p.add_argument('--micro-batch-size', type=int, default=128)
    p.add_argument('--replay-size', type=int, default=131072)
    p.add_argument('--defer-replay', action='store_true',
                   help='Keep replay on disk during self-play; reload the identical FIFO window for training')
    p.add_argument('--target-replay-ratio', type=float, default=4.,
                   help='Updates per round = admitted policy positions x ratio / batch size '
                        '(4: each new policy row is used about 4 times over its replay lifetime)')
    p.add_argument('--policy-sampling', choices=('fresh-first', 'uniform'), default='fresh-first',
                   help='fresh-first: every row admitted this round is in one of its batches, the rest '
                        'uniform older replay; uniform: independent uniform batches (earlier sampler)')
    p.add_argument('--minimum-updates', type=int, default=1)
    p.add_argument('--maximum-updates', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--lr-min', type=float, default=5e-5)
    p.add_argument('--lr-warmup', type=int, default=100)
    p.add_argument('--lr-decay-updates', type=int, default=0, help='Cosine decay length; 0 keeps lr after warmup')
    p.add_argument('--ema-decay', type=float, default=.99)
    p.add_argument('--ema-warmup', action=argparse.BooleanOptionalAction, default=True,
                   help='Ramp EMA decay at startup; disable for a trained-weight continuation requiring the full horizon immediately')
    p.add_argument('--value-loss-weight', type=float, default=1.)
    p.add_argument('--moves-left-weight', type=float, default=.5, help='Weight of the moves-left (plies to end) loss')
    p.add_argument('--moves-left-slope', type=float, default=.002,
                   help='Search bonus per ply of difference toward shorter wins / longer losses (0 disables)')
    p.add_argument('--moves-left-max', type=float, default=.05, help='Bound of the moves-left search bonus')
    p.add_argument('--moves-left-threshold', type=float, default=.75, help='|value| above which it applies')
    p.add_argument('--value-replay-ratio', type=float, default=0.,
                   help='Value rows drawn per round = newly admitted value-labelled rows x ratio, spread over '
                        'the round\'s updates (0: --value-batch-size rows per update). Policy reuse and value '
                        'reuse are separate: at policy ratio 4 a shared batch memorised game outcomes.')
    p.add_argument('--fast-visits', type=int, default=0,
                   help='Playout cap randomisation: visits of a fast search (0 disables: every move is full)')
    p.add_argument('--fast-visits-schedule', default='', help="Like --simulations-schedule, for --fast-visits ('6:128')")
    p.add_argument('--round-positions-schedule', default='',
                   help="Like --simulations-schedule, for --round-positions ('6:8192'): small early rounds")
    p.add_argument('--max-plies-schedule', default='',
                   help="Like --simulations-schedule, for --max-plies ('6:1000'); the cap may only rise")
    p.add_argument('--temperature-value-cutoff', type=float, default=0.,
                   help='Lc0-style: when sampling a move, skip children whose search Q is more than this below '
                        'the most-visited child (0 disables); the policy target is unchanged')
    p.add_argument('--cpuct', type=float, default=1.5, help='Self-play PUCT exploration constant')
    p.add_argument('--search', choices=('puct', 'gumbel'), default='puct',
                   help='Self-play search: PUCT with Dirichlet noise and visit-count targets, or Gumbel '
                        '(Sequential Halving at the root, improved-policy targets)')
    p.add_argument('--gumbel-considered', type=int, default=16, help='Gumbel: root moves sampled per search')
    p.add_argument('--gumbel-base-considered', type=int, default=16)
    p.add_argument('--gumbel-piece-extra', type=int, choices=(0,1,2), default=0,
                   help='Preserve base top moves, add moves per missing piece up to --gumbel-considered')
    p.add_argument('--endgame-curriculum', help='Verified curriculum directory; new experiment output only')
    p.add_argument('--endgame-fraction', type=float, default=.1, help='Endgame share of fresh positions and sampled policy/value rows')
    p.add_argument('--endgame-value-fraction', type=float,
                   help='Endgame share of sampled value rows only (default: --endgame-fraction)')
    p.add_argument('--endgame-value-family-balanced',action='store_true',
                   help='Within the unchanged curriculum value share, sample material families uniformly')
    p.add_argument('--init-replay', help='Fresh output: start the replay window from this carried shard '
                   '(scripts/carry_replay.py) instead of an empty buffer. Ignored on --resume')
    p.add_argument('--endgame-slots', type=int, default=32)
    p.add_argument('--endgame-policy-weight', type=float, default=.25)
    p.add_argument('--endgame-hints', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--endgame-unproved-values', choices=('observed', 'withheld'), default='observed',
                   help='withheld: curriculum positions without a certified result get no value label '
                        '(their observed outcome is kept in the row as evidence)')
    p.add_argument('--endgame-certified-pool', action=argparse.BooleanOptionalAction, default=False,
                   help='Add every certified proof position as a value-only row to the curriculum value source')
    p.add_argument('--endgame-solve-plies', type=int, default=0,
                   help='After collection, try to prove uncertified curriculum positions up to this ply (0: off)')
    p.add_argument('--endgame-solve-workers', type=int, default=4)
    p.add_argument('--endgame-solve-ms', type=int, default=1000)
    p.add_argument('--endgame-solve-nodes', type=int, default=300000)
    p.add_argument('--endgame-solve-depth', type=int, default=21)
    p.add_argument('--endgame-verifier', help='Frozen certificate verifier binary (required by --endgame-solve-plies)')
    p.add_argument('--endgame-solve-ordinary', action='store_true',
                   help='Also mine eligible ordinary own self-play positions; their recorded/teacher targets remain unchanged')
    p.add_argument('--endgame-solve-all-plies', action='store_true', help='Mine eligible curriculum positions at all plies')
    p.add_argument('--endgame-solve-max-positions', type=int, default=192)
    p.add_argument('--endgame-solve-widening', type=int, default=0, help='Opt-in progressive attacking expansion width')
    p.add_argument('--endgame-start-pool-size', type=int, default=0, help='Opt-in rotating, balanced proved start pool (0: original fixed starts)')
    p.add_argument('--endgame-start-refresh-fraction', type=float, default=.5)
    p.add_argument('--gumbel-c-visit', type=float, default=50., help='Gumbel: sigma(q) = (c_visit + max N) c_scale q')
    p.add_argument('--gumbel-c-scale', type=float, default=1.)
    p.add_argument('--gumbel-leaves', type=int, default=8, help='Gumbel: descents per game per inference wave')
    p.add_argument('--gumbel-target-scale', type=float, default=1.,
                   help='Gumbel: sigma(q) multiplier for the policy target only (1: as searched; smaller is softer)')
    p.add_argument('--full-probability', type=float, default=1.,
                   help='Chance a move gets a full search (--simulations visits, noise, a policy target)')
    p.add_argument('--root-policy-temperature', type=float, default=1.,
                   help='Root prior temperature of full searches (above 1 spreads visits)')
    p.add_argument('--draw-score', type=float, default=0.,
                   help='Self-play search utility of a draw for the side choosing (negative: both sides avoid draws)')
    p.add_argument('--twofold-draw', action=argparse.BooleanOptionalAction, default=False,
                   help='Self-play search scores a repetition inside the tree as a draw (Lc0)')
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--exclude-norm-bias-decay', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--replay-compression', type=int, choices=range(1, 10), default=1)
    p.add_argument('--encode-threads', type=int, choices=range(1, 17), default=8,
                   help='Native workers re-encoding training batches')
    p.add_argument('--endgame-collection', choices=('serial', 'concurrent'), default='serial',
                   help='Curriculum games after the ordinary quota with --endgame-slots (serial), or in '
                        '--endgame-slots extra slots alongside the ordinary games, sharing their batches (concurrent)')
    p.add_argument('--mirror-probability', type=float, default=0.,
                   help='Replace each drawn replay row that has an exact file reflection by it with this '
                        'probability (replay_mirror.py; seeded by round and update)')
    p.add_argument('--mirror-workers', type=int, default=8,
                   help='Processes computing a replay shard\'s reflections once, when it is admitted or loaded')
    p.add_argument('--teacher', help='Teacher in the loop (teacher_loop.py): a checkpoint of any architecture whose EMA '
                   'weights start a teacher that trains on every batch, then labels it for the student')
    p.add_argument('--teacher-policy-weight', type=float, default=0.,
                   help='Share of the teacher\'s policy in each policy target (the rest is the recorded target)')
    p.add_argument('--teacher-value-weight', type=float, default=0.,
                   help='Share of the teacher\'s WDL and moves-left in each value row\'s targets (the rest is recorded)')
    p.add_argument('--record-root-moves', action='store_true',
                   help='Self-play rows also keep every visited root move\'s visits, searched value and draw '
                        'probability and the move played (for search values in the value target)')
    p.add_argument('--teacher-value-search-weight', type=float, default=0.,
                   help='Share of the best root move\'s searched WDL in the value target the teacher trains on; the '
                        'rest is the game outcome (gpu_targets.blended_wdl; curriculum certificates and rows '
                        'without recorded root moves keep their outcome). The student\'s targets are unchanged')
    p.add_argument('--teacher-value-search-min-visits', type=int, default=16,
                   help='Visits the best root move needs for its searched value to enter the blend')
    p.add_argument('--teacher-lr', type=float, default=0.,
                   help='Teacher AdamW rate, constant after --teacher-lr-warmup (0: a frozen teacher)')
    p.add_argument('--teacher-lr-warmup', type=int, default=50)
    p.add_argument('--teacher-micro-batch-size', type=int, default=8)
    p.add_argument('--archive-start-fraction', type=float, default=0.,
                   help='Share of newly started ordinary games taken from archived self-play branches (0: off)')
    p.add_argument('--archive-coverage-fraction', type=float, default=.2,
                   help='Coverage share of the archived-starts shortlist and branch queue')
    p.add_argument('--archive-shortlist-size', type=int, default=128)
    p.add_argument('--archive-search-simulations', type=int, default=0,
                   help='Stage-2 search visits per shortlisted root (0: current round --simulations)')
    p.add_argument('--archive-max-utility-gap', type=float, default=.15)
    p.add_argument('--archive-min-policy', type=float, default=.05)
    p.add_argument('--archive-min-visits', type=int, default=4)
    p.add_argument('--archive-max-per-lineage', type=int, default=4)
    p.add_argument('--archive-max-depth', type=int, default=2)
    p.add_argument('--archive-window-rounds', type=int, default=12)
    p.add_argument('--archive-min-ply', type=int, default=4)
    p.add_argument('--archive-sparse-log', action='store_true',
                   help='Write compact top-k alternative stats for full-search ordinary roots to alternatives-NNNN.json')
    args = p.parse_args()
    if args.init_teacher_state and (not args.init_training_state or not args.teacher):
        p.error('--init-teacher-state needs --init-training-state and --teacher')
    if args.persistent_native_workers and not hasattr(native, 'WorkerPool'):
        p.error('Native extension lacks persistent worker pools; use the tested isolated wheel')
    if not args.teacher and (args.teacher_policy_weight or args.teacher_value_weight or args.teacher_lr
                             or args.teacher_value_search_weight):
        p.error('Teacher weights and rate need --teacher')
    if not 0 <= args.teacher_value_search_weight <= 1 or args.teacher_value_search_min_visits < 1:
        p.error('Invalid search share of the teacher\'s value target')
    if not (0 <= args.teacher_policy_weight <= 1 and 0 <= args.teacher_value_weight <= 1 and args.teacher_lr >= 0
            and args.teacher_lr_warmup >= 0 and args.teacher_micro_batch_size >= 1):
        p.error('Invalid teacher weights, rate or micro-batch')
    if args.cuda_memory_gib < 0 or (args.cuda_memory_gib and args.device != 'cuda'):
        p.error('--cuda-memory-gib must be non-negative and needs --device cuda')
    if args.init_training_state and args.init_weights:
        p.error('Choose --init-training-state or --init-weights')
    parse_schedule(args.simulations_schedule)
    for schedule in (args.fast_visits_schedule, args.round_positions_schedule, args.max_plies_schedule):
        parse_schedule(schedule)
    caps = [args.max_plies] + [v for _, v in parse_schedule(args.max_plies_schedule)]
    if caps != sorted(caps):
        p.error('--max-plies-schedule may only raise the cap (carried-over games must stay within it)')
    if not (0 <= args.minimum_free_gib < float('inf')
            and args.rounds >= 1 and args.round_positions >= 1 and args.slots >= args.lanes >= 1
            and args.slots <= 256 * args.lanes and args.simulations >= 2 and args.max_plies >= 1
            and 0 <= args.noise <= 1 and args.noise_alpha_scale >= 0 and args.temperature_plies >= 0
            and args.temperature_start >= 0 and args.temperature_end >= 0 and args.temperature_final >= 0
            and args.temperature_visit_offset >= 0
            and 1 <= args.inference_batch_size <= 256 and args.batch_size >= 1 and args.value_batch_size >= 1
            and args.micro_batch_size >= 1 and args.replay_size >= args.batch_size
            and 0 <= args.mirror_probability <= 1 and args.mirror_workers >= 1
            and 1 <= args.minimum_updates <= args.maximum_updates and args.target_replay_ratio > 0
            and args.lr > 0 and 0 <= args.lr_min <= args.lr and args.lr_warmup >= 0 and args.lr_decay_updates >= 0
            and 0 <= args.ema_decay < 1 and args.value_loss_weight >= 0 and args.clip > 0
            and args.moves_left_weight >= 0 and args.moves_left_slope >= 0 and args.moves_left_max >= 0
            and args.moves_left_threshold >= 0 and args.value_replay_ratio >= 0 and args.fast_visits >= 0
            and 0 < args.full_probability <= 1 and args.root_policy_temperature > 0 and -1 <= args.draw_score <= 1
            and args.temperature_value_cutoff >= 0 and args.cpuct > 0):
        p.error('Invalid run limits')
    if args.external_games and (args.endgame_curriculum or args.archive_start_fraction or args.fast_visits):
        p.error('External games are ordinary full-search games: no curriculum, archived starts or fast searches')
    if args.external_games and max(args.round_positions, args.external_maximum_positions) > .8 * args.replay_size:
        p.error('A round of external games must fit the replay window with room to spare (at most 80% of --replay-size)')
    if args.inference_runtime == 'cuda-graph' and args.device != 'cuda':
        p.error('CUDA graph inference requires CUDA')
    if (args.policy_graphs or args.inference_pinned_mib) and args.inference_runtime != 'cuda-graph':
        p.error('Pinned uploads and policy graphs need the CUDA-graph runtime')
    if args.inference_pinned_mib < 0 or (args.pipelined_inference and not (args.policy_graphs and args.inference_pinned_mib)):
        p.error('Pipelined inference needs --policy-graphs and a positive --inference-pinned-mib')
    if args.gumbel_piece_extra and not 1 <= args.gumbel_base_considered <= args.gumbel_considered <= 256:
        p.error('Piece coverage needs base <= maximum considered <=256')
    if args.endgame_curriculum and not (0 < args.endgame_fraction < .5 and args.endgame_slots > 0
                                       and 0 <= args.endgame_policy_weight <= 1):
        p.error('Invalid endgame curriculum share/slots/policy weight')
    if (args.endgame_unproved_values != 'observed' or args.endgame_certified_pool or args.endgame_solve_plies) \
            and not args.endgame_curriculum:
        p.error('Curriculum value options need --endgame-curriculum')
    if args.endgame_value_family_balanced and not args.endgame_curriculum:p.error('Family value balance needs a curriculum')
    if args.endgame_value_fraction is not None and not (args.endgame_curriculum and 0 < args.endgame_value_fraction < .5):
        p.error('--endgame-value-fraction needs --endgame-curriculum and a share in (0, 0.5)')
    if args.endgame_solve_plies and not (args.endgame_verifier and 1 <= args.endgame_solve_workers <= 16
                                         and min(args.endgame_solve_ms, args.endgame_solve_nodes,
                                                 args.endgame_solve_depth) >= 1):
        p.error('Curriculum solving needs --endgame-verifier and positive solver limits')
    if (args.endgame_solve_ordinary or args.endgame_solve_all_plies or args.endgame_solve_widening) and not args.endgame_solve_plies:
        p.error('Expanded discovery needs enabled curriculum solving')
    if (args.endgame_start_pool_size and not args.endgame_curriculum) or args.endgame_start_pool_size < 0 \
            or not 0 <= args.endgame_start_refresh_fraction <= 1 or args.endgame_solve_max_positions < 1 \
            or not 0 <= args.endgame_solve_widening <= 4096:
        p.error('Invalid rotating start/discovery budget')
    if not (0 <= args.archive_start_fraction < .8 and 0 <= args.archive_coverage_fraction <= 1
            and args.archive_shortlist_size >= 1 and args.archive_search_simulations >= 0
            and args.archive_max_utility_gap >= 0 and 0 <= args.archive_min_policy <= 1
            and args.archive_min_visits >= 1 and args.archive_max_per_lineage >= 1
            and args.archive_max_depth >= 1 and args.archive_window_rounds >= 1
            and args.archive_min_ply >= 0):
        p.error('Invalid archived self-play start limits')
    return args


def load_replay(files, capacity, annotate=None):
    """Newest files first until the FIFO window is full; oldest rows first in the result.
    `annotate(path, rows)` sees each file's retained rows (its last ones)."""
    retained, used = deque(maxlen=capacity), []
    for path in reversed(files):
        rows = load_rows(path, tail=capacity-len(retained))
        chunk = rows[-(capacity - len(retained)):] if capacity > len(retained) else []
        if chunk and annotate:
            annotate(path, chunk)
        if chunk:
            used.append(path)
            retained.extendleft(reversed(chunk))
        if len(retained) == capacity:
            break
    return retained, list(reversed(used))


def release_host_memory():
    """Drop finished lane cycles and return unused glibc arenas between phases.

    This changes residency only; all live game/RNG/model objects stay owned.
    Other allocators still benefit from collecting unreachable Python cycles.
    """
    gc.collect()
    import ctypes
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
    if trim is not None:
        trim.argtypes = [ctypes.c_size_t]
        trim.restype = ctypes.c_int
        trim(0)


def training_allocator(args, training):
    """Use demand-mapped segments for variable training shapes. CUDA graph
    capture keeps the normal allocator; existing graphs and their parameter
    addresses remain live across both phases."""
    if args.training_expandable_segments and args.device == 'cuda':
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.memory._set_allocator_settings(f'expandable_segments:{training}')


class Encoder:
    """Re-encode replay positions to tensors (native, parallel, GIL released)."""

    def __init__(self, seed, threads, retain_workers=False, lines=False):
        self.seed, self.threads = seed, threads
        self.options = dict(lines=True) if lines else {}  # line policy head inputs
        self.worker_pool = native.WorkerPool(threads) if retain_workers else None
        self.seconds = 0.

    def __call__(self, rows, value_only):
        start = time.perf_counter()
        # Carried replay rows keep the resolver seed of the run that recorded them:
        # its grouped-action representatives are what their policy targets index.
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault(row.get('resolver_seed', self.seed), []).append(i)
        encoded = [None] * len(rows)
        for seed, indices in groups.items():
            requests = json.dumps([{'position': rows[i]['position'], 'value_only': value_only} for i in indices],
                                  separators=(',', ':'))
            for i, result in zip(indices, native.encode_rows(requests, seed, self.threads, **self.options)):
                encoded[i] = result
        out = []
        for row, (digest, count, arrays) in zip(rows, encoded):
            # Policy rows must reproduce their recorded actions exactly; a value row
            # encoded with its moves (a model that reads them) when it recorded a digest.
            if not value_only and (len(row['policy']) or row.get('action_digest')) and (
                    digest != row.get('action_digest') or (len(row['policy']) and count != len(row['policy']))):
                raise ValueError(f'Re-encoded actions differ from the recorded target (game {row["game"]} '
                                 f'ply {row["ply"]}); the encoder or resolver changed')
            item = {k: torch.from_numpy(v) for k, v in arrays.items()}
            item.update(schema=SCHEMA, _packed=True)
            out.append(dict(row, input=item))
        self.seconds += time.perf_counter() - start
        return out


def mean_of(rows, key):
    """Mean of a search diagnostic over policy rows that recorded it (None if none)."""
    values = [r['search'][key] for r in rows if r['policy'] and (r.get('search') or {}).get(key) is not None]
    return statistics.mean(values) if values else None


def backfill_moves_left(rows, out):
    """Rows admitted before the moves-left head lack its target; every game
    record knows its final ply count, so finished games get exact targets."""
    missing = [r for r in rows if 'moves_left' not in r]
    if not missing:
        return 0
    finished = {}
    for path in out.glob('games-*.json'):
        for g in json.loads(path.read_text())['games']:
            if not g['capped']:
                finished[g['game']] = g['plies']
    for r in missing:
        plies = finished.get(r['game'])
        r['moves_left'] = None if plies is None or r['value'] is None else plies - r['ply']
    return len(missing)


def sha256(path):
    return file_sha256(path, release_cache=True)


def save_inflight(out, iteration, games, episode_prefix):
    rows = []
    for g in games:
        for row in g.rows:
            row['episode_id'] = f'{episode_prefix}#game-{g.index}'
            rows.append(row)
    replay = out / f'inflight-{iteration:04}.rows.pt'
    save_rows(replay, rows)
    state = out / f'inflight-{iteration:04}.json'
    temporary = state.with_name(state.name + '.tmp')
    write(temporary, dict(games=[g.state() for g in games], replay=str(replay), replay_sha256=sha256(replay)))
    temporary.replace(state)
    return dict(state=str(state), state_sha256=sha256(state))


def load_inflight(record):
    state_path = Path(record['state'])
    if sha256(state_path) != record['state_sha256']:
        raise ValueError('In-flight game state changed since its checkpoint')
    state = json.loads(state_path.read_text())
    if sha256(state['replay']) != state['replay_sha256']:
        raise ValueError('In-flight rows changed since their checkpoint')
    by_game = {}
    for row in load_rows(state['replay']):
        row.pop('episode_id', None)
        row['policy'] = array('f', row['policy'].numpy().tobytes())
        by_game.setdefault(row['game'], []).append(row)
    return [Game.restore(s, by_game.get(s['index'], [])) for s in state['games']]


def write_atomic(path, value):
    """Replace a JSON file in one rename, so readers never see a partial write."""
    temporary = path.with_name(path.name + '.tmp')
    write(temporary, value)
    temporary.replace(path)


def reconcile_report(out, report):
    """Append committed rounds missing from `report` from the records their
    checkpoints carry (a crash between the commit and the report write)."""
    known = {r['iteration'] for r in report['rounds']}
    added = 0
    for path in sorted(out.glob('model-[0-9][0-9][0-9][0-9].pt')):
        iteration = int(path.stem.split('-')[1])
        if iteration == 0 or iteration in known:
            continue
        record = torch.load(path, map_location='cpu', weights_only=True, mmap=True).get('round_record')
        if record is None:
            raise ValueError(f'{path.name} is committed but carries no round record; recover it by hand')
        report['rounds'].append(record)
        added += 1
    report['rounds'].sort(key=lambda r: r['iteration'])
    return added


def move_orphans(out, iteration):
    """Outputs of an uncommitted round (no checkpoint) are preserved, not reused."""
    if (out / f'model-{iteration:04}.pt').exists():
        raise FileExistsError(f'Round {iteration} is already committed; resume from its checkpoint')
    found = [out / name.format(iteration) for name in ROUND_OUTPUTS if (out / name.format(iteration)).exists()]
    if found:
        attempt = 1
        while (out / 'orphans' / f'round-{iteration:04}-attempt-{attempt}').exists():
            attempt += 1
        target = out / 'orphans' / f'round-{iteration:04}-attempt-{attempt}'
        target.mkdir(parents=True)
        for path in found:
            shutil.move(str(path), target / path.name)
        return str(target)
    return None


def main():
    if sys.argv[1:2] == ['--reconcile-only']:
        # Controller recovery: restore report entries of committed rounds, nothing else.
        out = Path(sys.argv[2]).resolve()
        path = out / 'report.json'
        report = json.loads(path.read_text()) if path.exists() else dict(rounds=[], reconstructed_from_checkpoints=True)
        added = reconcile_report(out, report)
        if added:
            write_atomic(path, report)
        print(json.dumps(dict(phase='reconcile', added_rounds=added)))
        return
    args = parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'STOP').exists():
        raise SystemExit('This run has a STOP marker; preserve it and use a new output or remove it deliberately')
    if (out / 'report.json').exists() and not args.resume:
        raise SystemExit('Output already has a run; use --resume with its latest checkpoint')
    configure(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA is unavailable; no silent CPU fallback')
    if args.policy_cells:
        import eval_native
        eval_native.POLICY_CELLS = args.policy_cells
    if args.cuda_memory_gib:
        # Arm B's smoke test (Oct 31): the 40M teacher's steps allocate 6.5 GiB but fragment the
        # uncapped cache to 20.8 GiB, which spilled ~7 GiB into shared memory.
        total = torch.cuda.get_device_properties(0).total_memory
        if args.cuda_memory_gib * 2 ** 30 > total:
            raise SystemExit('--cuda-memory-gib exceeds the device')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_gib * 2 ** 30 / total)
    amp = args.device == 'cuda' and not args.no_amp
    rng, value_rng = random.Random(args.seed), random.Random(args.seed + 170033)
    forking = bool(args.init_training_state and not args.resume)
    if args.resume:
        model, saved = load_any(args.resume, args.device, weights='online')
        if saved.get('schema') != SCHEMA:
            raise SystemExit('Input schema changed; use --init-weights in a fresh output with fresh replay and games')
        if saved.get('rules_version') != RULES_VERSION:
            raise SystemExit('Checkpoint rules differ from current rules; use --init-weights in a fresh output '
                             'with fresh replay and carried-game state, rather than --resume')
        init = None  # a resumed run's report already records how it started
        if Path(args.resume).resolve().parent != out:
            raise SystemExit('Resume a run from its own output directory (carry-over files live there)')
        if saved.get('run_configuration',{}).get('value_sampling','episode') != args.value_sampling:
            raise SystemExit('Value sampler changed; start a fresh experiment output')
        ema = EMA(model, args.ema_decay, saved['ema'])
        iteration, updates_done = saved['iteration'], saved['updates_done']
        rng.setstate(saved['python_rng'])
        value_rng.setstate(saved['value_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        selfplay = saved['selfplay']
        carried = load_inflight(selfplay['inflight']) if selfplay.get('inflight') else []
        next_index, replay_files = selfplay['next_game_index'], list(saved['replay_files'])
    elif forking:
        model, saved = load_any(args.init_training_state,args.device,weights='online')
        if saved.get('schema') != SCHEMA or saved.get('rules_version') != RULES_VERSION:
            raise ValueError('Training-state continuation requires unchanged rules and tensor schema')
        if saved.get('run_configuration',{}).get('value_sampling','episode') != args.value_sampling:
            raise ValueError('Training-state continuation requires unchanged value sampling')
        if any(getattr(model.config,k,None)!=v for k,v in json.loads(args.model_config).items()):
            raise ValueError('Training-state continuation cannot change model configuration')
        if saved['ema']['decay'] != args.ema_decay:
            raise ValueError('Training-state continuation requires unchanged EMA decay')
        ema = EMA(model,args.ema_decay,saved['ema'])
        iteration,updates_done,next_index = 0,saved['updates_done'],0
        carried,replay_files = [],[]
        rng.setstate(saved['python_rng']);value_rng.setstate(saved['value_rng'])
        torch.set_rng_state(saved['torch_rng'].cpu())
        if args.device == 'cuda' and saved.get('cuda_rng'):
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        init = dict(checkpoint=str(Path(args.init_training_state).resolve()),
            checkpoint_sha256=sha256(args.init_training_state),iteration=saved['iteration'],
            weights='online',actor='ema',optimizer_preserved=True,ema_preserved=True,
            updates_preserved=updates_done,fresh_replay=True,fresh_games=True)
    else:
        if args.init_weights and torch.load(args.init_weights, map_location='cpu', weights_only=True,
                                            mmap=True).get('format') == MOVES_ARCHITECTURE:
            # A move-token model (gpu_model_v2) starts from its checkpoint as it is.
            if json.loads(args.model_config):
                raise SystemExit('--model-config overrides apply to the current architecture only')
            model, source = load_any(args.init_weights, args.device, weights=args.init_from)
            init = dict(checkpoint=str(Path(args.init_weights).resolve()), sha256=sha256(args.init_weights),
                        weights=args.init_from, architecture=MOVES_ARCHITECTURE, updates=source.get('updates_done'))
            del source
        elif args.init_weights:
            model, init = initial_weights(args.init_weights, args.device, args.init_from, json.loads(args.model_config))
        else:
            model, init = RelativeTransformer(ModelConfig(**json.loads(args.model_config))).to(args.device), None
        saved, ema = None, EMA(model, args.ema_decay, warmup=args.ema_warmup)
        iteration = updates_done = next_index = 0
        carried, replay_files = [], []
    initial_replay = None
    if args.init_replay and not args.resume:  # the controller passes it on every round; a resumed run keeps its own replay
        # Carried rows were re-tagged as older than round 1 and keep their resolver
        # seed; training re-encodes and digest-checks each one like any replay row.
        record = json.loads(Path(args.init_replay + '.json').read_text())
        replay_files = [str(Path(args.init_replay).resolve())]
        initial_replay = dict(path=replay_files[0], rows=record['rows'], sha256=record['sha256'])
    optimizer = make_optimizer(model, args.lr, saved.get('optimizer') if saved else None,
                               args.exclude_norm_bias_decay)
    teacher_record = saved.get('teacher') if saved and (not forking or args.init_teacher_state) else None
    if forking and args.init_teacher_state:
        if not teacher_record:
            raise ValueError('Training-state checkpoint has no teacher to preserve')
        init['teacher_preserved'] = True
    if teacher_record and not args.teacher:
        raise SystemExit('This run has a teacher in the loop; resume it with the same --teacher')
    teacher = None
    if args.teacher:
        from teacher_loop import LoopTeacher
        teacher = LoopTeacher(args, teacher_record)
    # Checkpoint tensors have been copied to their owning model/optimizer.
    for source in (args.resume, args.init_weights, args.init_training_state, args.teacher,
                   teacher_record.get('path') if teacher_record else None):
        if source:
            release_file_cache(source)
    discovery_queue = None
    archive_manager = None
    engine = Engine(args.binary)
    try:
        rules_version = require_engine_version(engine)
        rules = NativeRules(engine, args.seed, verify_mate=args.mate_preflight)
        if reads_moves(model):
            # Its value reads legal moves: every leaf is fully encoded (NativePool), eager inference.
            from move_inference import MoveEvaluator
            actor = MoveEvaluator(ema.model, args.device, amp)
        elif args.inference_runtime == 'cuda-graph':
            from gpu_cuda_graph import GraphEvaluator
            actor = GraphEvaluator(ema.model, compile_trunk=args.compile_trunk,
                                   pinned_bytes=args.inference_pinned_mib << 20, policy_graphs=args.policy_graphs,
                                   pipelined=args.pipelined_inference, prestage=args.prestage_uploads)
        else:
            actor = Evaluator(ema.model, args.device, amp)
        starts = json.loads(Path(args.starts).read_text())
        if not starts:
            raise ValueError('No self-play starts')
        endgame_book = None
        if args.endgame_curriculum:
            from endgame_curriculum import EndgameBook
            endgame_book = EndgameBook(args.endgame_curriculum,args.seed)
        from endgame_curriculum import solver_limits_from_config, profile_from_config
        solver_limits = solver_limits_from_config(vars(args))
        expanded_discovery = args.endgame_solve_ordinary or args.endgame_solve_all_plies or args.endgame_solve_widening
        endgame_profile = profile_from_config(endgame_book,vars(args))
        if endgame_book and solver_limits and iteration:
            # Each worker starts from the bank; earlier rounds' verified proofs rejoin it.
            from endgame_curriculum import load_solver_proofs
            load_solver_proofs(endgame_book, out, iteration, args.endgame_verifier)
        if saved and not forking and saved.get('endgame_profile') != endgame_profile:
            raise ValueError('Endgame profile changed; start a fresh experiment output')
        if endgame_book and expanded_discovery:
            from curriculum_pipeline import SolverQueue
            discovery_queue=SolverQueue(out/'solver-cache',endgame_book.manifest['oracle_binary'],
                args.endgame_verifier,seed=args.seed,workers=args.endgame_solve_workers)
            discovery_queue.recover_training_cache(iteration,out/'orphans')
        if args.archive_start_fraction > 0:
            from archived_starts import ArchiveStartManager
            archive_manager = ArchiveStartManager(
                out,
                fraction=args.archive_start_fraction,
                coverage_fraction=args.archive_coverage_fraction,
                shortlist_size=args.archive_shortlist_size,
                search_simulations=args.archive_search_simulations,
                max_utility_gap=args.archive_max_utility_gap,
                min_policy=args.archive_min_policy,
                min_visits=args.archive_min_visits,
                max_per_lineage=args.archive_max_per_lineage,
                max_depth=args.archive_max_depth,
                window_rounds=args.archive_window_rounds,
                min_ply=args.archive_min_ply,
                seed=args.seed,
                sparse_log=args.archive_sparse_log,
            )
            archive_manager.recover_training_state(iteration, out / 'orphans')
        # Online/EMA/optimizer/RNG and game state now have their live owners.
        # Do not keep the checkpoint's duplicate parameter tensors for the
        # lifetime of a persistent worker.
        saved = None
        replay, backfilled = None, 0
        replay_initialized = False
        mirror_stats = {}

        def annotate(path, rows):
            # Exact reflections of qualifying rows, from the shard's sidecar in out/mirror.
            if args.mirror_probability:
                from replay_mirror import annotate_file
                mirror_stats[Path(path).name] = annotate_file(out / 'mirror', path, rows, args.seed,
                                                              args.mirror_workers)
        if not args.defer_replay:
            replay, replay_files = load_replay(replay_files, args.replay_size, annotate)
            backfilled = backfill_moves_left(replay, out)
            replay_initialized = True
        encoder = Encoder(args.seed, args.encode_threads, retain_workers=args.persistent_native_workers,
                          lines=getattr(model.config, "policy_lines", None) is not None)
        code = provenance(args.binary)
        report = (json.loads((out / 'report.json').read_text()) if (out / 'report.json').exists() else
                  dict(configuration=vars(args), model=vars(model.config), parameters=sum(p.numel() for p in model.parameters()),
                       rules_version=rules_version, tensor_schema=SCHEMA, resolver_version=RESOLVER_VERSION,
                       starts_sha256=sha256(args.starts), torch=torch.__version__,
                       device=torch.cuda.get_device_name() if args.device == 'cuda' else 'cpu', rounds=[],
                       initial_weights=init, **({'initial_replay': initial_replay} if initial_replay else {}),
                       interpretation='Self-play RL pipeline. Loss and timing are not strength measurements.'))
        if any(r['iteration'] > iteration for r in report['rounds']):
            raise ValueError('Report has rounds newer than this checkpoint')
        report.setdefault('sessions', []).append(dict(started_at_utc=datetime.now(timezone.utc).isoformat(),
                                                      replay_moves_left_backfilled=backfilled,
                                                      configuration=vars(args), provenance=code))

        def moves_left_is_ready():
            return model.moves_left is not None and (getattr(model,'moves_left_trained',False)
                                                     or ema.updates_of('moves_left.')>0)

        def checkpoint(path, inflight_record, round_record=None):
            model.save(path, ema=ema.state(), iteration=iteration, updates_done=updates_done, round_record=round_record,
                       moves_left_trained=moves_left_is_ready(),
                       optimizer=optimizer.state_dict(), python_rng=rng.getstate(), value_rng=value_rng.getstate(),
                       torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if args.device == 'cuda' else [],
                       **({'endgame_profile':endgame_profile} if endgame_profile else {}),
                       replay_files=replay_files, rules_version=rules_version, provenance=code,
                       run_configuration=vars(args), teacher=teacher_record,
                       selfplay=dict(next_game_index=next_index, inflight=inflight_record))
            release_file_cache(path, written=True)

        external = None
        if args.external_games:
            from external_games import ExternalGames
            external = ExternalGames(args.external_games, report['rounds'], args.external_maximum_positions)
        if iteration == 0 and not (out / 'model-0000.pt').exists():
            checkpoint(out / 'model-0000.pt', None)
        for worker_round in range(args.rounds):
            if (out / 'STOP').exists():
                break
            if shutil.disk_usage(out).free < args.minimum_free_gib * 2 ** 30:
                print(json.dumps(dict(phase='disk_budget_reached', iteration=iteration,
                                      minimum_free_gib=args.minimum_free_gib)), flush=True)
                break
            training_allocator(args, False)
            iteration += 1
            orphans = move_orphans(out, iteration)
            visits = visits_for_round(iteration, args.simulations, args.simulations_schedule)
            fast = scheduled(iteration, args.fast_visits, args.fast_visits_schedule) if args.fast_visits else None
            target = scheduled(iteration, args.round_positions, args.round_positions_schedule)
            cap = scheduled(iteration, args.max_plies, args.max_plies_schedule)
            round_start = time.perf_counter()
            memory_phases = []

            def memory_phase(where):
                if args.memory_diagnostics:
                    from gpu_memory import snapshot
                    data = dict(where=where, at_utc=datetime.now(timezone.utc).isoformat(),
                                replay_rows=len(replay) if replay is not None else 0,
                                carried_games=len(carried), carried_rows=sum(len(g.rows) for g in carried),
                                **({'solver_workers':discovery_queue.worker_stats()} if discovery_queue is not None else {}),
                                **snapshot(actor))
                    memory_phases.append(data)
                    write_atomic(out / f'memory-{iteration:04}.json', dict(iteration=iteration, phases=memory_phases))
                    print(json.dumps(dict(phase='memory', iteration=iteration, **data)), flush=True)

            memory_phase('selfplay_start')
            before = dict(forward=actor.forward_seconds, positions=actor.positions, calls=actor.calls)

            def progress(data):
                print(json.dumps(dict(phase='selfplay', iteration=iteration, visits=visits,
                                      moves_left_bonus=moves_left_ready,
                                      at_utc=datetime.now(timezone.utc).isoformat(), **data)), flush=True)

            # The search bonus waits until the actor's moves-left head has been
            # trained (a fresh or newly added head predicts noise).
            moves_left_ready = moves_left_is_ready()
            moves_left_bonus = (dict(slope=args.moves_left_slope, max=args.moves_left_max,
                                     threshold=args.moves_left_threshold) if moves_left_ready else None)
            collector = external.collect if external else collect
            start_pool_stats = None
            if endgame_book:
                if args.endgame_start_pool_size:
                    start_pool_stats=endgame_book.select_starts(iteration,args.endgame_start_pool_size,
                                                              args.endgame_start_refresh_fraction)
                from endgame_curriculum import collect_mixed
                def collector(starts,rules,evaluator,**kwargs):
                    stage=lambda positions,**options:collect(positions,rules,evaluator,**options)
                    return collect_mixed(stage,starts,endgame_book,
                        fraction=args.endgame_fraction,endgame_slots=args.endgame_slots,
                        concurrent=args.endgame_collection=='concurrent',**kwargs)
            if archive_manager is not None:
                gumbel_cfg = (dict(considered=args.gumbel_considered, c_visit=args.gumbel_c_visit, c_scale=args.gumbel_c_scale,
                                   **(dict(base_considered=args.gumbel_base_considered, piece_extra=args.gumbel_piece_extra)
                                      if args.gumbel_piece_extra else {}))
                              if args.search == 'gumbel' else None)
                archive_worker_pool = None
                if args.persistent_native_workers:
                    if not hasattr(actor, '_archive_worker_pool') or actor._archive_worker_pool[0] != args.search_threads:
                        actor._archive_worker_pool = (args.search_threads, native.WorkerPool(args.search_threads, private_pool=True))
                    archive_worker_pool = actor._archive_worker_pool[1]
                archive_manager.prepare_round(
                    iteration,
                    report['rounds'],
                    carried_games=carried,
                    rules=rules,
                    evaluator=actor,
                    simulations=visits,
                    max_plies=cap,
                    inference_batch_size=args.inference_batch_size,
                    search_threads=args.search_threads,
                    private_pools=args.private_pools,
                    moves_left=moves_left_bonus,
                    draw_score=args.draw_score,
                    twofold_draw=args.twofold_draw,
                    cpuct=args.cpuct,
                    gumbel=gumbel_cfg,
                    gumbel_leaves=args.gumbel_leaves,
                    gumbel_target_scale=args.gumbel_target_scale,
                    worker_pool=archive_worker_pool,
                    heldout_geometries=getattr(endgame_book, 'heldout_geometries', ()),
                    actor_updates=ema.updates,
                )
            finished, in_flight, next_index, counters = collector(
                starts, rules, actor, carried=carried, next_index=next_index,
                target_positions=target, simulations=visits, round_number=iteration,
                seed=args.seed, slots=args.slots, lanes=args.lanes, max_plies=cap, noise=args.noise,
                noise_alpha_scale=args.noise_alpha_scale, temperature_start=args.temperature_start,
                temperature_end=args.temperature_end, temperature_plies=args.temperature_plies,
                temperature_final=args.temperature_final,
                visit_offset=args.temperature_visit_offset, inference_batch_size=args.inference_batch_size,
                search_threads=args.search_threads, private_pools=args.private_pools,
                moves_left=moves_left_bonus, fast_visits=fast, value_cutoff=args.temperature_value_cutoff,
                cpuct=args.cpuct, search=args.search, gumbel_considered=args.gumbel_considered,
                gumbel_base_considered=args.gumbel_base_considered,gumbel_piece_extra=args.gumbel_piece_extra,
                gumbel_c_visit=args.gumbel_c_visit, gumbel_c_scale=args.gumbel_c_scale,
                gumbel_leaves=args.gumbel_leaves, gumbel_target_scale=args.gumbel_target_scale,
                full_probability=args.full_probability, root_policy_temperature=args.root_policy_temperature,
                draw_score=args.draw_score, twofold_draw=args.twofold_draw,
                actor_updates=ema.updates, progress=progress,
                persistent_workers=args.persistent_native_workers,
                archive_starts=archive_manager, sparse_alternatives=args.archive_sparse_log,
                record_root_moves=args.record_root_moves,
                stop=lambda: (out / 'STOP').exists())
            selfplay_seconds = time.perf_counter() - round_start
            if start_pool_stats is not None:counters['endgame_start_pool']=start_pool_stats
            sparse_alternatives_rows = counters.pop('sparse_alternatives', None)
            memory_phase('selfplay_end')
            training_allocator(args, True)
            # Persist admitted rows, game records and in-flight games (all uncommitted
            # until the checkpoint below is renamed into place). When defer_replay is
            # enabled, finish solver discovery and release its CPU heaps BEFORE
            # loading replay. Replay loading still overlaps current-round writes.
            persist_start = time.perf_counter()
            replay_future = None
            replay_pool = None
            try:
                admitted = []
                for g, record in finished:
                    if g.data_source:record['data_source']=g.data_source
                    for row in g.rows:
                        row.update(episode_id=f'{out}#game-{g.index}', admitted_round=iteration,
                                   rules_version=rules_version)
                        if g.data_source:row['data_source']=g.data_source
                        admitted.append(row)
                if endgame_book and solver_limits:
                    solver_metadata=None
                    if discovery_queue is not None:
                        from curriculum_pipeline import discover
                        discovery_queue.begin_round(iteration)
                        tick=time.perf_counter()
                        try:
                            certificates,solver_metadata,counters['endgame_solver']=discover(admitted,endgame_book,discovery_queue,
                                limits=solver_limits,include_ordinary=args.endgame_solve_ordinary,
                                all_plies=args.endgame_solve_all_plies,max_ply=args.endgame_solve_plies,
                                maximum=args.endgame_solve_max_positions,iteration=iteration)
                        finally:
                            worker_release = discovery_queue.release_workers()
                        counters['endgame_solver']['seconds']=time.perf_counter()-tick
                        counters['endgame_solver']['worker_release']=worker_release
                        memory_phase('solver_released')
                    else:
                        from endgame_curriculum import solve_curriculum_positions
                        certificates, counters['endgame_solver'] = solve_curriculum_positions(
                            endgame_book, admitted, max_ply=args.endgame_solve_plies, workers=args.endgame_solve_workers,
                            limits=solver_limits, verifier=args.endgame_verifier)
                    write_atomic(out / f'solver-proofs-{iteration:04}.json',
                                 dict(round=iteration, limits=solver_limits, plies=args.endgame_solve_plies,
                                      stats=counters['endgame_solver'], certificates=certificates,
                                      **({'metadata':solver_metadata} if solver_metadata is not None else {})))
                release_host_memory()
                if replay is None and replay_files:
                    replay_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='replay-load')
                    replay_future = replay_pool.submit(load_replay, list(replay_files), args.replay_size, annotate)
                hint_stats = endgame_book.apply(admitted,args.endgame_policy_weight) if endgame_book and args.endgame_hints else {}
                if endgame_book:counters['endgame_hints']=hint_stats
                if endgame_book and args.endgame_unproved_values == 'withheld':
                    from endgame_curriculum import withhold_unproved_values
                    counters['endgame_withheld_values'] = withhold_unproved_values(admitted)
                replay_path = out / f'selfplay-{iteration:04}.rows.pt'
                write_stats = save_rows(replay_path, admitted, compresslevel=args.replay_compression)
                annotate(replay_path, admitted)
                records = [record for _, record in finished]
                write(out / f'games-{iteration:04}.json', dict(round=iteration, visits=visits, games=records))
                if sparse_alternatives_rows is not None:
                    write_atomic(out / f'alternatives-{iteration:04}.json',
                                 dict(round=iteration, count=len(sparse_alternatives_rows), entries=sparse_alternatives_rows))
                    counters['sparse_alternatives_logged'] = len(sparse_alternatives_rows)
                inflight_record = save_inflight(out, iteration, in_flight, str(out))
                persist_seconds = time.perf_counter() - persist_start
                staleness = [iteration - r['generated_round'] for r in admitted if r['policy']]
                if replay is None:
                    if replay_future is not None:
                        replay, window_files = replay_future.result()
                    else:
                        release_host_memory()
                        replay, window_files = load_replay(replay_files, args.replay_size, annotate)
                    # Match eager resume's one-time file pruning. Later rounds keep
                    # the same checkpoint references as an in-memory FIFO would.
                    if not replay_initialized:
                        replay_files = window_files
                        report['sessions'][-1]['replay_moves_left_backfilled'] = backfill_moves_left(replay, out)
                        replay_initialized = True
                    else:
                        backfill_moves_left(replay, out)
            finally:
                if replay_pool is not None:
                    replay_pool.shutdown(wait=True)
            replay.extend(dict(r, policy=torch.tensor(r['policy'], dtype=torch.float32)) for r in admitted)
            replay_files.append(str(replay_path))
            replay_files=retained_files(replay_files,args.replay_size)
            compact_policy_views(replay)
            carried = in_flight
            memory_phase('replay_loaded')
            # EMA updates keep parameter storage fixed: captured trunk graphs
            # read the new weights on their next replay. Retain the bounded
            # cache rather than destroying/recreating private pools each round.
            # Training: updates are budgeted on newly admitted policy positions.
            train_start = time.perf_counter()
            encode_before = encoder.seconds
            model.train()
            population = list(replay)
            if endgame_book and args.endgame_certified_pool:
                certified = endgame_book.certified_rows()
                counters['endgame_certified_pool'] = len(certified)
                population += certified
            sampler = ReplaySampler(population)
            cover_fresh = args.policy_sampling == 'fresh-first'
            planned = update_budget(counters['admitted_policy_positions'], args.batch_size, 0,
                                    args.target_replay_ratio, args.minimum_updates, args.maximum_updates, cover_fresh)
            metrics = []
            # Sample every batch in the original RNG order, then re-encode batch
            # k+1 on a background thread while the GPU trains on batch k.
            fraction = args.endgame_fraction if endgame_book else 0.
            policy = sampler.policy_batches(planned, args.batch_size, rng, iteration, args.policy_sampling,
                                            endgame_fraction=fraction)
            if sampler.plan['fresh_policy_rows'] != counters['admitted_policy_positions']:
                raise RuntimeError('Replay does not hold exactly this round\'s admitted policy rows')
            new_value_rows = sum(r['value'] is not None for r in admitted)
            value_batch = (max(1, round(new_value_rows * args.value_replay_ratio / max(1, planned)))
                           if args.value_replay_ratio else args.value_batch_size)
            value_fraction = (args.endgame_value_fraction if args.endgame_value_fraction is not None
                              else args.endgame_fraction) if endgame_book else 0.
            draws = [(p, sampler.value_batch(value_batch, value_rng, args.value_sampling,
                                             endgame_fraction=value_fraction,
                                             endgame_family_balanced=args.endgame_value_family_balanced)) for p in policy]
            # Mirror draws use their own stream, so the replay RNGs and resumes are unchanged.
            reflect_rows = lambda rows, k, stream: reflect(rows, args.mirror_probability,
                                                           [args.seed, 11, iteration, k, stream])
            # Value rows need their moves for a model, or a teacher, that reads them.
            full_values = reads_moves(model) or (teacher is not None and teacher.reads_moves)
            encode = lambda k: (encoder(reflect_rows(draws[k][0], k, 0), False),
                                encoder(reflect_rows(draws[k][1], k, 1), not full_values) if draws[k][1] else [])
            teacher_before = teacher.seconds if teacher is not None else 0.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='replay-encode') as pool:
                pending = pool.submit(encode, 0) if draws else None
                for k in range(planned):
                    if (out / 'STOP').exists():
                        raise KeyboardInterrupt
                    batch, values = pending.result()
                    pending = pool.submit(encode, k + 1) if k + 1 < planned else None
                    lr = learning_rate(updates_done, args.lr, args.lr_min, args.lr_warmup, args.lr_decay_updates)
                    for group in optimizer.param_groups:
                        group['lr'] = lr
                    taught = teacher.step(batch, values, amp) if teacher is not None else None
                    optimizer.zero_grad(set_to_none=True)
                    if reads_moves(model) or teacher is not None:
                        # The same objective; value rows keep their moves, and mixed teacher targets are read
                        # (corpus_training.grouped_loss).
                        from corpus_training import grouped_loss
                        total, metric = grouped_loss(model, batch, args.device, amp, values, args.micro_batch_size,
                                                     backward=True, value_weight=args.value_loss_weight,
                                                     moves_left_weight=args.moves_left_weight)
                    else:
                        total, metric = loss(model, batch, args.device, amp, value_rows=values,
                                             micro_batch_size=args.micro_batch_size, backward=True,
                                             value_weight=args.value_loss_weight,
                                             moves_left_weight=args.moves_left_weight)
                    if not torch.isfinite(total):
                        raise RuntimeError('Non-finite training loss')
                    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                    if not torch.isfinite(gradient):
                        raise RuntimeError('Non-finite gradient')
                    optimizer.step()
                    ema.update(model)
                    updates_done += 1
                    metrics.append(dict(metric, total=total.item(), lr=lr, gradient_norm=gradient.item(),
                                        mirrored_policy_rows=sum(r.get('mirrored', False) for r in batch),
                                        mirrored_value_rows=sum(r.get('mirrored', False) for r in values),
                                        **({'teacher': taught} if teacher is not None else {})))
                    if teacher is not None and (k + 1) % 10 == 0:
                        # Teacher steps lengthen training past the watcher's stall window: report progress.
                        print(json.dumps(dict(phase='training', iteration=iteration, update=k + 1, planned=planned,
                                              teacher_seconds=teacher.seconds - teacher_before)), flush=True)
                    del batch, values
            if args.device == 'cuda':
                torch.cuda.synchronize()
            training_allocator(args, False)
            train_seconds = time.perf_counter() - train_start
            memory_phase('training_end')
            write(out / f'optimizer-{iteration:04}.json', metrics)
            if teacher is not None:
                teacher_record = teacher.save(out / f'teacher-{iteration:04}.pt')
            archive_report = None
            if archive_manager is not None:
                archive_report = archive_manager.build_round_report(
                    finished_records=records,
                    in_flight_games=in_flight,
                    admitted_rows=admitted,
                    draws=draws,
                    selfplay_seconds=selfplay_seconds,
                )
                archive_manager.stage_round_output(iteration, records, in_flight, archive_report)
            checkpoint_path = out / f'model-{iteration:04}.pt'
            played = sum(len(r['moves']) for r in records)
            entry = dict(iteration=iteration, visits=visits, fast_visits=fast, target_positions=target, max_plies=cap,
                         moves_left_bonus=moves_left_ready,
                         policy_sampling=args.policy_sampling,
                         mirror=dict(probability=args.mirror_probability, admitted=mirror_stats.get(replay_path.name),
                                     mirrored_policy_rows=sum(m['mirrored_policy_rows'] for m in metrics),
                                     mirrored_value_rows=sum(m['mirrored_value_rows'] for m in metrics)),
                         # Dense improved-policy targets raise the policy loss floor
                         # (their entropy): compare KL to the prior, not raw loss.
                         search=dict(kind=args.search, **(dict(considered=args.gumbel_considered,
                                     **(dict(base_considered=args.gumbel_base_considered,piece_extra=args.gumbel_piece_extra)
                                        if args.gumbel_piece_extra else {}),
                                     c_visit=args.gumbel_c_visit, c_scale=args.gumbel_c_scale,
                                     leaves=args.gumbel_leaves, native=native.GUMBEL_SEARCH,
                                     target_scale=args.gumbel_target_scale, q='(utility + 1) / 2, utility = -Q + draw_score D '
                                     '+ moves-left bonus') if args.search == 'gumbel' else {}),
                                     target_entropy=mean_of(admitted, 'entropy'),
                                     target_prior_kl=mean_of(admitted, 'policy_kl')),
                         value_budget=dict(ratio=args.value_replay_ratio, new_value_rows=new_value_rows,
                                           batch_size=value_batch,sampling=args.value_sampling,
                                           **({'source_uses':dict(Counter(r.get('data_source') or 'normal'
                                                for _,batch in draws for r in batch)),
                                               'exposure':value_sample_exposure(r for _,batch in draws for r in batch)}
                                              if (endgame_book or archive_manager is not None) else {})),
                         update_budget=dict(batch_size=args.batch_size, ratio=args.target_replay_ratio,
                                            minimum=args.minimum_updates, maximum=args.maximum_updates,
                                            cover_fresh=cover_fresh),
                         **({'archive_starts': archive_report} if archive_report is not None else {}),
                         checkpoint=str(checkpoint_path), replay=str(replay_path),
                         orphans_moved=orphans, selfplay_seconds=selfplay_seconds, persist_seconds=persist_seconds,
                         training_seconds=train_seconds, round_wall_seconds=time.perf_counter() - round_start,
                         **counters, replay_write=write_stats, replay_samples=len(replay),
                         replay_window_rounds=len(replay_files),
                         admitted_staleness_rounds=dict(mean=statistics.mean(staleness) if staleness else 0,
                                                        max=max(staleness, default=0)),
                         policy_positions_per_second=counters['admitted_policy_positions'] / selfplay_seconds,
                         finished_game_plies=dict(total=played, mean=played / max(1, len(records)),
                                                  max=max((r['plies'] for r in records), default=0)),
                         outcomes=dict(white=sum(r['status']['winner'] == 'white' for r in records),
                                       black=sum(r['status']['winner'] == 'black' for r in records),
                                       draws=sum(r['status']['state'] == 'draw' for r in records),
                                       capped=sum(r['capped'] for r in records),
                                       draw_reasons=dict(sorted({k: sum(r['status']['reason'] == k for r in records)
                                                                 for k in {r['status']['reason'] for r in records
                                                                           if r['status']['state'] == 'draw'}}.items()))),
                         inferred_positions=actor.positions - before['positions'],
                         inference_calls=actor.calls - before['calls'],
                         gpu_forward_seconds=actor.forward_seconds - before['forward'],
                         **({'policy_graphs': dict(actor.policy_graph_stats, cached=len(actor.policy_cache))}
                            if getattr(actor, 'policy_graphs', False) else {}),
                         planned_updates=planned, updates=len(metrics), updates_done=updates_done,
                         replay_encode_seconds=encoder.seconds - encode_before,
                         ema_updates=ema.updates, sampler=sampler.report(args.value_sampling),
                         first_loss=metrics[0], last_loss=metrics[-1],
                         **({'teacher': dict(teacher_record, parameters=teacher.parameters,
                                             policy_weight=args.teacher_policy_weight,
                                             value_weight=args.teacher_value_weight, lr=args.teacher_lr,
                                             seconds=teacher.seconds - teacher_before)}
                            if teacher is not None else {}),
                         peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if args.device == 'cuda' else 0,
                         peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved() if args.device == 'cuda' else 0)
            if endgame_book:
                entry['source_outcomes']={source:dict(Counter(
                    'capped' if r['capped'] else r['status']['winner'] or 'draw'
                    for r in records if r.get('data_source','normal')==source)) for source in ('normal','endgame')}
            # Commit point: the checkpoint carries its round record, so a crash before the
            # report write cannot lose a committed round (reconcile_report restores it).
            checkpoint(checkpoint_path, inflight_record, entry)
            if teacher is not None and args.teacher_keep_every and (iteration - 1) % args.teacher_keep_every:
                # Superseded by this round's, and written by this run: a resume reads the last committed one only.
                (out / f'teacher-{iteration - 1:04}.pt').unlink(missing_ok=True)
            if discovery_queue is not None:discovery_queue.commit_round(iteration)
            if archive_manager is not None:archive_manager.commit_round(iteration)
            report['rounds'].append(entry)
            write_atomic(out / 'report.json', report)
            print(json.dumps(dict(phase='round', **{k: v for k, v in entry.items() if k != 'sampler'})), flush=True)
            del population, sampler
            del policy, draws, pending, finished, admitted, records
            if args.defer_replay:
                # Batches and completed Game objects also own replay rows. Drop
                # every such reference before starting the next search phase.
                replay = None
            release_host_memory()
            memory_phase('round_released')
    finally:
        try:
            if discovery_queue is not None:discovery_queue.close()
        finally:engine.close()


if __name__ == '__main__':
    main()
