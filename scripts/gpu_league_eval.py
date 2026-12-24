#!/usr/bin/env python3
"""One candidate, batched fixed external evaluation, independent verifier.

No training/replay writes. Reuses the existing twelve-opening suite and pinned
opponent. This wrapper permits new own weights without changing frozen old
26/47 comparison checks or their reports.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import torch
from eval_apeiron import sha256, summarize
from eval_native import run_native
from eval_material_reference import material_reference_preflight
from gpu_model import configure, RelativeTransformer, Evaluator
from gpu_model_v2 import load_any, reads_moves
from gpu_rules import RULES_VERSION, require_engine_version
from gpu_schema import SCHEMA, RESOLVER_VERSION
from study import ROOT, Engine, binary_path, write, require, apeiron_binary, rules_probe_binary
from provenance import provenance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output',action='append',required=True,
                        help='Output directory; repeat together with --level to evaluate several levels at once')
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--level',type=int,choices=range(1,33),action='append',required=True,
                        help='Apeiron strength 1..8, or with --opponent-ladder a rung of the ladder (1-based)')
    parser.add_argument('--opponent-ladder',
                        help='JSON {"strength":8,"depths":[...],"milliseconds":N}: level L plays Apeiron at that '
                             'strength with search depth depths[L-1] and a time cap (levels 1-7 add its skill limiter)')
    parser.add_argument('--plies',type=int,default=384)
    parser.add_argument('--visits',type=int,default=128)
    parser.add_argument('--visit-budget',choices=('new','total'),default='new',
                        help='new: add --visits simulations per turn, retaining the subtree; '
                             'total: count retained visits toward --visits (legacy reviews)')
    parser.add_argument('--allow-live-training',action='store_true',
                        help='Allow read-only CPU verification beside an authorized GPU-sharing training run')
    parser.add_argument('--inference-batch-size',type=int,choices=range(1,257),default=64)
    parser.add_argument('--search-threads',type=int,choices=range(1,17),default=1)
    parser.add_argument('--inference-runtime',choices=('eager','cuda-graph'),default='eager')
    parser.add_argument('--compile-trunk',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--leaves-per-wave',type=int,choices=range(1,17),default=1,
                        help='Descents per game per wave (unscored virtual visits); 1 is the sequential search')
    parser.add_argument('--suite',default='eval/checkpoint-head-v1.json')
    parser.add_argument('--opening-prefixes', help='JSON settings: generate evaluation-only prefixes anew from this checkpoint and Apeiron')
    parser.add_argument('--search',choices=('puct','gumbel'),default='puct',
                        help='Our search: PUCT (tree reuse) or Gumbel without noise (fresh tree per move)')
    parser.add_argument('--gumbel-considered',type=int,default=16)
    parser.add_argument('--gumbel-c-visit',type=float,default=50.)
    parser.add_argument('--gumbel-c-scale',type=float,default=1.)
    parser.add_argument('--gumbel-base-considered',type=int,default=16)
    parser.add_argument('--gumbel-piece-extra',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--moves-left-slope',type=float,default=0.)
    parser.add_argument('--moves-left-max',type=float,default=.05)
    parser.add_argument('--moves-left-threshold',type=float,default=.75)
    parser.add_argument('--draw-score',type=float,default=0.)
    parser.add_argument('--twofold-draw',action=argparse.BooleanOptionalAction,default=False)
    args=parser.parse_args()
    if args.visits<1 or not -1<=args.draw_score<=1:parser.error('Visits must be positive and draw_score in [-1, 1]')
    if args.gumbel_piece_extra and not 1<=args.gumbel_base_considered<=args.gumbel_considered<=256:
        parser.error('Invalid Gumbel base/candidate cap')
    if args.inference_runtime=='cuda-graph' and args.device!='cuda':parser.error('CUDA graphs require CUDA')
    if len(args.level)!=len(args.output) or len(set(args.level))!=len(args.level):
        parser.error('Give one --output per distinct --level')
    ladder=json.loads(args.opponent_ladder) if args.opponent_ladder else None
    if ladder and not (1<=ladder['strength']<=8 and all(1<=d<=100 for d in ladder['depths'])
                       and max(args.level)<=len(ladder['depths']) and ladder['milliseconds']>=10):
        parser.error('Invalid opponent ladder or level outside it')
    if not ladder and max(args.level)>8:parser.error('Without a ladder, levels are Apeiron strengths 1..8')
    opponent_for=lambda level:(dict(strength=ladder['strength'],depth=ladder['depths'][level-1],
                                    milliseconds=ladder['milliseconds']) if ladder
                               else dict(strength=level,depth=None,milliseconds=1000))
    configure(291019)
    outputs={level:Path(out) for level,out in zip(args.level,args.output)}
    if any(o.exists() for o in outputs.values()):raise ValueError('Choose fresh evaluation outputs')
    model,saved=load_any(args.checkpoint,args.device)
    # The moves-left bonus needs a trained head; a checkpoint from before the
    # head would bias decisive positions with an untrained prediction.
    trained=getattr(model,'moves_left_trained',bool(saved.get('moves_left_trained')) or (saved.get('updates_done') or 0)>0)
    bonus=args.moves_left_slope>0 and trained
    reference_preflight=material_reference_preflight()
    for o in outputs.values():o.mkdir(parents=True)
    opponent=apeiron_binary()
    probe=rules_probe_binary()
    identity=json.loads(subprocess.check_output([opponent,'commit-info'],text=True))
    manifest=json.loads(Path('eval/apeiron.json').read_text())
    require(identity['commit'] and manifest['commit'].startswith(identity['commit']) and not identity['dirty'],"Pinned opponent identity mismatch")
    cases=json.loads(Path(args.suite).read_text())['cases']
    # All levels' games share one native pool and one GPU evaluator, so long
    # games of different levels overlap and batches stay larger. Each game
    # still owns its search tree and its opponent process.
    base=dict(vars(args),binary=binary_path(),opponent=opponent,opponent_ms=1000,seed=291019,rules_backend='native',
              search_backend='rust',tree_reuse=args.search=='puct',max_batch=args.inference_batch_size,mate_preflight=True,
              gumbel=dict(considered=args.gumbel_considered,c_visit=args.gumbel_c_visit,c_scale=args.gumbel_c_scale,
                         **(dict(base_considered=args.gumbel_base_considered,piece_extra=args.gumbel_piece_extra)
                            if args.gumbel_piece_extra else {}))
              if args.search=='gumbel' else None,
              combined_levels=args.level,moves_left_bonus_applied=bonus,
              moves_left=dict(slope=args.moves_left_slope,max=args.moves_left_max,
                              threshold=args.moves_left_threshold) if bonus else None)
    runtime=Evaluator
    if args.inference_runtime=='cuda-graph':
        from gpu_cuda_graph import GraphEvaluator
        runtime=GraphEvaluator
    if reads_moves(model):
        # A model whose value reads legal moves: full leaves, eager inference (move_inference).
        from move_inference import MoveEvaluator
        evaluator=MoveEvaluator(model,args.device,args.device=='cuda')
    else:
        evaluator=(runtime(model,compile_trunk=args.compile_trunk) if args.inference_runtime=='cuda-graph'
                   else runtime(model,args.device,args.device=='cuda'))
    cases_by_level = {level: cases for level in outputs}
    suites = {level: Path(args.suite) for level in outputs}
    if args.opening_prefixes:
        from eval_opening_prefixes import generate, options, ranked_checkpoint
        settings = options(json.loads(args.opening_prefixes))
        require(len(cases) == 1 and not cases[0].get('moves'), 'Dynamic opening generation needs a default-only base suite')
        prefix_engine = Engine(base['binary'])
        try:
            ranking = ranked_checkpoint(cases[0]['position'], evaluator, settings, base['seed'],
                                        args.search_threads, args.inference_batch_size, base['moves_left'],
                                        args.draw_score, args.twofold_draw)
            for level, out in outputs.items():
                level_cases, path, _ = generate(cases[0], evaluator, settings, opponent_for(level), prefix_engine, out,
                    dict(checkpoint=args.checkpoint, checkpoint_sha256=sha256(args.checkpoint), weights='ema',
                         device=args.device, runtime=args.inference_runtime, pinned_apeiron=identity,
                         source_sha256=sha256(Path('scripts/eval_opening_prefixes.py'))),
                    seed=base['seed'], threads=args.search_threads, max_batch=args.inference_batch_size,
                    moves_left=base['moves_left'], checkpoint_ranking=ranking)
                cases_by_level[level], suites[level] = level_cases, path
                print(json.dumps(dict(phase='opening_prefixes_generated', level=level,
                                     cases=len(level_cases), games=2*len(level_cases), suite=str(path))), flush=True)
        finally:
            prefix_engine.close()
        base['opening_prefixes'] = settings
    reports={}
    for level,out in outputs.items():
        spec=opponent_for(level)
        config=dict(base,level=level,output=str(out),opponent_strength=spec['strength'],
                    opponent_depth=spec['depth'],opponent_ms=spec['milliseconds'],opponent_ladder=ladder)
        if args.opening_prefixes:
            config.update(base_suite=args.suite, suite=str(suites[level]))
        reports[level]=dict(purpose='evaluation_only',state='running',configuration=config,
            material_reference_preflight=reference_preflight,provenance=provenance(binary_path()),
            rules_version=RULES_VERSION,started_at_utc=datetime.now(timezone.utc).isoformat(),
            requested_games=len(cases_by_level[level])*2,games=[],summary=summarize([]),
            checkpoint_sha256_before=sha256(args.checkpoint),rules_binary_sha256=sha256(base['binary']),
            suite_sha256=sha256(suites[level]),opponent=dict(manifest,build_identity=identity,binary_sha256=sha256(opponent)))
        write(out/'report.json',reports[level])
    tasks={}
    for level,out in outputs.items():
        for case in cases_by_level[level]:
            for color in ('white','black'):
                name=case['name']+'-'+color
                key=f'L{level}:{name}'
                tasks[key]=dict(id=key,case=case,seed=291019,relative_color=color,level=level,opponent=opponent_for(level),
                    log_dir=str(out),log_name=name,
                    models_by_color={color:'candidate',('white' if color=='black' else 'black'):'apeiron'})
    def completed(key,game):
        level=tasks[key]['level'];report=reports[level]
        report['games'].append(game)
        report['summary']=summarize(report['games'])
        write(outputs[level]/'report.json',report)
        print(json.dumps(dict(phase='eval_game_finished',level=level,case=game['case'],
            color=game['relative_color'],outcome=game['outcome'],plies=game['plies'])),flush=True)
    for report in reports.values():
        report.update(tensor_schema=SCHEMA,resolver_version=RESOLVER_VERSION,checkpoint_tensor_schema=saved['schema'])
    del saved
    engine=Engine(base['binary'])
    start=time.perf_counter()
    first=next(iter(outputs.values()))
    try:
        require_engine_version(engine)
        _,scheduler=run_native(tasks,engine,opponent,first,SimpleNamespace(**base),
            {'candidate':evaluator},completed,stop=lambda:any((o/'STOP').exists() for o in outputs.values()),
            progress=lambda d:print(json.dumps(dict(phase='eval_progress',**d)),flush=True))
        after=sha256(args.checkpoint)
        for level,report in reports.items():
            require(len(report['games'])==report['requested_games'],f"Level {level}: missing games")
            report.update(state='completed',scheduler=scheduler,checkpoint_sha256_after=after,
                checkpoint_unchanged=after==report['checkpoint_sha256_before'],
                finished_at_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start)
            require(report['checkpoint_unchanged'],"Checkpoint changed during evaluation")
            write(outputs[level]/'report.json',report)
    finally:engine.close()
    for level,out in outputs.items():
        path=out/'report.json'
        subprocess.run([sys.executable,'scripts/eval_apeiron_verify.py','--report',str(path),
            '--output',str(out/'verified.json'),'--rules-probe',probe,
            *(['--allow-live-training'] if args.allow_live_training else [])],check=True,cwd=ROOT,
            stdout=(out/'verification.log').open('w'),stderr=subprocess.STDOUT)
        require(json.loads((out/'verified.json').read_text())['passed'],f"Level {level}: independent verification failed")
        write(out/'summary.json',dict(passed=True,visit_budget=args.visit_budget,summary=reports[level]['summary'],
            games=reports[level]['requested_games'],report=str(path),verification=str(out/'verified.json')))


if __name__=='__main__':main()
