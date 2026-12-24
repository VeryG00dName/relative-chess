#!/usr/bin/env python3
"""Paired same-weight compilation matches; evaluation only, never learner data."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import torch
from eval_apeiron import sha256,summarize
from eval_native import run_native
from gpu_model import RelativeTransformer,Evaluator,configure
from gpu_rules import RULES_VERSION,require_engine_version
from gpu_schema import SCHEMA,RESOLVER_VERSION
from provenance import provenance
from study import ROOT,Engine,binary_path,rules_probe_binary,apeiron_binary,write,require


def match_summary(games,requested):
    result=summarize(games)
    pending=requested-len(games)
    require(pending>=0,'More games than requested')
    points=result['wins']+.5*result['draws']
    result.update(pending=pending,requested_games=requested,
        all_games_score_bounds=[points/requested,(points+result['capped']+result['errors']+pending)/requested])
    return result


def verify_report(path,output):
    with output.with_suffix('.log').open('x') as log:
        verified=subprocess.run([sys.executable,str(ROOT/'scripts/eval_apeiron_verify.py'),'--report',str(path),
            '--output',str(output),'--rules-probe',rules_probe_binary(),'--allow-live-training'],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=300)
    require(verified.returncode==0,'Independent verifier failed: '+output.with_suffix('.log').read_text()[-3000:])
    require(json.loads(output.read_text())['passed'],'Independent rules verification failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--suite',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--continue-from',help='Retain independently verified completed games from an earlier match output; restart missing games in this fresh output')
    parser.add_argument('--search',nargs='+',choices=('puct','gumbel'),default=['puct','gumbel'])
    parser.add_argument('--cases',type=int,default=6)
    parser.add_argument('--visits',type=int,default=1024);parser.add_argument('--plies',type=int,default=768)
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda',help='CPU is a driver smoke test, not a compiler comparison')
    args=parser.parse_args()
    if min(args.cases,args.visits,args.plies)<1 or len(set(args.search))!=len(args.search):parser.error('Invalid match budget')
    out=Path(args.output).resolve();out.mkdir(exist_ok=False,parents=True)
    configure(291019)
    source=json.loads(Path(args.suite).read_text())['cases']
    # Fixed, evenly spread archived openings; no runtime-specific regeneration.
    n=min(args.cases,len(source))
    indices=([0] if n==1 else [round(i*(len(source)-1)/(n-1)) for i in range(n)])
    cases=[source[i] for i in indices]
    if args.continue_from:
        previous=Path(args.continue_from)
        require(json.loads((previous/'suite.json').read_text())['cases']==cases,'Continuation openings differ')
    write(out/'suite.json',dict(purpose='evaluation_only_compilation_diagnostic',source=str(args.suite),
        source_sha256=sha256(args.suite),indices=indices,cases=cases))
    model,saved=RelativeTransformer.load(args.checkpoint,args.device)
    bonus=model.moves_left_trained
    del saved
    if args.device=='cuda':
        from gpu_cuda_graph import GraphEvaluator
        actors={name:GraphEvaluator(model.eval(),compile_trunk=compiled,max_cache_bytes=1<<30,
            pinned_bytes=16<<20,policy_graphs=True,max_policy_graphs=64,pipelined=True)
            for name,compiled in [('compiled',True),('uncompiled',False)]}
    else:actors={name:Evaluator(model.eval(),'cpu',False) for name in ('compiled','uncompiled')}
    before=sha256(args.checkpoint);engine=Engine(binary_path())
    try:
        require_engine_version(engine)
        for search in args.search:
            folder=out/search;folder.mkdir()
            config=dict(vars(args),checkpoint=str(Path(args.checkpoint).resolve()),binary=binary_path(),search=search,
                opponent=apeiron_binary(),opponent_role='terminal_rules_verification_only',
                visit_budget='new',tree_reuse=search=='puct',seed=291019,max_batch=64,
                mate_preflight=True,search_threads=2,leaves_per_wave=4,draw_score=-.1,twofold_draw=True,
                moves_left=dict(slope=.002,max=.05,threshold=.75) if bonus else None,
                gumbel=dict(considered=32,base_considered=16,piece_extra=1,c_visit=50.,c_scale=1.) if search=='gumbel' else None,
                compilation_comparison_effective=args.device=='cuda',
                pinned_mib=16,policy_graphs=args.device=='cuda',pipelined=args.device=='cuda')
            report=dict(purpose='evaluation_only_same_weight_compiler_head_to_head',state='running',configuration=config,
                rules_version=RULES_VERSION,tensor_schema=SCHEMA,resolver_version=RESOLVER_VERSION,
                requested_games=len(cases)*2,games=[],summary=match_summary([],len(cases)*2),checkpoint_sha256_before=before,
                checkpoint_unchanged=True,checkpoint_hashes={config['checkpoint']:before},
                started_at_utc=datetime.now(timezone.utc).isoformat(),provenance=provenance(binary_path()),
                perspective='wins/losses are compiled runtime, with colors swapped for every opening',
                limitation='Small paired regression screen; lack of a significant difference is not proof of equal strength.')
            tasks={}
            for case in cases:
                for color in ('white','black'):
                    key=case['name']+'-'+color
                    tasks[key]=dict(id=key,case=case,seed=config['seed'],relative_color=color,level=8,
                        models_by_color={color:'compiled',('black' if color=='white' else 'white'):'uncompiled'})
            old_path=Path(args.continue_from)/search/'report.json' if args.continue_from else None
            if old_path and old_path.exists():
                old=json.loads(old_path.read_text())
                require(old['checkpoint_sha256_before']==before,'Continuation checkpoint differs')
                require(old['rules_version']==RULES_VERSION and old['tensor_schema']==SCHEMA
                        and old['resolver_version']==RESOLVER_VERSION,'Continuation rules/features differ')
                for key in ('search','visits','plies','device','seed','visit_budget','tree_reuse','max_batch',
                            'mate_preflight','search_threads','leaves_per_wave','draw_score','twofold_draw',
                            'moves_left','gumbel','pinned_mib','policy_graphs','pipelined'):
                    require(old['configuration'][key]==config[key],f'Continuation option differs: {key}')
                retained=old['games']
                for game in retained:
                    key=game['case']+'-'+game['relative_color']
                    require(key in tasks,'Duplicate or unexpected completed game')
                    del tasks[key]
                if retained:
                    snapshot=dict(old,state='completed',requested_games=len(retained),checkpoint_unchanged=True,
                                  checkpoint_sha256_after=before,verification_scope='completed_subset_only',
                                  parent_report=str(old_path.resolve()),parent_report_sha256=sha256(old_path))
                    write(folder/'retained-source-report.json',snapshot)
                    verify_report(folder/'retained-source-report.json',folder/'retained-source-verified.json')
                report.update(games=retained,summary=match_summary(retained,len(cases)*2),
                    continuation=dict(report=str(old_path.resolve()),sha256=sha256(old_path),
                        retained_games=len(retained),restarted_games=len(tasks),
                        note='Unfinished games restart from their opening with fresh trees; smaller active cohort can change inference padding.'))
                print(json.dumps(dict(phase='compile_match_continuation',search=search,
                    retained_games=len(retained),restarted_games=len(tasks))),flush=True)
            write(folder/'report.json',report)
            def completed(key,game):
                report['games'].append(game);report['summary']=match_summary(report['games'],report['requested_games'])
                write(folder/'report.json',report)
                print(json.dumps(dict(phase='compile_match_finished',search=search,case=game['case'],
                    compiled_color=game['relative_color'],outcome=game['outcome'],plies=game['plies'],summary=report['summary'])),flush=True)
            start=time.perf_counter()
            if tasks:
                _,scheduler=run_native(tasks,engine,None,folder,SimpleNamespace(**config),actors,completed,
                    stop=lambda:(out/'STOP').exists(),
                    progress=lambda d:print(json.dumps(dict(phase='compile_match_progress',search=search,**d)),flush=True))
            else:scheduler=dict(all_games_retained=True)
            require(len(report['games'])==report['requested_games'],'Missing match games')
            after=sha256(args.checkpoint);require(after==before,'Checkpoint changed')
            report.update(state='completed',scheduler=scheduler,checkpoint_sha256_after=after,
                wall_seconds=time.perf_counter()-start,finished_at_utc=datetime.now(timezone.utc).isoformat())
            write(folder/'report.json',report)
            verify_report(folder/'report.json',folder/'verified.json')
            write(folder/'summary.json',dict(passed=True,summary=report['summary'],games=report['requested_games']))
    finally:engine.close()


if __name__=='__main__':main()
