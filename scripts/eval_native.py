"""Batched Rust PUCT with independent model/game trees and packed inference.

Only actual played moves cross the JSON boundary. No noise or virtual loss.
An external move can retain a child only with exact complete Position equality.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import time
import relative_chess_native as native
from eval_apeiron import Apeiron,move_token,parse_move,position_to_icn
from gpu_rules import RULES_VERSION
from gpu_schema import SCHEMA, RESOLVER_VERSION
from gpu_model import evaluate_wave
from study import require


POLICY_CELLS = 1 << 20
# Self-play searches remember each game's network answers from move to move: the same searches with fewer requests.
# Whoever sets this calls native.forget_answers() whenever the network changes.
KEEP_ANSWERS = False
# Fixed cost of one trunk call, in padded relation pairs (RTX 3090: ~15 ns per
# pair; ~0.9 ms per CUDA-graph replay incl. input fill, ~4.5 ms per eager call).
# Native packing merges piece buckets whenever one call is cheaper than two.
TRUNK_OVERHEAD_CELLS = {'graph': 1 << 16, 'eager': 1 << 18}


def native_layout(evaluator, policy_cells=None):
    """Keyword arguments for the native (bucketed) work layout of this evaluator. `policy_cells`
    defaults to the module's POLICY_CELLS at call time (gpu_train --policy-cells sets it)."""
    policy_cells = policy_cells or POLICY_CELLS
    if getattr(native, 'INFERENCE_SCHEMA', 0) < 4:
        raise ValueError('Native extension predates the rebuild; install it with scripts/build_native.sh')
    runtime = 'graph' if getattr(evaluator, 'use_cuda_graphs', False) else 'eager'
    layout = dict(policy_cells=policy_cells, trunk_overhead_cells=TRUNK_OVERHEAD_CELLS[runtime])
    if getattr(evaluator, 'compact_policy', False):
        if getattr(native, 'COMPACT_POLICY_TRANSPORT', 0) < 2:
            raise ValueError('Native extension lacks compact policy transport; rebuild with scripts/build_native.sh')
        layout['compact_policy'] = True
    return layout


def line_policy_model(evaluator):
    """Whether this evaluator's model reads the line policy inputs (gpu_line_policy)."""
    return getattr(getattr(getattr(evaluator,'model',None),'config',None),'policy_lines',None) is not None


class NativePool:
    def __init__(self,positions,seed,evaluator,mate_preflight=True,max_batch=64,search_threads=1,private_pool=False,
                 moves_left=None,draw_score=0.,twofold_draw=False,cpuct=1.5,gumbel=None,
                 fpu_reduction=.25,fpu_root_reduction=.10,worker_pool=None):
        """`gumbel` (dict of considered, c_visit, c_scale) makes this a Gumbel
        search session (self-play); evaluation keeps PUCT."""
        if not 1<=max_batch<=256:raise ValueError('Require inference batch size1..256')
        if gumbel and getattr(native,'GUMBEL_SEARCH',0)<1:
            raise ValueError('Native extension predates Gumbel search; rebuild with scripts/build_native.sh')
        if gumbel and gumbel.get('piece_extra',0) and getattr(native,'GUMBEL_PIECE_COVERAGE',0)<1:
            raise ValueError('Native extension lacks piece coverage; build/install it while workers are stopped')
        if getattr(native,'EVAL_SEARCH_SCHEMA',None)!=1 or native.RULES_VERSION!=RULES_VERSION:
            raise ValueError('Native eval/rules schema mismatch; rebuild with scripts/build_native.sh')
        if getattr(native,'TENSOR_SCHEMA',1)!=SCHEMA or getattr(native,'RESOLVER_VERSION',None)!=RESOLVER_VERSION:
            raise ValueError('Native eval feature/resolver mismatch; rebuild with scripts/build_native.sh')
        self.search_threads=search_threads
        # A model whose value reads legal moves needs every leaf fully encoded.
        eager=getattr(evaluator,'reads_moves',False)
        self.session=native.SearchSession(json.dumps(positions),seed=seed,verify_mate=mate_preflight,search_threads=search_threads,
            **({'worker_pool':worker_pool} if worker_pool is not None else {}),
            **({'lazy':False} if eager else {}),
            **({'line_policy':True} if line_policy_model(evaluator) else {}),
            private_pool=private_pool,**({f'moves_left_{k}':v for k,v in moves_left.items()} if moves_left else {}),
            **({'draw_score':draw_score} if draw_score else {}),**({'twofold_draw':True} if twofold_draw else {}),
            **({'cpuct':cpuct} if cpuct!=1.5 else {}),
            **({'fpu_reduction':fpu_reduction} if fpu_reduction!=.25 else {}),
            **({'fpu_root_reduction':fpu_root_reduction} if fpu_root_reduction!=.10 else {}),
            **({'keep_answers':True} if gumbel and KEEP_ANSWERS else {}),
            **({'gumbel':True,**{f'gumbel_{k}':v for k,v in gumbel.items()}} if gumbel else {}))
        self.gumbel=bool(gumbel)
        self.evaluator=evaluator;self.max_batch=max_batch
        self.layout = native_layout(evaluator)
        self.native_seconds=0.;self.promotions=[0]*len(positions)
        self.resets=[Counter() for _ in positions]

    def call(self,function,*args,**kwargs):
        start=time.perf_counter()
        try:return function(*args,**kwargs)
        finally:self.native_seconds+=time.perf_counter()-start

    def respond(self,event):
        if not event['needs_response']:return
        p,v,m,d=evaluate_wave(self.evaluator,event)
        self.call(self.session.submit,event['ticket'],p,v,m,d)

    def advance_ahead(self,stop=None,deadline=None,on_progress=None,preserve_on_stop=False):
        """Run the started search with two waves in flight: the next one is selected and encoded
        while the GPU evaluates the last. Needs a pipelined evaluator (launch_bucketed).
        With `deadline` (time.perf_counter()), stop when one more wave would end after it."""
        flying=None;waves=0;begin=last=time.perf_counter()
        while True:
            if on_progress:
                on_progress(self.call(self.session.root_visits), json.loads(self.call(self.session.stats)))
            if stop and stop():
                if preserve_on_stop:
                    if flying:p,v,m,d=flying[1]();self.call(self.session.submit,flying[0],p,v,m,d)
                    self.call(self.session.finish_search)
                raise KeyboardInterrupt('Evaluation STOP requested')
            if deadline is not None and waves:
                last=time.perf_counter()
                if last+(last-begin)/waves>=deadline:
                    if flying:p,v,m,d=flying[1]();self.call(self.session.submit,flying[0],p,v,m,d)
                    return self.session.halt()
            waves+=1
            event=self.call(self.session.advance,self.max_batch,ahead=flying is not None,**self.layout)
            launched=None
            if event['needs_response']:
                launched=(event['ticket'],self.evaluator.launch_bucketed(event) if event['has_work'] else lambda e=event:evaluate_wave(self.evaluator,e))
            if flying:
                p,v,m,d=flying[1]();self.call(self.session.submit,flying[0],p,v,m,d)
            flying=launched
            if event['done']:return

    def search(self,active,visits,stop=None,leaves=1,*,visit_budget='total',ahead=False,deadline=None,on_progress=None,preserve_on_stop=False):
        """Search active roots with a total or new-simulation visit budget.
        `new` adds `visits` to each active root's own retained count; `total`
        preserves the original absolute target for existing library callers.
        `leaves` > 1 batches that many descents
        per game per wave (unscored virtual visits); 1 is the sequential search.
        Gumbel sessions search with zero Gumbel noise (the paper's evaluation): the
        sampled moves are the prior's top ones, and the result is deterministic."""
        if visit_budget not in ('new','total') or visits<1:
            raise ValueError('Require positive visits and a new or total visit budget')
        if deadline is not None and self.gumbel:raise ValueError('Gumbel search divides a fixed number of visits: it cannot stop on a clock')
        self.respond(self.call(self.session.prepare_active,active,self.max_batch,**self.layout))
        n=len(active)
        targets=([r+visits if a else visits for r,a in zip(self.call(self.session.root_visits),active)]
                 if visit_budget=='new' else [visits]*n)
        if self.gumbel:
            priors=self.call(self.session.root_priors)
            self.call(self.session.begin_active_targets,targets,priors,active,[leaves]*n,
                      [[0.]*len(p) if a and p else None for a,p in zip(active,priors)])
        elif leaves==1 and visit_budget=='total':
            self.call(self.session.begin_eval,visits,active)
        else:
            self.call(self.session.begin_active_targets,targets,self.call(self.session.root_priors),active,[leaves]*n)
        if ahead:
            self.advance_ahead(stop,deadline,on_progress,preserve_on_stop)
            if on_progress:
                on_progress(self.call(self.session.root_visits), json.loads(self.call(self.session.stats)))
        waves,begin=0,time.perf_counter()
        while not ahead:
            if on_progress:
                on_progress(self.call(self.session.root_visits), json.loads(self.call(self.session.stats)))
            if stop and stop():
                if preserve_on_stop:
                    self.call(self.session.finish_search)
                raise KeyboardInterrupt('Evaluation STOP requested')
            if deadline is not None and waves:  # stop when one more wave would end after it
                now=time.perf_counter()
                if now+(now-begin)/waves>=deadline:self.call(self.session.halt);break
            waves+=1
            event=self.call(self.session.advance,self.max_batch,**self.layout)
            self.respond(event)
            if event['done']:
                if on_progress:
                    on_progress(self.call(self.session.root_visits), json.loads(self.call(self.session.stats)))
                break
        return json.loads(self.call(self.session.eval_results))

    def accept(self,moves,reuse=True):
        result=json.loads(self.call(self.session.accept_moves,json.dumps(moves),reuse))
        for i,r in enumerate(result):
            if r:
                if r['reused']:self.promotions[i]+=1
                else:self.resets[i][r['reset_reason']]+=1
        return result

    def close(self):self.session.close()


def run_native(tasks,engine,opponent_binary,output,args,evaluators,completed=None,stop=None,progress=None):
    """Collect next neural turns, masked roots; at most 64 games/model/seed.

    External turns advance first, so both colors contribute to the same neural
    batch. Per-game ply counts (not scheduler rounds) control caps and seeds.
    """
    games={};pools={};results={}
    def check_stop():
        if stop and stop():raise KeyboardInterrupt('Evaluation STOP requested')
    def finish(key,status=None,error=None):
        g=games[key];r=g['result'];task=g['task']
        if status and status['state']!='playing':
            r['termination']=status['reason']
            r['outcome']='draws' if status['winner'] is None else 'wins' if status['winner']==task['relative_color'] else 'losses'
        if error:r.update(outcome='errors',termination='evaluation_error',error_type=type(error).__name__,error=str(error))
        tree_stats={}
        for (model,seed),(ids,pool) in pools.items():
            if key in ids:
                i=ids.index(key);tree_stats[model]={'model_key':model,'exact_child_promotions':pool.promotions[i],
                    'resets':dict(pool.resets[i])}
        # Session counters are cohort counters; never mislabel them per game.
        r.update(plies=len(r['moves']),final_position=g['position'],relative_search_seconds=g['relative_seconds'],
            opponent_request_seconds=g['opponent_seconds'],model_search_latency_seconds=dict(g['model_seconds']),
            additional_exact_mate_checks=None,additional_exact_mate_witnesses=None,
            additional_exact_mate_check_seconds=None,tree_reuse=tree_stats,
            search_timing_scope='Per-game latency includes cohort waiting; use cohort wall time. Mate checks are cohort counters.')
        if g['opponent']:g['opponent'].close();g['opponent']=None
        results[key]=r;g['done']=True
        if completed:completed(key,r)
    try:
        for key,task in tasks.items():
            check_stop();case=task['case'];position=deepcopy(case['position']);prefix=deepcopy(case.get('moves',[]))
            base_icn=position_to_icn(position)
            for move in prefix:position=engine.request('play',position=position,mv=move)['position']
            games[key]={'task':task,'position':position,'done':False,'relative_seconds':0.,'opponent_seconds':0.,
                'model_seconds':Counter(),'opponent':None,'result':{'case':case['name'],
                'relative_color':task['relative_color'],'initial_position':deepcopy(position),
                'base_position':deepcopy(case['position']),'base_icn':base_icn,'prefix':prefix,
                'outcome':'capped','termination':'ply_limit','moves':[]}}
        for key,g in games.items():
            task=g['task']
            for model in sorted(set(task['models_by_color'].values())-{'apeiron'}):
                pools.setdefault((model,task['seed']),[]).append(key)
        for identity,ids in list(pools.items()):
            model,seed=identity
            pools[identity]=(ids,NativePool([games[k]['position'] for k in ids],seed,evaluators[model],
                args.mate_preflight,args.max_batch,getattr(args,'search_threads',1),
                moves_left=getattr(args,'moves_left',None),draw_score=getattr(args,'draw_score',0.),
                twofold_draw=getattr(args,'twofold_draw',False),gumbel=getattr(args,'gumbel',None)))
        for key,g in games.items():
            if 'apeiron' in g['task']['models_by_color'].values():
                g['opponent']=Apeiron(opponent_binary,Path(g['task'].get('log_dir',output))/(g['task'].get('log_name',key)+'.opponent.log'))
        for ply in range(args.plies):
            check_stop()
            for key,g in games.items():
                if not g['done']:
                    # Every successful play already returns the exact referee
                    # status. Only the initial position needs this extra RPC.
                    if 'status' not in g:
                        g['status']=engine.request('moves',position=g['position'])['status']
                    status=g['status']
                    if status['state']!='playing':finish(key,status)
                    elif len(g['result']['moves'])>=args.plies:finish(key)
            if all(g['done'] for g in games.values()):break
            # Reach each game's next neural decision before opening search.
            # A ply barrier would split opposite colors into half-sized batches.
            external={}
            for key,g in games.items():
                if g['done'] or g['task']['models_by_color'][g['position']['turn']]!='apeiron':continue
                check_stop();task=g['task'];position=g['position'];r=g['result']
                try:
                    history=r['prefix']+[e['move'] for e in r['moves']]
                    icn=r['base_icn']+(' '+'|'.join(map(move_token,history)) if history else '')
                    # Ladder tasks carry their opponent (full strength, capped depth); legacy
                    # tasks use the level as Apeiron's strength at the fixed time.
                    spec=task.get('opponent') or dict(strength=task['level'],depth=None,milliseconds=args.opponent_ms)
                    start=time.perf_counter();answer=g['opponent'].request(icn,spec['milliseconds'],
                        task['seed']+len(r['moves']),spec['strength'],spec['depth'])
                    seconds=time.perf_counter()-start;g['opponent_seconds']+=seconds
                    if answer['bestmove'] is None:raise ValueError('Opponent returned no move in a position our referee considers ongoing')
                    move=parse_move(answer['bestmove']);detail={'player':'apeiron','move':move,
                        'wall_seconds':seconds,'reported_elapsed_ms':answer.get('elapsed_ms')}
                    r['attempted_move']=detail
                    after=engine.request('play',position=position,mv=move)
                    external[key]={'before':position,'mv':move,'after':after['position']}
                    g['position']=after['position'];g['status']=after['status']
                    r['moves'].append(detail);del r['attempted_move'];task['played_plies']=len(r['moves'])
                except (ValueError,RuntimeError,TimeoutError,OSError) as error:finish(key,error=error)
            for ids,pool in pools.values():pool.accept([external.get(k) for k in ids],args.tree_reuse)
            for key in external:
                g=games[key]
                if g['status']['state']!='playing':finish(key,g['status'])
                elif len(g['result']['moves'])>=args.plies:finish(key)
            decisions={};starts={key:time.perf_counter() for key,g in games.items() if not g['done']}
            for (model,seed),(ids,pool) in pools.items():
                active=[not games[k]['done'] and games[k]['task']['models_by_color'][games[k]['position']['turn']]==model for k in ids]
                if not any(active):continue
                budget=getattr(args,'visit_budget','total')
                found=pool.search(active,args.visits,stop,getattr(args,'leaves_per_wave',1),visit_budget=budget)
                for k,r in zip(ids,found):
                    if r['active']:
                        expected=(r['retained_visits']+args.visits if budget=='new'
                                  else max(args.visits,r['retained_visits']))
                        require(r['root_visits']==expected,'Root visits do not match the configured visit budget')
                        require(r['search']['new_simulations']==r['root_visits']-r['retained_visits'],"Check failed: r['search']['new_simulations']==r['root_visits']-r['retained_visits']")
                        decisions[k]=(model,r)
            played={}
            for key,g in games.items():
                if g['done']:continue
                check_stop();task=g['task'];position=g['position'];r=g['result'];color=task['relative_color']
                try:
                    model=task['models_by_color'][position['turn']]
                    if model!='apeiron':
                        _,answer=decisions[key];move=answer['mv'];seconds=time.perf_counter()-starts[key]
                        g['model_seconds'][model]+=seconds
                        if position['turn']==color:g['relative_seconds']+=seconds
                        else:g['opponent_seconds']+=seconds
                        detail={'player':'relative' if position['turn']==color else 'checkpoint_opponent',
                            'model_key':model,'move':move,'wall_seconds':seconds,
                            **{k:answer[k] for k in ('root_visits','retained_visits','search')}}
                    else:
                        raise RuntimeError('External turn was not advanced before neural search')
                    r['attempted_move']=detail
                    after=engine.request('play',position=position,mv=move)
                    played[key]={'before':position,'mv':move,'after':after['position']}
                    g['position']=after['position'];g['status']=after['status']
                    r['moves'].append(detail);del r['attempted_move'];task['played_plies']=len(r['moves'])
                except (ValueError,RuntimeError,TimeoutError,OSError) as error:finish(key,error=error)
            for ids,pool in pools.values():pool.accept([played.get(k) for k in ids],args.tree_reuse)
            for key in played:
                if games[key]['status']['state']!='playing':finish(key,games[key]['status'])
            if progress and (ply+1)%16==0:progress({'decision_rounds':ply+1,'active_games':sum(not g['done'] for g in games.values())})
        for key,g in games.items():
            if not g['done']:finish(key)
        return results,{'backend':'rust','cpu_search_threads':getattr(args,'search_threads',1),'pools':[
            {'model':model,'seed':seed,'games':len(ids),'native_seconds':pool.native_seconds,
             'native':json.loads(pool.session.stats())} for (model,seed),(ids,pool) in pools.items()]}
    finally:
        for value in pools.values():
            if isinstance(value,tuple):value[1].close()
        for g in games.values():
            if g['opponent']:g['opponent'].close()
