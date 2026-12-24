#!/usr/bin/env python3
"""Serial bounded fresh-game league pilot, with fixed held-out external checks."""
import argparse
from datetime import datetime, timezone, timedelta
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from file_cache import sha256 as file_sha256
from study import ROOT, write, require
from gpu_training_options import round_target_met, round_update_budget
from eval_material_reference import material_reference_preflight


NEGATABLE_TRAINING_FLAGS = {'compile_trunk', 'mate_preflight', 'exclude_norm_bias_decay', 'private_pools', 'twofold_draw',
                            'endgame_hints', 'policy_graphs', 'pipelined_inference', 'ema_warmup',
                            'endgame_certified_pool'}


LEGACY_EVALUATION_VISITS = 128
LEGACY_EVALUATION_PLIES = 384


def evaluation_visits(config):
    return config.get('evaluation_runtime', {}).get('visits', LEGACY_EVALUATION_VISITS)


def evaluation_plies(config):
    return config.get('evaluation_runtime', {}).get('plies', LEGACY_EVALUATION_PLIES)


DEFAULT_EVALUATION_SUITE = 'eval/checkpoint-head-v1.json'


def training_block_end(config, number):
    """Bound worker lifetime independently of the review cadence."""
    review_every = config['review_every_rounds']
    end = min(config['maximum_rounds'], ((number - 1) // review_every + 1) * review_every)
    limit = config.get('training_worker_rounds')
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('training_worker_rounds must be a positive integer')
        end = min(end, number + limit - 1)
    return end


def evaluation_level_block(config, levels):
    """Optionally bound simultaneous games by running fewer levels per process."""
    limit = config.get('evaluation_worker_levels')
    if limit is None:
        return levels
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError('evaluation_worker_levels must be a positive integer')
    return levels[:limit]


def evaluation_spec(config, level):
    """Everything that decides one level's evaluation games: our search budget and
    options, the opponent (strength, depth, time) and the suite."""
    runtime = config.get('evaluation_runtime', {})
    ladder = config.get('evaluation_opponent')
    moves_left = runtime.get('moves_left_slope')
    spec = dict(visits=evaluation_visits(config), plies=evaluation_plies(config),
                visit_budget=runtime.get('visit_budget', 'new'),
                leaves_per_wave=runtime.get('leaves_per_wave', 1),
                moves_left=[moves_left, runtime.get('moves_left_max', .05), runtime.get('moves_left_threshold', .75)]
                if moves_left else None,
                opponent=(dict(strength=ladder['strength'], depth=ladder['depths'][level - 1],
                               milliseconds=ladder['milliseconds']) if ladder
                          else dict(strength=level, depth=None, milliseconds=1000)),
                suite=config.get('evaluation_suite', DEFAULT_EVALUATION_SUITE))
    if config.get('evaluation_prefixes'):
        from eval_opening_prefixes import options
        spec['opening_prefixes'] = options(config['evaluation_prefixes'])
    return spec


def recorded_spec(entry):
    """An evaluation's spec as recorded; entries from before specs were stored
    ran Apeiron's level as its strength at 1 s, one leaf per wave."""
    spec = entry.get('spec') or dict(
        visits=entry.get('visits', LEGACY_EVALUATION_VISITS), plies=entry.get('plies', LEGACY_EVALUATION_PLIES),
        leaves_per_wave=1, moves_left=None, opponent=dict(strength=entry['level'], depth=None, milliseconds=1000),
        suite=DEFAULT_EVALUATION_SUITE)
    # New-budget reviews already carry this field in their verified summary;
    # legacy records lacking both fields used the original total-visit budget.
    return {'visit_budget': entry.get('visit_budget', 'total'), **spec}


def evaluated(state, config):
    """Recorded evaluations made exactly as configured, keyed (round, level).
    Results under another opponent, budget or search option never mix."""
    return {(e['round'], e['level']): e for e in state['evaluations']
            if recorded_spec(e) == evaluation_spec(config, e['level'])}


def spec_suffix(spec):
    """Short identity for evaluation directory names."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]


def pessimistic_score(evaluation):
    """Score with every cap and error counted as a loss."""
    return evaluation['summary']['all_games_score_bounds'][0]


def levels_for(state, config, review_round):
    """Levels to evaluate at a review round.

    A fixed list, or {"adaptive": {"start", "count", "saturation", "max"}}:
    a window of `count` levels starting just above the highest level whose
    pessimistic score reached `saturation` at this or any earlier review round
    (at the same visits). The frontier never moves back down.
    """
    levels = config.get('evaluation_levels', [1])
    if isinstance(levels, list):
        return levels
    rule = levels['adaptive']
    done = evaluated(state, config)
    saturated = [level for (r, level), e in done.items()
                 if r <= review_round and pessimistic_score(e) >= rule.get('saturation', .75)]
    first = min(rule.get('max', 8), max([rule.get('start', 1) - 1] + saturated) + 1)
    return list(range(first, min(rule.get('max', 8), first + rule.get('count', 2) - 1) + 1))


def next_evaluation(state, config):
    """First pending (round, level, checkpoint) in review order, or None.

    Recomputed after every evaluation, so a level that saturates during a
    review immediately opens the next level for the same checkpoint. Rounds
    before `evaluation_from_round` are not reviewed, so a changed review spec
    need not re-review every earlier checkpoint."""
    done = evaluated(state, config)
    for sequence, r in enumerate(sorted(state['rounds'], key=lambda r: r['round']), 1):
        if sequence % config['review_every_rounds'] and sequence != config['maximum_rounds']:
            continue
        if r['round'] < config.get('evaluation_from_round', 0):
            continue
        for level in levels_for(state, config, r['round']):
            if (r['round'], level) not in done:
                return r['round'], level, r['checkpoint']
    return None


def extra_spec(config, extra, level):
    """The spec of an extra review search (`evaluation_extra`): the main review's
    opponent, suite and ply cap with its own search, budget and leaves per wave."""
    spec = dict(evaluation_spec(config, level), visits=extra['visits'],
                leaves_per_wave=extra.get('leaves_per_wave', 1), search=extra['search'])
    if extra['search'] == 'gumbel':
        spec['gumbel'] = dict(considered=extra.get('considered', 16), c_visit=extra.get('c_visit', 50.),
                              c_scale=extra.get('c_scale', 1.))
        if extra.get('piece_extra'):
            spec['gumbel'].update(base_considered=extra.get('base_considered',16),piece_extra=extra['piece_extra'])
    return spec


def next_extra_evaluation(state, config):
    """First (round, checkpoint, extra, levels) still owed an extra review search:
    the levels the main review evaluated at that round, from `from_round` on.
    Extra results never enter the main review's adaptive window."""
    main = evaluated(state, config)
    for extra in config.get('evaluation_extra', []):
        for r in sorted({r for r, _ in main}):
            if r < extra.get('from_round', 0):
                continue
            levels = [level for (rr, level) in sorted(main) if rr == r
                      and not any(e['round'] == r and e['level'] == level and e.get('spec') == extra_spec(config, extra, level)
                                  for e in state['evaluations'])]
            if levels:
                return r, main[(r, levels[0])]['checkpoint'], extra, levels
    return None


def pending_evaluations(state, config):
    """Compatibility view: the currently known next evaluation (or none)."""
    nxt = next_evaluation(state, config)
    return [nxt] if nxt else []


def evaluation_runtime_flags(config):
    """Carry speed options into held-out eval without changing any search budget."""
    inherited = config.get('training', {})
    override = config.get('evaluation_runtime', {})
    allowed = dict(search_threads=range(1,17), inference_batch_size=range(1,257),
                   visit_budget=('new', 'total'),
                   inference_runtime=('eager','cuda-graph'), compile_trunk=(True,False),
                   moves_left_slope=None, moves_left_max=None, moves_left_threshold=None,
                   draw_score='signed', twofold_draw=(True, False),
                   leaves_per_wave=range(1, 17))
    flags = []
    if 'leaves_per_wave' in inherited and 'leaves_per_wave' not in override:
        inherited = {k: v for k, v in inherited.items() if k != 'leaves_per_wave'}  # evaluation only
    for key, choices in allowed.items():
        value = override.get(key, inherited.get(key))
        if value is None:continue
        if choices == 'signed':
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not -1 <= value <= 1:
                raise ValueError(f'Invalid evaluation runtime option {key}: {value}')
        elif choices is None:
            if isinstance(value,bool) or not isinstance(value,(int,float)) or value<0:
                raise ValueError(f'Invalid evaluation runtime option {key}: {value}')
        elif value not in choices:raise ValueError(f'Invalid evaluation runtime option {key}: {value}')
        if isinstance(value,bool):
            flags += ['--'+('' if value else 'no-')+key.replace('_','-')]
        else:
            flags += ['--'+key.replace('_','-'), str(value)]
    return flags


def evaluation_command(config, checkpoint, outputs, extra=None):
    """Build the exact review command for both main and extra searches."""
    flags = evaluation_runtime_flags(config)
    if extra:
        flags = [flag for i, flag in enumerate(flags) if flag != '--leaves-per-wave'
                 and (i == 0 or flags[i - 1] != '--leaves-per-wave')]
    visits = extra['visits'] if extra else evaluation_visits(config)
    command = [sys.executable, 'scripts/gpu_league_eval.py', '--checkpoint', str(checkpoint),
               '--visits', str(visits), '--plies', str(evaluation_plies(config)), *flags]
    if extra:
        command += ['--leaves-per-wave', str(extra.get('leaves_per_wave', 1)), '--search', extra['search']]
        if extra['search'] == 'gumbel':
            gumbel = extra_spec(config, extra, next(iter(outputs)))['gumbel']
            command += ['--gumbel-considered', str(gumbel['considered']), '--gumbel-c-visit', str(gumbel['c_visit']),
                        '--gumbel-c-scale', str(gumbel['c_scale'])]
            if gumbel.get('piece_extra'):
                command += ['--gumbel-base-considered',str(gumbel['base_considered']),
                            '--gumbel-piece-extra',str(gumbel['piece_extra'])]
    if config.get('evaluation_opponent'):
        command += ['--opponent-ladder', json.dumps(config['evaluation_opponent'])]
    if config.get('evaluation_suite'):
        command += ['--suite', config['evaluation_suite']]
    if config.get('evaluation_prefixes'):
        command += ['--opening-prefixes', json.dumps(evaluation_spec(config, next(iter(outputs)))['opening_prefixes'])]
    for level, output in outputs.items():
        command += ['--level', str(level), '--output', str(output)]
    return command


def validate_evaluation_games(verified, report):
    """Validate the actual suite's complete paired games, rather than assuming 24."""
    suite = Path(report['configuration']['suite'])
    require(hashlib.sha256(suite.read_bytes()).hexdigest() == report['suite_sha256'], 'Evaluation suite changed')
    cases = json.loads(suite.read_text())['cases']
    expected = {(c['name'], color) for c in cases for color in ('white', 'black')}
    actual = [(g['case'], g['relative_color']) for g in report['games']]
    count = len(cases) * 2
    require(count > 0 and len(expected) == count and verified['passed'] and verified['games'] == report['requested_games'] == count
            and len(actual) == count and set(actual) == expected, 'Evaluation not verified or incomplete')


def round_record(entry,training):
    """Check one committed training round (against the update budget and position
    target it ran with) and return its controller state record."""
    admitted=entry['admitted_policy_positions']
    require(round_target_met(entry,training),"Round ended before its admitted-position target")
    expected,_=round_update_budget(entry,training)
    require(entry['updates']==expected==entry['planned_updates'],"Update count differs from the admitted-data budget")
    return dict(round=entry['iteration'],checkpoint=entry['checkpoint'],visits=entry['visits'],
        admitted_policy_positions=admitted,finished_games=entry['finished_games'],
        completed=entry['completed_games'],capped=entry['capped_games'],
        carried_out_games=entry['carried_out_games'],
        selfplay_seconds=entry['selfplay_seconds'],updates=entry['updates'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='experiments/league-fresh-v1.json')
    args=parser.parse_args()
    os.chdir(ROOT)
    config=json.loads(Path(args.config).read_text())
    evaluation_level_block(config, [])  # Reject invalid worker limits before starting work.
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    with (output/'controller.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('League controller already active')
        state_path=output/'state.json'
        state=json.loads(state_path.read_text()) if state_path.exists() else dict(rounds=[],evaluations=[])
        if config.get('duration_hours'):
            state.setdefault('deadline_utc',(datetime.now(timezone.utc)+timedelta(hours=config['duration_hours'])).isoformat())
        deadline=datetime.fromisoformat(state['deadline_utc']).timestamp() if state.get('deadline_utc') else float('inf')
        child=None;interrupted=False
        def persist(**changes):
            state.update(changes,updated_at_utc=datetime.now(timezone.utc).isoformat())
            temporary=state_path.with_suffix('.tmp');write(temporary,state);temporary.replace(state_path)
        def stop(signum,frame):
            nonlocal interrupted
            interrupted=True
        signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
        def stopping():return interrupted or (output/'STOP').exists() or (output/'training/STOP').exists() or time.time()>=deadline
        def terminate():
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGINT)
                try:child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
        training=output/'training'
        checkpoint=state['rounds'][-1]['checkpoint'] if state['rounds'] else config.get('resume')
        def sync_rounds():
            nonlocal checkpoint
            report_path=training/'report.json'
            if not report_path.exists():return
            try:report=json.loads(report_path.read_text())
            except Exception:return
            known={r['round'] for r in state['rounds']}
            changed=False
            for entry in report.get('rounds',[]):
                r_num=entry['iteration']
                if r_num in known:continue
                record=round_record(entry,config['training'])
                checkpoint=record['checkpoint']
                state['rounds'].append(record)
                known.add(r_num);changed=True
            if changed:persist(last_checkpoint=checkpoint)
        def reconcile():
            """Restore report entries of committed rounds (crash between the checkpoint
            commit and the report write) from their checkpoints, then sync the state."""
            if training.exists():
                subprocess.run([sys.executable,'scripts/gpu_train.py','--reconcile-only',str(training)],
                               check=True,cwd=ROOT,stdout=subprocess.DEVNULL)
            sync_rounds()
        def job(command,log,phase):
            nonlocal child
            if stopping():raise KeyboardInterrupt
            # A retried job reuses its name; never overwrite an earlier attempt's log.
            original,attempt=log,1
            while log.exists():
                log=original.with_name(f'{original.stem}-attempt{attempt}{original.suffix}');attempt+=1
            persist(phase=phase,command=command,log=str(log))
            with log.open('w') as stream:
                child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,
                    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',
                             APEIRON_THREADS='1',PYTHONUNBUFFERED='1'))
                persist(child_pid=child.pid)
                try:
                    while child.poll() is None:
                        if stopping():terminate();raise KeyboardInterrupt
                        if phase=='training':sync_rounds()
                        time.sleep(3)
                    if child.returncode:raise RuntimeError(f'{phase} failed: {log}')
                finally:
                    terminate();child=None;persist(child_pid=None)
        def record_evaluation(evaluation,done_round,level,candidate,visits,spec):
            """Check a finished evaluation against the spec it was run for, then record it."""
            plies=evaluation_plies(config)
            verified=json.loads((evaluation/'summary.json').read_text())
            raw=json.loads((evaluation/'report.json').read_text())
            validate_evaluation_games(verified,raw)
            require(Path(raw['configuration']['checkpoint']).resolve()==Path(candidate).resolve(),"Evaluation used another checkpoint")
            require(raw['configuration']['level']==level and raw['checkpoint_unchanged'],"Evaluation level/checkpoint mismatch")
            require(raw['checkpoint_sha256_after']==file_sha256(candidate, release_cache=True),"Checkpoint changed after evaluation")
            require(raw['configuration']['visits']==visits and raw['configuration']['plies']==plies,
                    "Evaluation ran at a different search budget or ply cap")
            c=raw['configuration']
            ran=dict(visits=c['visits'],plies=c['plies'],visit_budget=c.get('visit_budget','total'),
                     leaves_per_wave=c.get('leaves_per_wave',1),
                     moves_left=[c['moves_left_slope'],c['moves_left_max'],c['moves_left_threshold']]
                     if c.get('moves_left_slope') else None,
                     opponent=dict(strength=c.get('opponent_strength',level),depth=c.get('opponent_depth'),
                                   milliseconds=c.get('opponent_ms',1000)),
                     suite=c.get('base_suite',c.get('suite',DEFAULT_EVALUATION_SUITE)))
            if c.get('opening_prefixes'):
                ran['opening_prefixes']=c['opening_prefixes']
            if c.get('search','puct')!='puct':  # PUCT specs predate the field
                ran['search']=c['search']
                if c['search']=='gumbel':
                    ran['gumbel']=dict(considered=c['gumbel_considered'],c_visit=c['gumbel_c_visit'],c_scale=c['gumbel_c_scale'])
                    if c.get('gumbel_piece_extra'):
                        ran['gumbel'].update(base_considered=c['gumbel_base_considered'],piece_extra=c['gumbel_piece_extra'])
            require(ran==spec,f"Evaluation report does not match its spec: ran {ran}, expected {spec}")
            state['evaluations'].append(dict(round=done_round,level=level,checkpoint=candidate,visits=visits,
                                             plies=plies,spec=spec,**verified))
            persist(last_evaluation=state['evaluations'][-1])
        eval_runtime_flags=[]
        try:
            persist(phase='starting',controller_pid=os.getpid(),child_pid=None,
                    config=args.config,maximum_rounds=config['maximum_rounds'])
            reconcile()
            if config.get('evaluation_levels', [1]) and not stopping():
                eval_runtime_flags=evaluation_runtime_flags(config)
                persist(evaluation_preflight=material_reference_preflight())
            while True:
                # Also handles a restart after a saved round but before its eval.
                visits,plies=evaluation_visits(config),evaluation_plies(config)
                legacy=(visits,plies)==(LEGACY_EVALUATION_VISITS,LEGACY_EVALUATION_PLIES)
                while (pending:=next_evaluation(state, config)) is not None:
                    done_round, _, candidate = pending
                    # Share pending levels unless an explicit memory bound
                    # limits how many levels each worker may hold at once.
                    done=evaluated(state, config)
                    levels=[l for l in levels_for(state, config, done_round) if (done_round, l) not in done]
                    levels=evaluation_level_block(config, levels)
                    suffix='' if legacy else f'-v{visits}-p{plies}'
                    # Ladder or other non-legacy settings: the directory names the exact spec too.
                    tagged=lambda level:suffix+(f'-{spec_suffix(evaluation_spec(config,level))}'
                        if evaluation_spec(config,level)!=recorded_spec(dict(level=level,visits=visits,plies=plies)) else '')
                    evaluations={}
                    for level in levels:
                        evaluation=output/f'eval-{done_round:03}-level{level}{tagged(level)}'
                        if not (evaluation/'summary.json').exists() and evaluation.exists():
                            # Never overwrite an interrupted partial/adverse report.
                            attempt=1
                            while evaluation.with_name(evaluation.name+f'-attempt{attempt}').exists():
                                attempt+=1
                            evaluation=evaluation.with_name(evaluation.name+f'-attempt{attempt}')
                        evaluations[level]=evaluation
                    missing=[l for l in levels if not (evaluations[l]/'summary.json').exists()]
                    if missing:
                        command=evaluation_command(config,candidate,{l:evaluations[l] for l in missing})
                        name=f'eval-{done_round:03}-level'+'+'.join(map(str,missing))+suffix
                        job(command,output/(name+'.log'),'evaluation')
                    for level in levels:
                        record_evaluation(evaluations[level],done_round,level,candidate,visits,
                                          evaluation_spec(config,level))
                # Extra review searches (e.g. the Gumbel search self-play uses) at the same levels.
                while (extra_pending:=next_extra_evaluation(state,config)) is not None:
                    done_round,candidate,extra,levels=extra_pending
                    levels=evaluation_level_block(config, levels)
                    name=f"{extra['search']}{extra['visits']}-p{plies}"
                    evaluations={}
                    for level in levels:
                        evaluation=output/f'eval-{done_round:03}-level{level}-{name}-{spec_suffix(extra_spec(config,extra,level))}'
                        if not (evaluation/'summary.json').exists() and evaluation.exists():
                            attempt=1
                            while evaluation.with_name(evaluation.name+f'-attempt{attempt}').exists():
                                attempt+=1
                            evaluation=evaluation.with_name(evaluation.name+f'-attempt{attempt}')
                        evaluations[level]=evaluation
                    missing=[l for l in levels if not (evaluations[l]/'summary.json').exists()]
                    if missing:
                        command=evaluation_command(config,candidate,{l:evaluations[l] for l in missing},extra)
                        job(command,output/(f'eval-{done_round:03}-level'+'+'.join(map(str,missing))+f'-{name}.log'),'evaluation')
                    for level in levels:
                        record_evaluation(evaluations[level],done_round,level,candidate,extra['visits'],
                                          extra_spec(config,extra,level))
                if len(state['rounds'])>=config['maximum_rounds']:
                    break
                number=len(state['rounds'])+1
                if stopping():raise KeyboardInterrupt
                if shutil.disk_usage(ROOT).free < config['minimum_free_gib']*1024**3:
                    persist(phase='disk_budget_reached');return
                target_round=training_block_end(config,number)
                block_rounds=target_round-number+1
                command=[sys.executable,'scripts/gpu_train.py',
                    '--output',str(training),'--rounds',str(block_rounds),'--starts',config['starts'],
                    '--minimum-free-gib',str(config['minimum_free_gib'])]
                if checkpoint:command+=['--resume',checkpoint]
                for key,value in config['training'].items():
                    if isinstance(value,bool):
                        # store_true flags only exist positively; BooleanOptional
                        # options must also be passed when False, or the default wins.
                        if value:command+=['--'+key.replace('_','-')]
                        elif key in NEGATABLE_TRAINING_FLAGS:command+=['--no-'+key.replace('_','-')]
                        continue
                    for item in value if isinstance(value,list) else [value]:
                        command+=['--'+key.replace('_','-'),str(item)]
                log_name=f'train-{number:03}.log' if block_rounds==1 else f'train-{number:03}-to-{target_round:03}.log'
                job(command,output/log_name,'training')
                reconcile()
                sync_rounds()
            persist(phase='completed' if config.get('duration_hours') else 'pilot_completed',
                    interpretation='Bounded training completed; inspect held-out results before extending')
        except KeyboardInterrupt:persist(phase='deadline_reached' if time.time()>=deadline else 'stopped')
        except BaseException as error:
            persist(phase='failed',error=type(error).__name__+': '+str(error));raise
        finally:
            terminate();persist(controller_pid=None,child_pid=None)


if __name__=='__main__':main()
