"""Generate evaluation-only opening prefixes from the two current opponents.

No replay, curricula, labels or rewards are written here. Each evaluation
archives its exact generated suite and both rankings; openings change between
checkpoints and Apeiron depths, so scores do not form a fixed-opening series.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from study import require


def options(settings):
    result = dict(per_engine=11, search='puct', visits=1024, leaves_per_wave=4)
    require(not (settings.keys() - result.keys()), 'Unknown opening generation setting')
    result.update(settings)
    require(result['search'] == 'puct', 'Opening ranking currently uses PUCT')
    require(isinstance(result['per_engine'], int) and 1 <= result['per_engine'] <= 64, 'Invalid prefix count')
    require(1 <= result['visits'] <= 16384 and 1 <= result['leaves_per_wave'] <= 16, 'Invalid prefix search budget')
    return result


def ranked_checkpoint(position, evaluator, settings, seed, threads, max_batch, moves_left,
                      draw_score=0., twofold_draw=False):
    from eval_native import NativePool
    pool = NativePool([position], seed, evaluator, search_threads=threads, max_batch=max_batch,
                      private_pool=True, moves_left=moves_left, draw_score=draw_score, twofold_draw=twofold_draw)
    try:
        result = pool.search([True], settings['visits'], leaves=settings['leaves_per_wave'])[0]
        record = json.loads(pool.session.root_records([True]))[0]
        priors = pool.session.root_priors()[0]
        order = sorted(range(len(priors)), key=lambda i: (-record['counts'][i],
                       -(record['values'][i] or 0), -priors[i], i))
        ranked = [dict(action=i, mv=json.loads(pool.session.root_moves([i]))[0],
                       visits=record['counts'][i], q=record['values'][i], prior=priors[i])
                  for i in order[:settings['per_engine']]]
        require(ranked and ranked[0]['mv'] == result['mv'], 'Opening ranking disagrees with the selected PUCT move')
        return ranked, dict(result=result, root_record=record)
    finally:
        pool.close()


def ranked_apeiron(position, opponent, count, seed, log):
    from engine_server import ApeironWeb, site_move
    from eval_apeiron import position_to_icn, sha256
    require(opponent['strength'] == 8, 'Apeiron MultiPV opening ranking requires full strength (8)')
    binary = Path(os.environ.get('RELATIVE_CHESS_APEIRON_WEB',
                                '/tmp/relative-chess-apeiron-web-target/release/relative-chess-apeiron-web'))
    require(binary.is_file(), 'Build the pinned analysis adapter with scripts/build_web_engines.py first')
    # A new process for each depth prevents prior requests' transposition tables
    # from influencing the opening ranking.
    client = ApeironWeb(binary, log)
    try:
        answer = client.request(position_to_icn(position), opponent['milliseconds'], seed,
                                opponent['strength'], opponent['depth'], count, 1)
    finally:
        client.close()
    ranked = [dict(mv=site_move(line['moves'][0]), score=line.get('score'), depth=line.get('depth'))
              for line in answer.get('variations', []) if line['moves']][:count]
    require(ranked, 'Apeiron returned no ranked opening moves')
    return ranked, dict(response=answer, adapter=str(binary), adapter_sha256=sha256(binary))


def merge_cases(base, rankings, count, engine):
    """Union the top N from each engine, preserving all sources of duplicates."""
    cases = [dict(name='start', position=base, moves=[])]
    seen = {}
    for rank in range(count):
        for source, moves in rankings.items():
            if rank >= len(moves):
                continue
            candidate = moves[rank]
            move = candidate['mv']
            key = json.dumps(move, sort_keys=True)
            if key not in seen:
                engine.request('play', position=base, mv=move)  # exact legality, including promotion
                case = dict(name=f'prefix-{len(cases):02}', position=base, moves=[move], sources=[])
                cases.append(case)
                seen[key] = case
            seen[key]['sources'].append(dict(engine=source, rank=rank + 1, **candidate))
    require(len(cases) > 1, 'No legal evaluation prefixes were generated')
    return cases


def generate(base_case, evaluator, settings, opponent, engine, output, provenance, *,
             seed=291019, threads=1, max_batch=128, moves_left=None, checkpoint_ranking=None):
    if (output/'generated-suite.json').exists() or (output/'prefix-apeiron.log').exists():
        raise FileExistsError('Choose fresh opening-generation outputs; preserve prior evidence')
    settings = options(settings)
    base = base_case['position']
    require(not base_case.get('moves') and not base.get('history') and base['turn'] == 'white',
            'Generated openings require the unprefixed default setup')
    canonical = next(p['position'] for p in engine.request('presets')['presets'] if p['id'] == 'classical')
    require({k:v for k,v in base.items() if k != 'history_squares'} ==
            {k:v for k,v in canonical.items() if k != 'history_squares'} and not base.get('history_squares'),
            'Opening generation base differs from the default classical setup')
    trained, own_detail = checkpoint_ranking or ranked_checkpoint(
        base, evaluator, settings, seed, threads, max_batch, moves_left)
    apeiron, other_detail = ranked_apeiron(base, opponent, settings['per_engine'], seed, output/'prefix-apeiron.log')
    rankings = dict(trained=trained, apeiron=apeiron)
    cases = merge_cases(base, rankings, settings['per_engine'], engine)
    generation = dict(purpose='evaluation_only', generated_at_utc=datetime.now(timezone.utc).isoformat(),
                      settings=settings, seed=seed, opponent=opponent, rankings=rankings,
                      runtime_settings=dict(search_threads=threads,max_batch=max_batch,moves_left=moves_left),
                      trained_search=own_detail, apeiron_search=other_detail, **provenance)
    path = output/'generated-suite.json'
    with path.open('x') as stream:
        json.dump(dict(version=1, purpose='evaluation_only_dynamic_openings', cases=cases,
                       generation=generation), stream, indent=1)
        stream.write('\n')
    return cases, path, hashlib.sha256(path.read_bytes()).hexdigest()
