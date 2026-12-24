#!/usr/bin/env python3
"""Reconstruct completed external matches; independently check draw counters.

Evaluation only. Never emits replay/training targets or saves opponent scores.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from eval_apeiron import Apeiron,move_token,sha256,position_to_icn
from eval_physical_state import physical_state_key,physical_matching_plies
from study import Engine,ROOT,binary_path,write
from gpu_rules import engine_version, LEGACY_RULES_VERSION, RULES_VERSION
from eval_material_reference import OfficialMaterialProbe


def require_idle_experiment():
    """Allow saved pauses or completed runs, without rewriting controller state."""
    state=json.loads((ROOT/'runs/gpu-overnight-20261019/state.json').read_text())
    paused=state['phase']=='paused_between_blocks'
    finished=state['phase'] in ('budget_completed','stopped','disk_budget_reached','failed')
    if not (paused or finished) or state.get('child_pid'):
        raise ValueError('Pause or finish the experiment worker first')
    if finished and state.get('controller_pid'):
        raise ValueError('Completed controller has not finished cleanup')
    # Saved PIDs alone cannot establish idleness after a restart.
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit(): continue
        try:
            if proc.joinpath('cwd').resolve()!=ROOT: continue
            command=proc.joinpath('cmdline').read_bytes().decode().split('\0')
        except (OSError,UnicodeError): continue
        scripts={Path(arg).name for arg in command if arg.endswith('.py')}
        if 'gpu_train.py' in scripts or ('gpu_overnight.py' in scripts and not paused):
            raise ValueError('Live experiment worker still owns this project')


def live_ep(engine,position):
    """Whether a pawn of the side to move can legally capture en passant."""
    if position['ep'] is None: return False
    for piece in position['pieces']:
        if piece['color']==position['turn'] and piece['kind']=='P':
            try: engine.request('play',position=position,mv={'from':piece['at'],'to':position['ep']})
            except RuntimeError: continue
            return True
    return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report',action='append',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--rules-probe',help='Optional separate pinned material/check/evasion client')
    parser.add_argument('--allow-live-training',action='store_true',
                        help='Read-only CPU verification alongside a live training worker; writes only verification outputs')
    args=parser.parse_args()
    if not args.allow_live_training:require_idle_experiment()
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    binaries={json.loads(Path(name).read_text())['configuration'].get('binary',binary_path()) for name in args.report}
    if len(binaries)!=1: raise ValueError('Verify different referee binaries in separate calls')
    engine=Engine(binaries.pop()); actual_rules_version=engine_version(engine)
    result={'purpose':'evaluation_only_verification','reports':[],'rules_version':actual_rules_version}
    official=None
    if args.rules_probe: result['opponent_rules_probe_sha256']=sha256(args.rules_probe)
    try:
        for name in args.report:
            report=json.loads(Path(name).read_text())
            assert report.get('rules_version',LEGACY_RULES_VERSION)==actual_rules_version, 'Wrong version of referee'
            assert report['state']=='completed' and report['checkpoint_unchanged']
            assert report['checkpoint_sha256_before']==sha256(report['configuration']['checkpoint'])
            record={'report':name,'games':[],'checkpoint_unchanged':True}
            for checkpoint,digest in report.get('checkpoint_hashes',{}).items():
                assert sha256(checkpoint)==digest, 'Head-to-head checkpoint changed'
            if report.get('checkpoint_hashes'): record['all_checkpoints_unchanged']=True
            for index,game in enumerate(report['games']):
                position=game['initial_position'];count=position['halfmove']
                physical_keys=[physical_state_key(position,live_ep(engine,position))]
                prefix_length=0
                if 'base_position' in game:
                    base=game['base_position']
                    assert position_to_icn(base)==game['base_icn']
                    physical_keys=[physical_state_key(base,live_ep(engine,base))]
                    for move in game['prefix']:
                        base=engine.request('play',position=base,mv=move)['position']
                        physical_keys.append(physical_state_key(base,live_ep(engine,base)))
                    assert base==position, 'Prefix does not reconstruct the starting state'
                    prefix_length=len(game['prefix'])
                for entry in game['moves']:
                    if entry['player']!='apeiron':
                        retained=entry.get('retained_visits',0)
                        if not report['configuration'].get('tree_reuse',False):
                            assert retained==0, 'Fresh search cannot retain visits'
                        assert 0<=retained<=entry['root_visits']
                        budget=report['configuration'].get('visit_budget','total')
                        assert budget in ('new','total','time'), 'Unknown visit budget'
                        if budget!='time':  # equal-time matches: visits vary, the accounting below still holds
                            visits=report['configuration']['visits']
                            expected=retained+visits if budget=='new' else max(retained,visits)
                            assert entry['root_visits']==expected, 'Root visit budget mismatch'
                        assert entry['search']['new_simulations']==entry['root_visits']-retained, 'Visit accounting mismatch'
                    if report['configuration'].get('mode')=='head_to_head':
                        assert entry['model_key']==('47' if position['turn']==game['relative_color'] else '26'), 'Wrong side model'
                    moving=next(p for p in position['pieces'] if p['at']==entry['move']['from'])
                    played=engine.request('play',position=position,mv=entry['move'])
                    next_position=played['position']
                    count=0 if moving['kind']=='P' or len(next_position['pieces'])<len(position['pieces']) else count+1
                    assert count==next_position['halfmove']
                    position=next_position
                    physical_keys.append(physical_state_key(position,live_ep(engine,position)))
                assert position==game['final_position']
                status=engine.request('moves',position=position)['status']
                item={'case':game['case'],'color':game['relative_color'],'outcome':game['outcome'],
                    'plies':game['plies'],'status':status,'all_moves_and_final_position_exact':True,
                    'independent_halfmove_counter':count}
                if status['state']=='checkmate':
                    history=game['prefix']+[e['move'] for e in game['moves']]
                    icn=game['base_icn']+' '+'|'.join(map(move_token,history))
                    opponent=Apeiron(report['configuration']['opponent'],output.with_name(output.stem+f'-{len(result["reports"])}-{index}.log'))
                    try: answer=opponent.request(icn,10,report['configuration']['seed'],1)
                    finally: opponent.close()
                    item['opponent_also_returns_no_move']=answer['bestmove'] is None
                    assert item['opponent_also_returns_no_move'],'Checkmate disagreement'
                    if args.rules_probe:
                        answer=subprocess.run([args.rules_probe],input=icn+'\n',text=True,
                            capture_output=True,check=True,timeout=30)
                        probe=json.loads(answer.stdout)
                        item['opponent_rules_probe']=probe
                        assert probe['in_check'] and probe['legal_evasion_exists'] is False, 'Pinned mate/evasion disagreement: '+json.dumps(probe)
                        if probe['dead_draw'] or actual_rules_version == RULES_VERSION:
                            if official is None: official=OfficialMaterialProbe()
                            ref=official.request(position)
                            assert not ref['dead_draw'], 'Official material/mate disagreement'
                            item['official_mating_material_probe']=ref
                if status['reason']=='50-move rule': assert count>=100
                if status['reason']=='insufficient material':
                    assert args.rules_probe, 'Material draws require independent pinned validation'
                    history=game['prefix']+[e['move'] for e in game['moves']]
                    icn=game['base_icn']+' '+'|'.join(map(move_token,history))
                    answer=subprocess.run([args.rules_probe],input=icn+'\n',text=True,
                        capture_output=True,check=True,timeout=30)
                    probe=json.loads(answer.stdout)
                    item['pinned_insufficient_material_probe']=probe
                    if official is None: official=OfficialMaterialProbe()
                    ref=official.request(position)
                    assert ref['dead_draw'], 'Official material draw disagreement'
                    item['official_insufficient_material_probe']=ref
                if (args.rules_probe and game.get('error')==
                    'Opponent returned no move in a position our referee considers ongoing'):
                    history=game['prefix']+[e['move'] for e in game['moves']]
                    icn=game['base_icn']+' '+'|'.join(map(move_token,history))
                    answer=subprocess.run([args.rules_probe],input=icn+'\n',text=True,
                        capture_output=True,check=True,timeout=30)
                    item['no_move_rules_probe']=json.loads(answer.stdout)
                if status['reason']=='threefold repetition':
                    matches=[i-prefix_length for i in physical_matching_plies(physical_keys)]
                    assert len(matches)>=3, 'Fewer than three exact physical states'
                    item['independent_physical_repetition_plies']=matches
                    item['physical_state_sha256']=hashlib.sha256(physical_keys[-1].encode()).hexdigest()
                if game['outcome']=='wins': assert status['winner']==game['relative_color']
                if game['outcome']=='losses': assert status['winner'] is not None and status['winner']!=game['relative_color']
                if game['outcome']=='draws': assert status['state']=='draw' and status['winner'] is None
                record['games'].append(item)
            result['reports'].append(record)
            write(output,result)
        result['passed']=True;write(output,result);print(json.dumps(result),flush=True)
    finally:
        engine.close()
        if official is not None: official.close()


if __name__=='__main__': main()
