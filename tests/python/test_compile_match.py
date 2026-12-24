"""The compiler match driver preserves pairing, perspective and exact budgets."""
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))


class CompileMatchDriverTest(unittest.TestCase):
    def test_color_pairs_budget_and_rule_verified_outcomes(self):
        from gpu_model import ModelConfig,RelativeTransformer
        from study import Engine,binary_path
        engine=Engine(binary_path())
        try:mate=next(p for p in engine.request('presets')['presets'] if p['id']=='mate')
        finally:engine.close()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);checkpoint=root/'model.pt';suite=root/'suite.json';out=root/'eval'
            RelativeTransformer(ModelConfig(width=32,layers=1,heads=2,template_dim=8,policy_dim=16,
                policy_heads=2,policy_head_dim=4,policy_value_dim=4)).save(checkpoint)
            suite.write_text(json.dumps(dict(cases=[dict(name='mate',position=mate['position'])])))
            result=subprocess.run([sys.executable,str(ROOT/'scripts/eval_compile_match.py'),
                '--checkpoint',str(checkpoint),'--suite',str(suite),'--output',str(out),
                '--search','puct','gumbel','--device','cpu','--visits','4','--plies','4','--cases','1'],
                cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr[-3000:])
            for search in ('puct','gumbel'):
                report=json.loads((out/search/'report.json').read_text())
                self.assertEqual(report['summary']['wins'],1);self.assertEqual(report['summary']['losses'],1)
                self.assertEqual(report['summary']['errors'],0)
                self.assertEqual({g['relative_color'] for g in report['games']},{'white','black'})
                for game in report['games']:
                    self.assertEqual(game['plies'],1)
                    self.assertEqual(game['moves'][0]['search']['new_simulations'],4)
                    self.assertEqual(game['moves'][0]['model_key'],
                        'compiled' if game['relative_color']=='white' else 'uncompiled')
                self.assertTrue(json.loads((out/search/'verified.json').read_text())['passed'])
            # An interrupted cohort retains completed games byte-for-byte,
            # validates them, and runs only missing color/opening pairs.
            from eval_apeiron import summarize
            partial=root/'partial';(partial/'puct').mkdir(parents=True)
            (partial/'suite.json').write_text((out/'suite.json').read_text())
            original=json.loads((out/'puct/report.json').read_text())
            first=original['games'][0]
            original.update(state='running',games=[first],summary=summarize([first]))
            (partial/'puct/report.json').write_text(json.dumps(original))
            retried=root/'retry'
            command=[sys.executable,str(ROOT/'scripts/eval_compile_match.py'),'--checkpoint',str(checkpoint),
                '--suite',str(suite),'--output',str(retried),'--continue-from',str(partial),
                '--search','puct','--device','cpu','--visits','4','--plies','4','--cases','1']
            retry=subprocess.run(command,cwd=ROOT,env=dict(os.environ,OMP_NUM_THREADS='1'),
                                 capture_output=True,text=True,timeout=60)
            self.assertEqual(retry.returncode,0,retry.stderr[-3000:])
            resumed=json.loads((retried/'puct/report.json').read_text())
            self.assertEqual(resumed['games'][0],first)
            self.assertEqual(resumed['continuation']['retained_games'],1)
            self.assertEqual(resumed['continuation']['restarted_games'],1)
            self.assertEqual(resumed['summary']['wins'],1);self.assertEqual(resumed['summary']['losses'],1)
            self.assertTrue(json.loads((retried/'puct/retained-source-verified.json').read_text())['passed'])

    def test_caps_remain_unresolved(self):
        from gpu_model import ModelConfig,RelativeTransformer
        from study import Engine,binary_path
        engine=Engine(binary_path())
        try:start=next(p['position'] for p in engine.request('presets')['presets'] if p['id']=='classical')
        finally:engine.close()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);checkpoint=root/'model.pt';suite=root/'suite.json';out=root/'eval'
            RelativeTransformer(ModelConfig(width=32,layers=1,heads=2,template_dim=8,policy_dim=16,
                policy_heads=2,policy_head_dim=4,policy_value_dim=4)).save(checkpoint)
            suite.write_text(json.dumps(dict(cases=[dict(name='start',position=start)])))
            r=subprocess.run([sys.executable,str(ROOT/'scripts/eval_compile_match.py'),
                '--checkpoint',str(checkpoint),'--suite',str(suite),'--output',str(out),'--search','puct',
                '--device','cpu','--visits','2','--plies','1','--cases','1'],cwd=ROOT,
                env=dict(os.environ,OMP_NUM_THREADS='1'),capture_output=True,text=True,timeout=60)
            self.assertEqual(r.returncode,0,r.stderr[-3000:])
            summary=json.loads((out/'puct/report.json').read_text())['summary']
            self.assertEqual(summary['capped'],2);self.assertEqual(summary['draws'],0)
            self.assertEqual(summary['all_games_score_bounds'],[0.,1.])

    def test_pending_games_are_unresolved_in_planned_score_bounds(self):
        from eval_compile_match import match_summary
        summary=match_summary([{'outcome':'wins'},{'outcome':'losses'}]+[{'outcome':'draws'}]*4,12)
        self.assertEqual(summary['pending'],6)
        self.assertEqual(summary['completed_score_fraction'],.5)
        self.assertEqual(summary['all_games_score_bounds'],[.25,.75])
