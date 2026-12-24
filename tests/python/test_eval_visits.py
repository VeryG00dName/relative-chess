"""Evaluation-only new-visit budgets, including unequal retained/inactive roots."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))

from eval_native import NativePool
from gpu_model import Evaluator
from study import Engine, binary_path
from tests.python.test_native_transport import small_model


class EvaluationVisitsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)
        cls.model=small_model()
        cls.engine=Engine(binary_path())
        cls.start=next(p['position'] for p in cls.engine.request('presets')['presets'] if p['id']=='classical')

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def pool(self,n=1,gumbel=None):
        pool=NativePool([self.start]*n,42,Evaluator(self.model,'cpu',False),gumbel=gumbel)
        self.addCleanup(pool.close)
        return pool

    def test_new_budget_adds_to_each_root_and_preserves_inactive_roots(self):
        for leaves in (1,4):
            with self.subTest(leaves=leaves):
                pool=self.pool(3)
                initial=pool.search([True,False,True],32,leaves=leaves)
                move=initial[0]['mv']
                after=self.engine.request('play',position=self.start,mv=move)['position']
                promotion=pool.accept([dict(before=self.start,mv=move,after=after),None,None])[0]
                self.assertTrue(promotion['reused'])
                self.assertGreater(promotion['retained_visits'],0)
                before=pool.session.root_visits()
                found=pool.search([True,True,False],11,leaves=leaves,visit_budget='new')
                for i in (0,1):
                    self.assertEqual(found[i]['retained_visits'],before[i])
                    self.assertEqual(found[i]['root_visits'],before[i]+11)
                    self.assertEqual(found[i]['search']['new_simulations'],11)
                self.assertEqual(pool.session.root_visits()[2],before[2])
                # A requested budget smaller than retained work still adds visits.
                again=pool.search([True,False,False],3,leaves=leaves,visit_budget='new')[0]
                self.assertEqual(again['retained_visits'],found[0]['root_visits'])
                self.assertEqual(again['root_visits'],found[0]['root_visits']+3)
                self.assertEqual(again['search']['new_simulations'],3)

    def test_legacy_total_budget_and_fresh_search_parity(self):
        for leaves in (1,4):
            with self.subTest(leaves=leaves):
                total,new=self.pool(),self.pool()
                a=total.search([True],24,leaves=leaves,visit_budget='total')
                b=new.search([True],24,leaves=leaves,visit_budget='new')
                self.assertEqual(a,b)
                self.assertEqual(json.loads(total.session.root_records([True])),
                                 json.loads(new.session.root_records([True])))
                same=total.search([True],24,leaves=leaves,visit_budget='total')[0]
                self.assertEqual(same['root_visits'],24)
                self.assertEqual(same['search']['new_simulations'],0)

    def test_fresh_gumbel_is_identical_under_both_budget_labels(self):
        for leaves in (1,4):
            with self.subTest(leaves=leaves):
                gumbel=dict(considered=16,c_visit=50.,c_scale=1.)
                a,b=self.pool(gumbel=gumbel),self.pool(gumbel=gumbel)
                old=a.search([True],32,leaves=leaves,visit_budget='total')
                new=b.search([True],32,leaves=leaves,visit_budget='new')
                self.assertEqual(old,new)
                self.assertEqual(json.loads(a.session.root_records([True])),
                                 json.loads(b.session.root_records([True])))

    def test_separate_level_pools_preserve_deterministic_search(self):
        """Compare real CPU model/native responses across combined/split pools.

        Exact moves, visit allocation and tree structure must match; CPU FP32
        priors/values may differ slightly across inference batch layouts.
        """
        import math
        move={'from':{'x':'5','y':'2'},'to':{'x':'5','y':'4'}}
        after=self.engine.request('play',position=self.start,mv=move)['position']
        positions=[self.start,after]
        differences=[]
        def compare(a,b):
            if isinstance(a,dict):
                self.assertEqual(a.keys(),b.keys())
                for key in a:compare(a[key],b[key])
            elif isinstance(a,list):
                self.assertEqual(len(a),len(b))
                for x,y in zip(a,b):compare(x,y)
            elif isinstance(a,float):
                differences.append(abs(a-b))
                self.assertTrue(math.isclose(a,b,rel_tol=3e-6,abs_tol=3e-6),(a,b))
            else:self.assertEqual(a,b)
        for gumbel,leaves in ((None,4),(dict(considered=16,c_visit=50.,c_scale=1.),16)):
            combined=NativePool(positions,42,Evaluator(self.model,'cpu',False),gumbel=gumbel)
            separate=[]
            try:
                results=combined.search([True,True],64,leaves=leaves,visit_budget='new')
                trees=json.loads(combined.session.root_records([True,True]))
                for i,position in enumerate(positions):
                    pool=NativePool([position],42,Evaluator(self.model,'cpu',False),gumbel=gumbel)
                    separate.append(pool)
                    result=pool.search([True],64,leaves=leaves,visit_budget='new')[0]
                    tree=json.loads(pool.session.root_records([True]))[0]
                    compare(results[i],result)
                    compare(trees[i],tree)
            finally:
                combined.close()
                for pool in separate:pool.close()
        maximum=max(differences,default=0.)
        print(f'combined/split CPU native search: maximum float difference {maximum:.9g}',flush=True)
        if os.environ.get('RELATIVE_CHESS_EVAL_LEVEL_PROOF'):
            Path(os.environ['RELATIVE_CHESS_EVAL_LEVEL_PROOF']).write_text(json.dumps(dict(
                device='cpu',roots=2,visits=64,puct_leaves=4,gumbel_leaves=16,
                max_absolute_float_difference=maximum,absolute_tolerance=3e-6,relative_tolerance=3e-6,
                moves_visits_and_tree_structure='exact',full_round_gpu_parity=False),indent=2)+'\n')

    def test_reject_invalid_budget_before_search(self):
        pool=self.pool()
        for budget,visits in (('invalid',10),('new',0),('new',-1)):
            with self.assertRaises(ValueError):
                pool.search([True],visits,visit_budget=budget)

    def test_independent_verifier_accepts_new_and_legacy_and_rejects_wrong_count(self):
        # Replaying a real one-ply recorded game exercises the verifier's own
        # arithmetic, independently of the search-side assertion.
        from eval_apeiron import sha256, position_to_icn
        from gpu_rules import RULES_VERSION
        move={'from':{'x':'5','y':'2'},'to':{'x':'5','y':'4'}}
        after=self.engine.request('play',position=self.start,mv=move)['position']
        entry=dict(player='relative',move=move,retained_visits=7,root_visits=18,
                   search=dict(new_simulations=11))
        game=dict(case='start',relative_color='white',initial_position=self.start,
                  base_position=self.start,base_icn=position_to_icn(self.start),prefix=[],
                  outcome='capped',termination='ply_limit',moves=[entry],plies=1,final_position=after)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            checkpoint=path/'checkpoint';checkpoint.write_bytes(b'unchanged fixture')
            report=dict(state='completed',checkpoint_unchanged=True,rules_version=RULES_VERSION,
                        checkpoint_sha256_before=sha256(checkpoint),games=[game],
                        configuration=dict(checkpoint=str(checkpoint),binary=binary_path(),
                                           tree_reuse=True,visits=11,visit_budget='new'))
            for case,budget,total,fresh,expected in (
                    ('new','new',18,11,0),('legacy',None,11,4,0),('bad','new',11,4,1)):
                if budget is None:report['configuration'].pop('visit_budget',None)
                else:report['configuration']['visit_budget']=budget
                entry.update(root_visits=total,search=dict(new_simulations=fresh))
                name=path/(case+'.json');name.write_text(json.dumps(report))
                result=subprocess.run([sys.executable,'scripts/eval_apeiron_verify.py',
                    '--report',str(name),'--output',str(path/(case+'-verified.json')),
                    '--allow-live-training'],
                    cwd=ROOT,capture_output=True,text=True,timeout=30)
                self.assertEqual(result.returncode,expected,result.stdout+result.stderr)
                if not expected:self.assertTrue(json.loads((path/(case+'-verified.json')).read_text())['passed'])
                else:self.assertIn('Root visit budget mismatch',result.stderr)
