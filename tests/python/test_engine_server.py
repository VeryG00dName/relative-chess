"""CPU checks of the web engine service: job lifecycle, cancellation, status
while busy, GPU policy and Apeiron history reconstruction (tiny model)."""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))

from engine_server import Service, handler  # noqa: E402
from gpu_model import EMA, ModelConfig, RelativeTransformer  # noqa: E402
from http.server import ThreadingHTTPServer  # noqa: E402
from study import Engine, apeiron_binary, binary_path  # noqa: E402

CHECKPOINT = 'runs/tiny/model-0001.pt'
WEB_APEIRON = Path(os.environ.get('RELATIVE_CHESS_APEIRON_WEB',
                                 '/tmp/relative-chess-apeiron-web-target/release/relative-chess-apeiron-web'))


def presets():
    engine = Engine(binary_path())
    try:
        return {p['id']: p['position'] for p in engine.request('presets')['presets']}
    finally:
        engine.close()


class EngineServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        model = RelativeTransformer(ModelConfig(width=32, layers=1, heads=2, template_dim=8, policy_dim=16,
                                                policy_heads=2, policy_head_dim=4, policy_value_dim=4))
        model.save(cls.root / CHECKPOINT, ema=EMA(model, .99).state(), iteration=1, updates_done=3)
        cls.presets = presets()
        cls.service = Service(root=cls.root, gpu_policy='never')
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), handler(cls.service))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f'http://127.0.0.1:{cls.server.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.service.close()
        cls.directory.cleanup()

    def call(self, path, body=None, timeout=60):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data, {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def checkpoint_request(self, job, visits):
        return dict(job=job, engine=dict(kind='checkpoint', checkpoint=CHECKPOINT, visits=visits),
                    position=self.presets['classical'], seed=1, top=8)

    def background(self, body):
        out = {}
        thread = threading.Thread(target=lambda: out.update(reply=self.call('/search', body)))
        thread.start()
        return thread, out

    def wait_for(self, condition, seconds=30):
        end = time.time() + seconds
        while time.time() < end:
            if condition():
                return
            time.sleep(.02)
        self.fail('condition not reached')

    def test_listing_and_analysis_record(self):
        listed = self.call('/checkpoints')['checkpoints']
        self.assertEqual([c['path'] for c in listed], [CHECKPOINT])
        reply = self.call('/search', self.checkpoint_request(11, 24))
        self.assertFalse(reply['cancelled'])
        a = reply['analysis']
        self.assertEqual((a['kind'], a['device'], a['weights'], a['visits_requested']), ('checkpoint', 'cpu', 'ema', 24))
        self.assertEqual(a['root_visits'], 24)
        self.assertEqual(a['fresh_visits'] + a['retained_visits'], 24)
        self.assertEqual((a['perspective'], a['side']), ('side_to_move', 'white'))
        self.assertIsNone(a['moves_left_bonus'])  # this checkpoint has a fresh, untrained head
        visits = [c['visits'] for c in a['candidates']]
        self.assertEqual(visits, sorted(visits, reverse=True))
        self.assertEqual(a['candidates'][0]['visits'], max(visits))
        self.assertIn(a['mv'], [c['mv'] for c in a['candidates'] if c['visits'] == max(visits)])
        self.assertTrue(all(0 <= c['prior'] <= 1 for c in a['candidates']))
        self.assertTrue(-1 <= a['q'] <= 1 and -1 <= a['net'] <= 1)

    def owned(self, job, visits=24, role='analysis', client='test-tab', game='test-game'):
        return dict(self.checkpoint_request(job,visits),owner=dict(client=client,game=game,role=role),
                    base=self.presets['classical'],moves=[],line_mode='branches')

    def test_owned_puct_adds_fresh_visits_and_inspection_is_read_only(self):
        body=self.owned(101,32,game='accumulate')
        first=self.call('/search',body)['analysis']
        second=self.call('/search',dict(body,job=102,engine=dict(body['engine'],visits=16)))['analysis']
        self.assertEqual((second['retained_visits'],second['fresh_visits'],second['root_visits']),(32,16,48))
        self.assertEqual(first['tree']['id'],second['tree']['id'])
        self.assertTrue(second['tree']['reused'])
        self.assertGreaterEqual(second['depth']['tree_max_plies'],1)
        self.assertEqual(second['depth']['batch_mean_plies'],second['search_stats']['depth_sum']/16)
        args=dict(owner=body['owner'],tree_id=second['tree']['id'],generation=second['tree']['generation'],
                  position=body['position'],top=0,lines=5,pv_plies=8,line_mode='branches')
        view=self.call('/inspect',args)['analysis']
        self.assertEqual(view['root_visits'],48)
        self.assertEqual(view['search_stats'],second['search_stats'])
        self.assertTrue(all('evaluation' in v and 'line_plies' in v for v in view['variations']))
        third=self.call('/search',dict(body,job=103))['analysis']
        self.assertEqual((third['retained_visits'],third['root_visits']),(48,80))
        with self.assertRaises(urllib.error.HTTPError):self.call('/inspect',args)
        self.call('/reset',dict(owner=body['owner']))
        reset=self.call('/search',dict(body,job=104))['analysis']
        self.assertEqual(reset['retained_visits'],0)
        self.assertNotEqual(reset['tree']['id'],third['tree']['id'])

    def test_owned_sessions_isolate_tabs_settings_history_and_gumbel(self):
        body=self.owned(111,16,game='isolation')
        first=self.call('/search',body)['analysis']
        other=self.call('/search',dict(body,job=112,owner=dict(body['owner'],client='different-tab')))['analysis']
        changed=self.call('/search',dict(body,job=113,engine=dict(body['engine'],draw_score=0)))['analysis']
        self.assertEqual((other['retained_visits'],changed['retained_visits']),(0,0))
        self.assertNotEqual(first['tree']['id'],other['tree']['id'])
        different=dict(body,job=114,position=dict(body['position'],halfmove=1))
        self.assertEqual(self.call('/search',different)['analysis']['retained_visits'],0)
        g=dict(body,job=115,engine=dict(body['engine'],search='gumbel'))
        self.assertEqual(self.call('/search',g)['analysis']['retained_visits'],0)
        self.assertEqual(self.call('/search',dict(g,job=116))['analysis']['retained_visits'],0)

    def test_player_reuses_exact_committed_child(self):
        body=self.owned(121,64,role='white',game='promotion')
        first=self.call('/search',body)['analysis']
        candidate=next(c for c in first['candidates'] if c['visits']>0)
        mv=candidate['mv'];after=self.service.rules.request('play',position=body['position'],mv=mv)['position']
        # Twofold validation can remove visits; this non-repeating first ply keeps all of them.
        advanced=self.call('/search',dict(body,job=122,position=after,moves=[mv]))['analysis']
        self.assertEqual(advanced['retained_visits'],candidate['visits'])
        self.assertEqual(advanced['root_visits'],candidate['visits']+64)
        self.assertEqual(advanced['tree']['id'],first['tree']['id'])

    def test_owned_cancellation_preserves_a_resumable_tree(self):
        body=self.owned(131,5000,game='cancel-resume')
        thread,out=self.background(body)
        self.wait_for(lambda:(self.service.status()['current'] or {}).get('fresh_visits',0)>3)
        self.call('/cancel',dict(job=131));thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertTrue(out['reply']['cancelled'])
        resumed=self.call('/search',dict(body,job=132,engine=dict(body['engine'],visits=16)))['analysis']
        self.assertGreater(resumed['retained_visits'],0)
        self.assertEqual(resumed['fresh_visits'],16)

    def test_large_budget_validation_does_not_require_a_large_neural_search(self):
        from unittest.mock import patch
        from engine_server import NativePool
        original=NativePool.search
        for i,n in enumerate((8192,16384)):
            def small(pool,active,visits,*a,**kw):
                self.assertEqual(visits,n)
                return original(pool,active,4,*a,**kw)
            with patch.object(NativePool,'search',small):
                result=self.call('/search',self.checkpoint_request(141+i,n))['analysis']
                self.assertEqual(result['visits_requested'],n)
        with self.assertRaises(urllib.error.HTTPError):self.call('/search',self.checkpoint_request(143,16385))

    def test_cache_eviction_foreign_inspection_and_inference_failure(self):
        from unittest.mock import patch
        from engine_server import NativePool, project_script
        service=Service(root=self.root,gpu_policy='never',tree_cache_entries=1)
        try:
            a=self.owned(151,8,game='evict-a');b=self.owned(152,8,game='evict-b')
            first=service.search(a)['analysis']
            service.search(b)
            self.assertEqual(len(service.sessions.trees),1)
            second=service.search(dict(a,job=153))['analysis']
            self.assertEqual(second['retained_visits'],0)
            self.assertNotEqual(first['tree']['id'],second['tree']['id'])
            args=dict(tree_id=second['tree']['id'],generation=second['tree']['generation'],
                      owner=dict(a['owner'],client='foreign'),position=a['position'])
            with self.assertRaises(ValueError):service.inspect(args)
            with patch.object(NativePool,'respond',side_effect=RuntimeError('injected inference failure')):
                with self.assertRaises(RuntimeError):service.search(dict(a,job=154))
            self.assertEqual(len(service.sessions.trees),0)
            self.assertEqual(service.search(dict(a,job=155))['analysis']['retained_visits'],0)
            service.sessions.trees[next(iter(service.sessions.trees))].touched-=1000
            service.sessions.prune();self.assertEqual(len(service.sessions.trees),0)
        finally:service.close()
        root=Path('/projects/relative-chess')
        self.assertTrue(project_script(root.parent/'relative-chess-distill/scripts/gpu_train.py',root))
        self.assertFalse(project_script(root.parent/'other-project/scripts/gpu_train.py',root))

    def test_mate_line_value_and_terminal_root(self):
        body=dict(self.owned(161,8,game='mate-values'),position=self.presets['mate'])
        result=self.call('/search',body)['analysis']
        line=result['variations'][0]
        self.assertEqual(line['evaluation']['value'],1.)
        self.assertEqual(line['evaluation']['source'],'verified_mate')
        self.assertTrue(line['forced_from_root'])
        terminal=self.service.rules.request('play',position=body['position'],mv=line['moves'][0])['position']
        end=self.call('/search',dict(body,job=162,position=terminal))['analysis']
        self.assertIsNone(end['mv']);self.assertIsNotNone(end['terminal'])
        self.assertEqual(end['fresh_visits'],0)
        self.assertEqual(end['stop_reason'],'terminal')

    def test_memory_limit_returns_partial_completed_work_and_can_resume(self):
        service=Service(root=self.root,gpu_policy='never')
        try:
            service.tree_search_bytes=1
            body=self.owned(171,24,game='memory-limit')
            partial=service.search(body)['analysis']
            self.assertEqual(partial['stop_reason'],'memory_limit')
            self.assertFalse(partial['budget_complete'])
            self.assertGreater(partial['fresh_visits'],0)
            self.assertLess(partial['fresh_visits'],24)
            service.tree_search_bytes=4096<<20
            resumed=service.search(dict(body,job=172))['analysis']
            self.assertEqual(resumed['retained_visits'],partial['root_visits'])
            self.assertEqual(resumed['fresh_visits'],24)
            service.tree_search_bytes=1
            exact=self.owned(173,1,game='limit-on-final-visit')
            completed=service.search(exact)['analysis']
            self.assertEqual(completed['fresh_visits'],1)
            self.assertTrue(completed['budget_complete'])
            self.assertEqual(completed['stop_reason'],'completed')
        finally:service.close()

    def test_time_limit_plays_on_time_keeps_its_tree_and_can_be_cancelled(self):
        def timed(job, milliseconds, **k):
            body=self.owned(job,24,game='timed');body['engine'].update(milliseconds=milliseconds,leaves=8,**k);return body
        first=self.service.search(timed(181,400))['analysis']
        self.assertEqual((first['stop_reason'],first['budget_complete'],first['visits_requested'],first['milliseconds']),('time_limit',True,None,400))
        self.assertIsNotNone(first['mv']);self.assertGreater(first['fresh_visits'],24)  # `visits` is not the limit
        self.assertLess(first['seconds'],.8)
        longer=self.service.search(timed(182,800))['analysis']
        self.assertEqual(longer['retained_visits'],first['root_visits'])
        self.assertGreater(longer['seconds'],first['seconds'])
        shortest=self.service.search(timed(183,10))['analysis']
        self.assertGreater(shortest['fresh_visits'],0)  # always at least one wave
        by_visits=self.service.search(timed(184,0))['analysis']
        self.assertEqual((by_visits['fresh_visits'],by_visits['stop_reason']),(24,'completed'))
        with self.assertRaisesRegex(ValueError,'PUCT'):self.service.search(timed(185,400,search='gumbel'))
        with self.assertRaisesRegex(ValueError,'10..60000'):self.service.search(timed(186,5))
        thread,out=self.background(timed(187,30000));self.wait_for(lambda:(self.service.current or {}).get('fresh_visits',0)>0)
        begin=time.time();self.call('/cancel',dict(job=187));thread.join(10)
        self.assertTrue(out['reply']['cancelled']);self.assertLess(time.time()-begin,3)

    def test_full_16384_fresh_visits_on_retained_tree_above_idle_cache_budget(self):
        from copy import deepcopy
        from unittest.mock import patch
        import numpy as np
        class UniformEvaluator:
            def evaluate_bucketed(self,event):
                counts=event['counts'];n=len(counts)
                priors=np.zeros((n,max(counts,default=0)),np.float32)
                for i,k in enumerate(counts):
                    if k:priors[i,:k]=1/k
                return priors,*[np.zeros(n,np.float32) for _ in range(3)]
        service=Service(root=self.root,gpu_policy='never',tree_cache_mib=1)
        try:
            position=deepcopy(self.presets['classical'])
            position['pieces']=[p for p in position['pieces'] if p['kind']=='K' or
                (p['color']=='white' and p['kind']=='R') or
                (p['color']=='black' and p['kind']=='N' and p['at']['x']=='2')]
            position['castling']=''
            body=dict(self.owned(181,16384,game='full-large-budget'),position=position,base=position)
            body['engine']=dict(body['engine'],leaves=16)
            info=dict(checkpoint_sha256='f'*64,moves_left_head=False,iteration=1,updates=3,ema=True)
            # Real native PUCT, uniform predictions. Simulate a process estimate
            # above the former 512 MiB stop without allocating dummy memory.
            with patch.object(service,'evaluator',return_value=(UniformEvaluator(),info)), \
                 patch('engine_server.native.live_tree',return_value=(0,(600<<20)//128)):
                first=service.search(body)['analysis']
                self.assertGreater(first['tree']['estimated_bytes'],service.sessions.max_bytes)
                second=service.search(dict(body,job=182))['analysis']
            self.assertEqual(first['fresh_visits'],16384)
            self.assertEqual((second['retained_visits'],second['fresh_visits'],second['root_visits']),
                             (16384,16384,32768))
            self.assertTrue(second['budget_complete'])
            self.assertEqual(second['stop_reason'],'completed')
            self.assertEqual(first['tree']['id'],second['tree']['id'])
        finally:service.close()

    def test_search_memory_pressure_evicts_inactive_tree_before_stopping(self):
        from unittest.mock import patch
        service=Service(root=self.root,gpu_policy='never',tree_search_mib=1)
        try:
            service.search(self.owned(191,8,game='inactive-memory'))
            def estimate():
                return (0,32768 if len(service.sessions.trees)>1 else 0)
            with patch('engine_server.native.live_tree',side_effect=estimate):
                a=service.search(self.owned(192,16,game='active-memory'))['analysis']
            self.assertEqual(a['fresh_visits'],16)
            self.assertEqual(a['stop_reason'],'completed')
            self.assertEqual(len(service.sessions.trees),1)
        finally:service.close()

    def test_gumbel_search_without_noise_is_deterministic_and_reports_its_target(self):
        body = self.checkpoint_request(12, 32)
        body['engine']['search'] = 'gumbel'
        first, second = (self.call('/search', dict(body, job=j))['analysis'] for j in (12, 13))
        self.assertEqual((first['search'], first['root_visits'], first['retained_visits']), ('gumbel', 32, 0))
        self.assertEqual(first['considered'], min(16, first['action_count']))
        self.assertEqual((first['mv'], first['candidates']), (second['mv'], second['candidates']))  # no noise
        improved = [c['improved'] for c in first['candidates']]
        self.assertTrue(all(0 < p < 1 for p in improved) and sum(improved) <= 1 + 1e-9)
        self.assertIn(first['mv'], [c['mv'] for c in first['candidates']])
        puct = self.call('/search', self.checkpoint_request(14, 32))['analysis']
        self.assertEqual(puct['search'], 'puct')
        self.assertTrue(all('improved' not in c for c in puct['candidates']))
        with self.assertRaises(urllib.error.HTTPError):
            self.call('/search', dict(body, job=15, engine=dict(body['engine'], search='alpha')))

    def test_cancel_running_search_while_status_stays_responsive(self):
        thread, out = self.background(self.checkpoint_request(21, 5000))
        self.wait_for(lambda: (self.service.status()['current'] or {}).get('waves', 0) > 3)
        start = time.perf_counter()
        status = self.call('/status', timeout=2)
        self.assertLess(time.perf_counter() - start, 1)  # never waits for the search lock
        self.assertEqual((status['current']['job'], status['current']['visits']), (21, 5000))
        self.assertEqual(self.call('/cancel', dict(job=21)), dict(cancelled=True, running=True))
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertEqual(out['reply'], dict(job=21, cancelled=True))
        self.assertIsNone(self.service.status()['current'])

    def test_cancel_while_queued(self):
        self.service.search_lock.acquire()
        try:
            thread, out = self.background(self.checkpoint_request(31, 16))
            self.wait_for(lambda: self.service.status()['queued'] == 1)
            self.call('/cancel', dict(job=31))
        finally:
            self.service.search_lock.release()
        thread.join(10)
        self.assertEqual(out['reply'], dict(job=31, cancelled=True))
        self.assertNotIn(31, self.service.cancelled)

    def test_gpu_policy(self):
        busy = Service(root=self.root, gpu_policy='idle', gpu_jobs=lambda: ['gpu_train.py (pid 1)'])
        idle = Service(root=self.root, gpu_policy='idle', gpu_jobs=lambda: [])
        try:
            self.assertEqual(busy.device(), ('cpu', 'training/evaluation is using the GPU'))
            self.assertEqual(idle.device(), ('cpu', 'CUDA unavailable'))  # CUDA hidden in CPU tests
        finally:
            busy.close()
            idle.close()

    def test_all_choices_and_real_continuations_are_exported_with_explicit_limits(self):
        body=self.checkpoint_request(51,64)
        body.update(top=0,lines=0,pv_plies=0)
        a=self.call('/search',body)['analysis']
        self.assertTrue(a['pv_available'])
        self.assertTrue(a['candidates_complete'])
        self.assertEqual(len(a['candidates']),a['action_count'])
        self.assertGreater(len(a['candidates']),8)
        self.assertEqual(a['root_expanded'],sum(c['visits']>0 for c in a['candidates']))
        self.assertGreater(a['nodes'],1)
        self.assertEqual(a['variations'][0]['moves'][0],a['mv'])
        for variation in a['variations']:
            position=body['position']
            for mv in variation['moves']:
                position=self.service.rules.request('play',position=position,mv=mv)['position']
        b=self.call('/search',dict(body,job=52,top=2,lines=1,pv_plies=1))['analysis']
        self.assertEqual(len(b['candidates']),2)
        self.assertFalse(b['candidates_complete'])
        self.assertEqual(len(b['variations']),1)
        self.assertEqual(len(b['variations'][0]['moves']),1)
        self.assertEqual(b['inspection_limits'],dict(top=2,lines=1,pv_plies=1))

    def test_inspection_preserves_search_and_subsequent_continuation(self):
        from engine_server import GUMBEL, NativePool
        evaluator, _ = self.service.evaluator(CHECKPOINT, 'cpu')
        for gumbel in (None, GUMBEL):
            pools = [NativePool([self.presets['classical']], 99, evaluator, gumbel=gumbel) for _ in range(2)]
            try:
                for pool in pools:
                    pool.search([True], 64)
                inspected, control = (p.session for p in pools)
                before = (inspected.root_records([True]), inspected.stats(), inspected.eval_results(), inspected.root_priors())
                details = json.loads(inspected.inspect_search(top=0, lines=0, pv_plies=0))
                self.assertEqual(details['candidates'][0]['visits'], max(c['visits'] for c in details['candidates']))
                with self.assertRaises(ValueError):
                    inspected.inspect_search(root=1)
                self.assertEqual(before, (inspected.root_records([True]), inspected.stats(), inspected.eval_results(), inspected.root_priors()))
                if gumbel:  # Gumbel starts a new search only after advancing to fresh roots.
                    move = json.loads(inspected.eval_results())[0]['mv']
                    before = self.presets['classical']
                    after = self.service.rules.request('play', position=before, mv=move)['position']
                    moves = [dict(before=before, mv=move, after=after)]
                    for pool in pools:
                        pool.accept(moves, reuse=False)
                for pool in pools:
                    pool.search([True], 128)
                self.assertEqual(inspected.root_records([True]), control.root_records([True]))
                self.assertEqual(inspected.eval_results(), control.eval_results())
            finally:
                for pool in pools:
                    pool.close()

    def test_pinned_apeiron_web_lines_and_statistics(self):
        if not WEB_APEIRON.exists():self.skipTest('web analysis adapter not built')
        a=self.call('/search',dict(job=61,engine=dict(kind='apeiron',level=8,milliseconds=500,depth=3,multipv=3),
                                   position=self.presets['classical'],seed=2,pv_plies=12))['analysis']
        self.assertTrue(a['pv_available'])
        self.assertGreater(a['nodes'],0)
        self.assertGreaterEqual(len(a['variations']),2)
        self.assertEqual(a['variations'][0]['moves'][0],a['mv'])
        for line in a['variations']:
            position=self.presets['classical']
            for mv in line['moves']:
                position=self.service.rules.request('play',position=position,mv=mv)['position']

    def test_apeiron_versions_switch_and_report_their_build(self):
        listed = self.call('/apeiron')
        versions = {v['version']: v for v in listed['versions']}
        self.assertTrue(versions[listed['default']]['series'])
        other = next((v for v, b in versions.items() if not b['series'] and b['available']), None)
        if other is None:
            self.skipTest('no second pinned Apeiron build')
        body = dict(engine=dict(kind='apeiron', level=8, milliseconds=500, depth=3), position=self.presets['classical'], seed=2)
        a = self.call('/search', dict(body, job=71, engine=dict(body['engine'], version=other)))['analysis']
        self.assertEqual(a['version'], other)
        self.assertTrue(a['commit'] and other in self.service.apeiron_builds
                        and self.service.apeiron_builds[other]['commit'].startswith(a['commit']))
        b = self.call('/search', dict(body, job=72))['analysis']  # no version: the evaluation pin
        self.assertEqual(b['version'], listed['default'])
        self.assertNotEqual(a['commit'], b['commit'])
        with self.assertRaises(Exception):
            self.call('/search', dict(body, job=73, engine=dict(body['engine'], version='0.0.0')))

    def test_apeiron_line_limit_and_compressed_coordinates(self):
        if not WEB_APEIRON.exists():
            self.skipTest('web analysis adapter not built')
        body = dict(job=62, engine=dict(kind='apeiron', level=8, milliseconds=500, depth=3),
                    position=self.presets['classical'], seed=3, pv_plies=1)
        limited = self.call('/search', body)['analysis']
        self.assertEqual(len(limited['principal_variation']), 1)
        self.assertEqual(limited['variations'][0]['stop'], 'display_limit')
        shifted = json.loads(json.dumps(self.presets['classical']))
        offset = 10 ** 15  # needs Apeiron compression, within our referee's signed i64 range
        shifted['castling'] = ''
        for piece in shifted['pieces']:
            piece['at']['x'] = str(int(piece['at']['x']) + offset)
        a = self.call('/search', dict(body, job=63, position=shifted, pv_plies=0))['analysis']
        self.assertTrue(a['principal_variation'])
        self.assertGreater(int(a['principal_variation'][0]['from']['x']), offset)
        for mv in a['principal_variation']:
            shifted = self.service.rules.request('play', position=shifted, mv=mv)['position']

    def test_apeiron_history_reconstruction(self):
        start = self.presets['classical']
        moves = [{'from': {'x': '7', 'y': '1'}, 'to': {'x': '6', 'y': '3'}},
                 {'from': {'x': '7', 'y': '8'}, 'to': {'x': '6', 'y': '6'}}]
        rules = Engine(binary_path())
        try:
            position = start
            for mv in moves:
                position = rules.request('play', position=position, mv=mv)['position']
        finally:
            rules.close()
        icn, full = self.service.icn(position, start, moves)
        self.assertTrue(full)
        self.assertTrue(icn.endswith(' 7,1>6,3|7,8>6,6'))
        self.assertEqual(self.service.icn(position, start, moves[:1])[1], False)  # line does not reach it
        self.assertEqual(self.service.icn(position, position, [])[1], False)       # start carries history
        self.assertEqual(self.service.icn(start, None, [])[1], True)               # fresh setup, no history

    @unittest.skipUnless(Path(apeiron_binary()).exists(), 'pinned Apeiron binary not built')
    def test_cancel_apeiron_request(self):
        body = dict(job=41, engine=dict(kind='apeiron', level=8, milliseconds=5000),
                    position=self.presets['classical'], seed=1)
        thread, out = self.background(body)
        self.wait_for(lambda: (self.service.status()['current'] or {}).get('kind') == 'apeiron')
        time.sleep(.3)
        start = time.perf_counter()
        self.call('/cancel', dict(job=41))
        thread.join(10)
        self.assertLess(time.perf_counter() - start, 3)
        self.assertEqual(out['reply'], dict(job=41, cancelled=True))
        reply = self.call('/search', dict(body, job=42, engine=dict(kind='apeiron', level=1, milliseconds=100)))
        self.assertEqual(reply['analysis']['level'], 1)  # a fresh process answers the next request


if __name__ == '__main__':
    unittest.main()
