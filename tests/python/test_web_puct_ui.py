"""Opt-in jsdom integration using CPU-only servers owned by this test."""
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
import urllib.request


@unittest.skipUnless(os.environ.get('RELATIVE_CHESS_WEB_UI_TESTS') == '1', 'Opt-in browser dependencies')
class WebPuctUiTest(unittest.TestCase):
    def test_retained_analysis_inspection_reset_and_exact_mate(self):
        import sys
        root=Path(__file__).resolve().parents[2]
        sys.path.insert(0,str(root/'scripts'))
        from engine_server import Service, handler
        from gpu_model import EMA, ModelConfig, RelativeTransformer
        from study import binary_path
        node=os.environ['RELATIVE_CHESS_TEST_NODE']
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp)
            model=RelativeTransformer(ModelConfig(width=32,layers=1,heads=2,template_dim=8,policy_dim=16,
                                                  policy_heads=2,policy_head_dim=4,policy_value_dim=4))
            model.save(directory/'runs/tiny/model-0001.pt',ema=EMA(model,.99).state(),iteration=1,updates_done=3)
            service=Service(root=directory,gpu_policy='never')
            server=ThreadingHTTPServer(('127.0.0.1',0),handler(service))
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
            referee=subprocess.Popen([binary_path(),'serve','--port',str(port)],cwd=root,
                                     stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                base=f'http://127.0.0.1:{port}'
                for _ in range(100):
                    try:urllib.request.urlopen(base,timeout=1).close();break
                    except OSError:time.sleep(.03)
                env=dict(os.environ,REFEREE_URL=base,TEST_ENGINE_URL=f'http://127.0.0.1:{server.server_address[1]}')
                result=subprocess.run([node,'tests/web/puct_smoke.js'],cwd=root,env=env,text=True,
                                      stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=90)
                print(result.stdout,flush=True)
                self.assertEqual(result.returncode,0,result.stdout)
            finally:
                referee.terminate();referee.wait(timeout=5)
                server.shutdown();server.server_close();service.close()
