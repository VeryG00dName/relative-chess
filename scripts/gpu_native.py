"""Native owned feature arrays, with the existing Python PUCT search unchanged."""
import json
import time
import torch
import relative_chess_native
from gpu_selfplay import Rules
from gpu_rules import RULES_VERSION
from gpu_schema import SCHEMA, RESOLVER_VERSION


class NativeRules(Rules):
    def __init__(self, engine, seed=42, verify_mate=False):
        super().__init__(engine, seed, verify_mate)
        if relative_chess_native.TRANSPORT_SCHEMA != 1:
            raise ValueError('Unsupported native transport schema')
        if getattr(relative_chess_native, 'TENSOR_SCHEMA', 1) != SCHEMA:
            raise ValueError('Native extension has older input features; rebuild/install it while workers are stopped')
        if getattr(relative_chess_native, 'RESOLVER_VERSION', None) != RESOLVER_VERSION:
            raise ValueError('Native extension has an incompatible move resolver')
        if getattr(relative_chess_native, 'RULES_VERSION', None) != RULES_VERSION:
            raise ValueError('Native extension has older terminal rules; rebuild/install it while workers are stopped')
        identity = engine.request('presets')
        if identity.get('rules_version') != RULES_VERSION:
            raise ValueError('Native extension and protocol referee use different terminal rules')
        if identity.get('tensor_schema', 1) != SCHEMA:
            raise ValueError('Native extension and protocol binary use different input features')
        if identity.get('resolver_version') != RESOLVER_VERSION:
            raise ValueError('Native extension and protocol binary use different move resolvers')

    def __call__(self, items):
        result = []
        start = time.perf_counter()
        for offset in range(0,len(items),64):
            chunk = items[offset:offset+64]
            if self.verify_mate:
                chunk = [dict(item,verify_mate=True) for item in chunk]
            encoded = relative_chess_native.encode(json.dumps(chunk,separators=(',',':')),self.seed)
            for metadata, arrays in encoded:
                item = json.loads(metadata)
                item['tensors'] = {key:(value if key=='schema' else torch.from_numpy(value))
                                   for key,value in arrays.items()}
                result.append(item)
            self.calls += 1
            self.positions += len(chunk)
        self.seconds += time.perf_counter()-start
        self.mate_checks += sum(x['mate_checks'] for x in result)
        self.mate_witnesses += sum(x['mate_in_one'] is not None for x in result)
        self.mate_check_seconds += sum(x['mate_check_ms'] for x in result)/1000.
        return result
