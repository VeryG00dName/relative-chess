"""Phase-level allocation accounting for persistent training workers."""
import ctypes
import os
from pathlib import Path

import torch
import relative_chess_native as native


class _Mallinfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_size_t) for name in
                ('arena', 'ordblks', 'smblks', 'hblks', 'hblkhd', 'usmblks', 'fsmblks',
                 'uordblks', 'fordblks', 'keepcost')]


def snapshot(actor=None):
    """Separate live allocations, reusable allocator space and bounded graphs.
    This observes memory; it imposes no RSS or allocator limits."""
    result = {}
    try:
        result['rss_bytes'] = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        libc = ctypes.CDLL(None)
        libc.mallinfo2.restype = _Mallinfo
        heap = libc.mallinfo2()
        result['host_heap'] = dict(used=heap.uordblks, free=heap.fordblks, mapped=heap.hblkhd)
    except (OSError, AttributeError):
        pass
    try:
        fields = ('MemAvailable', 'MemFree', 'Cached', 'Dirty', 'Writeback', 'AnonPages', 'SwapFree')
        result['system_memory_bytes'] = {
            name: int(value.split()[0]) * 1024
            for line in Path('/proc/meminfo').read_text().splitlines()
            for name, value in [line.split(':', 1)] if name in fields}
    except (OSError, ValueError):
        pass
    if hasattr(native, 'live_tree'):
        nodes, actions = native.live_tree()
        queued, done = native.deferred_drops()
        result['native'] = dict(nodes=nodes, actions=actions, deferred=queued - done)
    if torch.cuda.is_initialized():
        stats = torch.cuda.memory_stats()
        result['cuda'] = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                              inactive_split=stats.get('inactive_split_bytes.all.current', 0))
        host = getattr(torch.cuda.memory, 'host_memory_stats', None)
        if host:
            # Keep the raw counters for audit. This installed Torch build's
            # active_* counters do not reliably decrement on the no-event
            # free path (100 freed 1KiB tensors still report 100 active).
            # allocated_bytes measures backing storage; check it alongside RSS.
            result['pinned'] = {k: v for k, v in host().items() if k.endswith('.current')}
    if actor is not None and hasattr(actor, 'policy_cache'):
        result['graphs'] = dict(trunk=len(actor.cache), trunk_bytes=actor.cache_bytes,
                                policy=len(actor.policy_cache),
                                policy_captures=actor.policy_graph_stats.get('captures', 0))
    if actor is not None and hasattr(actor, '_native_worker_pools'):
        result['owned_native_worker_pools'] = sum(len(pools) for _, pools in actor._native_worker_pools.values())
    return result
