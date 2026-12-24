#!/usr/bin/env python3
"""Run one offline GPU job with desktop/Windows memory limits and fail-closed telemetry.

The child must call configure_cuda_limit() before its first CUDA allocation.
PyTorch's allocator limit prevents large reservations; this independent parent
also watches Windows shared GPU memory, host availability and process-tree RSS.
No production-run changes, driver settings or Windows settings are made.
"""
import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time

GIB = 2**30


def child_command(command, parent_pid):
    """Exec in the same PID after binding lifetime to the guard (no fork hook)."""
    return [sys.executable, str(Path(__file__).resolve()), '--guard-child', str(parent_pid), '--', *command]


def run_guard_child(arguments):
    import ctypes
    parent = int(arguments[0])
    command = arguments[2:]  # parent PID, --, command...
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux PR_SET_PDEATHSIG: even SIGKILL of the outer guard cannot orphan a
    # live CUDA worker in its separate process group. Register before exec and
    # close the race where the guard exited before registration.
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_PDEATHSIG failed')
    if os.getppid() != parent:
        raise SystemExit('Memory guard exited before child registration')
    os.execvpe(command[0], command, os.environ)
WINDOWS_PROBE = r'''
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
public class RelativeChessAdapter {
    public string Name;
    public uint VendorId;
    public ulong DedicatedBytes;
    public string CounterPrefix;
}
public static class RelativeChessDxgi {
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    public struct Desc {
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=128)] public string Name;
        public uint VendorId, DeviceId, SubSysId, Revision;
        public UIntPtr DedicatedVideoMemory, DedicatedSystemMemory, SharedSystemMemory;
        public uint LuidLow;
        public int LuidHigh;
        public uint Flags;
    }
    [DllImport("dxgi.dll", ExactSpelling=true)]
    static extern int CreateDXGIFactory1(ref Guid id, out IntPtr factory);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int EnumAdapters(IntPtr factory, uint index, out IntPtr adapter);
    [UnmanagedFunctionPointer(CallingConvention.StdCall)]
    delegate int GetDescription(IntPtr adapter, out Desc description);
    public static RelativeChessAdapter[] Adapters() {
        var id = new Guid("770aae78-f26f-4dba-a829-253c83d1b387");
        IntPtr factory;
        Marshal.ThrowExceptionForHR(CreateDXGIFactory1(ref id, out factory));
        var result = new List<RelativeChessAdapter>();
        try {
            var table = Marshal.ReadIntPtr(factory);
            var enumerate = (EnumAdapters)Marshal.GetDelegateForFunctionPointer(
                Marshal.ReadIntPtr(table, 12*IntPtr.Size), typeof(EnumAdapters));
            for(uint index=0; index<32; index++) {
                IntPtr adapter;
                int status = enumerate(factory, index, out adapter);
                if(status == unchecked((int)0x887A0002)) break;
                Marshal.ThrowExceptionForHR(status);
                try {
                    var methods = Marshal.ReadIntPtr(adapter);
                    var describe = (GetDescription)Marshal.GetDelegateForFunctionPointer(
                        Marshal.ReadIntPtr(methods, 10*IntPtr.Size), typeof(GetDescription));
                    Desc description;
                    Marshal.ThrowExceptionForHR(describe(adapter, out description));
                    result.Add(new RelativeChessAdapter {
                        Name=description.Name, VendorId=description.VendorId,
                        DedicatedBytes=description.DedicatedVideoMemory.ToUInt64(),
                        CounterPrefix=String.Format("luid_0x{0:x8}_0x{1:x8}_phys_",
                            unchecked((uint)description.LuidHigh), description.LuidLow)
                    });
                } finally { Marshal.Release(adapter); }
            }
        } finally { Marshal.Release(factory); }
        return result.ToArray();
    }
}
'@ | Out-Null
$mapping = @([RelativeChessDxgi]::Adapters())
$counters = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory)
$selected = @($mapping | Where-Object {
    $adapter = $_
    $present = @($counters | Where-Object { $_.Name.StartsWith($adapter.CounterPrefix, [StringComparison]::OrdinalIgnoreCase) })
    $adapter.VendorId -eq 0x10DE -and $adapter.Name -like '*RTX 3090*' -and $present.Count -gt 0
})
if ($selected.Count -ne 1) { throw "Expected exactly one NVIDIA RTX 3090 adapter" }
while ($true) {
    $g = @(Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory |
        Select-Object Name,DedicatedUsage,SharedUsage)
    $target = @($g | Where-Object { $_.Name.StartsWith($selected[0].CounterPrefix, [StringComparison]::OrdinalIgnoreCase) })
    if ($target.Count -eq 0) { throw "RTX 3090 memory counters unavailable" }
    $o = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{
        at_utc=[DateTime]::UtcNow.ToString("o")
        gpu_name=$selected[0].Name
        adapter_mapping=$mapping
        adapters=$target
        all_adapters=$g
        available_ram_bytes=[uint64]$o.FreePhysicalMemory*1024
        total_ram_bytes=[uint64]$o.TotalVisibleMemorySize*1024
    } | ConvertTo-Json -Compress -Depth 4
    Start-Sleep -Seconds 1
}
'''


def configure_cuda_limit():
    """Experiments cap allocation; routine jobs use hardware capacity and spill telemetry."""
    import torch
    limit = int(os.environ.get('RELATIVE_CHESS_CUDA_LIMIT_BYTES', '0'))
    parent = int(os.environ.get('RELATIVE_CHESS_MEMORY_GUARD_PID', '0'))
    mode = os.environ.get('RELATIVE_CHESS_MEMORY_GUARD_MODE', 'experiment')
    if parent != os.getppid() or (limit <= 0 and mode != 'routine'):
        raise RuntimeError('Run this GPU experiment through scripts/guarded_gpu.py')
    total = torch.cuda.get_device_properties(0).total_memory
    expected_name = os.environ.get('RELATIVE_CHESS_MEMORY_GUARD_GPU_NAME')
    if expected_name and torch.cuda.get_device_properties(0).name != expected_name:
        raise RuntimeError('CUDA device and monitored Windows graphics adapter differ')
    if mode == 'routine':
        return dict(mode=mode, limit_bytes=None, fraction=None)
    if limit > total - 2 * GIB:
        raise RuntimeError('Leave at least 2 GiB of physical VRAM outside the allocator limit')
    torch.cuda.set_per_process_memory_fraction(float(limit / total), 0)
    return dict(limit_bytes=limit, fraction=limit / total)


def windows_totals(snapshot):
    adapters = snapshot['adapters']
    if not isinstance(adapters, list) or not adapters:
        raise ValueError('Missing Windows GPU memory counters')
    dedicated = sum(int(a['DedicatedUsage']) for a in adapters)
    shared = sum(int(a['SharedUsage']) for a in adapters)
    available = int(snapshot['available_ram_bytes'])
    total = int(snapshot['total_ram_bytes'])
    if min(dedicated, shared, available) < 0 or not 0 < available <= total:
        raise ValueError('Invalid Windows memory counters')
    return dict(dedicated=dedicated, shared=shared, available=available)


def violation(current, baseline, rss, args):
    if getattr(args, 'mode', 'experiment') != 'routine':
        if rss > args.max_rss_gib * GIB:
            return 'Process-tree RSS exceeded limit'
        if current['available'] < args.min_host_free_gib * GIB:
            return 'Windows available RAM fell below headroom limit'
        if current['dedicated'] > args.max_dedicated_gib * GIB:
            return 'Windows dedicated GPU memory exceeded limit'
    if current['shared'] > args.max_shared_gib * GIB:
        return 'Windows shared GPU memory exceeded limit'
    return None


def tree_rss(pid):
    """RSS sum counts shared pages conservatively for child/compiler processes."""
    records = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            stat = path.joinpath('stat').read_text().rsplit(')', 1)[1].split()
            records[int(path.name)] = (int(stat[1]), int(path.joinpath('statm').read_text().split()[1]))
        except (OSError, ValueError, IndexError):
            continue
    owned = {pid}
    while True:
        updated = owned | {child for child, (parent, _) in records.items() if parent in owned}
        if updated == owned:
            break
        owned = updated
    return sum(records.get(p, (0, 0))[1] for p in owned) * os.sysconf('SC_PAGE_SIZE')


def stop_child(child):
    if child and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
        except ProcessLookupError:
            pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, help='Fresh directory for guard state, memory samples and child log')
    p.add_argument('--mode', choices=('experiment', 'routine'), default='experiment',
                   help='Routine train/eval: monitor host/VRAM use, enforce only the shared-GPU spill limit')
    p.add_argument('--max-allocator-gib', type=float, default=20.)
    p.add_argument('--max-rss-gib', type=float, default=8.)
    p.add_argument('--min-host-free-gib', type=float, default=16.)
    p.add_argument('--max-dedicated-gib', type=float, default=22.)
    p.add_argument('--max-shared-gib', type=float, default=2.5)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or min(args.max_allocator_gib, args.max_rss_gib, args.min_host_free_gib,
                          args.max_dedicated_gib, args.max_shared_gib) <= 0:
        p.error('Positive memory limits and a command are required')
    out = Path(args.output)
    if out.exists():
        p.error('Choose a fresh output; evidence is never overwritten')
    powershell = shutil.which('powershell.exe')
    if not powershell:
        p.error('Windows telemetry is required; powershell.exe unavailable')
    out.mkdir(parents=True)
    messages = queue.Queue()
    encoded = base64.b64encode(WINDOWS_PROBE.encode('utf-16le')).decode('ascii')
    probe_log = (out / 'windows-probe.log').open('x')
    probe = subprocess.Popen([powershell, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=probe_log, text=True)
    def read_probe(process):
        for line in process.stdout:
            messages.put(line)
    threading.Thread(target=read_probe, args=(probe,), daemon=True).start()
    limits = {k: v for k, v in vars(args).items() if k != 'command'}
    if args.mode == 'routine':
        for key in ('max_allocator_gib', 'max_rss_gib', 'min_host_free_gib', 'max_dedicated_gib'):
            limits[key] = None
    state = dict(phase='checking', command=command, limits=limits,
                 started_at_utc=datetime.now(timezone.utc).isoformat(), guard_pid=os.getpid(), peak_tree_rss=0)
    def persist(**fields):
        state.update(fields, updated_at_utc=datetime.now(timezone.utc).isoformat())
        temporary = out / 'state.tmp'
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(out / 'state.json')
    child = None
    requested = False
    def request_stop(signum, frame):
        nonlocal requested
        requested = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    persist()
    try:
        snapshot = json.loads(messages.get(timeout=15))
        baseline = windows_totals(snapshot)
        reason = violation(baseline, baseline, 0, args)
        if reason:
            raise RuntimeError(reason)
        env = dict(os.environ, RELATIVE_CHESS_CUDA_LIMIT_BYTES=str(int(args.max_allocator_gib * GIB) if args.mode == 'experiment' else 0),
                   RELATIVE_CHESS_MEMORY_GUARD_MODE=args.mode,
                   RELATIVE_CHESS_MEMORY_GUARD_PID=str(os.getpid()), OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   TORCHINDUCTOR_COMPILE_THREADS='2', MAX_JOBS='2', PYTHONUNBUFFERED='1',
                   PYTORCH_ALLOC_CONF='backend:native')
        env['RELATIVE_CHESS_MEMORY_GUARD_GPU_NAME'] = snapshot['gpu_name']
        with (out / 'worker.log').open('x') as log, (out / 'memory.jsonl').open('x') as samples:
            child = subprocess.Popen(child_command(command, os.getpid()), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=env)
            persist(phase='running', child_pid=child.pid, baseline=baseline)
            last_sample = time.monotonic()
            last_probe_restart = last_sample
            while child.poll() is None:
                if requested:
                    raise KeyboardInterrupt('Guard stop requested')
                newest = None
                while True:
                    try:
                        newest = json.loads(messages.get_nowait())
                    except queue.Empty:
                        break
                if newest is not None:
                    snapshot = newest
                    last_sample = time.monotonic()
                stale = probe.poll() is not None or time.monotonic() - last_sample > 6
                if stale:
                    if args.mode == 'experiment':
                        raise RuntimeError('Windows memory telemetry stopped or became stale')
                    if not state.get('telemetry_warning'):
                        persist(telemetry_warning='Windows counters unavailable; routine worker continues')
                    if probe.poll() is not None and time.monotonic() - last_probe_restart > 15:
                        probe = subprocess.Popen([powershell, '-NoProfile', '-NonInteractive', '-EncodedCommand', encoded],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=probe_log, text=True)
                        threading.Thread(target=read_probe, args=(probe,), daemon=True).start()
                        last_probe_restart = time.monotonic()
                elif state.get('telemetry_warning'):
                    persist(telemetry_warning=None)
                current = windows_totals(snapshot)
                rss = tree_rss(child.pid)
                state['peak_tree_rss'] = max(state['peak_tree_rss'], rss)
                state['peak_dedicated'] = max(state.get('peak_dedicated', 0), current['dedicated'])
                state['peak_shared_growth'] = max(state.get('peak_shared_growth', 0), current['shared'] - baseline['shared'])
                state['peak_shared'] = max(state.get('peak_shared', 0), current['shared'])
                state['current'] = current
                reason = violation(current, baseline, rss, args) if not stale else None
                if reason:
                    samples.write(json.dumps(dict(windows=snapshot, tree_rss=rss, violation=reason)) + '\n')
                    samples.flush()
                    raise RuntimeError(reason)
                if newest is not None:
                    samples.write(json.dumps(dict(windows=snapshot, tree_rss=rss)) + '\n')
                    samples.flush()
                    persist(current=current)
                time.sleep(.2)
            persist(phase='completed' if child.returncode == 0 else 'failed', returncode=child.returncode)
            if child.returncode:
                raise RuntimeError(f'Worker exited with code {child.returncode}; inspect worker.log')
    except BaseException as error:
        stop_child(child)
        reason = repr(error)
        (out / 'STOP').write_text(reason + '\n')
        persist(phase='stopped' if isinstance(error, KeyboardInterrupt) else 'failed', error=reason)
        raise
    finally:
        stop_child(child)
        probe.terminate()
        try:
            probe.wait(timeout=3)
        except subprocess.TimeoutExpired:
            probe.kill()
            probe.wait(timeout=3)
        probe_log.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--guard-child']:
        run_guard_child(sys.argv[2:])
    else:
        main()
