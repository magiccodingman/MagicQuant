#!/usr/bin/env python3
"""Supervise one Linux execution scope with explicit owner resource limits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


def counters(path):
    try:
        return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}
    except FileNotFoundError:
        return {}


def scalar(path):
    try:
        return int(path.read_text())
    except FileNotFoundError:
        return None


def pressure(path):
    try:
        return {name: {k: float(v) for k, v in (field.split('=') for field in fields)}
                for name, *fields in (line.split() for line in path.read_text().splitlines())}
    except FileNotFoundError:
        return {}


def swapout_mib_s(row, previous, seconds):
    return (row['swapout'] - previous['swapout']) * os.sysconf('SC_PAGE_SIZE') / (2**20 * seconds)


class Policy:
    def __init__(self, grace=30):
        self.grace = grace
        self.strikes = {}
        self.warned = set()

    def evaluate(self, row, previous, elapsed, dt, limits):
        def full(kind):
            return row[kind]['full']['avg10']

        if row['ram_mib'] < limits.ram_mib:
            return 'host RAM reserve', []
        if row['vram_mib'] < limits.vram_mib or any(g['free_mib'] < g['reserve_mib'] for g in row.get('extra_gpu', [])):
            return 'GPU VRAM reserve', []
        if any(row['disk_gib'][p] < floor for p, floor in limits.disk):
            return 'disk reserve', []
        events = row['events']
        if any(events.get(key, 0) > previous['events'].get(key, 0)
               for key in ('max', 'oom', 'oom_kill')):
            return 'scope hard limit or OOM', []
        if full('memory') >= 10 or full('io') >= 30:
            return 'severe global pressure', []
        swap_rate = swapout_mib_s(row, previous, dt)
        if swap_rate >= 100:
            return 'severe active swap-out', []
        local_high = events.get('high', 0) > previous['events'].get('high', 0)
        local_full = row.get('local_memory', {}).get('full', {}).get('avg10', 0)
        signals = (
            ('global memory pressure', full('memory') >= 3, full('memory') < 1, 10),
            ('global I/O pressure', full('io') >= 5, full('io') < 2, 10),
            ('scope reclaim pressure', local_high and local_full >= 3, not local_high and local_full < 1, 15),
            ('active swap-out', swap_rate >= 25, swap_rate < 5, 3),
        )
        notes = []
        for name, high, recovered, seconds in signals:
            if high and name not in self.warned:
                notes.append(name)
                self.warned.add(name)
            if recovered:
                self.warned.discard(name)
            eligible = elapsed >= self.grace or name == 'active swap-out'
            self.strikes[name] = self.strikes.get(name, 0) + dt if high and eligible else 0
            if self.strikes[name] >= seconds:
                return f'sustained {name}', notes
        return None, notes


def extra_gpu_snapshot(devices):
    rows = []
    for pci, _, admission, reserve in devices:
        gpu = Path('/sys/bus/pci/devices') / pci
        total, used = (scalar(gpu / f'mem_info_vram_{key}') for key in ('total', 'used'))
        rows.append({'pci': pci, 'free_mib': (total - used) // 2**20 if total is not None and used is not None else -1,
                     'admit_mib': admission, 'reserve_mib': reserve,
                     'used_bytes': used, 'busy_percent': scalar(gpu / 'gpu_busy_percent')})
    return rows


def snapshot(args, scope):
    mem = dict((k, int(v.strip().split()[0])) for k, v in
               (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines()))
    gpu = Path('/sys/bus/pci/devices') / args.gpu
    total, used = (scalar(gpu / f'mem_info_vram_{key}') for key in ('total', 'used'))
    vm = counters(Path('/proc/vmstat'))
    devices = {name: [int(field) for field in fields] for major, minor, name, *fields in
               (line.split() for line in Path('/proc/diskstats').read_text().splitlines())
               if name in args.device}
    return {
        'unix': time.time(), 'extra_gpu': extra_gpu_snapshot(args.extra_gpu), 'ram_mib': mem['MemAvailable'] // 1024,
        'free_ram_mib': mem['MemFree'] // 1024, 'cached_mib': mem['Cached'] // 1024,
        'available_swap_mib': mem['SwapFree'] // 1024, 'swapout': vm['pswpout'], 'swapin': vm['pswpin'],
        'vram_mib': (total - used) // 2**20 if total is not None and used is not None else -1,
        'vram_used_bytes': used, 'gpu_busy_percent': scalar(gpu / 'gpu_busy_percent'),
        'disk_gib': {p: shutil.disk_usage(p).free / 2**30 for p, _ in args.disk},
        **{key: pressure(Path('/proc/pressure') / key) for key in ('memory', 'io', 'cpu')},
        **{f'local_{key}': pressure(scope / f'{key}.pressure') for key in ('memory', 'io', 'cpu')},
        'events': counters(scope / 'memory.events'), 'local_events': counters(scope / 'memory.events.local'),
        'scope_current': scalar(scope / 'memory.current'), 'scope_peak': scalar(scope / 'memory.peak'),
        'scope_swap': scalar(scope / 'memory.swap.current'),
        'scope_stat': counters(scope / 'memory.stat'), 'cpu_stat': counters(scope / 'cpu.stat'),
        'vm': {key: vm[key] for key in ('pgmajfault', 'workingset_refault_file', 'pgscan_direct', 'pgsteal_direct')
               if key in vm},
        'diskstats': devices,
    }


class PressureRecovery:
    def __init__(self, retries, io_backoff_seconds=45):
        self.io_backoff_seconds = io_backoff_seconds
        self.pause_limit = 45
        self.remaining = retries
        self.paused_at = None
        self.quiet = 0

    def pause(self, elapsed, reason=None):
        self.pause_limit = self.io_backoff_seconds if reason == 'sustained global I/O pressure' else 45
        self.remaining -= 1
        self.paused_at = elapsed
        self.quiet = 0

    def observe(self, row, elapsed, dt):
        if elapsed - self.paused_at >= self.pause_limit:
            return 'expired'
        ready = row['memory']['full']['avg10'] < 1 and row['io']['full']['avg10'] < 2
        self.quiet = self.quiet + dt if ready else 0
        if self.quiet >= 5:
            self.paused_at = None
            return 'resume'
        return None


def terminate(child, paused=False):
    for sig, wait in ((signal.SIGINT, 12), (signal.SIGTERM, 5), (signal.SIGKILL, 0)):
        try:
            os.killpg(child.pid, sig)
            if paused and sig == signal.SIGINT:
                os.killpg(child.pid, signal.SIGCONT)
        except ProcessLookupError:
            return
        if wait:
            try:
                child.wait(timeout=wait)
                return
            except subprocess.TimeoutExpired:
                pass
    child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True, help='PCI address of the dedicated accelerator')
    parser.add_argument('--gpu-uuid', required=True)
    parser.add_argument('--extra-gpu', nargs=4, action='append', default=[],
                        metavar=('PCI', 'UUID', 'ADMIT_MIB', 'RESERVE_MIB'))
    parser.add_argument('--device', action='append', default=[])
    parser.add_argument('--disk', action='append', nargs=2, required=True, metavar=('PATH', 'GIB'))
    for key in ('ram-mib', 'admit-ram-mib', 'vram-mib', 'admit-vram-mib', 'seconds',
                'expected-high-gib', 'expected-max-gib'):
        parser.add_argument(f'--{key}', type=int, required=True)
    parser.add_argument('--admit-swap-mib-s', type=float, default=0)
    parser.add_argument('--pressure-retries', type=int, default=0, choices=range(4))
    parser.add_argument('--io-backoff-seconds', type=int, default=45, choices=range(45, 181), metavar='45–180')
    parser.add_argument('--events', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.disk = [(path, float(floor)) for path, floor in args.disk]
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.seconds <= 0 or not 0 <= args.admit_swap_mib_s <= 5:
        parser.error('provide a workload, positive time ceiling, and admission swap rate between 0 and 5 MiB/s')
    scope = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
    for name, value in (('memory.high', args.expected_high_gib * 2**30),
                        ('memory.max', args.expected_max_gib * 2**30), ('memory.swap.max', 0)):
        if scalar(scope / name) != value:
            parser.error(f'kernel did not enforce the requested {name}')
    args.extra_gpu = [(pci, uuid, int(admit), int(reserve)) for pci, uuid, admit, reserve in args.extra_gpu]
    devices = [(args.gpu, args.gpu_uuid, args.admit_vram_mib, args.vram_mib), *args.extra_gpu]
    if len({pci for pci, _, _, _ in devices}) != len(devices):
        parser.error('duplicate GPU address')
    for pci, uuid, admit, reserve in devices:
        gid = (Path('/sys/bus/pci/devices') / pci / 'unique_id').read_text().strip()
        if uuid != f'GPU-{gid}' or not 0 < reserve <= admit:
            parser.error(f'GPU identity or reserve mismatch for {pci}')
    env = os.environ.copy()
    for key in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL'):
        env.pop(key, None)
    env['ROCR_VISIBLE_DEVICES'] = ','.join(uuid for _, uuid, _, _ in devices)

    def record(event, **row):
        with args.events.open('a') as f:
            print(json.dumps({'event': event, **row}), file=f)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    quiet = 0
    previous = None
    last_admission = time.monotonic()
    for _ in range(36):
        admission_time = time.monotonic()
        row = snapshot(args, scope)
        record('admission', **row)
        ready = (row['ram_mib'] >= args.admit_ram_mib and row['vram_mib'] >= args.admit_vram_mib
                 and all(row['disk_gib'][p] >= floor for p, floor in args.disk)
                 and all(g['free_mib'] >= g['admit_mib'] for g in row['extra_gpu'])
                 and row['memory']['full']['avg10'] < 1 and row['io']['full']['avg10'] < 2
                 and previous is not None
                 and 0 <= swapout_mib_s(row, previous, admission_time - last_admission) <= args.admit_swap_mib_s)
        quiet = quiet + 1 if ready else 0
        previous, last_admission = row, admission_time
        if quiet >= 8:
            break
        time.sleep(5)
    else:
        record('refused', reason='startup envelope did not stabilize')
        return 75

    policy = Policy()
    recovery = PressureRecovery(args.pressure_retries, args.io_backoff_seconds)
    child = subprocess.Popen(command, env=env, start_new_session=True)
    started = last = time.monotonic()
    try:
        record('started', pid=child.pid, **row)
        while True:
            try:
                code = child.wait(timeout=1)
                record('finished', exit_code=code, elapsed=time.monotonic() - started, **snapshot(args, scope))
                return code if code >= 0 else 128 - code
            except subprocess.TimeoutExpired:
                pass
            now = time.monotonic()
            row = snapshot(args, scope)
            elapsed = now - started
            dt = now - last
            reason, warnings = policy.evaluate(row, previous, elapsed, dt, args)
            record('sample', elapsed=elapsed, poll_delay=dt, warnings=warnings, **row)
            previous, last = row, now
            moderate = reason in ('sustained global memory pressure', 'sustained global I/O pressure',
                                  'sustained scope reclaim pressure')
            if elapsed >= args.seconds:
                reason = 'bounded runtime expired'
            elif recovery.paused_at is not None and (reason is None or moderate):
                response = recovery.observe(row, elapsed, dt)
                if response == 'resume':
                    os.killpg(child.pid, signal.SIGCONT)
                    policy.strikes.clear()
                    record('resumed', elapsed=elapsed, **row)
                    continue
                if response == 'expired':
                    reason = 'workstation did not recover during pressure backoff'
                else:
                    continue
            elif reason in ('sustained global memory pressure', 'sustained global I/O pressure') and recovery.remaining:
                os.killpg(child.pid, signal.SIGSTOP)
                recovery.pause(elapsed, reason)
                record('paused', elapsed=elapsed, reason=reason, **row)
                continue
            if reason:
                record('stopping', elapsed=elapsed, reason=reason or 'bounded runtime expired', **row)
                return 75
    except KeyboardInterrupt:
        record('stopping', elapsed=time.monotonic() - started, reason='operator cancellation')
        return 130
    finally:
        if child.poll() is None:
            terminate(child, recovery.paused_at is not None)


if __name__ == '__main__':
    raise SystemExit(main())
