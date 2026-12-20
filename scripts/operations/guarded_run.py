#!/usr/bin/env python3
"""Supervise one Linux execution scope with explicit owner resource limits."""
import argparse
from collections import deque
import re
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


class Admission:
    minimum_seconds = 300
    maximum_seconds = 900
    required_quiet = 60
    max_sample_swap_mib_s = 0.5
    max_window_swap_mib = 8

    def __init__(self, limits):
        self.limits = limits
        self.quiet = 0.0
        self.swap = deque()
        self.last_near = None

    def observe(self, row, previous, elapsed, dt):
        limits = self.limits
        ram, vram = row['ram_mib'], row['vram_mib']
        mem, io = (row[name]['full']['avg10'] for name in ('memory', 'io'))
        reasons = []
        if ram < limits.admit_ram_mib:
            reasons.append('available RAM')
        if (vram is not None and vram < limits.admit_vram_mib) or any(g['free_mib'] < g['admit_mib'] for g in row['extra_gpu']):
            reasons.append('free VRAM')
        if any(row['disk_gib'][p] < floor for p, floor in limits.disk):
            reasons.append('free disk')
        if row['scope_swap'] != 0 or any(row['events'].get(k, 0) for k in ('max', 'oom', 'oom_kill')):
            return 'refused', ['scope swap or hard memory event'], 0.0
        rate = swapout_mib_s(row, previous, dt) if previous is not None and dt > 0 else None
        if rate is not None:
            self.swap.append((elapsed, max(0, rate) * dt))
        while self.swap and self.swap[0][0] <= elapsed - self.required_quiet:
            self.swap.popleft()
        volume = sum(value for _, value in self.swap)
        if not reasons and mem < 2 and io < 5 and rate is not None and 0 <= rate < 5:
            self.last_near = elapsed
        if mem >= 1:
            reasons.append('global full memory PSI')
        if io >= 2:
            reasons.append('global full I/O PSI')
        if rate is None or not 0 <= rate <= self.max_sample_swap_mib_s or volume > self.max_window_swap_mib:
            reasons.append('global swap-out rate or rolling volume')
        if dt > 3:
            reasons.append('sampling gap')
        self.quiet = self.quiet + dt if not reasons else 0.0
        if elapsed >= self.minimum_seconds:
            if self.quiet >= self.required_quiet and elapsed <= self.maximum_seconds + 1:
                return 'ready', reasons, volume
            if elapsed >= self.maximum_seconds or self.last_near is None or elapsed - self.last_near > 60:
                return 'refused', reasons or ['quiet window incomplete'], volume
        return 'extended' if elapsed >= self.minimum_seconds else 'observing', reasons, volume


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
        if (row['vram_mib'] is not None and row['vram_mib'] < limits.vram_mib) or any(g['free_mib'] < g['reserve_mib'] for g in row.get('extra_gpu', [])):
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


def read_scope_io_stat(scope):
    try:
        return (scope / 'io.stat').read_text().splitlines()
    except (FileNotFoundError, PermissionError):
        return None


def snapshot(args, scope):
    mem = dict((k, int(v.strip().split()[0])) for k, v in
               (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines()))
    gpu = Path('/sys/bus/pci/devices') / args.gpu if args.gpu else None
    total, used = ((scalar(gpu / f'mem_info_vram_{key}') for key in ('total', 'used'))
                   if gpu is not None else (None, None))
    vm = counters(Path('/proc/vmstat'))
    devices = {name: [int(field) for field in fields] for major, minor, name, *fields in
               (line.split() for line in Path('/proc/diskstats').read_text().splitlines())
               if name in args.device}
    return {
        'unix': time.time(), 'extra_gpu': extra_gpu_snapshot(args.extra_gpu), 'ram_mib': mem['MemAvailable'] // 1024,
        'free_ram_mib': mem['MemFree'] // 1024, 'cached_mib': mem['Cached'] // 1024,
        'available_swap_mib': mem['SwapFree'] // 1024, 'swapout': vm['pswpout'], 'swapin': vm['pswpin'],
        'vram_mib': None if gpu is None else ((total - used) // 2**20 if total is not None and used is not None else -1),
        'vram_used_bytes': used, 'gpu_busy_percent': scalar(gpu / 'gpu_busy_percent') if gpu is not None else None,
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
        'scope_io_stat': read_scope_io_stat(scope),
    }


class PressureRecovery:
    def __init__(self, retries, io_backoff_seconds=45):
        self.io_backoff_seconds = io_backoff_seconds
        self.pause_limit = 45
        self.remaining = retries
        self.paused_at = None
        self.quiet = 0
        self.pauses = 0
        self.paused_seconds = 0
        self.previous_progress = None
        self.last_resume = None
        self.initial_pressure = None
        self.extended = False

    def available(self, elapsed, progress):
        if self.pauses >= 6 or self.paused_seconds >= 600:
            return False
        if self.remaining:
            return True
        return (self.last_resume is not None and elapsed - self.last_resume >= 60
                and self.previous_progress is not None and progress > self.previous_progress)

    def pause(self, elapsed, reason=None, row=None, progress=None):
        self.pause_limit = self.io_backoff_seconds if reason == 'sustained global I/O pressure' else 45
        self.remaining = max(0, self.remaining - 1)
        self.pauses += 1
        self.previous_progress = progress
        self.initial_pressure = self.pressure_ratio(row) if row is not None else None
        self.extended = False
        self.paused_at = elapsed
        self.quiet = 0

    @staticmethod
    def pressure_ratio(row):
        return max(row['memory']['full']['avg10'], row['io']['full']['avg10'] / 2)

    def observe(self, row, elapsed, dt, swap_rate=0):
        age = elapsed - self.paused_at
        if age + self.paused_seconds >= 600:
            return 'expired'
        if age >= self.pause_limit:
            improved = self.initial_pressure is not None and self.pressure_ratio(row) <= self.initial_pressure / 2
            if self.extended or not improved or not 0 <= swap_rate < 5:
                return 'expired'
            self.pause_limit += 60
            self.extended = True
        ready = self.pressure_ratio(row) < 1 and 0 <= swap_rate < 5
        self.quiet = self.quiet + dt if ready else 0
        if self.quiet >= 5:
            self.paused_seconds += age
            self.last_resume = elapsed
            self.paused_at = None
            return 'resume'
        return None


class SwapRecovery:
    """Permit one bounded recovery, with emergency checks taking priority."""
    def __init__(self, pause_reason='severe active swap-out'):
        self.pause_reason = pause_reason
        self.used = False
        self.paused_at = None
        self.quiet = 0.0

    def evaluate(self, reason, elapsed, dt, row, swap_out, swap_in):
        if row['scope_swap'] != 0:
            return 'stop', 'unexpected scope swap'
        if self.paused_at is None:
            if reason == self.pause_reason and not self.used:
                self.used = True
                self.paused_at = elapsed
                return 'pause', reason
            return 'pass', reason
        moderate = ('sustained global memory pressure', 'sustained global I/O pressure',
                    'sustained scope reclaim pressure')
        if reason is not None and reason not in moderate:
            return 'stop', reason
        if elapsed - self.paused_at >= 150:
            return 'stop', 'swap recovery deadline expired'
        ready = (row['ram_mib'] >= 32768 and row['memory']['full']['avg10'] < 1
                 and row['io']['full']['avg10'] < 2 and 0 <= swap_out < 5 and 0 <= swap_in < 5)
        self.quiet = self.quiet + dt if ready else 0.0
        if self.quiet >= 10:
            self.paused_at = None
            return 'resume', None
        return 'wait', None


def scope_members(scope):
    return {int(pid) for pid in (scope / 'cgroup.procs').read_text().split()} - {os.getpid()}


def signal_scope(scope, sig):
    # Pin the PID before rechecking ownership. Native subprocesses can
    # create a new process group without leaving this dedicated scope.
    for pid in scope_members(scope):
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if pid in scope_members(scope):
                signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)


def terminate(child, paused=False, scope=None):
    for sig, wait in ((signal.SIGINT, 12), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if scope is None:
            try:
                os.killpg(child.pid, sig)
                if paused and sig == signal.SIGINT:
                    os.killpg(child.pid, signal.SIGCONT)
            except ProcessLookupError:
                child.wait()
                return
        else:
            signal_scope(scope, sig)
            if paused and sig == signal.SIGINT:
                signal_scope(scope, signal.SIGCONT)

        until = time.monotonic() + wait
        while time.monotonic() < until:
            if child.poll() is not None and (scope is None or not scope_members(scope)):
                return
            time.sleep(0.1)

    if child.poll() is None or (scope is not None and scope_members(scope)):
        raise RuntimeError('workload processes survived scope termination')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--gpu', help='PCI address of the dedicated accelerator')
    mode.add_argument('--cpu-only', action='store_true', help='Hide ROCm and CUDA GPUs and omit VRAM checks')
    parser.add_argument('--gpu-uuid')
    parser.add_argument('--vram-mib', type=int)
    parser.add_argument('--admit-vram-mib', type=int)
    parser.add_argument('--extra-gpu', nargs=4, action='append', default=[],
                        metavar=('PCI', 'UUID', 'ADMIT_MIB', 'RESERVE_MIB'))
    parser.add_argument('--device', action='append', default=[])
    parser.add_argument('--disk', action='append', nargs=2, required=True, metavar=('PATH', 'GIB'))
    for key in ('ram-mib', 'admit-ram-mib', 'seconds',
                'expected-high-gib', 'expected-max-gib'):
        parser.add_argument(f'--{key}', type=int, required=True)
    parser.add_argument('--pressure-retries', type=int, default=0, choices=range(4))
    parser.add_argument('--io-backoff-seconds', type=int, default=45, choices=range(45, 181), metavar='45–180')
    parser.add_argument('--swap-recovery', action='store_true')
    parser.add_argument('--monitor-moderate-io', action='store_true')
    parser.add_argument('--progress-log', type=Path)
    parser.add_argument('--events', required=True, type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    gpu_args = args.gpu_uuid, args.admit_vram_mib, args.vram_mib
    if args.cpu_only and (any(value is not None for value in gpu_args) or args.extra_gpu):
        parser.error('--cpu-only does not accept GPU identity or VRAM options')
    if not args.cpu_only and any(value is None for value in gpu_args):
        parser.error('--gpu requires --gpu-uuid, --vram-mib and --admit-vram-mib')
    if args.monitor_moderate_io and not args.progress_log:
        parser.error('--monitor-moderate-io requires --progress-log')
    args.disk = [(path, float(floor)) for path, floor in args.disk]
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or args.seconds < 0:
        parser.error('provide a workload and nonnegative ceiling (0 disables elapsed deadline)')
    scope = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
    if scope_members(scope):
        parser.error('the guarded workload requires a dedicated execution scope')
    for name, value in (('memory.high', args.expected_high_gib * 2**30),
                        ('memory.max', args.expected_max_gib * 2**30), ('memory.swap.max', 0)):
        if scalar(scope / name) != value:
            parser.error(f'kernel did not enforce the requested {name}')
    args.extra_gpu = [(pci, uuid, int(admit), int(reserve)) for pci, uuid, admit, reserve in args.extra_gpu]
    devices = [] if args.cpu_only else [(args.gpu, *gpu_args), *args.extra_gpu]
    if len({pci for pci, _, _, _ in devices}) != len(devices):
        parser.error('duplicate GPU address')
    for pci, uuid, admit, reserve in devices:
        gid = (Path('/sys/bus/pci/devices') / pci / 'unique_id').read_text().strip()
        if uuid != f'GPU-{gid}' or not 0 < reserve <= admit:
            parser.error(f'GPU identity or reserve mismatch for {pci}')
    env = os.environ.copy()
    for key in ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL'):
        env.pop(key, None)
    if args.cpu_only:
        env.update(ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
    else:
        env['ROCR_VISIBLE_DEVICES'] = ','.join(uuid for _, uuid, _, _ in devices)

    def record(event, **row):
        with args.events.open('a') as f:
            print(json.dumps({'event': event, **row}), file=f)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    quiet = 0.0
    proc_previous = {}
    previous = None
    baseline_start = last_admission = time.monotonic()

    def add_process_io(row):
        nonlocal proc_previous
        current, changes = {}, []
        denied = 0
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                counters = {k: int(v) for k, v in
                    (line.split(':', 1) for line in (proc / 'io').read_text().splitlines())}
                stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                identity = (proc.name, stat[19])
                values = (counters['read_bytes'], counters['write_bytes'])
                current[identity] = values
                if identity in proc_previous:
                    delta = tuple(a - b for a, b in zip(values, proc_previous[identity]))
                    if min(delta) >= 0 and any(delta):
                        changes.append([proc.name, (proc / 'comm').read_text().strip(), *delta])
            except (OSError, ValueError, IndexError, KeyError):
                denied += 1
        proc_previous = current
        row['process_io'] = sorted(changes, key=lambda x: x[2] + x[3], reverse=True)[:12]
        row['process_io_readable'] = len(current)
        row['process_io_inaccessible_or_gone'] = denied
    admission = Admission(args)
    try:
        while True:
            admission_time = time.monotonic()
            elapsed = admission_time - baseline_start
            row = snapshot(args, scope)
            add_process_io(row)
            state, reasons, volume = admission.observe(row, previous, elapsed, admission_time - last_admission)
            details = dict(admission_state=state, blockers=reasons, quiet_seconds=admission.quiet,
                           quiet_required_seconds=admission.required_quiet,
                           extension_remaining_seconds=max(0, admission.maximum_seconds - max(elapsed, admission.minimum_seconds)),
                           swapout_window_mib=volume,
                           admission_limits={'ram_mib': args.admit_ram_mib, 'vram_mib': args.admit_vram_mib,
                                             'disk_gib': dict(args.disk), 'memory_full': 1, 'io_full': 2,
                                             'sample_swap_mib_s': admission.max_sample_swap_mib_s,
                                             'window_swap_mib': admission.max_window_swap_mib})
            record('admission', baseline_elapsed=elapsed, **details, **row)
            previous, last_admission = row, admission_time
            if state == 'ready':
                break
            if state == 'refused':
                record('refused', reason='passive admission exhausted: ' + ', '.join(reasons), **details)
                return 75
            time.sleep(max(0.0, admission_time + 1 - time.monotonic()))
    except KeyboardInterrupt:
        record('stopping', reason='operator cancellation during passive admission')
        return 130

    policy = Policy()
    recovery = PressureRecovery(args.pressure_retries, args.io_backoff_seconds)
    child = subprocess.Popen(command, env=env, start_new_session=True)
    started = last = time.monotonic()
    swap_pause_reason = 'sustained active swap-out' if args.cpu_only else 'severe active swap-out'
    swap_recovery = SwapRecovery(swap_pause_reason) if args.swap_recovery else None
    last_progress = started
    progress_bytes = progress_chunk = 0
    log_offset = 0
    moderate_monitoring = False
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
            add_process_io(row)
            elapsed = now - started
            dt = now - last
            reason, warnings = policy.evaluate(row, previous, elapsed, dt, args)
            if args.monitor_moderate_io:
                with args.progress_log.open('rb') as progress:
                    progress.seek(log_offset)
                    while line := progress.readline():
                        if not line.endswith(b'\n'):
                            break
                        log_offset = progress.tell()
                        match = re.search(rb'MQ002 completed chunk (\d+)', line)
                        direct = re.search(rb'paced-read: bytes=(\d+)', line)
                        if match is None:
                            match = re.search(rb'(?:^|\s)\[(\d+)\][0-9]+\.[0-9]+,', line)
                        if match and int(match[1]) > progress_chunk:
                            progress_chunk = int(match[1])
                            last_progress = now
                        if direct and not progress_chunk and int(direct[1]) > progress_bytes:
                            progress_bytes = int(direct[1])
                            last_progress = now
                        if b'unexpected non-direct' in line or b'fell back to buffered' in line or b'falling back to buffered' in line:
                            reason = reason or 'direct I/O identity mismatch'
                age = now - last_progress
                row['progress_age_s'] = age
                row['completed_chunk'] = progress_chunk
                row['paced_read_bytes'] = progress_bytes
                if not reason and recovery.paused_at is None and (swap_recovery is None or swap_recovery.paused_at is None) and age >= 150:
                    reason = 'loss of verified forward progress'
                if reason == 'sustained global I/O pressure' and recovery.paused_at is None:
                    locally_healthy = (row['local_io']['full']['avg10'] < 3
                        and row['memory']['full']['avg10'] < 1 and row['ram_mib'] >= 24576
                        and swapout_mib_s(row, previous, dt) < 5 and age < 60
                        and bool(progress_bytes or progress_chunk))
                    if locally_healthy:
                        reason = None
                        if not moderate_monitoring:
                            record('moderate-io-monitor', elapsed=elapsed, **row)
                            moderate_monitoring = True
                if moderate_monitoring and row['io']['full']['avg10'] < 2:
                    moderate_monitoring = False
                    record('moderate-io-recovered', elapsed=elapsed, **row)
            if row['ram_mib'] < 24576:
                warnings.append('host RAM below 24 GiB')
            row['recovery'] = dict(pauses=recovery.pauses, initial_pauses_remaining=recovery.remaining,
                                   hard_pause_limit=6, total_pause_seconds_limit=600,
                                   seconds_paused=recovery.paused_seconds,
                                   currently_paused=recovery.paused_at is not None,
                                   current_pause_limit_seconds=recovery.pause_limit)
            record('sample', elapsed=elapsed, poll_delay=dt, warnings=warnings, **row)
            swap_out = swapout_mib_s(row, previous, dt)
            swap_in = (row['swapin'] - previous['swapin']) * os.sysconf('SC_PAGE_SIZE') / (2**20 * dt)
            previous, last = row, now
            if swap_recovery is not None:
                if args.seconds > 0 and elapsed >= args.seconds:
                    reason = 'bounded runtime expired'
                decision, reason = swap_recovery.evaluate(reason, elapsed, dt, row, swap_out, swap_in)
                if decision == 'pause':
                    signal_scope(scope, signal.SIGSTOP)
                    record('swap-paused', elapsed=elapsed, swap_out_mib_s=swap_out, swap_in_mib_s=swap_in, reason=reason, **row)
                    continue
                if decision == 'wait':
                    continue
                if decision == 'resume':
                    signal_scope(scope, signal.SIGCONT)
                    recovery.paused_at = None
                    policy.strikes.clear()
                    last_progress = now
                    record('swap-resumed', elapsed=elapsed, swap_out_mib_s=swap_out, swap_in_mib_s=swap_in, **row)
                    continue
                if decision == 'stop':
                    record('stopping', elapsed=elapsed, swap_out_mib_s=swap_out, swap_in_mib_s=swap_in, reason=reason, **row)
                    return 75
            moderate = reason in ('sustained global memory pressure', 'sustained global I/O pressure',
                                  'sustained scope reclaim pressure')
            if args.seconds > 0 and elapsed >= args.seconds:
                reason = 'bounded runtime expired'
            elif recovery.paused_at is not None and (reason is None or moderate):
                response = recovery.observe(row, elapsed, dt, swap_out)
                if response == 'resume':
                    signal_scope(scope, signal.SIGCONT)
                    policy.strikes.clear()
                    record('resumed', elapsed=elapsed, **row)
                    continue
                if response == 'expired':
                    reason = 'workstation did not recover during pressure backoff'
                else:
                    continue
            elif reason in ('sustained global memory pressure', 'sustained global I/O pressure') and args.pressure_retries and recovery.available(
                    elapsed, (progress_chunk, progress_bytes // 2**24)):
                signal_scope(scope, signal.SIGSTOP)
                recovery.pause(elapsed, reason, row, (progress_chunk, progress_bytes // 2**24))
                record('paused', elapsed=elapsed, reason=reason, **row)
                continue
            if reason:
                record('stopping', elapsed=elapsed, reason=reason or 'bounded runtime expired', **row)
                return 75
    except KeyboardInterrupt:
        record('stopping', elapsed=time.monotonic() - started, reason='operator cancellation')
        return 130
    finally:
        if child.poll() is None or scope_members(scope):
            terminate(child, recovery.paused_at is not None or
                      (swap_recovery is not None and swap_recovery.paused_at is not None), scope)


if __name__ == '__main__':
    raise SystemExit(main())
