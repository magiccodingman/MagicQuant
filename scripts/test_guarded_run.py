import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

path = Path(__file__).parent / 'operations' / 'guarded_run.py'
spec = importlib.util.spec_from_file_location('guarded_run', path)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def sample(memory=0, io=0, ram=65000, vram=16000, events=None, swapout=0, disk=101, local=0):
    return {'ram_mib': ram, 'vram_mib': vram, 'disk_gib': {'/scratch': disk},
            'events': events or {}, 'swapout': swapout, 'memory': {'full': {'avg10': memory}},
            'io': {'full': {'avg10': io}}, 'local_memory': {'full': {'avg10': local}}}


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux pressure and swap-counter semantics")
class AdmissionTests(unittest.TestCase):
    def replay(self, scenario, seconds=905):
        policy = guard.Admission(SimpleNamespace(admit_ram_mib=61440, admit_vram_mib=15000,
                                                 disk=[('/scratch', 100)]))
        previous = None
        for elapsed in range(seconds):
            row = dict(scenario(elapsed), extra_gpu=[], scope_swap=0)
            state, blockers, volume = policy.observe(row, previous, elapsed, 1)
            previous = row
            if state in ('ready', 'refused'):
                return state, elapsed, blockers
        self.fail('Admission did not terminate')

    def test_cpu_only_observations_keep_host_admission_checks(self):
        self.assertEqual(self.replay(lambda _: sample(vram=None))[:2], ('ready', 300))
        self.assertEqual(self.replay(lambda _: sample(vram=None, io=10))[:2], ('refused', 300))

    def test_incidental_swap_at_original_cutoff(self):
        self.assertEqual(self.replay(lambda t: sample(swapout=41 if t >= 296 else 0))[:2],
                         ('ready', 300))

    def test_extra_four_seconds_after_56_of_60(self):
        self.assertEqual(self.replay(lambda t: sample(io=3 if t < 245 else 0))[:2],
                         ('ready', 304))

    def test_persistent_severe_and_low_ram_refuse(self):
        for row in (sample(io=31), sample(memory=10), sample(ram=11000)):
            self.assertEqual(self.replay(lambda _: row)[:2], ('refused', 300))

    def test_rolling_swap_volume_blocks_sustained_low_rate(self):
        self.assertEqual(self.replay(lambda t: sample(swapout=t*64))[:2], ('refused', 900))

    def test_healthy_window_after_improvement(self):
        self.assertEqual(self.replay(lambda t: sample(io=3 if t < 500 else 0))[:2],
                         ('ready', 559))

    def test_recovery_progress_and_exhaustion(self):
        recovery = guard.PressureRecovery(1)
        recovery.pause(120, 'sustained global I/O pressure', sample(io=10), (0, 200))
        for second in range(1, 6):
            outcome = recovery.observe(sample(), 120 + second, 1)
        self.assertEqual(outcome, 'resume')
        self.assertFalse(recovery.available(190, (0, 200)))
        self.assertTrue(recovery.available(190, (1, 200)))
        recovery.pauses = 6
        self.assertFalse(recovery.available(1000, (6, 200)))

    def test_improving_pause_extends_once(self):
        recovery = guard.PressureRecovery(1)
        recovery.pause(0, 'sustained global I/O pressure', sample(io=8), (0, 1))
        self.assertIsNone(recovery.observe(sample(io=3), 45, 1))
        self.assertTrue(recovery.extended)
        self.assertEqual(recovery.observe(sample(io=3), 105, 1), 'expired')


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux cgroup and signal semantics")
class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = guard.Policy()
        self.limits = SimpleNamespace(ram_mib=32768, vram_mib=3072, disk=[('/scratch', 100)])

    def check(self, row, previous=None, elapsed=31):
        return self.policy.evaluate(row, previous or sample(), elapsed, 1, self.limits)

    def test_cpu_only_observation_keeps_host_ram_floor(self):
        self.assertIsNone(self.check(sample(vram=None))[0])
        self.assertEqual(self.check(sample(vram=None, ram=10000))[0], 'host RAM reserve')

    def test_cpu_only_swap_backoff_preserves_severe_stop(self):
        recovery = guard.SwapRecovery('sustained active swap-out')
        row = dict(sample(), scope_swap=0)
        self.assertEqual(recovery.evaluate('severe active swap-out', 0, 1, row, 100, 0)[0], 'pass')
        self.assertEqual(recovery.evaluate('sustained active swap-out', 1, 1, row, 12, 0)[0], 'pause')
        self.assertEqual(recovery.evaluate('severe active swap-out', 2, 1, row, 100, 0)[0], 'stop')

    def test_startup_has_warning_but_no_moderate_stop(self):
        for now in range(1, 30):
            reason, warnings = self.check(sample(memory=5), elapsed=now)
            self.assertIsNone(reason)
            self.assertEqual(warnings, ['global memory pressure'] if now == 1 else [])

    def test_admission_rate_is_based_on_swap_pages_and_measured_time(self):
        pages = 2**20 // os.sysconf('SC_PAGE_SIZE')
        self.assertEqual(guard.swapout_mib_s(sample(swapout=10+pages), sample(swapout=10), 4), 0.25)
        self.assertEqual(guard.swapout_mib_s(sample(swapout=10), sample(swapout=10), 4), 0)

    def test_sustained_stop_and_warning_recovery(self):
        for _ in range(9):
            self.assertIsNone(self.check(sample(memory=3))[0])
        self.assertEqual(self.check(sample(memory=3))[0], 'sustained global memory pressure')
        self.assertEqual(self.check(sample()), (None, []))
        self.assertEqual(self.check(sample(memory=4)), (None, ['global memory pressure']))

    def test_interrupted_pressure_does_not_accumulate(self):
        for _ in range(30):
            self.assertIsNone(self.check(sample(io=6))[0])
            self.assertIsNone(self.check(sample(io=3))[0])

    def test_scope_reclaim_requires_local_pressure_and_growing_events(self):
        for n in range(1, 16):
            result = self.check(sample(events={'high': n}, local=4), sample(events={'high': n - 1}))[0]
            self.assertEqual(result, None if n < 15 else 'sustained scope reclaim pressure')

    def test_secondary_gpu_snapshot_carries_independent_headroom(self):
        from unittest.mock import patch
        with patch.object(guard, 'scalar', side_effect=[8*2**30, 3*2**30, 75]):
            row, = guard.extra_gpu_snapshot([('0000:18:00.0', 'GPU-example', 6000, 1024)])
        self.assertEqual(row['free_mib'], 5120)
        self.assertEqual(row['admit_mib'], 6000)
        self.assertEqual(row['reserve_mib'], 1024)
        self.assertEqual(row['busy_percent'], 75)

    def test_secondary_gpu_reserve_applies_during_startup(self):
        row = sample()
        row['extra_gpu'] = [{'free_mib': 3071, 'reserve_mib': 3072}]
        self.assertEqual(self.check(row, elapsed=1)[0], 'GPU VRAM reserve')

    def test_emergency_thresholds_apply_during_startup(self):
        for row, reason in (
            (sample(ram=32767), 'host RAM reserve'),
            (sample(vram=3071), 'GPU VRAM reserve'),
            (sample(disk=99), 'disk reserve'),
            (sample(events={'max': 1}), 'scope hard limit or OOM'),
            (sample(events={'oom': 1}), 'scope hard limit or OOM'),
            (sample(memory=10), 'severe global pressure'),
            (sample(io=30), 'severe global pressure'),
            (sample(swapout=100 * 2**20 // os.sysconf('SC_PAGE_SIZE')), 'severe active swap-out'),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(self.check(row, elapsed=1)[0], reason)

    def test_backoff_requires_quiet_window_and_is_bounded(self):
        recovery = guard.PressureRecovery(2)
        recovery.pause(40)
        for n in range(41, 45):
            self.assertIsNone(recovery.observe(sample(), n, 1))
        self.assertIsNone(recovery.observe(sample(memory=2), 45, 1))
        for n in range(46, 50):
            self.assertIsNone(recovery.observe(sample(), n, 1))
        self.assertEqual(recovery.observe(sample(), 50, 1), 'resume')
        self.assertIsNone(recovery.paused_at)
        recovery.pause(52)
        self.assertEqual(recovery.observe(sample(memory=2), 97, 1), 'expired')
        self.assertEqual(recovery.remaining, 0)

    def test_longer_io_backoff_does_not_extend_memory_pause(self):
        recovery = guard.PressureRecovery(2, io_backoff_seconds=120)
        recovery.pause(10, 'sustained global I/O pressure')
        self.assertIsNone(recovery.observe(sample(io=6), 56, 1))
        self.assertEqual(recovery.observe(sample(io=6), 130, 1), 'expired')
        recovery.pause(150, 'sustained global memory pressure')
        self.assertEqual(recovery.observe(sample(memory=4), 195, 1), 'expired')

    def test_live_runner_stops_on_missing_forward_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log, events = root / 'progress.log', root / 'events.jsonl'
            log.touch()
            args = [str(path), '--gpu', '0000:00:00.0', '--gpu-uuid', 'GPU-fixture',
                    '--disk', '/scratch', '100', '--ram-mib', '12288', '--admit-ram-mib', '61440',
                    '--vram-mib', '3072', '--admit-vram-mib', '15000', '--seconds', '0',
                    '--expected-high-gib', '88', '--expected-max-gib', '96', '--events', str(events),
                    '--monitor-moderate-io', '--progress-log', str(log), '--', 'fixture']
            clock = 0.0

            def sleep(seconds):
                nonlocal clock
                clock += seconds

            def wait(timeout):
                sleep(timeout)
                raise subprocess.TimeoutExpired('fixture', timeout)

            def read_text(file):
                if file == Path('/proc/self/cgroup'):
                    return '0::/fixture'
                return 'fixture'

            row = dict(sample(), extra_gpu=[], scope_swap=0, swapin=0)
            child = Mock(pid=12345)
            child.wait.side_effect = wait
            child.poll.return_value = None
            with (patch.object(sys, 'argv', args),
                  patch.object(guard.Path, 'read_text', read_text),
                  patch.object(guard.Path, 'iterdir', return_value=[]),
                  patch.object(guard, 'scalar', side_effect=[88*2**30, 96*2**30, 0]),
                  patch.object(guard.signal, 'signal'),
                  patch.object(guard, 'snapshot', side_effect=lambda *_: row.copy()),
                  patch.object(guard.time, 'monotonic', side_effect=lambda: clock),
                  patch.object(guard.time, 'sleep', side_effect=sleep),
                  patch.object(guard.subprocess, 'Popen', return_value=child) as launch,
                  patch.object(guard, 'scope_members', return_value=set()),
                  patch.object(guard, 'terminate') as terminate):
                self.assertEqual(guard.main(), 75)
            launch.assert_called_once()
            terminate.assert_called_once_with(child, False, unittest.mock.ANY)
            self.assertIn('"reason": "loss of verified forward progress"', events.read_text())

    def test_scope_shutdown_signals_a_worker_outside_the_launch_process_group(self):
        def launch():
            return subprocess.Popen(
                [sys.executable, '-c',
                 'import signal; signal.signal(signal.SIGINT, lambda *_: exit(23)); print("ready", flush=True); signal.pause()'],
                stdout=subprocess.PIPE, start_new_session=True)

        leader = launch()
        detached = launch()
        try:
            self.assertEqual(leader.stdout.readline().strip(), b'ready')
            self.assertEqual(detached.stdout.readline().strip(), b'ready')
            self.assertNotEqual(os.getpgid(leader.pid), os.getpgid(detached.pid))
            with patch.object(guard, 'scope_members', side_effect=lambda scope:
                              {p.pid for p in (leader, detached) if p.poll() is None}):
                guard.terminate(leader, scope=Path('/fixture'))
            self.assertEqual(leader.returncode, 23)
            self.assertEqual(detached.returncode, 23)
        finally:
            for process in (leader, detached):
                process.stdout.close()
                if process.poll() is None:
                    process.kill()
                    process.wait()

    def test_cancellation_signals_owned_process_group(self):
        self.assert_owned_cancellation(False)

    def test_cancellation_releases_paused_worker_to_handle_interrupt(self):
        self.assert_owned_cancellation(True)

    def assert_owned_cancellation(self, paused):
        child = subprocess.Popen(
            [sys.executable, '-c',
             'import signal; signal.signal(signal.SIGINT, lambda *_: exit(23)); print("ready", flush=True); signal.pause()'],
            stdout=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            self.assertEqual(child.stdout.readline().strip(), b'ready')
            if paused:
                os.killpg(child.pid, signal.SIGSTOP)
                self.assertTrue(os.WIFSTOPPED(os.waitpid(child.pid, os.WUNTRACED)[1]))
            guard.terminate(child, paused)
            self.assertEqual(child.returncode, 23)
        finally:
            child.stdout.close()
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


if __name__ == '__main__':
    unittest.main()
