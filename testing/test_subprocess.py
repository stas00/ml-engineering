import asyncio
import os
import signal
import sys
import unittest

from testing_utils import execute_subprocess_async


class SubprocessTest(unittest.TestCase):
    def test_timeout_while_worker_is_running(self):
        cmd = [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(2)"]
        with self.assertRaises(asyncio.TimeoutError):
            execute_subprocess_async(cmd, timeout=0.1, quiet=True, echo=False)

    def test_timeout_after_worker_closes_pipes(self):
        cmd = [sys.executable, "-c", "import os, time; os.close(1); os.close(2); time.sleep(2)"]
        with self.assertRaises(asyncio.TimeoutError):
            execute_subprocess_async(cmd, timeout=0.2, quiet=True, echo=False)

    @unittest.skipUnless(os.name == "posix", "requires POSIX signals")
    def test_timeout_lets_launcher_stop_worker(self):
        launcher = """
import signal
import subprocess
import sys

worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"])

def stop(signum, frame):
    worker.terminate()
    worker.wait()
    print("worker stopped", file=sys.stderr)
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
signal.pause()
"""
        with self.assertRaisesRegex(asyncio.TimeoutError, "worker stopped"):
            execute_subprocess_async([sys.executable, "-c", launcher], timeout=1, quiet=True, echo=False)

    @unittest.skipUnless(os.name == "posix", "requires POSIX signals")
    def test_signal_exit_is_a_failure(self):
        script = "import os, signal; print('started', flush=True); os.kill(os.getpid(), signal.SIGTERM)"
        cmd = [sys.executable, "-c", script]
        with self.assertRaisesRegex(RuntimeError, f"returncode {-signal.SIGTERM}"):
            execute_subprocess_async(cmd, quiet=True, echo=False)

    def test_captures_both_streams(self):
        cmd = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"]
        result = execute_subprocess_async(cmd, timeout=10, quiet=True, echo=False)
        self.assertEqual(result.stdout, ["out"])
        self.assertEqual(result.stderr, ["err"])
