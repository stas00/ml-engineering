import asyncio
import os
import signal
import sys
import tempfile
import threading
import unittest

from testing_utils import execute_subprocess_async


class SubprocessTest(unittest.TestCase):
    # Write a marker on SIGTERM so that we can tell a graceful stop from a kill.
    child_with_cleanup = """
import signal, sys, time

def stop(signum, frame):
    open(sys.argv[1], "w").close()
    sys.exit(0)

signal.signal(signal.SIGTERM, stop)
print("x" * int(sys.argv[2]), flush=True)
time.sleep(10)
"""

    @unittest.skipUnless(os.name == "posix", "requires POSIX signals")
    def test_failed_reader_lets_child_clean_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "stopped")
            cmd = [sys.executable, "-c", self.child_with_cleanup, marker, "200000"]  # over asyncio's 64 KiB line limit
            with self.assertRaises(ValueError):
                execute_subprocess_async(cmd, quiet=True, echo=False)
            self.assertTrue(os.path.exists(marker))

    @unittest.skipUnless(os.name == "posix", "requires POSIX signals")
    @unittest.skipIf(sys.version_info < (3, 11), "asyncio.run handles Ctrl-C differently before Python 3.11")
    def test_ctrl_c_lets_child_clean_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = os.path.join(tmp, "stopped")
            cmd = [sys.executable, "-c", self.child_with_cleanup, marker, "1"]
            interrupt = threading.Timer(1, os.kill, (os.getpid(), signal.SIGINT))
            interrupt.start()
            try:
                with self.assertRaises(KeyboardInterrupt):
                    execute_subprocess_async(cmd, quiet=True, echo=False)
            finally:
                interrupt.cancel()
            self.assertTrue(os.path.exists(marker))

    @unittest.skipUnless(os.name == "posix", "relies on the worker inheriting the pipes")
    def test_timeout_when_launcher_is_gone_but_worker_holds_pipes(self):
        launcher = """
import subprocess, sys
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"])
print("launched")
"""
        with self.assertRaises(asyncio.TimeoutError):
            execute_subprocess_async([sys.executable, "-c", launcher], timeout=1, quiet=True, echo=False)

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
