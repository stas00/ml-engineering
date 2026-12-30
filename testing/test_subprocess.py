import asyncio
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

    def test_captures_both_streams(self):
        cmd = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr)"]
        result = execute_subprocess_async(cmd, timeout=10, quiet=True, echo=False)
        self.assertEqual(result.stdout, ["out"])
        self.assertEqual(result.stderr, ["err"])
