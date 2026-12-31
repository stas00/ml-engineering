import asyncio
import importlib.util
import logging
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from parameterized import parameterized

import testing_utils
from testing_utils import CaptureStd, CaptureStderr, CaptureStdout, execute_subprocess_async, mockenv_context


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

    def test_env_is_passed(self):
        cmd = [sys.executable, "-c", "import os; print(os.environ['FOO'])"]
        result = execute_subprocess_async(cmd, env={**os.environ, "FOO": "bar"}, quiet=True, echo=False)
        self.assertEqual(result.stdout, ["bar"])

    def test_failure_reports_stderr(self):
        cmd = [sys.executable, "-c", "import sys; print('some error', file=sys.stderr); sys.exit(3)"]
        with self.assertRaisesRegex(RuntimeError, "(?s)returncode 3.*some error"):
            execute_subprocess_async(cmd, quiet=True, echo=False)

    def test_no_output_is_a_failure(self):
        with self.assertRaisesRegex(RuntimeError, "produced no output"):
            execute_subprocess_async([sys.executable, "-c", "pass"], quiet=True, echo=False)

    def test_echo_and_live_output(self):
        cmd = [sys.executable, "-c", "print('hello')"]
        with CaptureStdout(replay=False) as cs:
            execute_subprocess_async(cmd)
        self.assertIn("Running:  " + " ".join(cmd), cs.out)
        self.assertIn("stdout: hello", cs.out)
        with CaptureStd(replay=False) as cs:
            execute_subprocess_async(cmd, quiet=True, echo=False)
        self.assertEqual(cs.combined, "")


class RequireTest(unittest.TestCase):
    def is_skipped(self, decorator):
        def test():
            pass

        return getattr(decorator(test), "__unittest_skip__", False)

    @testing_utils.require_torch
    def test_number_of_gpus(self):
        # decorator: the numbers of GPUs, out of 0 to 3, it skips the test with
        skipped_with = {
            testing_utils.require_torch_no_gpus: [1, 2, 3],
            testing_utils.require_torch_multi_gpu: [0, 1],
            testing_utils.require_torch_non_multi_gpu: [2, 3],
            testing_utils.require_torch_up_to_2_gpus: [3],
        }
        for n_gpus in range(4):
            with mock.patch("torch.cuda.device_count", return_value=n_gpus):
                self.assertEqual(testing_utils.get_gpu_count(), n_gpus)
                for decorator, skipped in skipped_with.items():
                    with self.subTest(decorator=decorator.__name__, n_gpus=n_gpus):
                        self.assertEqual(self.is_skipped(decorator), n_gpus in skipped)

    def test_torch_is_missing(self):
        # None in sys.modules makes `import torch` fail
        with mock.patch.dict(sys.modules, torch=None), mock.patch("testing_utils._torch_available", False):
            self.assertEqual(testing_utils.get_gpu_count(), 0)
            self.assertFalse(self.is_skipped(testing_utils.require_torch_no_gpus))
            for decorator in (
                testing_utils.require_torch,
                testing_utils.require_torch_multi_gpu,
                testing_utils.require_torch_non_multi_gpu,
                testing_utils.require_torch_up_to_2_gpus,
                testing_utils.require_torch_bf16,
            ):
                with self.subTest(decorator=decorator.__name__):
                    self.assertTrue(self.is_skipped(decorator))

    def test_cuda(self):
        for device, skipped in (("cuda", False), ("cpu", True), (None, True)):
            with self.subTest(device=device), mock.patch("testing_utils.torch_device", device):
                self.assertEqual(self.is_skipped(testing_utils.require_torch_gpu), skipped)

    def test_packages(self):
        for available in (True, False):
            with self.subTest(available=available), mock.patch(
                "testing_utils.importlib.util.find_spec", return_value=object() if available else None
            ):
                self.assertEqual(self.is_skipped(testing_utils.require_deepspeed), not available)
                self.assertEqual(self.is_skipped(testing_utils.require_bnb), not available)
                if available:
                    testing_utils.require_bnb_non_decorator()
                else:
                    with self.assertRaises(unittest.SkipTest):
                        testing_utils.require_bnb_non_decorator()


class TorchTest(unittest.TestCase):
    @testing_utils.require_torch
    def test_assert_equal_and_close(self):
        import torch

        a = torch.tensor([1.0, 2.0])
        testing_utils.torch_assert_equal(a, a.clone())
        testing_utils.torch_assert_close(a, a + 1e-7)
        with self.assertRaises(AssertionError):
            testing_utils.torch_assert_equal(a, a + 1e-6)
        with self.assertRaises(AssertionError):
            testing_utils.torch_assert_close(a, a + 1e-2)

    def test_set_seed(self):
        def draw():
            numbers = [random.random(), np.random.rand()]
            if testing_utils.is_torch_available():
                import torch

                numbers.append(torch.rand(1).item())
            return numbers

        testing_utils.set_seed(1)
        first = draw()
        self.assertNotEqual(draw(), first)
        testing_utils.set_seed(1)
        self.assertEqual(draw(), first)


class EnvTest(unittest.TestCase):
    def test_parse_flag(self):
        for value, expected in (("1", True), ("yes", True), ("TRUE", True), ("0", False), ("no", False), ("off", False)):
            with self.subTest(value=value), mockenv_context(FLAG=value):
                self.assertIs(testing_utils.parse_flag_from_env("FLAG"), expected)
        with mockenv_context("FLAG"):
            self.assertIs(testing_utils.parse_flag_from_env("FLAG"), False)
            self.assertIs(testing_utils.parse_flag_from_env("FLAG", default=True), True)
        with mockenv_context(FLAG="maybe"), self.assertRaisesRegex(ValueError, "FLAG must be yes or no"):
            testing_utils.parse_flag_from_env("FLAG")

    def test_parse_int(self):
        with mockenv_context(NUMBER="12"):
            self.assertEqual(testing_utils.parse_int_from_env("NUMBER"), 12)
        with mockenv_context("NUMBER"):
            self.assertIsNone(testing_utils.parse_int_from_env("NUMBER"))
            self.assertEqual(testing_utils.parse_int_from_env("NUMBER", default=5), 5)
        with mockenv_context(NUMBER="1.5"), self.assertRaisesRegex(ValueError, "NUMBER must be a int"):
            testing_utils.parse_int_from_env("NUMBER")

    def test_mockenv(self):
        @testing_utils.mockenv(FOO="1")
        def get_foo():
            return os.environ["FOO"]

        with mockenv_context("FOO"):
            self.assertEqual(get_foo(), "1")
            self.assertNotIn("FOO", os.environ)

    def test_mockenv_context_restores(self):
        with mock.patch.dict(os.environ, {"CHANGED": "old", "REMOVED": "old"}):
            os.environ.pop("ADDED", None)
            before = dict(os.environ)
            with self.assertRaises(ZeroDivisionError), mockenv_context("REMOVED", CHANGED="new", ADDED="new"):
                self.assertEqual((os.environ["CHANGED"], os.environ["ADDED"]), ("new", "new"))
                self.assertNotIn("REMOVED", os.environ)
                1 / 0
            self.assertEqual(dict(os.environ), before)

    def test_xdist_worker(self):
        with mockenv_context("PYTEST_XDIST_WORKER"):
            self.assertEqual(testing_utils.get_xdist_worker_id(), 0)
            self.assertEqual(testing_utils.get_unique_port_number(), testing_utils.DEFAULT_MASTER_PORT)
        with mockenv_context(PYTEST_XDIST_WORKER="gw3"):
            self.assertEqual(testing_utils.get_xdist_worker_id(), 3)
            self.assertEqual(testing_utils.get_unique_port_number(), testing_utils.DEFAULT_MASTER_PORT + 3)


class CaptureTest(unittest.TestCase):
    def print_both(self):
        print("to stdout")
        print("to stderr", file=sys.stderr)

    def test_both_streams(self):
        with CaptureStd(replay=False) as cs:
            self.print_both()
        self.assertEqual((cs.out, cs.err, cs.combined), ("to stdout\n", "to stderr\n", "to stdout\nto stderr\n"))

    def test_one_stream(self):
        # the outer context gets what the inner one lets through
        with CaptureStd(replay=False) as outer, CaptureStdout(replay=False) as cs:
            self.print_both()
        self.assertEqual((cs.out, outer.out, outer.err), ("to stdout\n", "", "to stderr\n"))
        with CaptureStd(replay=False) as outer, CaptureStderr(replay=False) as cs:
            self.print_both()
        self.assertEqual((cs.err, outer.out, outer.err), ("to stderr\n", "to stdout\n", ""))

    def test_replay(self):
        with CaptureStd(replay=False) as outer, CaptureStd():
            self.print_both()
        self.assertEqual((outer.out, outer.err), ("to stdout\n", "to stderr\n"))

    def test_streams_are_restored_after_exception(self):
        streams = sys.stdout, sys.stderr
        with self.assertRaises(ZeroDivisionError), CaptureStd(replay=False):
            1 / 0
        self.assertEqual((sys.stdout, sys.stderr), streams)

    def test_progress_bar_is_reduced_to_its_last_state(self):
        with CaptureStdout(replay=False) as cs:
            print("first line\n10%\r50%\r100%")
        self.assertEqual(cs.out, "first line\n100%\n")

    def test_logger(self):
        logger = logging.getLogger("test_testing_utils")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        with testing_utils.CaptureLogger(logger) as cl:
            logger.info("inside")
        self.assertEqual(cl.out, "inside\n")
        self.assertEqual(logger.handlers, [])


class PathsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name).resolve()

    def make_case(self, test_file):
        """a started TestCasePlus that believes that its class is defined in `test_file`"""
        case = testing_utils.TestCasePlus()
        with mock.patch("testing_utils.inspect.getfile", return_value=str(test_file)):
            case.setUp()
        self.addCleanup(case.tearDown)
        return case

    def make_repo(self):
        for name in ("m4", "tests/unit"):
            (self.tmp / name).mkdir(parents=True)
        return self.make_case(self.tmp / "tests" / "unit" / "test_x.py")

    def test_accessors(self):
        case = self.make_repo()
        for name, expected in {
            "test_file_path": self.tmp / "tests" / "unit" / "test_x.py",
            "test_file_dir": self.tmp / "tests" / "unit",
            "tests_dir": self.tmp / "tests",
            "data_dir": self.tmp / "tests" / "test_data",
            "repo_root_dir": self.tmp,
            "src_dir": self.tmp,
        }.items():
            with self.subTest(name=name):
                self.assertEqual(getattr(case, name), expected)
                self.assertEqual(getattr(case, f"{name}_str"), str(expected))

    def test_get_env(self):
        case = self.make_repo()
        with mockenv_context(PYTHONPATH="/some/path"):
            env = case.get_env()
            self.assertEqual(env["PYTHONPATH"], f"{self.tmp}:{self.tmp / 'tests'}:/some/path")
            self.assertEqual(os.environ["PYTHONPATH"], "/some/path")

    def test_unique_tmp_dir(self):
        case = self.make_repo()
        removed, kept = case.get_auto_remove_tmp_dir(), case.get_auto_remove_tmp_dir(after=False)
        self.addCleanup(kept.rmdir)
        self.assertNotEqual(removed, kept)
        self.assertTrue(removed.is_dir())
        case.tearDown()
        self.assertFalse(removed.exists())
        self.assertTrue(kept.is_dir())

    def test_chosen_tmp_dir(self):
        case = self.make_repo()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.tmp)
        old_file = self.tmp / "xxx" / "old"

        def get_dir(**kwargs):
            old_file.parent.mkdir(exist_ok=True)
            old_file.touch()
            self.assertEqual(case.get_auto_remove_tmp_dir_str("./xxx", **kwargs), str(self.tmp / "xxx"))

        get_dir(before=False)
        self.assertTrue(old_file.exists())
        get_dir()
        self.assertFalse(old_file.exists())
        case.tearDown()
        self.assertTrue(old_file.parent.is_dir())
        get_dir(after=True)
        case.tearDown()
        self.assertFalse(old_file.parent.exists())

    def test_absolute_tmp_dir_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "can only be a relative path"):
            self.make_repo().get_auto_remove_tmp_dir(str(self.tmp / "xxx"))

    def test_get_tests_dir(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.assertEqual(testing_utils.get_tests_dir(), here)
        self.assertEqual(testing_utils.get_tests_dir("data"), os.path.join(here, "data"))

    def test_extend_sys_path(self):
        before = list(sys.path)
        with self.assertRaises(ZeroDivisionError), testing_utils.ExtendSysPath(self.tmp):
            self.assertEqual(sys.path, [str(self.tmp)] + before)
            1 / 0
        self.assertEqual(sys.path, before)

    def test_files(self):
        file = self.tmp / "config.json"
        testing_utils.write_file(file, '{"lr": 1, "min_lr": 1}')
        testing_utils.replace_str_in_file(file, "1", "2")
        self.assertEqual(testing_utils.read_json_file(file), {"lr": 2, "min_lr": 2})


class ParameterizedTest(unittest.TestCase):
    @parameterized.expand(
        [(0, True), (1, "a-b")], name_func=testing_utils.parameterized_custom_name_func_join_params
    )
    def test_name(self, number, value):
        self.assertEqual(self._testMethodName, {0: "test_name_0_True", 1: "test_name_1_a_b"}[number])


@unittest.skipIf(importlib.util.find_spec("pytest") is None, "requires pytest")
class ReportsTest(unittest.TestCase):
    conftest = """
import testing_utils

def pytest_addoption(parser):
    testing_utils.pytest_addoption_shared(parser)
    testing_utils.pytest_addoption_shared(parser)  # as with a second conftest.py, must not fail

def pytest_terminal_summary(terminalreporter):
    make_reports = terminalreporter.config.getoption("--make-reports")
    if make_reports:
        testing_utils.pytest_terminal_summary_main(terminalreporter, id=make_reports)
"""
    tests = """
import time, warnings, pytest

def test_good():
    time.sleep(0.1)
    warnings.warn("some warning")

def inner():
    assert 1 == 2

def test_bad():
    inner()

@pytest.fixture
def broken():
    raise ValueError("broken fixture")

def test_error(broken):
    pass
"""

    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "conftest.py").write_text(self.conftest)
            Path(tmp, "test_it.py").write_text(self.tests)
            here = os.path.dirname(os.path.abspath(__file__))
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--make-reports=mytests", "test_it.py"],
                cwd=tmp,
                env={**os.environ, "PYTHONPATH": here},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)  # 1: some tests failed
            reports = {file.stem: file.read_text() for file in Path(tmp, "reports", "mytests").iterdir()}

        for name, expected in {
            "durations": r"0\.1\ds call +test_it.py::test_good",
            "errors": "ValueError: broken fixture",
            "failures_long": r"(?s)def test_bad\(\):.*def inner\(\):",
            "failures_short": r"def inner\(\):",
            "failures_line": r"test_it.py:9: assert 1 == 2",
            "stats": "1 failed, 1 passed, 1 warning, 1 error",
            "summary_short": "FAILED test_it.py::test_bad",
            "warnings": "some warning",
        }.items():
            with self.subTest(report=name):
                self.assertRegex(reports[name], expected)
        self.assertNotIn("def test_bad", reports["failures_short"])
