#!/usr/bin/env python3

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("fio-json-extract.py")


class FioJsonExtractTest(unittest.TestCase):
    def run_script(self, job):
        with tempfile.TemporaryDirectory() as tmpdir:
            fixture = Path(tmpdir) / "fio.json"
            fixture.write_text(
                json.dumps(
                    {
                        "global options": {"numjobs": "2"},
                        "jobs": [job],
                    }
                )
            )
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(fixture)],
                capture_output=True,
                text=True,
                check=False,
            )

    def test_uses_read_stats_regardless_of_job_name(self):
        result = self.run_script(
            {
                "jobname": "bench",
                "read": {
                    "lat_ns": {"mean": 1_250_000},
                    "bw_bytes": 2 * 2**20,
                    "iops": 123.9,
                },
            }
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("|      1.2 |      2.0 |      123 |    2 |", result.stdout)

    def test_uses_write_stats_regardless_of_job_name(self):
        result = self.run_script(
            {
                "jobname": "custom-write",
                "write": {
                    "lat_ns": {"mean": 2_500_000},
                    "bw_bytes": 4 * 2**20,
                    "iops": 456,
                },
            }
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("|      2.5 |      4.0 |      456 |    2 |", result.stdout)

    def test_reports_missing_io_stats_clearly(self):
        result = self.run_script({"jobname": "bench"})

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no read/write stats in job 'bench'", result.stderr)


if __name__ == "__main__":
    unittest.main()
