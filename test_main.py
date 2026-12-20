"""Regression tests for Lazy 3.0. Run with python3 -m unittest -v."""

import csv
import gzip
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import unittest
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import main


class AnalysisTests(unittest.TestCase):
    def test_entropy_matches_full_recalculation(self):
        randomizer = random.Random(7)
        for size in (1, 3, 32, 500):
            sliding = main.SlidingWindowEntropy(size)
            expected = deque(maxlen=size)
            for _ in range(1500):
                value = str(randomizer.randrange(23))
                sliding.update(value)
                expected.append(value)
                self.assertAlmostEqual(sliding.entropy, sliding.entropy_of(expected), places=10)
            sliding.reset()
            sliding.update("again")
            self.assertEqual(sliding.entropy, 0)

    def test_temporal_cap(self):
        processor = main.AdvancedLogProcessor(main.LogProcessorConfig(event_buffer_size=10))
        for _ in range(12000):
            processor.process_line("ok", 1)
        report = processor.get_comprehensive_report()
        self.assertEqual(report["temporal_analysis"]["samples_retained"], 10)
        self.assertEqual(report["events_retained"], 10)

    def test_temporal_order_and_expiry(self):
        monitor = main.TemporalPatternAnalyzer(10, 3)
        for stamp in (20, 10, 15, 5, 25):
            monitor.record(stamp, stamp * 2)
        self.assertEqual(list(monitor._timestamps), [15, 20, 25])
        self.assertEqual(list(monitor._values), [30, 40, 50])

    def test_retention_modes(self):
        for mode, lengths in [("lazy", [200, 200]), ("hybrid", [200, 306]), ("eager", [300, 306])]:
            config = main.LogProcessorConfig(processing_mode=mode)
            processor = main.AdvancedLogProcessor(config)
            processor.process_line("x" * 300)
            processor.process_line("ERROR " + "x" * 300)
            self.assertEqual([len(e["line"]) for e in processor._event_buffer], lengths)

    def test_year_boundary(self):
        now = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
        self.assertEqual(main.TimestampParser.parse("Dec 31 23:59:59 host message", now), now - 1)
        self.assertEqual(main.TimestampParser.parse("Feb 31 23:59:59 host message", now), now)

    def test_fallback(self):
        for line in ("{broken", "ordinary", '{"MESSAGE":"bad","__REALTIME_TIMESTAMP":"invalid"}'):
            self.assertEqual(main.TimestampParser.decode(line, 42), (42, line, "fallback"))


class CommandTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.log = self.root / "messages"
        self.data = "Dec 20 01:00:00 host ERROR first\nDec 20 02:00:00 host second\n"
        self.log.write_text(self.data)
        self.command = [sys.executable, main.__file__]

    def cli(self, *args, status=0, **kwargs):
        run = subprocess.run(
            self.command + list(args), capture_output=True, text=True, timeout=10, **kwargs
        )
        self.assertEqual(run.returncode, status, run.stderr)
        self.assertNotIn("Traceback", run.stderr)
        return run

    def test_input_aliases(self):
        link = self.root / "link"
        link.symlink_to(self.log)
        hard = self.root / "hard"
        os.link(self.log, hard)
        for path in (self.log, link, hard):
            for flag in ("--csv", "--output", "--events-jsonl"):
                self.cli("--file", self.log, flag, path, status=2)
                self.assertEqual(self.log.read_text(), self.data)

    def test_redirected_stdin(self):
        with self.log.open() as stream:
            self.cli("--stdin", "--events-jsonl", self.log, stdin=stream, status=2)
        self.assertEqual(self.log.read_text(), self.data)

    def test_export_collision(self):
        self.cli("--output", self.log, "--csv", self.log, status=2)
        self.assertEqual(self.log.read_text(), self.data)

    def test_gzip_syslog(self):
        path = self.root / "test.gz"
        path.write_bytes(gzip.compress(self.data.encode()))
        result = json.loads(self.cli("--file", path, "--syslog-year", "2024", "--json").stdout)
        self.assertEqual(result["timestamp_sources"], {"syslog": 2})
        self.assertEqual(result["last_timestamp"] - result["first_timestamp"], 3600)
        self.assertEqual(result["window_statistics"]["total_events"], 1)

    def test_journal_and_severity(self):
        record = {"__REALTIME_TIMESTAMP": "1700000000123456", "MESSAGE": "ERROR example"}
        events = self.root / "events"
        out = self.root / "out.csv"
        self.cli(
            "--stdin",
            "--severity",
            "error=critical",
            "--events-jsonl",
            events,
            "--csv",
            out,
            input=json.dumps(record),
        )
        event = json.loads(events.read_text())
        self.assertEqual(event["line"], record["MESSAGE"])
        self.assertEqual(event["timestamp"], 1700000000.123456)
        self.assertEqual(event["timestamp_source"], "journal")
        with out.open() as stream:
            self.assertEqual(next(csv.DictReader(stream))["severity"], "critical")

    def test_large_line_is_one_record(self):
        report = json.loads(
            self.cli(
                "--stdin", "--max-line-length", "50", "--json", input="x" * 200000 + "\nnext"
            ).stdout
        )
        self.assertEqual(report["truncated_records"], 1)
        self.assertEqual(report["total_events_processed"], 2)

    def test_custom_rule(self):
        rules = self.root / "rules"
        rules.write_text(json.dumps({"disk": "disk full"}))
        report = json.loads(
            self.cli(
                "--stdin",
                "--json",
                "--patterns",
                rules,
                "--severity",
                "disk=high",
                input="Disk full",
            ).stdout
        )
        self.assertEqual(report["anomalies_by_type"], {"pattern_disk": 1})

    def test_follow_rotation_and_truncation(self):
        self.log.write_text("partial")
        events = self.root / "events"

        def wait_for(count):
            for _ in range(300):
                if events.exists() and len(events.read_text().splitlines()) >= count:
                    return
                time.sleep(0.01)
            self.fail("follow timed out")

        args = ["--file", self.log, "--follow", "--poll-interval", "0.01", "--events-jsonl", events]
        with subprocess.Popen(
            self.command + args, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc:
            try:
                wait_for(0)
                time.sleep(0.05)
                with self.log.open("a") as stream:
                    stream.write(" line\n")
                wait_for(1)
                for index in (1, 2):
                    self.log.rename(self.root / str(index))
                    self.log.write_text(f"replacement {index}\n")
                    wait_for(index + 1)
                self.log.write_text("x\n")
                wait_for(4)
            finally:
                proc.terminate()
                proc.communicate(timeout=5)
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(
            [json.loads(line)["line"] for line in events.read_text().splitlines()],
            ["partial line", "replacement 1", "replacement 2", "x"],
        )


if __name__ == "__main__":
    unittest.main()
