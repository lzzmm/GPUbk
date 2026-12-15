import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bk.config import Config
from bk.timeparse import to_iso
from bk.usage_cli import _print_payload, run_usage_cli
from bk.usage_store import UsageAuditStore


class UsageCliTests(unittest.TestCase):
    def test_gpu_filter_until_and_sm_counts_match_personal_samples(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Config(data_dir=Path(tmp), gpu_count=2)
            at = datetime(2030, 1, 1, tzinfo=timezone.utc)
            rows = [
                dict(
                    window_start=to_iso(at + timedelta(minutes=i)),
                    window_end=to_iso(at + timedelta(minutes=i + 1)),
                    gpu=gpu, uid=uid, status="ok", sample_count=3, observed_seconds=6,
                    active_sample_count=3, active_observed_seconds=6, sm_sample_count=2, avg_sm_percent=30,
                )
                for i in range(2) for gpu in range(2) for uid in (101, 102)
            ]
            UsageAuditStore(config.data_dir).append_rollups(rows)
            args = ["--from", "2030-01-01T08:00:00+08:00", "--until", "2030-01-01T08:01:00+08:00",
                    "--gpu", "0", "--user", "me", "--no-chart"]
            for action in ("me", "users", "samples"):
                with mock.patch("bk.usage_cli.os.getuid", return_value=101), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(run_usage_cli([action, *args, "--json"], config), 0)
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["query"]["gpu"], 0)
                self.assertEqual(payload["coverage"]["record_count"], 1)
                items = payload.get("records", payload.get("users"))
                self.assertEqual([row["uid"] for row in items], [101])
                self.assertEqual(items[0]["sm_sample_count"], 2)
                with mock.patch("bk.usage_cli.os.getuid", return_value=101), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(run_usage_cli([action, *args], config), 0)
                self.assertIn("2/3", out.getvalue())

    def test_sparse_history_does_not_claim_monitor_failure_or_another_uid(self):
        for coverage in ({}, {"store_has_samples": True}):
            payload = {
                "kind": "usage-users", "collector": {"state": "not-seen"},
                "query": {"uid": 202}, "coverage": coverage, "users": [],
            }
            with mock.patch("bk.usage_cli.os.getuid", return_value=101), redirect_stdout(io.StringIO()) as out:
                _print_payload(payload)
            self.assertIn("unknown", out.getvalue())
            self.assertNotIn("Current UID", out.getvalue())
            self.assertNotIn("because the monitor", out.getvalue())

    def test_new_monitor_explains_first_rollup_delay(self):
        now = datetime(2030, 1, 1, 12, tzinfo=timezone.utc)
        payload = {
            "kind": "usage-users",
            "collector": {
                "state": "running",
                "started_at": to_iso(now - timedelta(seconds=12)),
                "age_seconds": 1,
                "rollup_seconds": 60,
            },
            "query": {"start_at": to_iso(now - timedelta(hours=24)), "end_at": to_iso(now)},
            "coverage": {
                "record_count": 0,
                "first_sample_at": None,
                "last_sample_at": None,
                "continuous": False,
            },
            "users": [],
            "warnings": [],
            "truncated": False,
        }

        output = io.StringIO()
        with mock.patch("bk.usage_cli.utc_now", return_value=now), redirect_stdout(output):
            _print_payload(payload, personal=True)

        text = output.getvalue()
        self.assertIn("monitor: healthy | up 12s | sampled 1s ago", text)
        self.assertIn("No finalized usage yet.", text)
        self.assertIn("first summary should appear in about 48s", text)

    def test_human_output_surfaces_truncation_and_storage_warnings(self):
        payload = {
            "kind": "usage-samples",
            "collector": {"state": "not-seen"},
            "records": [],
            "warnings": ["skipped malformed usage record"],
            "truncated": True,
        }

        output = io.StringIO()
        with redirect_stdout(output):
            _print_payload(payload)

        text = output.getvalue()
        self.assertIn("result limit reached", text)
        self.assertIn("warning: skipped malformed usage record", text)

    def test_empty_summary_explains_numeric_uid_mismatch(self):
        payload = {
            "kind": "usage-users",
            "collector": {"state": "running", "rollup_seconds": 60},
            "coverage": {
                "record_count": 0,
                "first_sample_at": None,
                "last_sample_at": None,
                "continuous": False,
                "store_has_samples": True,
                "matching_process_event": False,
            },
            "query": {},
            "users": [],
        }

        output = io.StringIO()
        with mock.patch("bk.usage_cli.os.getuid", return_value=1003), redirect_stdout(output):
            _print_payload(payload, personal=True)

        text = output.getvalue()
        self.assertIn("samples exist, but none match your current numeric UID", text)
        self.assertIn("Current UID: 1003", text)


if __name__ == "__main__":
    unittest.main()
