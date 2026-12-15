import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bk.collector_status import COLLECTOR_STATUS_SCHEMA_VERSION, collector_document
from bk.config import Config
from bk.timeparse import parse_iso, to_iso
from bk.usage_schema import TIER_FOR_RESOLUTION, aggregate_rollups, encode_rollup
from bk.usage_api import UsageQueryService, auto_resolution, summarize_public_rollups
from bk.usage_store import UsageAuditStore, UsageRetentionPolicy
from bk.telemetry import (
    CollectorStatusSink,
    TELEMETRY_INGEST_SCHEMA_VERSION,
    open_usage_query,
    open_usage_store,
)
from bk.workload import describe_workload


class UsageApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name)
        self.config = Config(data_dir=self.data_dir, gpu_count=2)
        self.store = UsageAuditStore(self.data_dir)
        self.api = UsageQueryService(self.config, self.store)
        self.start = datetime(2030, 1, 1, 12, 0, tzinfo=timezone.utc)

    def tearDown(self):
        self.tmp.cleanup()

    def test_user_summary_is_uid_filterable_and_uses_process_metrics(self):
        alice_workload = self.store.register_workload(1001, describe_workload("torchrun train.py"))
        bob_workload = self.store.register_workload(1002, describe_workload("python eval.py"))
        self.store.append_rollups(
            [
                self._record(1001, "alice", 0, alice_workload, status="ok", active=60),
                self._record(1002, "bob", 1, bob_workload, status="unreserved", active=60),
            ]
        )

        payload = self.api.users(
            start=self.start - timedelta(minutes=1),
            end=self.start + timedelta(minutes=2),
            resolution="1m",
            uid=1001,
        )

        self.assertEqual(payload["schema_version"], "gpubk.usage.v1")
        self.assertEqual(payload["coverage"]["record_count"], 1)
        self.assertEqual(payload["coverage"]["first_sample_at"], "2030-01-01T12:00:00Z")
        self.assertEqual(payload["coverage"]["last_sample_at"], "2030-01-01T12:01:00Z")
        self.assertFalse(payload["coverage"]["continuous"])
        self.assertEqual(len(payload["users"]), 1)
        alice = payload["users"][0]
        self.assertEqual(alice["uid"], 1001)
        self.assertEqual(alice["active_gpu_seconds"], 60)
        self.assertEqual(alice["reserved_gpu_seconds"], 60)
        self.assertEqual(alice["workloads"][0]["kind"], "training")
        self.assertIn("not divided", payload["notes"][1])

    def test_requested_coarser_resolution_is_filled_from_current_minute_data(self):
        workload_id = self.store.register_workload(1001, describe_workload("python train.py"))
        self.store.append_rollups([self._record(1001, "alice", 0, workload_id, status="ok", active=60)])

        payload = self.api.samples(
            start=self.start,
            end=self.start + timedelta(minutes=5),
            resolution="5m",
            uid=1001,
        )

        self.assertEqual(payload["query"]["resolution_seconds"], 300)
        self.assertEqual(payload["coverage"]["record_count"], 1)
        self.assertEqual(len(payload["records"]), 1)
        self.assertEqual(payload["records"][0]["resolution_seconds"], 300)
        self.assertEqual(payload["records"][0]["workloads"][0]["label"], "train.py")
        summaries = summarize_public_rollups(payload["records"])
        self.assertEqual(summaries[0]["uid"], 1001)
        self.assertEqual(summaries[0]["active_gpu_seconds"], 60)
        self.assertEqual(summaries[0]["workloads"][0]["label"], "train.py")

    def _minute(self, offset, *, gpu=0, uid=1001, node=None, seconds=60, booking="base", sm=40):
        at = self.start + timedelta(minutes=offset)
        row = self._record(uid, f"user{uid}", gpu, 1, status="ok", active=seconds)
        row.update(
            window_start=to_iso(at), window_end=to_iso(at + timedelta(minutes=1)),
            reservation_ids=[booking], sample_count=seconds // 2, active_sample_count=seconds // 2,
            observed_seconds=seconds, workload_observed_seconds={"1": seconds},
            avg_sm_percent=sm, max_sm_percent=sm, sm_sample_count=seconds // 2 if sm is not None else 0,
        )
        if node:
            row["extensions"] = {"gpubk.node": {"schema": 1, "id": node}}
        return row

    def _compact(self, minutes, seconds=300):
        by_day = {}
        for item in aggregate_rollups(minutes, seconds):
            day = parse_iso(item["window_start"]).date()
            by_day.setdefault(day, []).append(encode_rollup(item))
        for day, rows in by_day.items():
            self.store._write_closed_partition(TIER_FOR_RESOLUTION[seconds], day, rows)

    def _check_total(self, expected, **query):
        samples = self.api.samples(**query)
        users = self.api.users(**query)
        self.assertFalse(samples["truncated"] or users["truncated"])
        self.assertEqual(users["coverage"], samples["coverage"])
        self.assertEqual(users["users"], summarize_public_rollups(samples["records"]))
        self.assertEqual(sum(u["active_gpu_seconds"] for u in users["users"]), expected)
        return samples["records"]

    def test_backfill_covers_entire_range_and_only_missing_buckets(self):
        # Full first day, missing second day and a hole in the last day's 5m partition.
        day = 1440
        rows = [self._minute(i) for i in (*range(5), *range(day, day + 4), 2 * day, 2 * day + 60)]
        self.store.append_rollups(rows)
        self._compact(rows[:5] + rows[-2:-1])
        for resolution in ("auto", "5m", "1m", "1h", "1d"):
            with self.subTest(resolution=resolution):
                self._check_total(
                    660, start=self.start, end=self.start + timedelta(days=3),
                    resolution=resolution, uid=1001,
                )

    def test_same_bucket_full_detail_can_replace_a_stale_subtotal_without_adding_it(self):
        day = 1440
        rows = [self._minute(i) for i in (*range(5), *range(day, day + 4), 2 * day, 2 * day + 1)]
        self.store.append_rollups(rows)
        for width in (300, 600, 3600):
            self._compact(rows[:5] + rows[-2:-1], width)
        for resolution in ("auto", "1m", "5m", "10m", "1h", "1d"):
            self._check_total(
                660, start=self.start, end=self.start + timedelta(days=3), resolution=resolution,
            )

    def test_finer_subset_never_replaces_a_more_complete_bucket(self):
        rows = [self._minute(i) for i in range(3)]
        self.store.append_rollups(rows[:1])
        self._compact(rows)
        self._check_total(180, start=self.start, end=self.start + timedelta(minutes=5), resolution="5m")

    def test_late_minute_in_sealed_bucket_is_counted_once_after_compaction(self):
        day = self.start.replace(hour=0)
        self.store.append_rollups([self._minute(0)])
        self.store.maintain(UsageRetentionPolicy(minute_days=0), now=day + timedelta(days=1))
        self.store.append_rollups([self._minute(1), self._minute(0)])
        for resolution in ("5m", "10m", "1h", "1d"):
            self._check_total(120, start=day, end=day + timedelta(days=1), resolution=resolution)

    def test_missing_first_hour_is_filled_before_aggregating_other_source_tiers(self):
        rows = [self._minute(i) for i in (0, 5, 10, 15, 20, 60)]
        self.store.append_rollups(rows)
        self._compact(rows[2:5:2])
        self._compact(rows[2:4], 600)
        self._compact(rows[-1:], 3600)
        self._check_total(360, start=self.start, end=self.start + timedelta(days=1), resolution="1d")

    def test_segments_survive_retries_filters_and_cross_tier_overlap(self):
        rows = []
        for gpu, durations in enumerate(((4, 2, 2, 2), (2, 2, 2, 4))):
            for i, seconds in enumerate(durations):
                token = f"r-{gpu}-{i}"
                row = self._minute(0, gpu=gpu, seconds=seconds, booking=token, sm=10 * i)
                row.update(record_id=token, max_gpu_memory_mb=8000 if i == 1 else 100)
                rows.append(row)
        self.store.append_rollups(rows + rows[::-1] + [self._minute(0, uid=1002)])
        self._compact(rows[:4])
        for resolution in ("1m", "5m", "10m"):
            with self.subTest(resolution=resolution):
                args = dict(start=self.start, end=self.start + timedelta(hours=1), resolution=resolution, uid=1001)
                selected = self._check_total(20, **args)
                self.assertEqual(len(selected), 8 if resolution == "1m" else 2)
                self.assertEqual(len({rid for r in selected for rid in r["reservation_ids"]}), 8)
                self._check_total(10, **args, gpu=0)
                user = self.api.users(**args, gpu=0)["users"][0]
                self.assertEqual(user["max_gpu_memory_mb"], 8000)
                self.assertEqual(user["avg_sm_percent"], 12)

    def test_shuffled_fragments_are_stable_across_storage_order(self):
        rows = [
            dict(self._minute(0, gpu=gpu, booking=str(i), seconds=s), record_id=f"{gpu}-{i}")
            for gpu, durations in enumerate(((4, 2, 2, 2), (2, 2, 2, 4)))
            for i, s in enumerate(durations)
        ]
        self.store.append_rollups(rows[1::2] + rows[::2] + rows[::-1])
        output = self._check_total(20, start=self.start, end=self.start + timedelta(minutes=1))
        self.assertEqual([r["record_id"] for r in output], [r["record_id"] for r in rows])

    def test_end_to_end_weekly_totals_include_uncompacted_previous_utc_day(self):
        self.start = self.start.replace(hour=0)
        self.api = UsageQueryService(Config(data_dir=self.data_dir, gpu_count=4), self.store)

        def minutes(offset, seconds):
            for i in range((seconds + 59) // 60):
                yield self._minute(offset + i // 4, gpu=i % 4, seconds=min(60, seconds - i * 60))

        earlier = list(minutes(0, 1_067_680))
        gap = list(minutes(5 * 1440, 345_252))
        self.store.append_rollups(earlier + gap)
        self._compact(earlier)
        args = dict(start=self.start, end=self.start + timedelta(days=7), uid=1001)
        self.assertEqual(self.api.users(**args)["users"][0]["active_gpu_seconds"], 1_412_932)
        self.assertEqual(self.api.users(**args, resolution="1m")["users"][0]["active_gpu_seconds"], 1_412_932)

    def test_overlapping_gpu_zero_on_separate_nodes_and_legacy_retries(self):
        a = dict(self._minute(0, node="a"), record_id="local-1")
        b = dict(self._minute(0, node="b"), record_id="local-1", status="unreserved")
        c = dict(self._minute(0, node="c"), record_id="local-1")
        self.store.append_rollups([a, b, c, a])
        self._compact([a])
        old = [self._minute(0, booking=bid, seconds=2) for bid in ("p", "q", "p")]
        self.store.rollups_path.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
        for resolution in ("1m", "5m"):
            with self.subTest(resolution=resolution):
                args = dict(start=self.start, end=self.start + timedelta(minutes=5), resolution=resolution)
                selected = self._check_total(184, **args)
                user = summarize_public_rollups(selected)[0]
                self.assertEqual(user["nodes"], ["a", "b", "c", "legacy"])
                self.assertEqual(user["violation_gpu_seconds"], 60)

    def test_adjacent_rollup_windows_across_utc_midnight(self):
        start = self.start.replace(hour=23, minute=59)
        middle = start + timedelta(minutes=1)
        end = middle + timedelta(minutes=1)
        local = timezone(timedelta(hours=8))
        rows = []
        for instant in (start, middle, end):
            for gpu in range(4):
                row = self._record(1001, "alice", gpu, 1, status="ok", active=60)
                row.update(window_start=instant.isoformat(), window_end=(instant + timedelta(minutes=1)).isoformat())
                rows.append(row)
        self.store.append_rollups(rows)
        for left, right, total in ((start, middle, 240), (middle, end, 240), (start, end, 480)):
            with self.subTest(left=left, right=right):
                args = dict(start=left.astimezone(local), end=right.astimezone(local), uid=1001)
                samples = self.api.samples(**args)
                self.assertEqual(sum(r["observed_seconds"] for r in samples["records"]), total)
                self.assertEqual(samples["coverage"]["record_count"], len(samples["records"]))
                self.assertEqual(self.api.users(**args)["users"][0]["active_gpu_seconds"], total)

    def test_sm_counts_exclude_unknown_values_but_include_zero(self):
        rows = [self._minute(i, seconds=2, sm=value) for i, value in enumerate((0, None, 60))]
        self.store.append_rollups(rows + [self._minute(0, uid=1002, seconds=2, sm=None)])
        for resolution in ("1m", "5m"):
            with self.subTest(resolution=resolution):
                args = dict(start=self.start, end=self.start + timedelta(minutes=5), resolution=resolution)
                self._check_total(8, **args)
                known, missing = self.api.users(**args)["users"]
                self.assertEqual(known["avg_sm_percent"], 30)
                self.assertEqual((known["sm_sample_count"], known["sample_count"]), (2, 3))
                self.assertAlmostEqual(known["sm_coverage"], 2 / 3)
                self.assertIsNone(missing["avg_sm_percent"])
                self.assertEqual(missing["sm_sample_count"], 0)
                self.assertEqual(missing["sm_coverage"], 0)

    def test_missing_mean_cannot_report_valid_sm_or_overstate_the_denominator(self):
        # Bypass the current writer to simulate inconsistent historical counters.
        self.store.ensure()
        rows = [
            dict(self._minute(0, seconds=2, sm=None), sm_sample_count=1),
            dict(self._minute(1, seconds=2, sm=0), sm_sample_count=7),
        ]
        self.store.rollups_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for resolution in ("1m", "5m"):
            args = dict(start=self.start, end=self.start + timedelta(minutes=5), resolution=resolution)
            records = self._check_total(4, **args)
            self.assertEqual(sum(row["sm_sample_count"] for row in records), 1)
            user = self.api.users(**args)["users"][0]
            self.assertEqual(user["sm_coverage"], 0.5)
            self.assertEqual(user["avg_sm_percent"], 0)

    def test_changing_container_attribution_stays_separate_during_read_only_backfill(self):
        rows = [self._minute(i, node="a") for i in range(3)]
        for row, source in zip(rows, ["host", "container-reservation", "container-ambiguous"]):
            row["extensions"]["gpubk.container-summary"] = {"identity_sources": [source]}
        self.store.append_rollups(rows)
        with self.assertRaisesRegex(ValueError, "aggregation rule"):
            aggregate_rollups(rows, 300)
        args = dict(start=self.start, end=self.start + timedelta(minutes=5), resolution="5m")
        records = self._check_total(180, **args)
        self.assertEqual(len(records), 3)
        user = self.api.users(**args)["users"][0]
        for key in ("verified_gpu_seconds", "inferred_gpu_seconds", "ambiguous_gpu_seconds"):
            self.assertEqual(user[key], 60)

    def test_overlapping_finer_rows_do_not_consume_the_backfill_budget(self):
        rows = [self._minute(i) for i in range(6)]
        self.store.append_rollups(rows)
        self._compact(rows[:5])
        with mock.patch("bk.usage_api.MAX_QUERY_RECORDS", 2):
            self._check_total(
                360, start=self.start, end=self.start + timedelta(days=90), resolution="5m", limit=2,
            )

    def test_truncated_source_is_reported_even_when_output_fits(self):
        self.store.append_rollups([self._minute(i) for i in range(3)])
        with mock.patch("bk.usage_api.MAX_QUERY_RECORDS", 2):
            for query in (self.api.samples, self.api.users):
                payload = query(start=self.start, end=self.start + timedelta(hours=1), resolution="5m", limit=2)
                self.assertTrue(payload["truncated"])
                self.assertTrue(any("limit" in warning for warning in payload["warnings"]))
                self.assertFalse(payload["coverage"]["continuous"])

    def test_filtered_out_rows_still_have_a_scan_limit(self):
        self.store.append_rollups([self._minute(i, uid=1002) for i in range(20)])
        with mock.patch("bk.usage_api.MAX_QUERY_SCAN_RECORDS", 5, create=True):
            for query in (self.api.users, self.api.samples):
                result = query(start=self.start, end=self.start + timedelta(days=3), uid=1001)
                self.assertTrue(result["truncated"])
                self.assertFalse(result["coverage"]["record_count"])
                self.assertTrue(any("limit" in message for message in result["warnings"]))

    def test_old_partial_history_warns_about_retention_without_asserting_outage(self):
        self.store.append_rollups([self._minute(15)])
        with mock.patch("bk.usage_api.utc_now", return_value=self.start + timedelta(days=90)):
            result = self.api.users(start=self.start, end=self.start + timedelta(days=2), resolution="1m")
        self.assertEqual(result["users"][0]["active_gpu_seconds"], 60)
        self.assertTrue(any("retention" in message for message in result["warnings"]))
        self.assertFalse(result["coverage"]["continuous"])

    def test_unaligned_edge_prefers_finer_starts_for_both_queries(self):
        rows = [self._minute(i) for i in range(5)]
        self.store.append_rollups(rows)
        self._compact(rows)
        a = self.start
        b = a + timedelta(minutes=2, seconds=10)
        c = a + timedelta(minutes=5)
        for resolution in ("1m", "5m", "1h"):
            self._check_total(180, start=a, end=b, resolution=resolution)
            self._check_total(120, start=b, end=c, resolution=resolution)
            self._check_total(300, start=a, end=c, resolution=resolution)

    def test_partial_requested_bucket_reports_precision_and_clipped_coverage(self):
        self.store.append_rollups([self._minute(i) for i in range(5)])
        left = self.start + timedelta(minutes=1)
        right = self.start + timedelta(minutes=4)
        result = self.api.samples(start=left, end=right, resolution="5m")
        self.assertEqual(result["records"][0]["observed_seconds"], 180)
        self.assertTrue(result["records"][0]["partial"])
        self.assertEqual(result["coverage"]["first_sample_at"], to_iso(left))
        self.assertEqual(result["coverage"]["last_sample_at"], to_iso(right))

    def test_outputs_report_their_own_limits_after_sorting_and_uid_filtering(self):
        self.store.append_rollups([self._minute(3, uid=1002), self._minute(1), self._minute(0)])
        args = dict(start=self.start, end=self.start + timedelta(hours=1), limit=1)
        samples, users = self.api.samples(**args), self.api.users(**args)
        self.assertTrue(samples["truncated"] and users["truncated"])
        self.assertEqual(samples["records"][0]["window_start"], to_iso(self.start))
        self.assertEqual(users["users"][0]["active_gpu_seconds"], 120)
        self.assertTrue(all(any("limit" in warning for warning in p["warnings"]) for p in (samples, users)))
        self.assertFalse(self.api.users(**args, uid=1001)["truncated"])

    def test_coarse_only_edges_are_unknown_and_never_interpolated(self):
        self.store.ensure()
        self._compact([self._minute(i) for i in range(5)])
        for start, end in ((0, 2), (2, 5)):
            payload = self.api.users(
                start=self.start + timedelta(minutes=start), end=self.start + timedelta(minutes=end),
                resolution="5m", uid=1001,
            )
            self.assertFalse(payload["users"])
            self.assertFalse(payload["coverage"]["continuous"])
            self.assertFalse(payload["coverage"]["store_has_samples"])
            self.assertTrue(any("unknown" in message for message in payload["warnings"]))

    def test_empty_user_query_does_not_diagnose_coarser_history_as_a_uid_mismatch(self):
        self.store.ensure()
        self._compact([self._minute(0)])
        result = self.api.users(
            start=self.start, end=self.start + timedelta(hours=1), resolution="1m", uid=1001,
        )
        self.assertFalse(result["users"])
        self.assertFalse(result["coverage"]["store_has_samples"])
        self.assertTrue(any("unknown" in warning for warning in result["warnings"]))

    def test_event_on_midnight_cutoff_is_visible_only_to_the_events_api(self):
        end = self.start.replace(hour=0) + timedelta(days=1)
        self.store.append_events([{
            "timestamp": to_iso(end), "event_id": "cutoff", "event": "process-start",
            "uid": 1001, "gpu": 0, "pid": 1, "key": "local", "status": "ok",
        }])
        args = dict(start=end - timedelta(minutes=1), end=end, uid=1001, gpu=0)
        self.assertEqual(len(self.api.events(**args)["records"]), 1)
        self.assertFalse(self.api.users(**args)["coverage"]["matching_process_event"])

    def test_zero_sample_denominator_and_legacy_sm_breakdown_are_unknown(self):
        row = self._minute(0, seconds=0, sm=None)
        summary = summarize_public_rollups([row])[0]
        self.assertIsNone(summary["avg_sm_percent"])
        self.assertIsNone(summary["sm_coverage"])
        self.assertIsNone(summary.get("sm_partial_sample_count"))

    def test_large_query_skips_proven_compacted_sources_and_keeps_late_rows(self):
        day = self.start.replace(hour=0)
        self.store.append_rollups([self._minute(1440 * i) for i in range(10)])
        self.store.maintain(UsageRetentionPolicy(minute_days=0), now=day + timedelta(days=11))
        self.store.append_rollups([self._minute(9 * 1440 + 15)])
        query = dict(start=day, end=day + timedelta(days=400), resolution="5m", uid=1001)
        with mock.patch.object(self.store, "_read_jsonl", wraps=self.store._read_jsonl) as reads:
            result = self.api.users(**query)
        self.assertEqual(result["users"][0]["active_gpu_seconds"], 660)
        minute_reads = [call.args[0] for call in reads.call_args_list if "minute" in call.args[0].parts]
        # Reconcile the single reopened day with its sealed source to detect retries.
        self.assertEqual(len(minute_reads), 2)
        self.assertEqual({path.suffix for path in minute_reads}, {".jsonl", ".gz"})
        self.assertEqual(len({path.name[:10] for path in minute_reads}), 1)

    def test_midnight_origin_does_not_hide_the_first_partial_bucket(self):
        day = self.start.replace(hour=0)
        self.start = day
        self.store.append_rollups([self._minute(i) for i in range(5)])
        self.store.maintain(UsageRetentionPolicy(minute_days=0), now=day + timedelta(days=1))
        self._check_total(180, start=day + timedelta(minutes=2), end=day + timedelta(days=1), resolution="5m")

    def test_empty_user_query_reports_empty_coverage(self):
        payload = self.api.users(
            start=self.start,
            end=self.start + timedelta(hours=1),
            resolution="1m",
            uid=1001,
        )

        self.assertEqual(payload["users"], [])
        self.assertEqual(
            payload["coverage"],
            {
                "record_count": 0,
                "first_sample_at": None,
                "last_sample_at": None,
                "continuous": False,
                "store_has_samples": False,
                "matching_process_event": False,
            },
        )

    def test_empty_uid_query_distinguishes_samples_owned_by_another_uid(self):
        workload_id = self.store.register_workload(1002, describe_workload("python train.py"))
        self.store.append_rollups(
            [self._record(1002, "bob", 0, workload_id, status="ok", active=60)]
        )

        payload = self.api.users(
            start=self.start,
            end=self.start + timedelta(hours=1),
            resolution="1m",
            uid=1001,
        )

        self.assertEqual(payload["users"], [])
        self.assertTrue(payload["coverage"]["store_has_samples"])
        self.assertFalse(payload["coverage"]["matching_process_event"])

    def test_event_api_expands_workload_without_exposing_command_arguments(self):
        workload_id = self.store.register_workload(
            1001,
            describe_workload("python train.py --api-key super-secret"),
        )
        self.store.append_events(
            [
                {
                    "event": "process-start",
                    "timestamp": self.start.isoformat().replace("+00:00", "Z"),
                    "event_id": "event-1",
                    "key": "g0:p1:s1",
                    "gpu": 0,
                    "pid": 1,
                    "uid": 1001,
                    "username": "alice",
                    "workload_id": workload_id,
                    "kind": "C",
                    "status": "ok",
                    "reservation_ids": [],
                }
            ]
        )

        payload = self.api.events(
            start=self.start - timedelta(seconds=1),
            end=self.start + timedelta(seconds=1),
            uid=1001,
        )

        text = str(payload)
        self.assertEqual(payload["records"][0]["workload"]["label"], "train.py")
        self.assertNotIn("super-secret", text)
        self.assertNotIn("api-key", text)

    def test_capabilities_expose_stable_interfaces_and_retention(self):
        payload = self.api.capabilities()

        self.assertEqual(payload["storage_format"], "gpubk.usage/1")
        self.assertEqual(payload["interfaces"]["writer_protocol"], "bk.telemetry.TelemetrySink")
        self.assertEqual(
            payload["interfaces"]["cluster_history_schema"],
            "gpubk.cluster-history.v1",
        )
        self.assertEqual(
            payload["interfaces"]["collector_status_protocol"],
            "bk.telemetry.CollectorStatusSink",
        )
        self.assertEqual(payload["collector"]["state"], "not-seen")
        self.assertNotIn("collector", payload["storage"])
        self.assertEqual(payload["retention"]["minute_days"], 30)
        self.assertEqual(payload["topology"]["record_extension"], "gpubk.node")
        self.assertFalse(payload["topology"]["multi_node_scheduling"])
        self.assertTrue(payload["topology"]["immutable_history_archive"])
        self.assertEqual(payload["retention"]["daily_days"], 0)
        self.assertEqual(
            payload["writer_policy"],
            {
                "configured_uid": None,
                "role_required": False,
                "root_owned_config_required": False,
            },
        )
        self.assertTrue(payload["durability"]["append_batch_rollback"])
        self.assertTrue(payload["durability"]["interrupted_tail_repair"])

    def test_every_public_query_reports_collector_freshness(self):
        self.store.save_collector_status(
            collector_document(
                monitor_id="monitor-api",
                status="running",
                uid=1001,
                pid=4321,
                hostname="gpu-host",
                heartbeat_interval_seconds=60.0,
                sample_interval_seconds=2.0,
                rollup_seconds=60,
                started_at=self.start - timedelta(minutes=1),
                sampled_at=self.start,
                written_at=self.start,
                devices=[
                    {
                        "gpu": 0,
                        "source": "nvml",
                        "device_telemetry": True,
                        "stable_device_identifier": True,
                        "process_telemetry": True,
                        "process_utilization": True,
                    },
                    {
                        "gpu": 1,
                        "source": "nvml",
                        "device_telemetry": True,
                        "stable_device_identifier": True,
                        "process_telemetry": True,
                        "process_utilization": True,
                    },
                ],
                stable_device_identifier_gap=[],
                process_telemetry_gap=[],
                process_utilization_gap=[],
            )
        )

        with mock.patch("bk.usage_api.utc_now", return_value=self.start):
            payloads = [
                self.api.capabilities(),
                self.api.samples(start=self.start - timedelta(minutes=1), end=self.start),
                self.api.events(start=self.start - timedelta(minutes=1), end=self.start),
                self.api.users(start=self.start - timedelta(minutes=1), end=self.start),
            ]

        self.assertTrue(all(payload["collector"]["state"] == "running" for payload in payloads))
        self.assertTrue(all(payload["collector"]["fresh"] for payload in payloads))
        self.assertTrue(all(payload["collector"]["topology_match"] for payload in payloads))
        self.assertTrue(
            all(
                payload["collector"]["stable_device_identifier_gap"] == []
                for payload in payloads
            )
        )
        self.assertTrue(
            all(payload["collector"]["process_identity_gap"] == [] for payload in payloads)
        )

    def test_public_telemetry_facade_is_ui_independent(self):
        store = open_usage_store(self.config)
        api = open_usage_query(self.config)

        self.assertIsInstance(store, UsageAuditStore)
        self.assertIsInstance(api, UsageQueryService)
        self.assertEqual(TELEMETRY_INGEST_SCHEMA_VERSION, "gpubk.telemetry.v1")
        self.assertEqual(COLLECTOR_STATUS_SCHEMA_VERSION, "gpubk.collector.v1")
        self.assertTrue(hasattr(CollectorStatusSink, "save_collector_status"))

    def test_auto_resolution_scales_with_query_window(self):
        self.assertEqual(auto_resolution(self.start, self.start + timedelta(hours=2)), 60)
        self.assertEqual(auto_resolution(self.start, self.start + timedelta(days=30)), 300)
        self.assertEqual(auto_resolution(self.start, self.start + timedelta(days=300)), 600)
        self.assertEqual(auto_resolution(self.start, self.start + timedelta(days=1000)), 3600)
        self.assertEqual(auto_resolution(self.start, self.start + timedelta(days=2000)), 86400)

    def _record(self, uid, username, gpu, workload_id, *, status, active):
        return {
            "window_start": self.start.isoformat().replace("+00:00", "Z"),
            "window_end": (self.start + timedelta(minutes=1)).isoformat().replace("+00:00", "Z"),
            "partial": False,
            "gpu": gpu,
            "uid": uid,
            "username": username,
            "status": status,
            "reservation_ids": [f"booking-{uid}"] if status == "ok" else [],
            "sample_count": 30,
            "observed_seconds": 60,
            "active_sample_count": 30 if active else 0,
            "active_observed_seconds": active,
            "avg_process_count": 1 if active else 0,
            "max_process_count": 1 if active else 0,
            "sm_sample_count": 30,
            "avg_sm_percent": 50,
            "max_sm_percent": 70,
            "avg_gpu_memory_mb": 4096,
            "max_gpu_memory_mb": 6144,
            "device_util_sample_count": 30,
            "avg_device_util_percent": 60,
            "max_device_util_percent": 80,
            "workload_ids": [workload_id],
            "workload_observed_seconds": {str(workload_id): active},
        }


if __name__ == "__main__":
    unittest.main()
