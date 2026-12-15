import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bk import occupancy_alerts as alerts
from bk.gpu import GpuProcessSnapshot, GpuSnapshot


def frame(n=1, util=1, board=95, memory=4096, stopped=False, card=0, seed="a"):
    rows = [[card, alerts.tag(card), "board", memory * n, board, False]]
    return rows + [[card, alerts.tag(seed, card, i), "process", memory, util, stopped]
                   for i in range(n)]


def replay(rows, end=1800, period=30):
    detector = alerts.Detector()
    emitted = []
    for now in range(0, end + 1, period):
        batch = rows(now) if callable(rows) else rows
        events = detector.observe(now, alerts.validate(batch))
        if events:
            emitted.append((now, alerts.describe("g01", events)))
            detector.acknowledge(events)
    return emitted


class DetectionTests(unittest.TestCase):
    def test_four_on_one_card_once(self):
        result = replay(frame(n=4, board=1), end=5400)
        self.assertEqual([when for when, _ in result], [1800])
        self.assertIn("4 个进程", result[0][1])
        self.assertNotIn("整卡", result[0][1])
        self.assertNotIn(alerts.tag("a", 0, 0), result[0][1])

    def test_four_cards_one_message(self):
        result = replay([row for i in range(4) for row in frame(card=i)])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][1].count("1 个进程"), 4)

    def test_busy_card_does_not_mask_idle_process(self):
        rows = frame(n=4, board=95)
        rows[1][4] = 91
        self.assertIn("3 个进程", replay(rows)[0][1])
        self.assertFalse(replay(frame(util=4)))
        self.assertFalse(replay(frame(memory=4095)))
        self.assertFalse(replay(frame(util=1), end=1770))

    def test_missing_never_implies_zero(self):
        self.assertFalse(replay(frame(util=None, board=None)))
        self.assertFalse(replay(frame(util=None)))
        result = replay(frame(util=None, board=0))
        self.assertIn("整卡", result[0][1])
        self.assertNotIn("个进程", result[0][1])
        self.assertFalse(replay(lambda t: frame(util=None if t < 390 else 0)))
        self.assertTrue(replay(lambda t: frame(util=None if t < 360 else 3)))
        self.assertFalse(replay(lambda t: frame(util=None if t == 1800 else 0)))
        self.assertEqual(len(replay(lambda t: frame(util=None if t == 1830 else 0), 2400)), 1)

    def test_insufficient_sampling(self):
        self.assertFalse(replay(frame(), period=60))
        self.assertFalse(replay(frame(stopped=True), end=300, period=60))

    def test_memory_drop_or_identity_change_restarts_window(self):
        self.assertFalse(replay(lambda t: frame(memory=1024 if t == 900 else 4096)))
        self.assertFalse(replay(lambda t: frame(seed="a" if t < 900 else "b")))
        detector = alerts.Detector()
        for t in [*range(0, 910, 30), *range(1050, 1801, 30)]:
            self.assertFalse(detector.observe(t, frame()))

    def test_stopped_is_distinct_and_requires_continuity(self):
        result = replay(frame(util=None, stopped=True), end=2100)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0][0], 300)
        self.assertIn("采样均为 T", result[0][1])
        self.assertFalse(replay(lambda t: frame(stopped=t != 180), end=300))

    def test_rearm_after_release(self):
        result = replay(lambda t: frame(memory=0 if t == 1830 else 5000), end=3660)
        self.assertEqual([when for when, _ in result], [1800, 3660])

    def test_bad_or_ambiguous_input_rejected(self):
        for rows in ([], None, {}, frame() * 2, frame()[1:], frame(util=101),
                     frame(stopped=1), frame(util=True), frame(util=float("nan"))):
            with self.assertRaises(ValueError):
                alerts.validate(rows)


class SamplerTests(unittest.TestCase):
    def test_proc_state_last_parenthesis_and_start_time(self):
        p = GpuProcessSnapshot(42, host_uid=7, host_start_id="5:40")
        root = MagicMock()
        proc = root.__truediv__.return_value
        proc.stat.return_value = SimpleNamespace(st_uid=7, st_ino=5, st_ctime_ns=40)
        for state in [b"T", b"t", b"S", b"D", b"R"]:
            proc.__truediv__.return_value.read_bytes.return_value = (
                b"42 (name) ) " + state + b" 0" * 18 + b" 701 0")
            self.assertEqual(alerts.proc_state(p, root), (701, state == b"T"))
        proc.stat.return_value.st_ctime_ns = 99
        self.assertIsNone(alerts.proc_state(p, root))

    def test_only_whitelisted_fields_and_fresh_process_identity(self):
        def card(pid):
            p = GpuProcessSnapshot(pid, uid=20001, username="example_user",
                                   command="train --private", gpu_memory_mb=6000,
                                   sm_utilization_percent=0)
            return GpuSnapshot(0, "test", 6200, 8000, 1, processes=(p,), source="nvml")
        with (patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""}),
              patch("bk.config.load_config"), patch.object(Path, "read_text", return_value="boot"),
              patch("bk.gpu.snapshot", side_effect=[[card(456789)], [card(456789)],
                                                    [card(456789)], [card(123456)]]),
              patch.object(alerts, "proc_state", return_value=(10, False)),
              patch.object(alerts.time, "sleep")):
            rows = alerts.collect()
            self.assertEqual(rows[1][4], 0)
            serialized = json.dumps(rows)
            for secret in ("example_user", "--private", "456789", "boot"):
                self.assertNotIn(secret, serialized)
            self.assertIsNone(alerts.collect()[1][4])

    def test_board_only_source_never_invents_owner(self):
        board = GpuSnapshot(0, "test", 32000, 49000, 0, source="nvidia-smi")
        with (patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""}),
              patch("bk.config.load_config"), patch.object(Path, "read_text", return_value="boot"),
              patch("bk.gpu.snapshot", return_value=[board])):
            rows = alerts.collect()
            self.assertEqual(len(rows), 1)
            result = replay(rows)
            self.assertIn("整卡", result[0][1])
            self.assertNotIn("进程", result[0][1])

    def test_unknown_source_is_failure(self):
        with (patch.dict(os.environ, {"BK_GPU_SIM_FILE": ""}),
              patch("bk.config.load_config"), patch.object(Path, "read_text", return_value="boot"),
              patch("bk.gpu.snapshot", return_value=[GpuSnapshot(0, "unknown")]),
              self.assertRaises(ValueError)):
            alerts.collect()


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.spec = {"host": "compute.example.invalid", "port": 22, "user": "observer"}
        self.out = io.StringIO()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stdout(self.out))
        stack.enter_context(contextlib.redirect_stderr(self.out))

    def test_export_creates_offline_project_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "observer"
            args = ["export", "--output", str(target)]
            self.assertEqual(alerts.main(args), 0)
            expected = {"Dockerfile", ".dockerignore", "gpu_occupancy_alerts.py",
                        "compose.yaml", "nodes.example.json", "smtp.example.json",
                        "ntfy.example.json"}
            self.assertEqual({f.name for f in target.iterdir()}, expected)
            self.assertEqual((target.stat().st_mode & 0o777), 0o700)
            self.assertIn('command: ["demo"]', (target / "compose.yaml").read_text())
            for config in target.glob("*.json"):
                self.assertNotIn("secret", json.loads(config.read_bytes()))
            helper = target / "gpu_occupancy_alerts.py"
            self.assertEqual(helper.read_bytes(), Path(alerts.__file__).read_bytes())
            helper.write_text("preserve")
            with self.assertRaises(SystemExit):
                alerts.main(args)
            self.assertEqual(helper.read_text(), "preserve")
            alias = Path(tmp) / "alias"
            alias.symlink_to(target)
            with self.assertRaises(SystemExit):
                alerts.main(["export", "--output", str(alias)])
            self.assertEqual(helper.read_text(), "preserve")

    def test_demo_offline_and_send_guard(self):
        with (patch.object(alerts, "pull") as pull, patch.object(alerts, "send") as send,
              patch.object(alerts, "nodes") as nodes):
            self.assertEqual(alerts.main([]), 0)
            self.assertIn("4 个进程", self.out.getvalue())
            for mode in ("once", "probe", "sample", "demo", "export"):
                with self.assertRaises(SystemExit):
                    alerts.main([mode, "--send", "smtp"])
            pull.assert_not_called()
            nodes.assert_not_called()
            send.assert_not_called()

    def test_probe_single_destination_no_login(self):
        config = {"g01": {"host": self.spec["host"], "port": 22}}
        with (patch.object(Path, "read_bytes", return_value=json.dumps(config).encode()),
              patch.object(alerts.socket, "create_connection") as connect,
              patch.object(alerts, "pull") as pull, patch.object(alerts, "send") as send):
            stream = connect.return_value.__enter__.return_value.makefile.return_value
            read = stream.__enter__.return_value.readline
            read.return_value = b"SSH-2.0-Example\r\n"
            self.assertEqual(alerts.main(["probe"]), 0)
            connect.assert_called_once_with((self.spec["host"], 22), timeout=5)
            read.return_value = b""
            self.assertEqual(alerts.main(["probe"]), 1)
            pull.assert_not_called()
            send.assert_not_called()
            with self.assertRaises(ValueError):
                alerts.nodes("once")

    def test_once_uses_pinned_ssh_no_secrets_or_delivery(self):
        with (patch.object(alerts, "nodes", return_value={"g01": self.spec}),
              patch.object(subprocess, "run") as run, patch.object(alerts, "send") as send):
            run.return_value.stdout = json.dumps(frame()).encode()
            self.assertEqual(alerts.main(["once"]), 0)
            argv = run.call_args.args[0]
            self.assertIn("StrictHostKeyChecking=yes", argv)
            self.assertIn("HostKeyAlias=g01", argv)
            self.assertIn("BatchMode=yes", argv)
            self.assertIn("IdentityFile=/run/alerts/id_g01", argv)
            self.assertIn("IdentityAgent=none", argv)
            self.assertEqual(argv[-1], "gpubk-sample")
            self.assertNotIn("shell", run.call_args.kwargs)
            self.assertNotIn(alerts.tag("a", 0, 0), self.out.getvalue())
            send.assert_not_called()
            with self.assertRaises(ValueError):
                alerts.pull("-oProxyCommand", self.spec)

    def test_network_fault_restarts_evidence(self):
        task = alerts.Watch("g01", self.spec, "smtp")
        with (patch.object(alerts, "pull") as fetch, patch.object(alerts, "send") as send):
            fetch.side_effect = [frame()] * 60 + [OSError("secret")] + [frame()] * 61
            for now in range(0, 3630, 30):
                task.tick(now, "watch")
            send.assert_not_called()
            task.tick(3630, "watch")
            send.assert_called_once()
            self.assertNotIn("secret", self.out.getvalue())

    def test_notification_failure_retries_while_active(self):
        task = alerts.Watch("g01", self.spec, "smtp")
        with (patch.object(alerts, "pull", return_value=frame()),
              patch.object(alerts, "send", side_effect=[OSError("secret"), None]) as send):
            for now in range(0, 2100, 30):
                task.tick(now, "watch")
            self.assertEqual(send.call_count, 1)
            for now in range(2100, 3600, 30):
                task.tick(now, "watch")
            self.assertEqual(send.call_count, 2)
            self.assertNotIn("secret", self.out.getvalue())

    def test_smtp_enforces_tls(self):
        config = dict(self.spec, port=465, to="admin@example.invalid", tls="implicit")
        config["from"] = "alert@example.invalid"
        with (patch.object(Path, "read_bytes") as cfg,
              patch.object(Path, "read_text", return_value="example\n"),
              patch.object(alerts.smtplib, "SMTP_SSL") as secure,
              patch.object(alerts.smtplib, "SMTP") as start):
            cfg.return_value = json.dumps(config).encode()
            client = secure.return_value.__enter__.return_value
            client.send_message.return_value = {}
            alerts.send("smtp", "GPUBK\n示例")
            client.login.assert_called_once_with("observer", "example")
            self.assertTrue(secure.call_args.kwargs["context"].check_hostname)
            cfg.return_value = json.dumps(dict(config, tls="starttls", port=587)).encode()
            client = start.return_value.__enter__.return_value
            client.starttls.side_effect = OSError("TLS unavailable")
            with self.assertRaises(OSError):
                alerts.send("smtp", "GPUBK\n示例")
            client.login.assert_not_called()
            cfg.return_value = json.dumps(dict(config, tls="off")).encode()
            with self.assertRaises(ValueError):
                alerts.send("smtp", "GPUBK\n示例")

    def test_watch_defaults_to_log_only(self):
        task = alerts.Watch("g01", self.spec, None)
        with (patch.object(alerts, "pull", return_value=frame(n=4)),
              patch.object(alerts, "send") as send):
            for now in range(0, 3600, 30):
                self.assertTrue(task.tick(now, "watch"))
            send.assert_not_called()
            self.assertEqual(self.out.getvalue().count("4 个进程"), 1)

    def test_same_card_on_two_nodes_keeps_separate_evidence(self):
        first = alerts.Watch("g01", self.spec, "smtp")
        second = alerts.Watch("g02", self.spec, "smtp")
        with (patch.object(alerts, "pull", return_value=frame(n=4)),
              patch.object(alerts, "send") as send):
            for now in range(0, 1830, 30):
                first.tick(now, "watch")
                if now >= 900:
                    second.tick(now, "watch")
            send.assert_called_once()
            self.assertIn("g01", send.call_args.args[1])
            for now in range(1830, 2730, 30):
                second.tick(now, "watch")
            self.assertEqual(send.call_count, 2)
            self.assertIn("g02", send.call_args.args[1])

    def test_recovered_condition_is_not_retried(self):
        task = alerts.Watch("g01", self.spec, "smtp")
        with (patch.object(alerts, "pull") as fetch,
              patch.object(alerts, "send", side_effect=OSError("secret")) as send):
            fetch.return_value = frame()
            for now in range(0, 1830, 30):
                task.tick(now, "watch")
            fetch.return_value = frame(memory=0)
            for now in range(1830, 3600, 30):
                task.tick(now, "watch")
            send.assert_called_once()
            self.assertNotIn("secret", self.out.getvalue())

    def test_private_alias_and_host_validation(self):
        for name, host in (("real-name", "dummy.invalid"), ("g01", "-override"),
                           ("g01", "host\nother"), ("g01", "bad name")):
            config = {name: {"host": host, "port": 22, "user": "observer"}}
            with (patch.object(Path, "read_bytes", return_value=json.dumps(config).encode()),
                  self.assertRaises(ValueError)):
                alerts.nodes("watch")

    def test_ntfy_refuses_redirects(self):
        config = {"host": "notify.example.invalid", "port": 443, "topic": "gpu-alerts"}
        with (patch.object(Path, "read_bytes", return_value=json.dumps(config).encode()),
              patch.object(Path, "read_text", return_value="example"),
              patch.object(alerts.http.client, "HTTPSConnection") as connection):
            server = connection.return_value
            server.getresponse.return_value.status = 307
            with self.assertRaises(ValueError):
                alerts.send("ntfy", "GPUBK\n示例")
            server.request.assert_called_once()
            server.close.assert_called_once()
            self.assertTrue(connection.call_args.kwargs["context"].check_hostname)
