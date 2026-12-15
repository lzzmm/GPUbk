"""Read-only GPUBK helper. Run without arguments for a synthetic, offline demo."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import smtplib
import socket
import ssl
import subprocess
import sys
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

PERIOD = 30
LOW_SECONDS = 30 * 60
STOP_SECONDS = 5 * 60
MIN_MIB = 4096
MAX_PERCENT = 3
VALID_FRACTION = 0.8
MAX_ROWS = 4096
SETTINGS = Path("/run/alerts")
NODE = re.compile(r"g[0-9]{2,3}")
TAG = re.compile(r"[0-9a-f]{32}")


def tag(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:32]


def percent(value):
    return value if type(value) in (int, float) and 0 <= value <= 100 else None


def proc_state(process, root=Path("/proc")):
    """Confirm that the PID still refers to the GPUBK observation."""
    directory = root / str(process.pid)
    try:
        raw = (directory / "stat").read_bytes()
        info = directory.stat()
        fields = raw.rsplit(b")", 1)[1].split()  # comm may contain parentheses
        if (process.host_uid != info.st_uid
                or process.host_start_id != f"{info.st_ino}:{info.st_ctime_ns}"
                or int(raw.split(b" ", 1)[0]) != process.pid):
            return None
        return int(fields[19]), fields[0] == b"T"  # fields 22 and 3
    except (IndexError, ValueError, OSError):
        return None


def collect():
    """Runs on a GPU host with GPUBK installed, never on the NAS."""
    from bk.config import load_config
    from bk.gpu import has_process_telemetry, has_process_utilization, snapshot
    from bk.usage import is_system_gpu_process

    if os.environ.get("BK_GPU_SIM_FILE"):
        raise ValueError("simulation disabled in live mode")
    config = load_config()
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not boot:
        raise ValueError("boot identity unavailable")
    # The initial NVML query can return buffered samples from before this poll.
    primed = set()
    for d in snapshot(config):
        if d.source == "nvml" and has_process_utilization(d):
            for p in d.processes:
                if p.gpu_memory_mb < MIN_MIB or p.pid <= 0:
                    continue
                before = proc_state(p)
                if before:
                    primed.add((d.index, d.device_uuid, p.pid, before[0]))
    if primed:
        time.sleep(1.1)
    rows = []
    for d in snapshot(config):
        if d.source not in ("nvml", "nvidia-smi"):
            raise ValueError("GPU telemetry unavailable")
        board = tag(boot, d.device_uuid, d.index)
        rows.append([d.index, board, "board", d.memory_used_mb,
                     percent(d.utilization_percent), False])
        if not has_process_telemetry(d):
            continue
        for p in d.processes:
            if ("C" not in p.kind.split("+") or is_system_gpu_process(p)
                    or p.gpu_memory_mb < MIN_MIB or p.pid <= 0):
                continue
            state = proc_state(p)
            if not state:
                continue
            start, stopped = state
            fresh = (d.index, d.device_uuid, p.pid, start) in primed
            sm = percent(p.sm_utilization_percent) if fresh and has_process_utilization(d) else None
            rows.append([d.index, tag(board, p.pid, start), "process",
                         p.gpu_memory_mb, sm, stopped])
    return validate(rows)


def validate(rows):
    if not isinstance(rows, list) or not 0 < len(rows) <= MAX_ROWS:
        raise ValueError("invalid snapshot")
    seen, boards, required = set(), set(), set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("invalid observation")
        gpu, token, kind, mib, util, stopped = row
        if (type(gpu) is not int or not 0 <= gpu < 1024
                or not isinstance(token, str) or not TAG.fullmatch(token)
                or token in seen or kind not in ("board", "process")
                or type(mib) is not int or not 0 <= mib <= 10**8
                or (util is not None and percent(util) is None)
                or type(stopped) is not bool):
            raise ValueError("invalid metric")
        seen.add(token)
        if kind == "board":
            if gpu in boards or stopped:
                raise ValueError("invalid board")
            boards.add(gpu)
        required.add(gpu)
    if required != boards:
        raise ValueError("incomplete snapshot")
    return rows


@dataclass
class Track:
    readings: deque
    stopped_since: float | None = None

    def observe(self, now, util, stopped, kind):
        if stopped and self.stopped_since is None:
            self.stopped_since = now
        elif not stopped:
            self.stopped_since = None
        self.readings.append((now, util))
        cutoff = now - LOW_SECONDS
        while len(self.readings) > 1 and self.readings[1][0] <= cutoff:
            self.readings.popleft()
        if self.stopped_since is not None and now - self.stopped_since >= STOP_SECONDS:
            recent = sum(t >= now - STOP_SECONDS - PERIOD / 2 for t, _ in self.readings)
            if recent >= VALID_FRACTION * (STOP_SECONDS // PERIOD + 1):
                return "stop"
        if self.readings[0][0] > cutoff:
            return None
        valid = [u for _, u in self.readings if u is not None]
        expected = max(len(self.readings), LOW_SECONDS // PERIOD + 1)
        if len(valid) >= VALID_FRACTION * expected and sum(valid) <= MAX_PERCENT * len(valid):
            return kind
        return None


class Detector:
    """One detector per node. Loss of evidence restarts the full observation window."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None
        self.tracks = {}
        self.sent = set()

    def observe(self, now, rows):
        if self.previous is not None and not 0 < now - self.previous <= 2 * PERIOD:
            self.reset()
        self.previous = now
        current, active = {}, {}
        for gpu, token, kind, mib, util, stopped in rows:
            if mib < MIN_MIB:
                continue
            key = (gpu, token, kind)
            track = self.tracks.get(key) or Track(deque(maxlen=2 * LOW_SECONDS // PERIOD + 2))
            current[key] = track
            reason = track.observe(now, util, stopped, kind)
            if reason:
                active[key] = reason
        self.tracks = current
        detailed = {key[0] for key, reason in active.items() if reason != "board"}
        events = {(key, reason) for key, reason in active.items()
                  if reason != "board" or key[0] not in detailed}
        # A missing latest reading neither opens nor re-arms a low-load incident.
        self.sent.intersection_update(events)
        return {(key, reason) for key, reason in events - self.sent
                if reason == "stop" or current[key].readings[-1][1] is not None}

    def acknowledge(self, events):
        self.sent.update(events)


def describe(node, events):
    if not NODE.fullmatch(node):
        raise ValueError("invalid node alias")
    counts = Counter((key[0], reason) for key, reason in events)
    lines = [f"GPUBK · {node} · 显存占用待核查"]
    for (gpu, reason), count in sorted(counts.items()):
        if reason == "stop":
            detail = f"{count} 个进程近 {STOP_SECONDS // 60} 分钟采样均为 T（已停止）"
        elif reason == "process":
            detail = f"{count} 个进程近 {LOW_SECONDS // 60} 分钟各自平均 SM ≤ {MAX_PERCENT}%"
        else:
            detail = f"近 {LOW_SECONDS // 60} 分钟整卡平均利用率 ≤ {MAX_PERCENT}%（未归因）"
        lines.append(f"GPU {gpu} · {detail}")
    lines.append(f"显存门槛 {MIN_MIB} MiB。请在服务器核查，未自动处理任务。")
    return "\n".join(lines)


def check_destination(host, port):
    if (not isinstance(host, str) or len(host) > 253
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.:-]*", host)
            or type(port) is not int or not 1 <= port <= 65535):
        raise ValueError("invalid destination")


def nodes(mode):
    config = json.loads((SETTINGS / "nodes.json").read_bytes())
    if not isinstance(config, dict) or not 1 <= len(config) <= 16:
        raise ValueError("invalid node list")
    for node, spec in config.items():
        if (not NODE.fullmatch(node) or not isinstance(spec, dict)
                or set(spec) - {"host", "port", "user"}):
            raise ValueError("invalid node")
        if mode != "probe" and (not isinstance(spec.get("user"), str)
                                or not re.fullmatch(r"[a-z_][a-z0-9_-]{0,31}", spec["user"])):
            raise ValueError("invalid account")
        check_destination(spec["host"], spec["port"])
    return config


def probe(spec):
    """Single configured SSH endpoint. No credentials, no authentication."""
    with (socket.create_connection((spec["host"], spec["port"]), timeout=5) as conn,
          conn.makefile("rb") as stream):
        for _ in range(4):
            if stream.readline(256).startswith(b"SSH-2.0-"):
                return
        raise ValueError("SSH banner unavailable")


def pull(node, spec):
    if not NODE.fullmatch(node):
        raise ValueError("invalid node")
    command = [
        "/usr/bin/ssh", "-F", "/dev/null", "-T", "-o", f"IdentityFile={SETTINGS}/id_{node}",
        "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none",
        "-o", "PreferredAuthentications=publickey", "-o", "ClearAllForwardings=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "UpdateHostKeys=no",
        "-o", f"HostKeyAlias={node}", "-o", f"UserKnownHostsFile={SETTINGS / 'known_hosts'}",
        "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ConnectTimeout=5",
        "-p", str(spec["port"]), "-l", spec["user"], "--", spec["host"], "gpubk-sample",
    ]
    result = subprocess.run(command, check=True, timeout=12, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if len(result.stdout) > 512_000:
        raise ValueError("oversized snapshot")
    return validate(json.loads(result.stdout))


def send(channel, body):
    cfg = json.loads((SETTINGS / (channel + ".json")).read_bytes())
    if not isinstance(cfg, dict):
        raise TypeError("invalid notification configuration")
    check_destination(cfg["host"], cfg["port"])
    secret = (SETTINGS / (channel + ".secret")).read_text().rstrip("\r\n")
    if not secret or "\n" in secret or "\r" in secret:
        raise ValueError("invalid notification secret")
    tls = ssl.create_default_context(cafile=cfg.get("ca_file"))
    if channel == "smtp":
        for field in ("from", "to", "user"):
            if not isinstance(cfg[field], str) or not cfg[field].strip():
                raise ValueError("invalid mail account")
        for address in (cfg["from"], cfg["to"]):
            if not re.fullmatch(r"[^\s<>,;@]+@[^\s<>,;@]+", address):
                raise ValueError("one mailbox required")
        msg = EmailMessage()
        msg["From"], msg["To"] = cfg["from"], cfg["to"]
        msg["Subject"] = body.splitlines()[0]
        msg.set_content(body)
        if cfg["tls"] == "implicit":
            connection = smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=8, context=tls)
        elif cfg["tls"] == "starttls":
            connection = smtplib.SMTP(cfg["host"], cfg["port"], timeout=8)
        else:
            raise ValueError("TLS required")
        with connection as client:
            if cfg["tls"] == "starttls":
                client.starttls(context=tls)
            client.login(cfg["user"], secret)
            if client.send_message(msg):
                raise ValueError("recipient refused")
    elif channel == "ntfy":
        topic = cfg["topic"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", topic):
            raise ValueError("invalid topic")
        server = http.client.HTTPSConnection(cfg["host"], cfg["port"], timeout=8, context=tls)
        try:
            server.request("POST", "/" + topic, body.encode(),
                           {"Authorization": "Bearer " + secret, "Content-Type": "text/plain"})
            if not 200 <= server.getresponse().status < 300:
                raise ValueError("ntfy rejected the message")
        finally:
            server.close()
    else:
        raise ValueError("unsupported channel")


FAILURES = (OSError, ValueError, TypeError, LookupError, OverflowError, RecursionError,
            subprocess.SubprocessError, http.client.HTTPException, smtplib.SMTPException)


class Watch:
    def __init__(self, node, spec, channel):
        self.node, self.spec, self.channel = node, spec, channel
        self.detector = Detector()
        self.retry_at = 0
        self.failed = False
        self.started = False

    def tick(self, now, mode):
        try:
            if mode == "probe":
                probe(self.spec)
                print(self.node, "已收到 SSH 服务响应，尚未登录")
                return True
            rows = pull(self.node, self.spec)
        except FAILURES as exc:
            self.detector.reset()
            if not self.failed:
                if mode == "probe":
                    hint = "未收到 SSH 响应，请核对地址、端口和网络权限"
                elif isinstance(exc, subprocess.CalledProcessError) and exc.returncode == 255:
                    hint = "SSH 连接失败，请核对主机指纹、专用密钥和授权"
                else:
                    hint = "未取得有效快照，请检查采集程序及权限"
                print(self.node, hint + "，状态未知", file=sys.stderr)
            self.failed = True
            return False
        if mode == "once" or self.failed or not self.started:
            cards = sum(row[2] == "board" for row in rows)
            sm = sum(row[2] == "process" and row[4] is not None for row in rows)
            print(self.node, f"已读取 {cards} 张卡，达到显存门槛且有 SM 读数的进程数 {sm}")
        self.failed = False
        self.started = True
        if mode == "once":
            return True
        events = self.detector.observe(now, rows)
        if not events or now < self.retry_at:
            return True
        body = describe(self.node, events)
        if self.channel:
            try:
                send(self.channel, body)
            except FAILURES:
                print(self.node, "通知失败，5 分钟后仅重试仍满足条件的告警", file=sys.stderr)
                self.retry_at = now + 300
                return False
        self.detector.acknowledge(events)
        self.retry_at = now + 300
        print(body, flush=True)
        return True


def demo():
    detector = Detector()
    rows = [[0, tag("gpu"), "board", 22000, 2, False]]
    rows += [[0, tag(i), "process", 5000, 1, False] for i in range(4)]
    print("离线演示，未连接服务器或发信")
    for now in range(0, LOW_SECONDS + 2 * PERIOD, PERIOD):
        events = detector.observe(now, validate(rows))
        if events:
            print(describe("g01", events))
            detector.acknowledge(events)


def export_project(destination: Path):
    """Export a fresh, self-contained NAS project without reading any credentials."""
    source = Path(__file__).resolve()
    assets = source.parent / "data" / "gpu-alerts"
    files = {
        "gpu_occupancy_alerts.py": source,
        ".dockerignore": assets / "dockerignore",
        "Dockerfile": assets / "Dockerfile",
        "compose.yaml": assets / "compose.yaml",
        "nodes.example.json": assets / "nodes.example.json",
        "smtp.example.json": assets / "smtp.example.json",
        "ntfy.example.json": assets / "ntfy.example.json",
    }
    # Read every required asset before creating the target. Never merge with
    # an existing project, which may already contain private settings.
    exported = {name: path.read_bytes() for name, path in files.items()}
    destination.mkdir(mode=0o700)
    for name, contents in exported.items():
        with (destination / name).open("xb") as handle:
            handle.write(contents)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=["demo", "sample", "probe", "once", "watch", "export"],
                        default="demo", nargs="?")
    parser.add_argument("--send", choices=["smtp", "ntfy"], help="watch only, default log only")
    parser.add_argument("--output", type=Path, help="new NAS project directory for export")
    args = parser.parse_args(argv)
    if args.send and args.mode != "watch":
        parser.error("--send requires watch")
    if args.mode == "export":
        if not args.output:
            parser.error("export requires --output NEW_DIRECTORY")
        if not (Path(__file__).resolve().parent / "data" / "gpu-alerts").is_dir():
            parser.error("run export from the installed GPUBK package")
        try:
            export_project(args.output)
        except FileExistsError:
            parser.error("output already exists, choose a new directory")
        print(f"NAS project exported to {args.output}")
        return 0
    if args.output:
        parser.error("--output requires export")
    if args.mode == "demo":
        demo()
        return 0
    if args.mode == "sample":
        print(json.dumps(collect(), separators=(",", ":")))
        return 0
    targets = [Watch(name, spec, args.send) for name, spec in nodes(args.mode).items()]
    with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
        while True:
            now = time.monotonic()
            results = list(pool.map(lambda task: task.tick(time.monotonic(), args.mode), targets))
            if args.mode != "watch":
                return 0 if all(results) else 1
            time.sleep(max(1.0, PERIOD - (time.monotonic() - now)))


def cli():
    try:
        return main()
    except FAILURES as exc:
        print(f"GPUBK 操作失败（{type(exc).__name__}），请核对目录、配置和采集权限", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(cli())
