# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import http.server
import threading
import time
import urllib.parse
from types import SimpleNamespace

import pytest

from slipstream.uptime import MSG_MAX, Monitor
from tests.test_archive import protocol, target  # noqa: F401 (fixtures)
from tests.test_builder import builder  # noqa: F401 (fixture)
from tests.test_transfer import pair  # noqa: F401 (fixture)


class Kuma:
    """A push endpoint that records each push as Kuma reads it; /api/push/missing
    answers 404."""

    def __init__(self):
        self.pushes = []
        pushes = self.pushes

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path, _, query = self.path.partition("?")
                q = urllib.parse.parse_qs(query, keep_blank_values=True)
                # A repeated key is a list to Kuma: a status that is not "up",
                # a message joined with commas.
                status = q.get("status", ["up"])
                msg = ",".join(q.get("msg", ["OK"]))
                pushes.append(("up" if status == ["up"] else "down", msg))
                self.send_response(404 if path.endswith("/missing") else 200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}/api/push"

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def wait_for(self, n):
        deadline = time.monotonic() + 5
        while len(self.pushes) < n and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(self.pushes) >= n, self.pushes
        return self.pushes


@pytest.fixture
def kuma():
    k = Kuma()
    yield k
    k.close()


class Recorder:
    """Stands in for a Monitor in the services' tests."""

    def __init__(self):
        self.results = []

    def result(self, key, ok, msg=""):
        self.results.append((key, ok, msg))

    def start(self):
        return self

    def close(self):
        pass


class TestMonitor:
    def test_start_pushes_up_and_a_failure_pushes_at_once(self, kuma):
        m = Monitor(f"{kuma.base}/t", print, every=3600).start()
        try:
            assert kuma.wait_for(1) == [("up", "ok")]
            m.result("v8", False, "build failed")
            assert kuma.wait_for(2)[1] == ("down", "v8: build failed")
        finally:
            m.close()

    def test_one_engines_success_does_not_clear_anothers_failure(self, kuma):
        m = Monitor(f"{kuma.base}/t", print, every=3600).start()
        try:
            kuma.wait_for(1)
            m.result("v8", False, "x")
            m.result("jsc", True)
            assert kuma.wait_for(2)[1] == ("down", "v8: x")
            m.result("v8", True)
            assert kuma.wait_for(3)[2] == ("up", "ok")
        finally:
            m.close()

    def test_the_heartbeat_repeats_a_failure(self, kuma):
        m = Monitor(f"{kuma.base}/t", print, every=0.05)
        m.result("v8", False, "x" * (MSG_MAX + 50))
        m.start()
        try:
            pushes = kuma.wait_for(3)
        finally:
            m.close()
        assert set(pushes) == {("down", "v8: " + "x" * (MSG_MAX - 4))}

    def test_close_pushes_a_change_recorded_just_before(self, kuma):
        m = Monitor(f"{kuma.base}/t", print, every=3600).start()
        kuma.wait_for(1)
        # The change wakes the thread too, so it may push before close does;
        # either way down goes out, and only once.
        m.result("bench", False, "hook failed")
        m.close()
        assert kuma.pushes == [("up", "ok"), ("down", "bench: hook failed")]

    def test_close_without_a_change_does_not_push_again(self, kuma):
        m = Monitor(f"{kuma.base}/t", print, every=3600).start()
        kuma.wait_for(1)
        m.close()
        assert kuma.pushes == [("up", "ok")]

    def test_a_failed_push_warns_once_without_the_token(self, kuma):
        logs = []
        m = Monitor(f"{kuma.base}/missing", logs.append, every=0.05).start()
        try:
            kuma.wait_for(3)
        finally:
            m.close()
        assert [str(line) for line in logs] == [
            "uptime push failed: HTTP Error 404: Not Found"
        ]

    def test_the_url_as_kuma_displays_it(self, kuma):
        m = Monitor(f"{kuma.base}/t?status=up&msg=OK&ping=", print, every=3600)
        m.start()
        try:
            assert kuma.wait_for(1) == [("up", "ok")]
            m.result("v8", False, "x")
            assert kuma.wait_for(2)[1] == ("down", "v8: x")
        finally:
            m.close()

    def test_without_a_url_nothing_runs(self):
        m = Monitor(None, print).start()
        assert m.thread is None
        m.result("v8", False, "x")
        assert m.status() == (False, "v8: x")
        m.close()


class TestKumatest:
    def _run(self, kuma, monkeypatch, section, *args):
        from typer.testing import CliRunner

        from slipstream import cli
        from slipstream.config import UptimeConfig

        monkeypatch.setattr(
            cli,
            "_load_config",
            lambda path: SimpleNamespace(uptime=UptimeConfig(**section)),
        )
        return CliRunner().invoke(cli.app, ["kumatest", *args])

    def test_pushes_every_configured_daemon(self, kuma, monkeypatch):
        section = {"bench": f"{kuma.base}/a", "archive": f"{kuma.base}/b?x=1"}
        run = self._run(kuma, monkeypatch, section)
        assert run.exit_code == 0, run.output
        assert run.stdout == "bench: ok\narchive: ok\n"
        assert kuma.pushes == [("up", "test from slipstream kumatest")] * 2
        run = self._run(kuma, monkeypatch, section, "--down", "archive")
        assert run.stdout == "archive: ok\n"
        assert kuma.pushes[2] == ("down", "test from slipstream kumatest")

    def test_failures_exit_1(self, kuma, monkeypatch):
        run = self._run(kuma, monkeypatch, {"build": f"{kuma.base}/missing"})
        assert run.exit_code == 1
        assert run.stdout == "build: HTTP Error 404: Not Found\n"
        run = self._run(kuma, monkeypatch, {}, "deliver")
        assert run.exit_code == 1 and run.stdout == "deliver: no URL\n"
        run = self._run(kuma, monkeypatch, {})
        assert run.exit_code == 1 and "no [uptime] URLs" in run.output
        run = self._run(kuma, monkeypatch, {"bench": f"{kuma.base}/a"}, "benhc")
        assert run.exit_code == 2 and "'benhc' is not one of" in run.output
        assert len(kuma.pushes) == 1  # only the 404 above


class TestConfig:
    def _load(self, tmp_path, section):
        from slipstream.config import load_config

        path = tmp_path / "config.toml"
        path.write_text(f'out_dir = "{tmp_path}"\n{section}')
        return load_config(path)

    def test_defaults_push_nothing(self, tmp_path):
        cfg = self._load(tmp_path, "")
        assert cfg.uptime.bench is None and cfg.uptime.heartbeat_seconds == 600

    def test_urls_and_heartbeat(self, tmp_path):
        cfg = self._load(
            tmp_path,
            '[uptime]\nheartbeat_seconds = 60\nbench = "https://kuma/api/push/a"\n',
        )
        assert cfg.uptime.bench == "https://kuma/api/push/a"
        assert cfg.uptime.heartbeat_seconds == 60

    @pytest.mark.parametrize(
        "section, error",
        [
            ('bench = "file:///etc/passwd"', r"bench must be an http\(s\) URL"),
            ("heartbeat_seconds = 0", "heartbeat_seconds must be positive"),
            ('benhc = "https://kuma/api/push/a"', r"unknown keys \['benhc'\]"),
        ],
    )
    def test_rejected(self, tmp_path, section, error):
        with pytest.raises(ValueError, match=error):
            self._load(tmp_path, f"[uptime]\n{section}\n")


class TestServices:
    def test_build_published(self, builder):  # noqa: F811
        builder.health = Recorder()
        assert builder.run_cycle(["v8"], lambda: False) > 0
        assert set(builder.health.results) == {("v8", True, "")}

    def test_build_failed(self, builder, monkeypatch):  # noqa: F811
        def no_tar(*a, **k):
            raise FileNotFoundError(2, "No such file or directory", "tar")

        monkeypatch.setattr("slipstream.builder.package", no_tar)
        builder.health = Recorder()
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert builder.health.results == [("v8", False, "package failed at 101")]

    def test_build_exception(self, builder, monkeypatch):  # noqa: F811
        import sqlite3

        def full(*a, **k):
            raise sqlite3.OperationalError("database or disk is full")

        monkeypatch.setattr(type(builder.store), "get_build_state", full)
        builder.health = Recorder()
        builder.run_cycle(["v8"], lambda: False)
        assert builder.health.results == [("v8", False, "database or disk is full")]

    def test_archive(self, protocol, target):  # noqa: F811
        from tests.test_archive import make, publish

        publish(protocol, 1, {"out": b"one"})
        archiver = make(protocol, target)
        archiver.health = Recorder()
        assert archiver.run_engine("v8")
        path = protocol.state_path("archive", "v8")
        path.write_text("{")
        assert not archiver.run_engine("v8")
        assert archiver.health.results[0] == ("v8", True, "")
        assert archiver.health.results[1][:2] == ("v8", False)

    def test_deliver(self, tmp_path, store, monkeypatch):
        from tests.test_delivery import coordinator, local

        c = coordinator(tmp_path, [local(store)])
        outcomes = iter([[OSError("spool unreachable")], []])

        def cycle(**kw):
            c.errors = next(outcomes)
            c.acknowledged_units = 1  # straight to the next cycle

        monkeypatch.setattr(c, "cycle", cycle)
        health = Recorder()
        monkeypatch.setattr(c, "should_stop", lambda: len(health.results) >= 2)
        assert c.run(health=health)
        assert health.results == [
            ("deliver", False, "spool unreachable"),
            ("deliver", True, ""),
        ]

    def test_transfer(self, pair, config, monkeypatch):  # noqa: F811
        from tests.test_transfer import publication
        from slipstream.config import BusConfig, BusSource, TransferRoute
        from slipstream.transfer import Coordinator

        src, dst = pair
        publication(src, 1)
        route = TransferRoute(
            "test",
            ["v8"],
            BusSource("src", str(src.root)),
            BusSource("dst", str(dst.root)),
            src.ready()["uuid"],
            dst.ready()["uuid"],
        )
        config.bus = BusConfig(src.root, routes=[route])
        record = {
            "source": route.source_uuid,
            "destination": route.destination_uuid,
            "cursor": None,
            "pending": None,
            "retry_after": 0,
        }
        Coordinator(config).save("v8", record)
        health = Recorder()
        assert Coordinator(config, health=health).run(once=True)
        assert ("v8", True, "") in health.results

        publication(src, 2)
        broken = Coordinator(config, health=Recorder())

        def fail(*a, **k):
            raise OSError("destination unreachable")

        monkeypatch.setattr(broken, "step", fail)
        assert not broken.run(once=True)
        assert ("v8", False, "destination unreachable") in broken.health.results


@pytest.mark.parametrize("bus_driven", [True, False])
def test_bench(config, tmp_path, monkeypatch, bus_driven):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from slipstream import cli
    from slipstream.collector import BenchCollector
    from slipstream.config import BusConfig, BusSource, EngineConfig
    from slipstream.consumer import DrainResult

    config.engines = {
        name: EngineConfig(
            name=name,
            src_dir=tmp_path,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        for name in ("v8", "jsc")
    }
    if bus_driven:
        config.bus = BusConfig(
            root=tmp_path / "bus",
            sources=[
                BusSource(
                    name="local", root=str(tmp_path / "bus"), engines=["v8", "jsc"]
                )
            ],
        )

        def subscribe(sources, schedule, log):
            for _, names in sources:
                schedule.changed(names)
            return SimpleNamespace(close=lambda: None)

        monkeypatch.setattr("slipstream.notifications.Subscriptions", subscribe)
    collector = BenchCollector(config)
    health = Recorder()
    turns = []
    monkeypatch.setattr(cli, "_load_config", lambda path: config)
    monkeypatch.setattr(cli, "_open_collector", lambda *a, **kw: collector)
    monkeypatch.setattr(cli, "_shutdown_flag", lambda **kw: lambda: len(turns) >= 2)
    monkeypatch.setattr(cli, "uptime_monitor", lambda cfg, service, log: health)

    def result(name):
        turns.append(name)
        return DrainResult(0, "no scores") if name == "v8" else DrainResult(1)

    monkeypatch.setattr(
        "slipstream.consumer.BusConsumer.drain",
        lambda self, source, name, should_stop, *, max_benches: result(name),
    )
    monkeypatch.setattr(collector, "find_frontier", lambda name: (100, 200))
    monkeypatch.setattr(collector, "collect", lambda name, *a, **k: result(name))
    run = CliRunner().invoke(cli.app, ["bench", "v8", "jsc", "--interval", "100h"])
    assert run.exit_code == 0, run.output
    assert sorted(health.results) == [("jsc", True, ""), ("v8", False, "no scores")]
