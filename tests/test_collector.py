# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from slipstream.collector import BenchCollector, FetchError
from slipstream.config import EngineConfig, RunSpec
from slipstream.runners import ShellRunner
from slipstream.runners.shell import parse_stdout
from keys import K1


class TestParseStdout:
    """Test parse_stdout with real score regexes from benchmarks.toml."""

    JS3_REGEX = r"^([A-Za-z0-9-]+)\s+([A-Za-z0-9-]+-Score|Score)\s+([0-9.]+)\s+pts$"
    JS2_REGEX = r"^([A-Za-z0-9.-]+) (Stdlib-Score|Tests-Score|Total-Score|Startup-Score|Average-Score|Worst-Case-Score|Run-Time-Score): ([0-9.]+)$"
    JS2_SUITE_REGEX = r"^\s+([A-Za-z]+-Score):\s+([0-9.]+)$"

    def test_js3_output(self, tmp_path):
        stdout = tmp_path / "stdout.1.js3.default.txt"
        stdout.write_text(
            "regexp-octane          Total-Score      45.23 pts\n"
            "chai-wtb               Score            112.50 pts\n"
            "Overall                Score            78.00 pts\n"
        )
        results = parse_stdout(stdout, "js3", "default", 1, self.JS3_REGEX, None)

        assert len(results) == 3
        assert results[0].benchmark == "regexp-octane"
        assert results[0].metric == "Total-Score"
        assert results[0].score == 45.23
        assert results[1].benchmark == "chai-wtb"
        assert results[1].metric == "Total-Score"  # "Score" → "Total-Score" for js3
        assert results[1].score == 112.50
        assert results[2].benchmark == "Overall"
        assert results[2].metric == "Total-Score"
        assert results[2].score == 78.00

    def test_js2_output(self, tmp_path):
        stdout = tmp_path / "stdout.1.js2.default.txt"
        stdout.write_text("Air Total-Score: 85.5\nAir Stdlib-Score: 90.2\n")
        results = parse_stdout(stdout, "js2", "default", 1, self.JS2_REGEX, None)

        assert len(results) == 2
        assert results[0].benchmark == "Air"
        assert results[0].metric == "Total-Score"
        assert results[1].metric == "Stdlib-Score"

    def test_js2_suite_score(self, tmp_path):
        stdout = tmp_path / "stdout.1.js2.default.txt"
        stdout.write_text(
            "Air Total-Score: 85.5\n    Total-Score: 331.675\n    Mean-Score: 210.3\n"
        )
        results = parse_stdout(
            stdout, "js2", "default", 1, self.JS2_REGEX, self.JS2_SUITE_REGEX
        )

        assert len(results) == 3
        overall = [r for r in results if r.benchmark == "Overall"]
        assert len(overall) == 2
        assert overall[0].metric == "Total-Score"
        assert overall[0].score == 331.675

    def test_empty_file(self, tmp_path):
        stdout = tmp_path / "stdout.1.js3.default.txt"
        stdout.write_text("")
        assert parse_stdout(stdout, "js3", "default", 1, self.JS3_REGEX, None) == []

    def test_run_and_flags_preserved(self, tmp_path):
        stdout = tmp_path / "stdout.txt"
        stdout.write_text("bench1          Total-Score      99.9 pts\n")
        results = parse_stdout(
            stdout, "js3", "turbolev_future", 3, self.JS3_REGEX, None
        )

        assert len(results) == 1
        assert results[0].flags == "turbolev_future"
        assert results[0].run == 3


class TestRunEnv:
    """_run must never leave git free to block on an interactive prompt."""

    def _make_collector(self, tmp_path):
        collector = object.__new__(BenchCollector)
        collector.dry_run = False
        collector.verbose = False
        collector.log_file = tmp_path / "collector.log"
        from slipstream.service_logging import EventLog

        collector.output = EventLog("bench", mirror_path=collector.log_file)
        return collector

    def test_git_terminal_prompt_disabled(self, tmp_path):
        collector = self._make_collector(tmp_path)
        res = collector._run(
            'echo "$GIT_TERMINAL_PROMPT"', capture=True, caffeinate=False
        )
        assert res.stdout.strip() == "0"

    def test_inherits_rest_of_environment(self, tmp_path):
        collector = self._make_collector(tmp_path)
        os.environ["SLIPSTREAM_TEST_VAR"] = "kept"
        try:
            res = collector._run(
                'echo "$SLIPSTREAM_TEST_VAR"', capture=True, caffeinate=False
            )
        finally:
            del os.environ["SLIPSTREAM_TEST_VAR"]
        assert res.stdout.strip() == "kept"

    def test_explicit_env_wins(self, tmp_path):
        collector = self._make_collector(tmp_path)
        res = collector._run(
            'echo "$GIT_TERMINAL_PROMPT"',
            env={"GIT_TERMINAL_PROMPT": "1", "PATH": os.environ["PATH"]},
            capture=True,
            caffeinate=False,
        )
        assert res.stdout.strip() == "1"


class TestFindFrontier:
    """A failed fetch must not fall through to a stale origin/main."""

    def _make_collector(self, tmp_path, run_results):
        collector = object.__new__(BenchCollector)
        collector.dry_run = False
        collector.verbose = False
        collector.log_file = tmp_path / "collector.log"
        from slipstream.service_logging import EventLog

        collector.output = EventLog("bench", mirror_path=collector.log_file)
        collector.cfg = SimpleNamespace(
            engines={
                "jsc": EngineConfig(
                    name="jsc",
                    src_dir=tmp_path,
                    build_cmd="true",
                    binary_path="jsc",
                    id_regex=r"Canonical link:.*/([0-9]+)@",
                )
            },
            platform="arm64",
        )
        collector.store = SimpleNamespace(max_done_key=lambda *a, **k: K1(320132))
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            return run_results[len(calls) - 1]

        collector._run = fake_run
        return collector, calls

    def test_fetch_failure_raises(self, tmp_path):
        # stderr carries bracket text to confirm it stays literal.
        failed = subprocess.CompletedProcess(
            "git fetch origin main",
            1,
            stdout="",
            stderr="fatal: could not read Username for 'https://github.com' [no tty]",
        )
        collector, calls = self._make_collector(tmp_path, [failed])

        with pytest.raises(FetchError):
            collector.find_frontier("jsc")
        # Only the fetch ran: falling through to git log would read a stale ref.
        assert calls == ["git fetch origin main"]

    def test_fetch_success_resolves_frontier(self, tmp_path):
        ok = subprocess.CompletedProcess("git fetch origin main", 0, "", "")
        head = subprocess.CompletedProcess("git log", 0, "deadbeef\n", "")
        collector, calls = self._make_collector(tmp_path, [ok, head])
        collector._commit_id_from_hash = lambda engine, h: 320200

        assert collector.find_frontier("jsc") == (320132, 320200)
        assert len(calls) == 2


class TestOutcomeStatus:
    def test_no_scores_is_failed(self):
        from slipstream.collector import BenchOutcome, outcome_status

        assert outcome_status(BenchOutcome(3, 3, 0)) == "failed"

    def test_a_failing_config_is_partial(self):
        from slipstream.collector import BenchOutcome, outcome_status

        assert outcome_status(BenchOutcome(2, 3, 40)) == "partial"

    def test_all_configs_with_scores_is_ok(self):
        from slipstream.collector import BenchOutcome, outcome_status

        assert outcome_status(BenchOutcome(3, 3, 40)) == "ok"


class TestMachineLockInCollect:
    """The build and every run of one commit happen under a single hold."""

    def _collector(self, config, tmp_path, monkeypatch, **kwargs):
        from slipstream.config import EngineConfig
        from slipstream.collector import BenchCollector

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=tmp_path / "src",
            build_cmd="true",
            binary_path="d8",
            id_regex=r"cr-commit-position: refs/heads/main@\{#([0-9]+)\}",
        )
        c = BenchCollector(config, **kwargs)
        c.lock.path = tmp_path / "machine.lock"
        c.store.upsert_commit("v8", "abc", 100, "2026-01-01", 17, "t")
        monkeypatch.setattr(
            c, "get_commit_list", lambda *a, **k: [{"hash": "abc", "title": "t"}]
        )
        monkeypatch.setattr(c, "populate_commit_metadata", lambda *a, **k: None)
        monkeypatch.setattr(c, "_provision", lambda *a, **k: tmp_path / "src")
        return c

    def test_held_across_build_and_runs_and_released_after(
        self, config, tmp_path, monkeypatch
    ):
        from slipstream.collector import BenchOutcome
        from slipstream.lock import MachineLock

        c = self._collector(config, tmp_path, monkeypatch)
        peer = MachineLock("peer", c.lock.path)
        during = {}

        def during_build(*a, **k):
            during["build"] = peer.try_acquire()
            return tmp_path / "src"

        def during_runs(*a, **k):
            during["runs"] = peer.try_acquire()
            return BenchOutcome(1, 1, 5)

        monkeypatch.setattr(c, "_provision", during_build)
        monkeypatch.setattr(c, "_run_benchmarks", during_runs)
        c.collect("v8", 99, 100)

        assert during == {"build": False, "runs": False}
        assert peer.try_acquire(), "the lock was not released after the commit"
        peer.release()
        assert c.store.get_status("v8", config.platform, 100) == "ok"

    def test_released_when_the_run_raises(self, config, tmp_path, monkeypatch):
        from slipstream.lock import MachineLock

        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(
            c,
            "_run_benchmarks",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")),
        )
        c.collect("v8", 99, 100)
        assert MachineLock("peer", c.lock.path).try_acquire()
        assert c.store.get_status("v8", config.platform, 100) == "failed"

    def test_a_commit_without_scores_is_an_error(self, config, tmp_path, monkeypatch):
        from slipstream.admission import StopReason
        from slipstream.collector import BenchOutcome

        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(c, "_run_benchmarks", lambda *a, **k: BenchOutcome(0, 1, 0))
        result = c.collect("v8", 99, 100)
        assert result.benched == 1
        assert result.error == "a commit produced no scores"
        assert result.reason == StopReason.FAILURE

    def test_a_failed_build_is_an_error(self, config, tmp_path, monkeypatch):
        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(c, "_provision", lambda *a, **k: None)
        assert c.collect("v8", 99, 100).error == "provisioning failed"

    def test_released_when_the_build_fails(self, config, tmp_path, monkeypatch):
        from slipstream.lock import MachineLock

        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(c, "_provision", lambda *a, **k: None)
        c.collect("v8", 99, 100)
        assert MachineLock("peer", c.lock.path).try_acquire()
        assert not c.store.is_done("v8", config.platform, 100)

    def test_an_ad_hoc_run_refuses_to_queue_behind_a_daemon(
        self, config, tmp_path, monkeypatch
    ):
        import pytest as _pytest

        from slipstream.lock import LockBusy, MachineLock

        c = self._collector(config, tmp_path, monkeypatch)
        daemon = MachineLock("watch", c.lock.path)
        daemon.try_acquire()
        with _pytest.raises(LockBusy, match="watch"):
            c.collect("v8", 99, 100)
        daemon.release()

    def test_a_dry_run_takes_no_lock(self, config, tmp_path, monkeypatch):
        from slipstream.lock import MachineLock

        c = self._collector(config, tmp_path, monkeypatch, dry_run=True)
        holder = MachineLock("watch", c.lock.path)
        holder.try_acquire()
        c.collect("v8", 99, 100)  # would raise LockBusy if it tried
        holder.release()


class TestBenchAtRoot:
    """One commit measured from a provisioned run root, wherever it came from."""

    def _collector(self, config, tmp_path, monkeypatch):
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=None,  # a bus consumer has no checkout
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        return BenchCollector(config)

    COMMIT = {
        "hash": "abc",
        "commit_id": 109680,
        "date": "2026-09-06",
        "timestamp": 17,
        "title": "a commit",
    }

    def test_writes_the_commit_row_with_the_state(self, config, tmp_path, monkeypatch):
        """A done commit with no commits row loses its scores permanently."""
        from slipstream.collector import BenchOutcome

        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(c, "_run_benchmarks", lambda *a: BenchOutcome(2, 2, 40))
        c.bench_at_root(config.engines["v8"], self.COMMIT, tmp_path / "root")

        assert c.store.is_done("v8", config.platform, 109680)
        assert c.store.get_status("v8", config.platform, 109680) == "ok"
        (row,) = c.store.get_commits_with_metadata("v8", ["abc"])
        assert row["commit_id"] == 109680 and row["title"] == "a commit"
        assert c.store.commit_ids_missing_commit_row("v8", config.platform) == []

    def test_a_failed_run_is_recorded_not_hidden(self, config, tmp_path, monkeypatch):
        from slipstream.collector import BenchOutcome

        c = self._collector(config, tmp_path, monkeypatch)
        monkeypatch.setattr(c, "_run_benchmarks", lambda *a: BenchOutcome(0, 2, 0))
        c.bench_at_root(config.engines["v8"], self.COMMIT, tmp_path / "root")
        assert c.store.get_status("v8", config.platform, 109680) == "failed"

    def test_a_colliding_commit_id_does_not_wedge_the_consumer(
        self, config, tmp_path, monkeypatch
    ):
        from slipstream.collector import BenchOutcome

        c = self._collector(config, tmp_path, monkeypatch)
        c.store.upsert_commit("v8", "incumbent", 109680, "d", 0, "held")
        monkeypatch.setattr(c, "_run_benchmarks", lambda *a: BenchOutcome(2, 2, 40))
        c.bench_at_root(config.engines["v8"], self.COMMIT, tmp_path / "root")

        assert c.store.get_status("v8", config.platform, 109680) == "failed"
        (row,) = c.store.get_commits_with_metadata("v8", ["incumbent"])
        assert row["title"] == "held"

    def test_the_run_root_decides_where_the_binary_comes_from(
        self, config, tmp_path, monkeypatch
    ):
        c = self._collector(config, tmp_path, monkeypatch)
        engine = config.engines["v8"]
        engine.dyld_lib_path = ["lib"]
        seen = {}

        def fake_cmd(self, argv, cwd, env, out_f, err_f, stderr_file, label):
            seen["argv"] = argv
            seen["dyld"] = env.get("DYLD_FRAMEWORK_PATH")
            return True

        monkeypatch.setattr(ShellRunner, "exec", fake_cmd)
        root = tmp_path / "roots" / "v8" / "109680"
        config.benchmarks["js3"].dir.mkdir(parents=True, exist_ok=True)
        c._run_benchmarks(engine, "109680", root)

        assert str(root / "out/d8") in seen["argv"]
        assert seen["dyld"] == str(root / "lib")

    def test_the_command_is_a_list_so_a_generated_root_cannot_split(
        self, config, tmp_path, monkeypatch
    ):
        c = self._collector(config, tmp_path, monkeypatch)
        seen = {}

        def fake_cmd(self, argv, *a, **k):
            seen["argv"] = argv
            return True

        monkeypatch.setattr(ShellRunner, "exec", fake_cmd)
        root = tmp_path / "a root with spaces"
        config.benchmarks["js3"].dir.mkdir(parents=True, exist_ok=True)
        c._run_benchmarks(config.engines["v8"], "109680", root)
        assert str(root / "out/d8") in seen["argv"]


class TestConfiguredMatrix:
    """The [[run]] list is what runs, and it is per engine."""

    def _collector(self, config, tmp_path, monkeypatch):
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=None,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        config.benchmarks["js3"].dir.mkdir(parents=True, exist_ok=True)
        return BenchCollector(config)

    def test_a_session_refuses_an_engine_with_no_entries(
        self, config, tmp_path, monkeypatch
    ):
        """Without this it measures nothing and marks every commit failed,
        which reads as a broken engine rather than a missing config line."""
        c = self._collector(config, tmp_path, monkeypatch)
        config.runs[:] = [RunSpec(engine="jsc", suite="js3")]
        with pytest.raises(ValueError, match="would measure nothing"):
            c.collect("v8", 1, 2)

    def test_only_this_engines_entries_run(self, config, tmp_path, monkeypatch):
        c = self._collector(config, tmp_path, monkeypatch)
        config.runs.append(RunSpec(engine="jsc", suite="js3", variant="jsc_only"))
        assert [r.variant for r in c.run_configs(config.engines["v8"])] == ["default"]

    def test_the_flags_reach_the_command(self, config, tmp_path, monkeypatch):
        c = self._collector(config, tmp_path, monkeypatch)
        config.runs[:] = [
            RunSpec(
                engine="v8",
                suite="js3",
                flags=("--turbolev-future", "--no-lazy-feedback-allocation"),
                variant="tlf",
                runs=1,
            )
        ]
        seen = []
        monkeypatch.setattr(
            ShellRunner, "exec", lambda self, argv, *a, **k: seen.append(argv) or True
        )
        c._run_benchmarks(config.engines["v8"], "109680", tmp_path / "root")
        (argv,) = seen
        assert (
            argv.index("--turbolev-future")
            == argv.index("--no-lazy-feedback-allocation") - 1
        )
        assert argv.index("--turbolev-future") > argv.index(
            str(tmp_path / "root/out/d8")
        )

    def test_a_failed_first_run_skips_the_rest_of_that_config(
        self, config, tmp_path, monkeypatch
    ):
        """Only the config that failed sits out, and only after its first run:
        a later failure is noise, not a broken setup."""
        from slipstream.runners import RunResult

        c = self._collector(config, tmp_path, monkeypatch)
        config.runs[:] = [
            RunSpec(engine="v8", suite="js3", variant=v) for v in ("bad", "flaky", "ok")
        ]
        fails = {("bad", 1), ("bad", 2), ("bad", 3), ("flaky", 2)}
        ran = []

        class Runner:
            def run(self, req):
                ran.append((req.spec.variant, req.run))
                return RunResult((req.spec.variant, req.run) not in fails, [])

        monkeypatch.setattr(c, "_runner", lambda engine: Runner())
        monkeypatch.setattr(c, "cool_down", lambda log: None)
        outcome = c._run_benchmarks(config.engines["v8"], "109680", tmp_path / "root")
        assert ran == [
            ("bad", 1), ("flaky", 1), ("ok", 1),
            ("flaky", 2), ("ok", 2),
            ("flaky", 3), ("ok", 3),
        ]  # fmt: skip
        # The two skipped runs of "bad" count as failures.
        assert (outcome.configs_ok, outcome.configs_total) == (5, 9)

    def test_a_per_benchmark_run_gets_a_synthesized_overall(
        self, config, tmp_path, monkeypatch
    ):
        """The harness prints no overall when invoked per line item, whatever
        the variant is called."""
        c = self._collector(config, tmp_path, monkeypatch)
        config.runs[:] = [
            RunSpec(
                engine="v8", suite="js3", variant="by_item", run_mode="per_benchmark"
            )
        ]
        config.benchmarks[
            "js3"
        ].score_regex = r"^([A-Za-z0-9-]+)\s+(Total-Score)\s+([0-9.]+)\s+pts$"
        res_dir = config.commit_results_dir("v8", "109680")
        res_dir.mkdir(parents=True, exist_ok=True)

        def fake_cmd(self, argv, *a, **k):
            (res_dir / "stdout.1.js3.by_item.txt").write_text(
                "Air Total-Score 4.0 pts\nBox2D Total-Score 9.0 pts\n"
            )
            return True

        monkeypatch.setattr(ShellRunner, "exec", fake_cmd)
        c._run_benchmarks(config.engines["v8"], "109680", tmp_path / "root")
        rows = c.store.conn.execute(
            "SELECT benchmark, score FROM scores WHERE benchmark = 'Overall'"
        ).fetchall()
        assert [tuple(r) for r in rows] == [("Overall", 6.0)]


class TestResultsLayout:
    def test_two_engines_at_one_commit_id_keep_their_own_logs(
        self, config, tmp_path, monkeypatch
    ):
        """The id spaces are independent, so a shared directory has whichever
        engine benches second overwrite the first's logs."""
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        for name in ("v8", "jsc"):
            config.engines[name] = EngineConfig(
                name=name,
                src_dir=None,
                build_cmd="true",
                binary_path="out/d8",
                id_regex=r"#([0-9]+)",
            )
        config.benchmarks["js3"].dir.mkdir(parents=True, exist_ok=True)
        config.runs[:] = [RunSpec(engine=n, suite="js3", runs=1) for n in ("v8", "jsc")]
        c = BenchCollector(config)
        monkeypatch.setattr(ShellRunner, "exec", lambda *a, **k: True)
        for name in ("v8", "jsc"):
            c._run_benchmarks(config.engines[name], "500", tmp_path / "root")

        written = sorted(
            p.relative_to(config.results_path).as_posix()
            for p in config.results_path.rglob("stdout*")
        )
        assert written == [
            "jsc/500/stdout.1.js3.default.txt",
            "v8/500/stdout.1.js3.default.txt",
        ]


class TestLocalProvenance:
    def test_a_locally_built_bench_is_recorded_as_local(
        self, config, tmp_path, monkeypatch
    ):
        """Otherwise the bus/local split in bus status can only ever say bus,
        and a repair with `bench` hides among archive-built neighbours."""
        from slipstream.collector import BenchCollector, BenchOutcome
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=tmp_path / "src",
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
            run_set=["out"],
        )
        c = BenchCollector(config)
        monkeypatch.setattr(c, "harness_revs", lambda: {"js3": "abc1234"})
        monkeypatch.setattr(c, "_run_benchmarks", lambda *a, **k: BenchOutcome(1, 1, 5))
        c.bench_at_root(
            config.engines["v8"],
            {"hash": "h", "commit_id": 100, "date": "d", "timestamp": 0, "title": "t"},
            tmp_path / "src",
        )
        row = c.store.get_run_env("v8", 100)
        assert row["source"] == "local" and row["runs"] == 3
        assert row["build_cfg_hash"].startswith("sha256:")
        assert row["runner_cfg_hash"].startswith("sha256:")
        assert json.loads(row["suite_cfg_hash"]) == c.suite_cfg_hashes(
            config.engines["v8"]
        )
        assert row["host_env"] == "{}"
        assert c.store.run_env_source_counts("v8") == {"local": 1}

    def test_each_suite_the_engine_runs_has_its_own_hash(self, config, tmp_path):
        """The runner's hash says how the engine is driven; a suite's says
        how its page is driven and read. Both are per (engine, commit) in
        run_env, the suites' as a dict so one suite's change names itself."""
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig
        from slipstream.runners import suite_cfg_hash

        v8 = EngineConfig(
            name="v8",
            src_dir=None,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        config.engines["v8"] = v8
        c = BenchCollector(config)
        assert c.suite_cfg_hashes(v8) == {
            "js3": suite_cfg_hash(config.benchmarks["js3"])
        }
        env = c.local_provenance(v8)
        assert json.loads(env["suite_cfg_hash"]) == c.suite_cfg_hashes(v8)

    def test_the_runners_side_is_recorded_beside_the_builds(
        self, config, tmp_path, monkeypatch
    ):
        """How the engine was driven and what it ran inside, from the run root:
        a browser's host application is read off the unpacked entry."""
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        config.engines["chrome"] = EngineConfig(
            name="chrome",
            src_dir=tmp_path / "src",
            build_cmd="true",
            binary_path="out/Chromium.app/Contents/MacOS/Chromium",
            id_regex=r"#([0-9]+)",
            runtime="chromium",
            run_set=["out/Chromium.app"],
        )
        root = tmp_path / "root"
        contents = root / "out" / "Chromium.app" / "Contents"
        contents.mkdir(parents=True)
        import plistlib

        with open(contents / "Info.plist", "wb") as f:
            plistlib.dump(
                {"CFBundleVersion": "7300.0.1", "CFBundleName": "Chromium"}, f
            )
        c = BenchCollector(config)
        monkeypatch.setattr(c, "harness_revs", lambda: {})
        env = c.local_provenance(config.engines["chrome"], root)
        assert env["runner_cfg_hash"] == c._runner(config.engines["chrome"]).cfg_hash()
        assert json.loads(env["host_env"]) == {"host_app": "Chromium 7300.0.1"}
        # Without a root there is nothing to read the host app from.
        assert c.local_provenance(config.engines["chrome"])["host_env"] == "{}"

    def test_a_missing_benchmark_dir_does_not_kill_the_bench(self, config, tmp_path):
        """Provenance runs after scores are already written."""
        from slipstream.collector import BenchCollector

        config.benchmarks["js3"].dir = tmp_path / "gone"
        assert BenchCollector(config).harness_revs() == {"js3": ""}


class TestGnGenRecovery:
    def test_a_failed_gn_gen_is_retried(self, config, tmp_path, monkeypatch):
        """args.gn is written before gn gen runs, so matching args alone would
        make the next attempt skip it and blame the commit for the compile."""
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        src = tmp_path / "src"
        (src / "out").mkdir(parents=True)
        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=src,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
            gn_args="is_debug = false",
        )
        c = BenchCollector(config)
        runs = []

        def failing_gn(cmd, **kwargs):
            runs.append(cmd)
            import subprocess as sp

            return sp.CompletedProcess(cmd, 1)

        monkeypatch.setattr(c, "_run", failing_gn)
        assert c._ensure_gn_args(config.engines["v8"]) == 1
        assert c._ensure_gn_args(config.engines["v8"]) == 1
        assert len(runs) == 2, "the second attempt skipped gn gen"

        # With a build dir behind the args, it is a no-op.
        (src / "out" / "build.ninja").write_text("")
        assert c._ensure_gn_args(config.engines["v8"]) == 0
        assert len(runs) == 2


class TestIncrementalBuildState:
    def test_checkout_preserves_state_and_unchanged_inputs(self, config, tmp_path):
        src = tmp_path / "src"
        src.mkdir()

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=src, text=True).strip()

        git("init")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "Test")
        (src / "shared.xcconfig").write_text("unchanged configuration\n")
        (src / "source.cpp").write_text("first\n")
        git("add", ".")
        git("commit", "-m", "first")
        first = git("rev-parse", "HEAD")
        (src / "source.cpp").write_text("second\n")
        git("commit", "-am", "second")
        second = git("rev-parse", "HEAD")
        git("checkout", first)
        os.utime(src / "shared.xcconfig", ns=(1_000_000_000, 1_000_000_000))
        git("update-index", "--refresh")
        state = src / "WebKit.xcworkspace/xcshareddata/swiftpm/Package.resolved"
        state.parent.mkdir(parents=True)
        state.write_text("cached package resolution")
        output = src / "WebKitBuild/cached.o"
        output.parent.mkdir()
        output.write_bytes(b"cached object")
        (src / "source.cpp").write_text("temporary pin/patch\n")
        engine = EngineConfig("jsc", src, "true", "jsc", "")
        assert BenchCollector(config).build_at(engine, second) is None
        assert (src / "source.cpp").read_text() == "second\n"
        assert (src / "shared.xcconfig").stat().st_mtime_ns == 1_000_000_000
        assert state.read_text() == "cached package resolution"
        assert output.read_bytes() == b"cached object"
        assert BenchCollector(config).build_at(engine, second) is None
        assert (src / "shared.xcconfig").stat().st_mtime_ns == 1_000_000_000

    def test_patch_does_not_touch_already_patched_file(self, config, tmp_path):
        path = tmp_path / "Base.xcconfig"
        path.write_text("GCC_TREAT_WARNINGS_AS_ERRORS = NO\n")
        os.utime(path, ns=(1_000_000_000, 1_000_000_000))
        engine = EngineConfig(
            "jsc",
            tmp_path,
            "true",
            "jsc",
            "",
            pre_build_patches=["Base.xcconfig"],
        )
        BenchCollector(config)._apply_pre_build_patches(engine)
        assert path.stat().st_mtime_ns == 1_000_000_000


class TestPinStep:
    """An embedded engine's build writes the inner revision into the deps
    file before sync, so that sync is what moves the inner checkout."""

    def _collector(self, config, tmp_path, monkeypatch, fail=None):
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        config.engines["chrome"] = EngineConfig(
            name="chrome",
            src_dir=tmp_path / "src",
            build_cmd="autoninja chrome",
            sync_cmd="gclient sync",
            binary_path="out/chrome",
            id_regex=r"#([0-9]+)",
            embeds="v8",
            pin="src/v8",
            roll_regex="x",
            gn_args="is_debug = false",
        )
        c = BenchCollector(config)
        runs = []

        def run(cmd, **kwargs):
            runs.append(cmd.split(" >")[0])
            import subprocess as sp

            return sp.CompletedProcess(cmd, 1 if fail and fail in cmd else 0)

        monkeypatch.setattr(c, "_run", run)
        return c, runs

    def test_the_pin_goes_between_checkout_and_sync(
        self, config, tmp_path, monkeypatch
    ):
        c, runs = self._collector(config, tmp_path, monkeypatch)
        assert (
            c.build_at(config.engines["chrome"], "roll", pins={"src/v8": "v8sha"})
            is None
        )
        assert runs == [
            "git checkout --force roll",
            "gclient setdep --deps-file=DEPS -r src/v8@v8sha",
            "gclient sync",
            "gn gen out",  # after sync, which is what moves build/ and the toolchain
            "autoninja chrome",
        ]

    def test_no_pins_means_no_step(self, config, tmp_path, monkeypatch):
        c, runs = self._collector(config, tmp_path, monkeypatch)
        c.build_at(config.engines["chrome"], "roll")
        assert not any("setdep" in r for r in runs)

    def test_a_failed_pin_is_infrastructure(self, config, tmp_path, monkeypatch):
        """gclient missing or the deps file not parsing says nothing about
        the commit, so the kind is one the builder retries."""
        c, runs = self._collector(config, tmp_path, monkeypatch, fail="setdep")
        failure = c.build_at(config.engines["chrome"], "roll", pins={"src/v8": "v8sha"})
        assert failure.kind == "pin"
        assert runs[-1].startswith("gclient setdep"), "sync ran after a failed pin"


class TestCleanRebuild:
    """A failed incremental compile is retried once from a clean build dir;
    only a failure there is the commit's fault."""

    def _collector(
        self, config, tmp_path, monkeypatch, engine, fail_compiles=0, fail_clean=False
    ):
        from slipstream.collector import BenchCollector

        config.engines[engine.name] = engine
        c = BenchCollector(config)
        runs = []
        compiles = [0]

        def run(cmd, **kwargs):
            cmd = cmd.split(" >")[0]
            runs.append(cmd)
            rc = 0
            if cmd == engine.build_cmd:
                compiles[0] += 1
                rc = 1 if compiles[0] <= fail_compiles else 0
            elif "clean" in cmd and fail_clean:
                rc = 1
            return subprocess.CompletedProcess(cmd, rc)

        monkeypatch.setattr(c, "_run", run)
        return c, runs

    def _gn_engine(self, tmp_path):
        return EngineConfig(
            name="v8",
            src_dir=tmp_path / "src",
            build_cmd="autoninja -C out/rel d8",
            binary_path="out/rel/d8",
            id_regex=r"#([0-9]+)",
            gn_args="is_debug = false",
        )

    def test_a_clean_rebuild_rescues_a_stale_build_dir(
        self, config, tmp_path, monkeypatch
    ):
        engine = self._gn_engine(tmp_path)
        c, runs = self._collector(config, tmp_path, monkeypatch, engine, 1)
        assert c.build_at(engine, "abc") is None
        assert runs[-3:] == [engine.build_cmd, "gn clean out/rel", engine.build_cmd]

    def test_a_clean_build_failure_is_the_commits(self, config, tmp_path, monkeypatch):
        engine = self._gn_engine(tmp_path)
        c, runs = self._collector(config, tmp_path, monkeypatch, engine, 2)
        assert c.build_at(engine, "abc").kind == "compile"
        assert runs.count(engine.build_cmd) == 2

    def test_a_failed_clean_is_infrastructure(self, config, tmp_path, monkeypatch):
        engine = self._gn_engine(tmp_path)
        c, runs = self._collector(
            config, tmp_path, monkeypatch, engine, 1, fail_clean=True
        )
        assert c.build_at(engine, "abc").kind == "clean"
        assert runs.count(engine.build_cmd) == 1

    def test_a_passing_compile_does_not_clean(self, config, tmp_path, monkeypatch):
        engine = self._gn_engine(tmp_path)
        c, runs = self._collector(config, tmp_path, monkeypatch, engine)
        assert c.build_at(engine, "abc") is None
        assert not any("clean" in r for r in runs)

    def test_without_gn_args_the_engine_clean_cmd_runs(
        self, config, tmp_path, monkeypatch
    ):
        engine = EngineConfig(
            "jsc", tmp_path, "xcodebuild", "jsc", "", clean_cmd="rm -rf WebKitBuild"
        )
        c, runs = self._collector(config, tmp_path, monkeypatch, engine, 1)
        assert c.build_at(engine, "abc") is None
        assert runs[-3:] == ["xcodebuild", "rm -rf WebKitBuild", "xcodebuild"]

    def test_the_bundled_jsc_engine_cleans_its_build_root(self, tmp_path):
        from slipstream.config import load_config

        user = tmp_path / "config.toml"
        user.write_text(f'out_dir = "{tmp_path}"\n[engines.jsc]\n')
        jsc = load_config(user).engines["jsc"]
        assert jsc.clean_cmd == "rm -rf WebKitBuild"
        assert 'OBJROOT="$PWD/WebKitBuild"' in jsc.build_cmd


class TestInterruptedCommitIsRemeasured:
    def test_partial_scores_are_cleared_on_the_git_path_too(
        self, config, tmp_path, monkeypatch
    ):
        """^C during run 2 leaves rows that INSERT OR IGNORE would preserve,
        half measured on each side of the interrupt."""
        from slipstream.collector import BenchCollector, BenchOutcome
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=tmp_path / "src",
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        c = BenchCollector(config)
        monkeypatch.setattr(c, "harness_revs", lambda: {})
        stale = {
            "suite": "js3",
            "flags": "default",
            "benchmark": "b",
            "metric": "Total-Score",
            "run": 1,
            "score": 1.0,
        }
        c.store.insert_scores("v8", config.platform, 100, 0, [stale])

        def rerun(engine, commit_id, run_root):
            c.store.insert_scores(
                "v8", config.platform, 100, 0, [{**stale, "score": 99.0}]
            )
            return BenchOutcome(1, 1, 1)

        monkeypatch.setattr(c, "_run_benchmarks", rerun)
        c.bench_at_root(
            config.engines["v8"],
            {"hash": "h", "commit_id": 100, "date": "d", "timestamp": 0, "title": "t"},
            tmp_path / "src",
        )
        scores = c.store.conn.execute(
            "SELECT score FROM scores WHERE commit_id=100"
        ).fetchall()
        assert [r[0] for r in scores] == [99.0]


class TestDryRunIsInert:
    def _engine(self, tmp_path):
        from slipstream.config import EngineConfig

        src = tmp_path / "src"
        (src / "cfgs").mkdir(parents=True)
        (src / "cfgs" / "Base.xcconfig").write_text(
            "GCC_TREAT_WARNINGS_AS_ERRORS = YES\n"
        )
        return EngineConfig(
            name="v8",
            src_dir=src,
            build_cmd="ninja",
            binary_path="out/rel/d8",
            id_regex=r"#([0-9]+)",
            gn_args="is_debug = false",
            pre_build_patches=["cfgs/Base.xcconfig"],
        )

    def test_build_at_writes_nothing_into_the_checkout(self, config, tmp_path):
        from slipstream.collector import BenchCollector

        engine = self._engine(tmp_path)
        config.engines["v8"] = engine
        BenchCollector(config, dry_run=True).build_at(engine, "deadbeef")
        assert not (engine.src_dir / "out" / "rel" / "args.gn").exists()
        assert "YES" in (engine.src_dir / "cfgs" / "Base.xcconfig").read_text(), (
            "the xcconfig was patched during a dry run"
        )

    def test_a_real_build_still_writes_them(self, config, tmp_path, monkeypatch):
        from slipstream.collector import BenchCollector

        engine = self._engine(tmp_path)
        config.engines["v8"] = engine
        c = BenchCollector(config)
        monkeypatch.setattr(c, "_run", lambda *a, **k: _ok())
        c.build_at(engine, "deadbeef")
        assert (engine.src_dir / "out" / "rel" / "args.gn").exists()
        assert "NO" in (engine.src_dir / "cfgs" / "Base.xcconfig").read_text()

    def test_a_dry_run_with_clear_shows_the_work(self, config, tmp_path, monkeypatch):
        """Nothing is cleared, so is_done would skip every commit and the plan
        would be empty."""
        from slipstream.collector import BenchCollector

        engine = self._engine(tmp_path)
        config.engines["v8"] = engine
        c = BenchCollector(config, dry_run=True)
        c.store.upsert_commit("v8", "abc", 100, "2026-01-01", 17, "t")
        c.store.mark_done("v8", config.platform, 100)
        monkeypatch.setattr(
            c, "get_commit_list", lambda *a, **k: [{"hash": "abc", "title": "t"}]
        )
        monkeypatch.setattr(c, "populate_commit_metadata", lambda *a, **k: None)
        monkeypatch.setattr(c, "_provision", lambda *a, **k: tmp_path / "src")
        benched = []
        monkeypatch.setattr(
            c, "_run_benchmarks", lambda *a: benched.append(a[1]) or _outcome()
        )
        c.collect("v8", 99, 100, clear=True)
        assert benched == [K1(100)], "the dry run skipped the commit it would clear"
        assert c.store.is_done("v8", config.platform, 100), "state was really cleared"


def _ok():
    import subprocess as sp

    return sp.CompletedProcess("x", 0, "", "")


def _outcome():
    from slipstream.collector import BenchOutcome

    return BenchOutcome(1, 1, 5)


class TestCollisionDropsTheScores:
    def test_scores_do_not_ship_under_the_other_commits_hash(
        self, config, tmp_path, monkeypatch
    ):
        """export_scores joins on (engine, commit_id), so leaving them would
        send this commit's numbers under the incumbent's git hash, and the
        missing-commit-row guard cannot see it because a row does exist."""
        from slipstream.collector import BenchCollector, BenchOutcome
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=None,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        c = BenchCollector(config)
        monkeypatch.setattr(c, "harness_revs", lambda: {})
        c.store.upsert_commit("v8", "hashA", 100, "2026-01-01", 1, "A")

        def measure(engine, commit_id, run_root):
            c.store.insert_scores(
                "v8",
                config.platform,
                100,
                0,
                [
                    {
                        "suite": "js3",
                        "flags": "default",
                        "benchmark": "test-bench",
                        "metric": "Total-Score",
                        "run": 1,
                        "score": 42.0,
                    }
                ],
            )
            return BenchOutcome(1, 1, 1)

        monkeypatch.setattr(c, "_run_benchmarks", measure)
        c.bench_at_root(
            config.engines["v8"],
            {
                "hash": "hashB",
                "commit_id": 100,
                "date": "d",
                "timestamp": 0,
                "title": "B",
            },
            tmp_path / "root",
        )
        assert c.store.get_status("v8", config.platform, 100) == "failed"
        assert (
            c.store.export_scores("v8", config.platform, {"js3": {"test-bench"}}) == []
        )
        # The incumbent is untouched.
        (row,) = c.store.get_commits_with_metadata("v8", ["hashA"])
        assert row["title"] == "A"


class TestAMidRunFailureExportsNothing:
    def test_partial_scores_go_with_the_failure(self, config, tmp_path, monkeypatch):
        """ "failed" means no scores everywhere else; leaving the runs that
        completed would export and push half a commit as if it were measured."""
        from slipstream.collector import BenchCollector
        from slipstream.config import EngineConfig

        config.engines["v8"] = EngineConfig(
            name="v8",
            src_dir=None,
            build_cmd="true",
            binary_path="out/d8",
            id_regex=r"#([0-9]+)",
        )
        c = BenchCollector(config)
        monkeypatch.setattr(c, "harness_revs", lambda: {})
        c.store.upsert_commit("v8", "abc", 100, "2026-01-01", 17, "t")

        def die_after_one_run(engine, commit_id, run_root):
            c.store.insert_scores(
                "v8",
                config.platform,
                100,
                0,
                [
                    {
                        "suite": "js3",
                        "flags": "default",
                        "benchmark": "test-bench",
                        "metric": "Total-Score",
                        "run": 1,
                        "score": 42.0,
                    }
                ],
            )
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(c, "_run_benchmarks", die_after_one_run)
        c.bench_at_root(
            config.engines["v8"],
            {
                "hash": "abc",
                "commit_id": 100,
                "date": "d",
                "timestamp": 0,
                "title": "t",
            },
            tmp_path / "root",
        )
        assert c.store.get_status("v8", config.platform, 100) == "failed"
        assert (
            c.store.export_scores("v8", config.platform, {"js3": {"test-bench"}}) == []
        )


class TestWindowClear:
    _collector = TestMachineLockInCollect._collector

    def test_deferred_clear_preserves_scores_and_results(
        self, config, tmp_path, monkeypatch
    ):
        from slipstream.bench_window import write_override
        from slipstream.admission import StopReason

        collector = self._collector(config, tmp_path, monkeypatch)
        collector.store.mark_done("v8", config.platform, 100)
        collector.store.insert_scores(
            "v8",
            config.platform,
            100,
            0,
            [
                {
                    "suite": "js3",
                    "flags": "default",
                    "benchmark": "test-bench",
                    "metric": "Total-Score",
                    "run": 1,
                    "score": 42.0,
                }
            ],
        )
        output = config.commit_results_dir("v8", K1(100))
        output.mkdir(parents=True)
        (output / "result").write_text("keep me")
        write_override("close")
        result = collector.collect("v8", 99, 100, clear=True)
        assert result.reason == StopReason.DEFERRED and result.benched == 0
        assert collector.store.is_done("v8", config.platform, 100)
        assert (output / "result").read_text() == "keep me"
        series = collector.store.get_series(
            "v8", "js3", "default", "test-bench", "Total-Score"
        )
        assert [row["score"] for row in series] == [42.0]
        assert not collector.lock.path.exists()

    def test_clear_is_limited_to_admitted_commit(self, config, tmp_path, monkeypatch):
        from slipstream.bench_window import write_override
        from slipstream.admission import StopReason

        collector = self._collector(config, tmp_path, monkeypatch)
        collector.store.upsert_commit("v8", "def", 101, "2026-01-01", 18, "t")
        for cid in (100, 101):
            collector.store.mark_done("v8", config.platform, cid)
        monkeypatch.setattr(
            collector,
            "get_commit_list",
            lambda *a, **k: [{"hash": "abc"}, {"hash": "def"}],
        )

        def run(*args):
            write_override("close")
            return _outcome()

        monkeypatch.setattr(collector, "_run_benchmarks", run)
        result = collector.collect("v8", 99, 101, clear=True)
        assert result.benched == 1 and result.reason == StopReason.DEFERRED
        assert collector.store.is_done("v8", config.platform, 101)
        assert collector.store.get_status("v8", config.platform, 100) == "ok"


def test_git_bench_cold_start_selects_newest_commit(config, monkeypatch):
    collector = BenchCollector(config)
    monkeypatch.setattr(collector, "head_commit_id", lambda *a, **kw: 123)
    try:
        assert collector.find_frontier("v8") == (122, 123)
    finally:
        collector.store.close()
