# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import os
import stat
import subprocess

import pytest

from slipstream.builder import build_cfg_hash
from slipstream.collector import BenchCollector
from slipstream.commit_filter import V8CommitFilter
from slipstream.config import BenchmarkConfig, EngineConfig, RunSpec, load_config
from slipstream.models import Score
from slipstream.runners import RunRequest, WalkmanRunner, runner_for, suite_cfg_hash
from slipstream.runners.walkman import parse_summary

LINE = (
    "walkman[1/1] sync=drain OK: ops=148632 callbacks=7070 "
    "main_active_ms=157.830 sync_wait_ms=1.572 wall_ms=159.402 "
    "total_cpu_ms=169.960"
)


class TestParseSummary:
    def test_the_four_metrics(self):
        assert parse_summary(f"noise\n{LINE}\n") == {
            "Total-Time": 157.83,
            "Sync-Wait-Time": 1.572,
            "Wall-Time": 159.402,
            "CPU-Time": 169.96,
        }

    def test_no_line_is_no_measurement(self):
        assert parse_summary("Load failed: bad tape\n") is None

    def test_several_iterations_are_refused(self):
        assert parse_summary(f"{LINE}\n{LINE.replace('[1/1]', '[2/2]')}\n") is None

    def test_a_line_missing_a_metric_is_refused(self):
        assert parse_summary(LINE.replace("wall_ms", "wall")) is None


# Stands in for the player: prints a summary line whose main_active_ms is the
# tape's size, fails on a tape named bad, prints nothing for one named mute.
PLAYER = """#!/bin/sh
for last; do :; done
case "$last" in
  */bad.tape) echo "Load failed" >&2; exit 1 ;;
  */mute.tape) exit 0 ;;
esac
echo "args: $*"
size=$(wc -c < "$last" | tr -d ' ')
echo "walkman[1/1] sync=drain OK: ops=1 callbacks=2 main_active_ms=$size.000 \
sync_wait_ms=1.000 wall_ms=2.000 total_cpu_ms=3.000"
"""


class TestRunner:
    kw = dict(log=lambda m: None, progress=lambda: None)

    def _req(self, tmp_path, names, flags=()):
        root = tmp_path / "root"
        root.mkdir()
        player = root / "walkman"
        player.write_text(PLAYER)
        player.chmod(player.stat().st_mode | stat.S_IXUSR)
        tapes = tmp_path / "tapes"
        tapes.mkdir()
        for i, name in enumerate(names):
            (tapes / f"{name}.tape").write_bytes(b"x" * (i + 1))
        res = tmp_path / "res"
        res.mkdir()
        return RunRequest(
            engine=EngineConfig(
                "v8_walkman", None, "true", "walkman", "", runtime="walkman"
            ),
            run_root=root,
            bench=BenchmarkConfig(
                name="walkman",
                dir=tapes,
                names=list(names),
                tape_suffix=".tape",
                timeout="10s",
            ),
            spec=RunSpec(
                engine="v8_walkman", suite="walkman", flags=tuple(flags), variant="v"
            ),
            run=2,
            res_dir=res,
        )

    def test_the_runtime_gets_this_runner(self):
        assert isinstance(runner_for("walkman", **self.kw), WalkmanRunner)

    def test_every_tape_is_played_and_reported(self, tmp_path):
        req = self._req(tmp_path, ["a", "b.worker1"], flags=["--no-maglev"])
        result = WalkmanRunner(**self.kw).run(req)
        assert result.ok
        assert [s for s in result.scores if s.metric == "Total-Time"] == [
            Score("walkman", "v", "a", "Total-Time", 2, 1.0),
            Score("walkman", "v", "b.worker1", "Total-Time", 2, 2.0),
        ]
        assert len(result.scores) == 8
        assert not any(s.benchmark == "Overall" for s in result.scores)
        stdout = req.artifact("stdout", "txt").read_text()
        assert f"args: --no-maglev {req.bench.dir}/a.tape" in stdout

    @pytest.mark.parametrize("broken", ["bad", "mute"])
    def test_one_failed_tape_fails_the_run(self, tmp_path, broken):
        """The tapes that did play are not reported: they would read as a
        clean run of a smaller set."""
        result = WalkmanRunner(**self.kw).run(self._req(tmp_path, ["a", broken, "c"]))
        assert not result.ok and result.scores == []

    def test_a_missing_tape_fails_the_run_before_any_plays(self, tmp_path):
        req = self._req(tmp_path, ["a"])
        req.bench.names.append("absent")
        logs = []
        result = WalkmanRunner(log=logs.append, progress=lambda: None).run(req)
        assert not result.ok and result.scores == []
        assert any("absent" in str(m) for m in logs)
        assert not req.artifact("stdout", "txt").exists()


def _write(tmp_path, body):
    cfg = tmp_path / "config.toml"
    cfg.write_text(f'out_dir = "{tmp_path}"\n{body}')
    return cfg


class TestConfig:
    BASE = (
        "[engines.v8]\n[engines.v8_walkman]\n{extra}"
        '[benchmarks.walkman]\ndir = "{d}"\n[benchmarks.js3]\ndir = "{d}"\n'
        '[[run]]\nengine = "{engine}"\nsuite = "{suite}"\n'
    )

    def _load(
        self, tmp_path, engine="v8_walkman", suite="walkman", extra="", extra_run=""
    ):
        body = self.BASE.format(d=tmp_path, engine=engine, suite=suite, extra=extra)
        return load_config(_write(tmp_path, body + extra_run))

    def test_the_bundled_defaults(self, tmp_path):
        cfg = self._load(tmp_path)
        engine = cfg.engines["v8_walkman"]
        assert engine.runtime == "walkman"
        assert engine.binary_path == "out/walkman/walkman"
        assert engine.build_dir == "out/walkman"
        assert "v8_enable_walkman = true" in engine.gn_args
        assert engine.patch_ref is None
        suite = cfg.benchmarks["walkman"]
        assert suite.has_tapes and not suite.has_shell
        assert "Overall" not in suite.names and len(set(suite.names)) == len(
            suite.names
        )
        assert suite.tape_path("lichess") == tmp_path / "lichess.tape"

    def test_the_player_is_built_like_d8_plus_the_hooks(self, tmp_path):
        """The two series are compared, so they must differ in nothing else."""
        cfg = self._load(tmp_path)
        norm = BenchCollector._normalize_gn_args
        assert norm(cfg.engines["v8_walkman"].gn_args) == sorted(
            [*norm(cfg.engines["v8"].gn_args), "v8_enable_walkman=true"]
        )

    def test_a_shell_engine_cannot_play_tapes(self, tmp_path):
        with pytest.raises(ValueError, match="is a set of tapes"):
            self._load(tmp_path, engine="v8")

    def test_the_player_runs_nothing_but_tapes(self, tmp_path):
        with pytest.raises(ValueError, match="has no tapes"):
            self._load(tmp_path, suite="js3")

    def test_a_tape_suite_has_no_run_mode(self, tmp_path):
        with pytest.raises(ValueError, match="run_mode does not apply"):
            self._load(tmp_path, extra_run='run_mode = "per_benchmark"\n')

    def test_patch_ref_is_the_users_to_set(self, tmp_path):
        cfg = self._load(tmp_path, extra='patch_ref = "refs/changes/46/8978846/20"\n')
        assert cfg.engines["v8_walkman"].patch_ref == "refs/changes/46/8978846/20"

    def test_patch_ref_may_be_a_full_hash(self, tmp_path):
        cfg = self._load(tmp_path, extra=f"patch_ref = '{'a' * 40}'\n")
        assert cfg.engines["v8_walkman"].patch_ref == "a" * 40

    @pytest.mark.parametrize(
        "ref",
        ["-x", "a b", "a;b", "$(x)", "", "main", "refs/heads/cl", "abc1234"],
    )
    def test_patch_ref_must_be_a_plain_ref(self, tmp_path, ref):
        with pytest.raises(ValueError, match="patch_ref"):
            self._load(tmp_path, extra=f"patch_ref = '{ref}'\n")

    def test_the_tape_suffix_is_in_the_suite_hash(self, tmp_path):
        from dataclasses import replace

        suite = self._load(tmp_path).benchmarks["walkman"]
        assert suite_cfg_hash(suite) != suite_cfg_hash(
            replace(suite, tape_suffix=".v8rec")
        )
        assert suite_cfg_hash(suite) != suite_cfg_hash(
            replace(suite, names=suite.names[1:])
        )


class TestTapeProvenance:
    """The tapes are a directory of files with no revision of its own."""

    def _collector(self, config, tmp_path):
        for name in ("a", "b"):
            (tmp_path / f"{name}.tape").write_bytes(name.encode())
        config.benchmarks = {
            "walkman": BenchmarkConfig(
                name="walkman", dir=tmp_path, names=["a", "b"], tape_suffix=".tape"
            )
        }
        return BenchCollector(config)

    def test_the_revision_follows_the_tapes_contents(self, config, tmp_path):
        c = self._collector(config, tmp_path)
        rev = c.harness_revs()["walkman"]
        assert rev and rev == c.harness_revs()["walkman"]
        (tmp_path / "b.tape").write_bytes(b"recorded again")
        assert c.harness_revs()["walkman"] not in ("", rev)

    def test_a_tape_outside_the_set_does_not_move_it(self, config, tmp_path):
        c = self._collector(config, tmp_path)
        rev = c.harness_revs()["walkman"]
        (tmp_path / "c.tape").write_bytes(b"c")
        assert c.harness_revs()["walkman"] == rev

    def test_an_unreadable_tape_is_an_empty_revision(self, config, tmp_path):
        c = self._collector(config, tmp_path)
        (tmp_path / "a.tape").unlink()
        assert c.harness_revs() == {"walkman": ""}


class TestCommitFilter:
    def test_metagen_is_an_input_of_the_walkman_build(self):
        d8 = V8CommitFilter('target_cpu = "arm64"', "arm64")
        player = V8CommitFilter(
            'target_cpu = "arm64"\nv8_enable_walkman = true', "arm64"
        )
        assert d8.ignores_path("tools/metagen/clang_bootstrap.py")
        assert not player.ignores_path("tools/metagen/clang_bootstrap.py")
        assert player.ignores_path("tools/gdbinit")
        assert player.ignores_path("test/mjsunit/foo.js")

    def test_the_collector_filters_the_walkman_engine(self, config, tmp_path):
        repo = _Repo(tmp_path / "src")
        repo.commit("base", {"src/a.cc": "1\n"})
        test_only = repo.commit("test", {"test/a.js": "1\n"})
        metagen = repo.commit("metagen", {"tools/metagen/x.py": "1\n"})
        engine = EngineConfig(
            "v8_walkman",
            repo.path,
            "true",
            "walkman",
            "",
            gn_args='target_cpu = "arm64"\nv8_enable_walkman = true',
        )
        c = BenchCollector(config)
        assert not c.commit_is_relevant(engine, test_only)
        assert c.commit_is_relevant(engine, metagen)


class _Repo:
    def __init__(self, path):
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")

    def git(self, *args):
        return subprocess.check_output(
            ["git", *args], cwd=self.path, text=True, stderr=subprocess.STDOUT
        ).strip()

    def commit(self, message, files):
        for rel, text in files.items():
            (self.path / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.path / rel).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD")


REF = "refs/changes/01/1/1"


class TestPatchRef:
    """Upstream is a.cc and b.cc; the patch adds hooks.cc and edits b.cc."""

    @pytest.fixture
    def repo(self, tmp_path):
        repo = _Repo(tmp_path / "src")
        repo.base = repo.commit("base", {"a.cc": "a1\n", "b.cc": "one\ntwo\nthree\n"})
        repo.git("checkout", "-q", "-b", "cl")
        repo.patch = repo.commit(
            "patch", {"hooks.cc": "hooks\n", "b.cc": "one\ntwo\nthree\nhook\n"}
        )
        repo.git("checkout", "-q", "main")
        repo.git("update-ref", REF, repo.patch)
        repo.second = repo.commit("second", {"a.cc": "a2\n"})
        repo.third = repo.commit("third", {"a.cc": "a3\n"})
        return repo

    def _engine(self, repo, patch_ref=REF):
        return EngineConfig(
            "v8_walkman", repo.path, "true", "walkman", "", patch_ref=patch_ref
        )

    def test_the_build_sees_the_commit_with_the_patch_merged(self, config, repo):
        c = BenchCollector(config)
        assert c.build_at(self._engine(repo), repo.second) is None
        assert (repo.path / "a.cc").read_text() == "a2\n"
        assert (repo.path / "hooks.cc").read_text() == "hooks\n"
        assert (repo.path / "b.cc").read_text() == "one\ntwo\nthree\nhook\n"
        assert repo.git("rev-parse", "HEAD^") == repo.second
        assert repo.git("rev-parse", "main") == repo.third

    def test_the_next_commit_rewrites_only_what_upstream_changed(self, config, repo):
        """Otherwise every commit would rebuild whatever includes a patched
        file."""
        c = BenchCollector(config)
        engine = self._engine(repo)
        assert c.build_at(engine, repo.second) is None
        for name in ("b.cc", "hooks.cc"):
            os.utime(repo.path / name, ns=(1_000_000_000, 1_000_000_000))
        repo.git("update-index", "--refresh")
        assert c.build_at(engine, repo.third) is None
        assert (repo.path / "a.cc").read_text() == "a3\n"
        for name in ("b.cc", "hooks.cc"):
            assert (repo.path / name).stat().st_mtime_ns == 1_000_000_000

    def test_the_patched_commit_is_reproducible(self, config, repo):
        c = BenchCollector(config)
        engine = self._engine(repo)
        first = c._patched_commit(engine, repo.second, None)
        assert first and first == c._patched_commit(engine, repo.second, None)

    def test_a_conflict_is_a_patch_failure_and_moves_nothing(
        self, config, repo, tmp_path
    ):
        clash = repo.commit("clash", {"b.cc": "one\ntwo\nthree\nupstream\n"})
        repo.git("checkout", "-q", repo.second)
        log = tmp_path / "build.log"
        failure = BenchCollector(config).build_at(self._engine(repo), clash, log)
        assert failure.kind == "patch"
        assert repo.git("rev-parse", "HEAD") == repo.second
        assert "merge-tree" in log.read_text()

    def test_a_ref_origin_lacks_is_a_patch_failure(self, config, repo):
        repo.git("remote", "add", "origin", ".")
        engine = self._engine(repo, "refs/changes/02/2/1")
        assert BenchCollector(config).build_at(engine, repo.second).kind == "patch"

    def test_a_missing_ref_is_fetched_from_origin(self, config, repo, tmp_path):
        clone = tmp_path / "clone"
        subprocess.run(
            ["git", "clone", "-q", str(repo.path), str(clone)],
            check=True,
            capture_output=True,
        )
        engine = EngineConfig("v8_walkman", clone, "true", "walkman", "", patch_ref=REF)
        assert subprocess.run(["git", "rev-parse", REF], cwd=clone).returncode != 0
        assert BenchCollector(config).build_at(engine, repo.second) is None
        assert (clone / "hooks.cc").read_text() == "hooks\n"

    def test_a_missing_hash_is_fetched_without_a_ref(self, config, repo, tmp_path):
        repo.git("config", "uploadpack.allowAnySHA1InWant", "true")
        clone = tmp_path / "clone"
        subprocess.run(
            # A URL: cloning a path would link every object, the patch too.
            ["git", "clone", "-q", "--single-branch", f"file://{repo.path}", clone],
            check=True,
            capture_output=True,
        )
        refs = subprocess.check_output(["git", "for-each-ref"], cwd=clone)
        missing = subprocess.run(
            ["git", "cat-file", "-e", repo.patch], cwd=clone, capture_output=True
        )
        assert missing.returncode != 0
        engine = EngineConfig(
            "v8_walkman", clone, "true", "walkman", "", patch_ref=repo.patch
        )
        assert BenchCollector(config).build_at(engine, repo.second) is None
        assert (clone / "hooks.cc").read_text() == "hooks\n"
        assert subprocess.check_output(["git", "for-each-ref"], cwd=clone) == refs

    def test_a_failure_names_its_cause(self, config, repo, tmp_path):
        """A conflict and a merge-tree that could not run are different
        problems; a root commit as the patch has no base to merge from."""
        logs = []
        c = BenchCollector(config)
        c.output = logs.append
        root = repo.git("rev-list", "--max-parents=0", "HEAD")
        assert c._patched_commit(self._engine(repo, root), repo.second, None) is None
        assert any("merge-tree failed" in str(m) for m in logs)
        clash = repo.commit("clash", {"b.cc": "one\ntwo\nthree\nupstream\n"})
        assert c._patched_commit(self._engine(repo), clash, None) is None
        assert any("does not merge" in str(m) for m in logs)

    def test_a_dry_run_writes_no_objects(self, config, repo):
        before = repo.git("count-objects", "-v")
        c = BenchCollector(config, dry_run=True)
        assert c.build_at(self._engine(repo), repo.second) is None
        assert repo.git("count-objects", "-v") == before

    def test_the_ref_is_in_the_build_hash_only_when_set(self, repo):
        plain = self._engine(repo, None)
        assert build_cfg_hash(self._engine(repo)) != build_cfg_hash(plain)
        assert build_cfg_hash(self._engine(repo)) != build_cfg_hash(
            self._engine(repo, "refs/changes/01/1/2")
        )
        other = EngineConfig("v8_walkman", repo.path, "true", "walkman", "")
        assert build_cfg_hash(plain) == build_cfg_hash(other)
