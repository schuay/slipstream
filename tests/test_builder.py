# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace
import io
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

from slipstream import host
from slipstream.builder import GB, BuildError, Builder, build_cfg_hash, package
from slipstream.bus import ENTRY_VERSION, Bus
from slipstream.collector import BuildStepError
from slipstream.config import DeltaConfig, EngineConfig
from slipstream.models import CommitKey
from keys import K, K1


def _engine(src_dir, run_set=("out/d8",), **kw):
    return EngineConfig(
        name="v8",
        src_dir=src_dir,
        build_cmd="autoninja -C out d8",
        binary_path="out/d8",
        id_regex=r"#([0-9]+)",
        run_set=list(run_set),
        **kw,
    )


def _commit(commit_id):
    return {
        "hash": f"hash{commit_id}",
        "commit_id": commit_id,
        "date": "2026-09-06",
        "timestamp": 1757116800 + commit_id,
        "title": f"commit {commit_id}",
    }


@pytest.fixture
def builder(config, tmp_path, monkeypatch):
    """A Builder whose git and compile steps are replaced by scripted results."""
    src = tmp_path / "src"
    (src / "out").mkdir(parents=True)
    (src / "out" / "d8").write_bytes(b"binary")
    config.engines["v8"] = _engine(src)
    config.build.engines = ["v8"]
    config.build.start_from = {"v8": K1(100)}
    config.build.min_free_gb = 0.001  # the floor has its own tests

    b = Builder(config, Bus(tmp_path / "bus"))
    b.lock.path = tmp_path / "machine.lock"
    b.logs = []
    b.log = b.logs.append
    # History: 100 is the starting frontier, the rest are buildable.
    b.history = [100, 101, 102, 103, 104]
    b.failures: list = []  # scripted build_at results, one per call
    b.built: list = []  # (commit_hash, pins) per build_at call

    def next_commit_after(engine, commit_id):
        later = [c for c in b.history if c > commit_id]
        return _commit(later[0]) if later else None

    def build_at(engine, commit_hash, log=None, *, pins=None):
        b.built.append((commit_hash, dict(pins or {})))
        if log is not None:
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("build log\n")
        return b.failures.pop(0) if b.failures else None

    monkeypatch.setattr(b.collector, "build_at", build_at)
    monkeypatch.setattr(b.collector, "next_commit_after", next_commit_after)
    monkeypatch.setattr(
        b.collector, "commit_metadata_for_id", lambda e, cid: _commit(cid)
    )
    monkeypatch.setattr(b.collector, "head_commit_id", lambda name, fetch=True: 999)
    monkeypatch.setattr("slipstream.builder.package", _fake_package)
    return b


def _fake_package(src_dir, run_set, dest, *, caffeinate=True):
    dest.write_bytes(b"archive of " + b",".join(e.encode() for e in run_set))


class TestPublishing:
    def test_the_published_line_sizes_the_payload_in_its_own_unit(self, builder):
        """A payload is tens of MB, so in GB every artifact reads 0.0."""
        builder.build_one("v8")
        (line,) = [m for m in builder.logs if "published" in m]
        assert "MB," in line and "GB" not in line, line

    def test_publishes_the_next_commit_above_the_frontier(self, builder):
        result = builder.build_one("v8")
        assert result.published and result.key == K1(101)
        assert builder.bus.keys("v8") == K(101)
        entry = builder.bus.read_entry("v8", 101)
        assert entry.hash == "hash101" and entry.title == "commit 101"
        assert entry.blobs[0].sha256 and entry.blob_bytes > 0
        assert entry.build_cfg_hash.startswith("sha256:")

    def test_walks_upward_one_commit_per_cycle(self, builder):
        for _ in range(3):
            builder.build_one("v8")
        assert builder.bus.keys("v8") == K(101, 102, 103)

    def test_up_to_date_publishes_nothing(self, builder):
        builder.history = [100]
        assert builder.build_one("v8").published is False
        assert builder.bus.keys("v8") == K()

    def test_the_state_file_reports_the_frontier(self, builder):
        builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        assert state.frontier == K1(101) and state.lowest_retained == K1(101)
        assert state.in_flight is None and state.updated_at > 0

    def test_an_engine_with_no_run_set_is_refused(self, builder, config):
        config.engines["v8"].run_set = []
        with pytest.raises(ValueError, match="no run_set"):
            builder.build_one("v8")


class TestBlobStore:
    """Each run set entry is one blob named by its tree; a commit that did
    not change an entry is published without archiving it again."""

    def test_an_unchanged_entry_is_archived_once(self, builder, monkeypatch):
        packaged = []
        monkeypatch.setattr(
            "slipstream.builder.package",
            lambda src, rs, dest, **kw: (
                packaged.append(list(rs)),
                _fake_package(src, rs, dest),
            )[1],
        )
        builder.build_one("v8")
        builder.build_one("v8")
        first, second = (builder.bus.read_entry("v8", k) for k in (101, 102))
        assert first.blobs == second.blobs
        assert packaged == [["out/d8"]]
        assert len(list(builder.bus.blobs_dir.glob("*.tar.zst"))) == 1

    def test_a_changed_entry_is_a_new_blob(self, builder, tmp_path):
        builder.build_one("v8")
        (tmp_path / "src" / "out" / "d8").write_bytes(b"binary, rebuilt")
        builder.build_one("v8")
        first, second = (builder.bus.read_entry("v8", k) for k in (101, 102))
        assert first.blobs[0].id != second.blobs[0].id
        assert first.blobs[0].path == second.blobs[0].path == "out/d8"
        assert builder.bus.has_blob(first.blobs[0].id)
        assert builder.bus.has_blob(second.blobs[0].id)

    def test_the_run_set_order_is_the_manifest_order(self, builder, config, tmp_path):
        (tmp_path / "src" / "icudtl.dat").write_bytes(b"icu")
        config.engines["v8"].run_set = ["out/d8", "icudtl.dat"]
        builder.build_one("v8")
        entry = builder.bus.read_entry("v8", 101)
        assert [b.path for b in entry.blobs] == ["out/d8", "icudtl.dat"]

    def test_retention_sweeps_the_blobs_it_orphaned(self, builder, config, tmp_path):
        config.build.retain_gb = 20 / 1e9  # bytes, effectively
        builder.build_one("v8")
        old = builder.bus.read_entry("v8", 101).blobs[0]
        (tmp_path / "src" / "out" / "d8").write_bytes(b"binary, rebuilt")
        builder.build_one("v8")
        # A head publish leaves retention to the start of the next cycle.
        assert builder.bus.keys("v8") == K(101, 102)
        builder._retain("v8", builder.bus.read_builder_state("v8"))
        assert builder.bus.keys("v8") == K(102)
        assert not builder.bus.has_blob(old.id)

    def test_migrate_rewrites_version_one_entries_under_the_lock(self, builder):
        import hashlib
        import json

        bus = builder.bus
        legacy = bus.legacy_blob_path("v8", 100)
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"old payload")
        data = {
            **_commit(100),
            "engine": "v8",
            "build_cfg_hash": "sha256:cfg",
            "version": 1,
            "blob_sha256": hashlib.sha256(b"old payload").hexdigest(),
            "blob_bytes": 11,
        }
        bus.entry_path("v8", 100).parent.mkdir(parents=True)
        bus.entry_path("v8", 100).write_text(json.dumps(data))

        builder.migrate()
        assert bus.read_entry("v8", 100).version == ENTRY_VERSION
        assert not legacy.exists()
        assert any("migrated 1 entries" in m for m in builder.logs)
        assert builder.lock.try_acquire(), "migrate left the machine lock held"
        builder.lock.release()


class TestDeltaStore:
    """A changed run set entry is stored as patches against the engine's
    newest base at that path, when the patches are small enough."""

    @pytest.fixture
    def delta_builder(self, builder, config, monkeypatch):
        # Real tar and zstd: the plan is over the archive's actual stream.
        monkeypatch.setattr("slipstream.builder.package", package)
        config.build.delta = DeltaConfig(block_mb=1, max_ratio=0.5, min_mb=0, workers=1)
        builder.history = list(range(100, 120))
        builder.d8 = builder.cfg.engines["v8"].src_dir / "out" / "d8"
        builder.d8.write_bytes(_payload(seed=1))
        return builder

    def _publish(self, builder, payload=None):
        if payload is not None:
            builder.d8.write_bytes(payload)
        key = builder.build_one("v8").key
        return builder.bus.read_entry("v8", key)

    def _patch_files(self, builder):
        return sorted(p.name for p in builder.bus.blobs_dir.glob("*.bsdiff"))

    def test_the_first_publish_is_a_full_archive(self, delta_builder):
        entry = self._publish(delta_builder)
        (blob,) = entry.blobs
        assert not blob.is_delta and delta_builder.bus.has_blob(blob.id)
        assert any("no base, stored whole" in m for m in delta_builder.logs)

    def test_a_change_is_a_delta_against_the_previous_archive(self, delta_builder):
        first = self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        (base,), (blob,) = first.blobs, second.blobs
        assert blob.is_delta
        assert blob.delta.base_id == base.id
        assert (blob.delta.base_sha256, blob.delta.base_bytes) == (
            base.sha256,
            base.bytes,
        )
        assert not delta_builder.bus.has_blob(blob.id)
        assert self._patch_files(delta_builder) == [
            f"{sha}.bsdiff" for sha in sorted(blob.delta.plan.patches())
        ]
        assert any("MB of it patches" in m for m in delta_builder.logs)

    def test_every_delta_shares_the_base_until_a_new_one(self, delta_builder):
        """Star, not chain: a consumer holds one base per path, and a chain
        would make each entry's cost depend on how many came before it."""
        first = self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        third = self._publish(delta_builder, _payload(seed=1, edits=40))
        assert third.blobs[0].is_delta
        assert third.blobs[0].delta.base_id == first.blobs[0].id
        assert third.blobs[0].id != second.blobs[0].id

    def test_an_unchanged_tree_names_the_stored_delta_again(self, delta_builder):
        self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        before = self._patch_files(delta_builder)
        third = self._publish(delta_builder)
        assert third.blobs == second.blobs
        assert self._patch_files(delta_builder) == before

    def test_a_delta_over_budget_is_stored_whole_and_is_the_next_base(
        self, delta_builder
    ):
        self._publish(delta_builder)
        # Nothing in common with the base: the patch is the whole thing.
        rebased = self._publish(delta_builder, _payload(seed=2))
        (blob,) = rebased.blobs
        assert not blob.is_delta and delta_builder.bus.has_blob(blob.id)
        assert any("exceeds 50%" in m for m in delta_builder.logs)
        after = self._publish(delta_builder, _payload(seed=2, edits=20))
        assert after.blobs[0].delta.base_id == blob.id
        # The abandoned plan's patches were swept with the publish.
        assert self._patch_files(delta_builder) == [
            f"{sha}.bsdiff" for sha in sorted(after.blobs[0].delta.plan.patches())
        ]

    def test_a_small_archive_is_stored_whole(self, delta_builder, config):
        config.build.delta.min_mb = 1
        self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        assert not second.blobs[0].is_delta
        assert self._patch_files(delta_builder) == []

    def test_a_failure_on_the_delta_path_stores_whole(self, delta_builder, monkeypatch):
        """A publish is never lost to the optimisation."""
        self._publish(delta_builder)

        def broken(*a, **kw):
            raise RuntimeError("bsdiff fell over")

        monkeypatch.setattr("slipstream.builder.delta.plan", broken)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        assert not second.blobs[0].is_delta
        assert delta_builder.bus.has_blob(second.blobs[0].id)
        assert any(
            "failed, stored whole: bsdiff fell over" in m for m in delta_builder.logs
        )

    def test_a_ratio_of_zero_turns_deltas_off(self, delta_builder, config):
        config.build.delta.max_ratio = 0
        self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        assert not second.blobs[0].is_delta

    def test_a_base_no_longer_stored_is_no_base(self, delta_builder):
        first = self._publish(delta_builder)
        delta_builder.bus.blob_path(first.blobs[0].id).unlink()
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        assert not second.blobs[0].is_delta

    def test_bases_are_per_run_set_path(self, delta_builder, config, tmp_path):
        icu = tmp_path / "src" / "icudtl.dat"
        icu.write_bytes(_payload(seed=3))
        config.engines["v8"].run_set = ["out/d8", "icudtl.dat"]
        first = self._publish(delta_builder)
        icu.write_bytes(_payload(seed=3, edits=20))
        second = self._publish(delta_builder, _payload(seed=1, edits=20))
        d8, icu_blob = second.blobs
        assert d8.delta.base_id == first.blobs[0].id
        assert icu_blob.delta.base_id == first.blobs[1].id

    def test_the_delta_unpacks_to_the_tree_that_was_built(
        self, delta_builder, tmp_path
    ):
        from slipstream.bus import patch_name
        from slipstream.consumer import _unpack_delta

        self._publish(delta_builder)
        payload = _payload(seed=1, edits=20)
        second = self._publish(delta_builder, payload)
        (blob,) = second.blobs
        bus = delta_builder.bus
        dest = tmp_path / "root"
        dest.mkdir()
        _unpack_delta(
            bus.blob_path(blob.delta.base_id),
            blob.delta,
            lambda sha: bus.object_path(patch_name(sha)).read_bytes(),
            dest,
        )
        assert (dest / "out" / "d8").read_bytes() == payload


class TestDeltaGroupAverage:
    """A group closes when the next delta would cost more than the group's
    average bytes per entry so far; the ratio stays the outer cap."""

    @pytest.fixture
    def delta_builder(self, builder, config, monkeypatch):
        monkeypatch.setattr("slipstream.builder.package", package)
        config.build.delta = DeltaConfig(block_mb=1, max_ratio=0.5, min_mb=0, workers=1)
        builder.history = list(range(100, 140))
        builder.d8 = builder.cfg.engines["v8"].src_dir / "out" / "d8"
        builder.d8.write_bytes(_payload(seed=1))
        return builder

    def _publish(self, builder, payload=None):
        if payload is not None:
            builder.d8.write_bytes(payload)
        result = builder.build_one("v8")
        assert result.published
        return builder.bus.read_entry("v8", result.key)

    def _group(self, builder):
        return builder.bus.read_builder_state("v8").delta_groups["out/d8"]

    def test_a_delta_above_the_group_average_is_stored_whole_and_is_the_next_base(
        self, delta_builder
    ):
        base = self._publish(delta_builder)
        # Nine small deltas pull the average to a tenth of the base or so.
        for edits in range(20, 29):
            assert self._publish(delta_builder, _payload(1, edits)).blobs[0].is_delta
        group = self._group(delta_builder)
        assert group["entries"] == 10
        average = group["bytes"] / group["entries"]
        # Well inside the 50% ratio, but above the average.
        rebased = self._publish(delta_builder, _payload(1, 8000))
        (blob,) = rebased.blobs
        assert not blob.is_delta, "the old ratio-only rule would accept this delta"
        assert blob.bytes * 0.5 > average
        assert any(
            "exceeds the group average" in m and "over 10 entries" in m
            for m in delta_builder.logs
        )
        assert self._group(delta_builder) == {
            "base_sha256": blob.sha256,
            "entries": 1,
            "bytes": blob.bytes,
        }
        after = self._publish(delta_builder, _payload(1, 8010))
        assert after.blobs[0].delta.base_id == blob.id != base.blobs[0].id

    def test_a_delta_below_the_average_is_accepted_and_the_totals_advance(
        self, delta_builder
    ):
        (base,) = self._publish(delta_builder).blobs
        assert self._group(delta_builder) == {
            "base_sha256": base.sha256,
            "entries": 1,
            "bytes": base.bytes,
        }
        (blob,) = self._publish(delta_builder, _payload(1, 2000)).blobs
        assert blob.is_delta
        assert self._group(delta_builder) == {
            "base_sha256": base.sha256,
            "entries": 2,
            "bytes": base.bytes + blob.delta.plan.patch_bytes,
        }

    def test_the_ratio_still_caps_when_it_is_the_lower_limit(self, delta_builder):
        self._publish(delta_builder)
        # Average is the whole base here; the ratio's half of it binds.
        (blob,) = self._publish(delta_builder, _payload(seed=2)).blobs
        assert not blob.is_delta
        assert any("exceeds 50%" in m for m in delta_builder.logs)
        assert not any("group average" in m for m in delta_builder.logs)

    def test_a_ratio_of_zero_still_disables_deltas(self, delta_builder, config):
        config.build.delta.max_ratio = 0
        self._publish(delta_builder)
        assert not self._publish(delta_builder, _payload(1, 20)).blobs[0].is_delta

    def test_the_totals_survive_a_restart(self, delta_builder, config):
        (base,) = self._publish(delta_builder).blobs
        (first,) = self._publish(delta_builder, _payload(1, 2000)).blobs
        fresh = Builder(config, Bus(delta_builder.bus.root))
        fresh.lock.path = delta_builder.lock.path
        fresh.collector = delta_builder.collector
        fresh.store = delta_builder.store
        fresh.d8 = delta_builder.d8
        (second,) = self._publish(fresh, _payload(1, 2100)).blobs
        assert second.delta.base_id == base.id
        assert self._group(fresh) == {
            "base_sha256": base.sha256,
            "entries": 3,
            "bytes": base.bytes
            + first.delta.plan.patch_bytes
            + second.delta.plan.patch_bytes,
        }

    @pytest.mark.parametrize("record", [None, "other", "torn"])
    def test_totals_are_rebuilt_from_the_bus_without_a_matching_record(
        self, delta_builder, record
    ):
        (base,) = self._publish(delta_builder).blobs
        patches = [
            self._publish(delta_builder, _payload(1, e)).blobs[0].delta.plan.patch_bytes
            for e in (2000, 2100)
        ]
        # The same tree again: one member, not two.
        self._publish(delta_builder, _payload(1, 2100))
        state = delta_builder.bus.read_builder_state("v8")
        if record is None:
            state.delta_groups = {}
        elif record == "torn":
            state.delta_groups["out/d8"] = {"base_sha256": base.sha256}
        else:
            state.delta_groups["out/d8"] = {
                "base_sha256": "0" * 64,
                "entries": 1,
                "bytes": 1,
            }
        delta_builder.bus.write_builder_state("v8", state)
        (blob,) = self._publish(delta_builder, _payload(1, 2200)).blobs
        assert blob.delta.base_id == base.id
        assert self._group(delta_builder) == {
            "base_sha256": base.sha256,
            "entries": 4,
            "bytes": base.bytes + sum(patches) + blob.delta.plan.patch_bytes,
        }

    def test_a_reused_blob_leaves_the_totals_unchanged(self, delta_builder):
        self._publish(delta_builder)
        second = self._publish(delta_builder, _payload(1, 2000))
        before = self._group(delta_builder)
        third = self._publish(delta_builder)  # the second build's tree again
        assert third.blobs == second.blobs
        assert self._group(delta_builder) == before

    def test_a_failed_publish_does_not_advance_the_totals(
        self, delta_builder, monkeypatch
    ):
        self._publish(delta_builder)
        before = self._group(delta_builder)
        delta_builder.d8.write_bytes(_payload(1, 2000))

        def full_disk(entry):
            raise OSError("no space left on device")

        monkeypatch.setattr(delta_builder.bus, "publish", full_disk)
        assert not delta_builder.build_one("v8").published
        assert self._group(delta_builder) == before


def _payload(seed: int, edits: int = 0) -> bytes:
    """64 KiB that zstd cannot shrink, so the archive's size is honest, with
    ``edits`` bytes changed at spread-out offsets: a build that touched a
    few functions."""
    import random

    data = bytearray(random.Random(seed).randbytes(64 << 10))
    for i in range(edits):
        pos = (i * 2999) % len(data)
        data[pos] ^= 0xFF
    return bytes(data)


class TestFrontier:
    def test_lowering_from_cannot_rewind_published_work(self, builder):
        assert builder.frontier("v8") == K1(100)
        builder.build_one("v8")
        assert builder.frontier("v8") == K1(101)
        # A restart must not rewind past what was published.
        builder.cfg.build.start_from = {"v8": K1(50)}
        assert builder.frontier("v8") == K1(101)

    @pytest.mark.parametrize("failure", [False, True])
    def test_cutover_advances_past_existing_history(self, builder, failure):
        if failure:
            builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")  # 101 is published or terminal.
        builder.cfg.build.start_from["v8"] = K1(103)
        assert builder.frontier("v8") == K1(103)
        assert builder.next_job("v8").key == K1(104)
        assert builder.build_one("v8").key == K1(104)
        assert builder.built == [("hash101", {}), ("hash104", {})]

    def test_explicit_retry_can_cross_cutover_bound(self, builder):
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.cfg.build.start_from["v8"] = K1(103)
        assert builder.store.request_build_retry("v8", 101)
        assert builder.next_job("v8").key == K1(101)

    def test_a_terminal_failure_advances_it(self, builder):
        """Otherwise a compile failure at the head is rebuilt every cycle."""
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        assert builder.frontier("v8") == K1(101)
        assert builder.build_one("v8").key == K1(102)

    def test_a_non_terminal_failure_does_not(self, builder):
        builder.failures = [BuildStepError("sync", 1)]
        builder.build_one("v8")
        assert builder.frontier("v8") == K1(100)
        assert builder.build_one("v8").key == K1(101)

    def test_no_history_and_no_from_is_an_error(self, builder):
        builder.cfg.build.start_from = {}
        with pytest.raises(BuildError, match="from"):
            builder.next_job("v8")


class TestResolverSeam:
    """The builder asks a Resolver what to build and does not look past it.

    Today every engine gets the IdentityResolver; the point of the seam is
    that an engine built inside another's tree gets a different one and the
    rest of the builder -- state, retries, packaging -- does not change.
    """

    def test_build_one_builds_what_the_resolver_hands_it(self, builder, monkeypatch):
        from slipstream.models import CommitKey
        from slipstream.resolve import BuildJob

        checked_out = []
        in_flight_seen = []

        def build_at(engine, commit_hash, log=None, *, pins=None):
            checked_out.append((commit_hash, pins))
            in_flight_seen.append(builder.bus.read_builder_state("chrome").in_flight)
            return None

        monkeypatch.setattr(builder.collector, "build_at", build_at)
        builder.cfg.engines["chrome"] = replace(
            builder.cfg.engines["v8"], name="chrome"
        )
        key = CommitKey(1534000, 101)

        class Scripted:
            def pending_keys(self, frontier, *, selected=None):
                yield key

            def fetch(self):
                pass

            def next_after(self, frontier):
                return BuildJob(
                    key=key,
                    commit=_commit(101),
                    checkout_hash="elsewhere",  # not the commit's own hash
                    pins={"src/v8": "hash101"},
                    embedder={"hash": "cr" * 20, "commit_id": 1534000, "title": "Roll"},
                )

            def for_key(self, key):
                return None

        builder._resolvers["chrome"] = Scripted()
        builder.cfg.build.start_from["chrome"] = CommitKey(1534000, 0)
        result = builder.build_one("chrome")
        assert result.published and result.key == key
        assert checked_out == [("elsewhere", {"src/v8": "hash101"})]
        entry = builder.bus.read_entry("chrome", key)
        assert entry.hash == "hash101"  # the entry describes the engine commit
        assert entry.pins == {"src/v8": "hash101"}
        assert entry.embedder_hash == "cr" * 20
        # While it built, the state file named the roll, so bus status can.
        assert in_flight_seen[0]["embedder_hash"] == "cr" * 20
        assert in_flight_seen[0]["embedder_id"] == 1534000

    def test_an_own_checkout_engine_writes_the_in_flight_record_it_always_did(
        self, builder, monkeypatch
    ):
        seen = []

        def build_at(engine, commit_hash, log=None, *, pins=None):
            seen.append(builder.bus.read_builder_state("v8").in_flight)
            return None

        monkeypatch.setattr(builder.collector, "build_at", build_at)
        builder.build_one("v8")
        assert set(seen[0]) == {"commit_id", "embedder_id", "phase", "started_at"}
        entry = builder.bus.read_entry("v8", K1(101))
        assert entry.embedder == {} and entry.pins == {}

    def test_an_embedder_key_on_an_identity_engine_is_a_misconfiguration(self, builder):
        """[build] from = { v8 = "7-100" } names a series v8 does not have."""
        from slipstream.models import CommitKey

        builder.cfg.build.start_from = {"v8": CommitKey(7, 100)}
        with pytest.raises(ValueError, match="own checkout"):
            builder.next_job("v8")
        # The cycle treats it like any other misconfigured engine: logged,
        # skipped, and the other engines keep going.
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert any("own checkout" in m for m in builder.logs)

    def test_the_cycle_fetches_through_the_resolver(self, builder, monkeypatch):
        fetched = []
        monkeypatch.setattr(
            builder.collector,
            "head_commit_id",
            lambda name, fetch=True: fetched.append((name, fetch)) or 999,
        )
        builder.run_cycle(["v8"], lambda: False)
        assert fetched[0] == ("v8", True)

    def _chrome(self, builder, **kw):
        fields = {
            "name": "chrome",
            "embeds": "v8",
            "pin": "src/v8",
            "roll_regex": r"'v8_revision': '([0-9a-f]+)'",
            **kw,
        }
        return replace(builder.cfg.engines["v8"], **fields)

    def test_an_engine_that_embeds_another_reads_the_embedders_history(self, builder):
        from slipstream.resolve import EmbedderResolver, IdentityResolver

        builder.cfg.engines["chrome"] = self._chrome(builder)
        resolver = builder.resolver("chrome")
        assert isinstance(resolver, EmbedderResolver)
        assert resolver.outer is builder.cfg.engines["chrome"]
        assert resolver.inner is builder.cfg.engines["v8"]
        assert resolver.pin == "src/v8" and resolver.roll_file == "DEPS"
        assert isinstance(builder.resolver("v8"), IdentityResolver)

    def test_an_embedded_engine_needs_the_inner_one_on_this_box(self, builder):
        """The inner checkout is where the series is read from, so a box
        without it cannot build the outer engine -- but can still build the
        others, which is why this is the per-engine error and not a load one."""
        builder.cfg.engines["chrome"] = self._chrome(builder, embeds="jsc")
        with pytest.raises(ValueError, match=r"no \[engines.jsc\]"):
            builder.resolver("chrome")
        builder.cfg.engines["chrome"] = self._chrome(builder)
        builder.cfg.engines["v8"] = replace(builder.cfg.engines["v8"], src_dir=None)
        with pytest.raises(ValueError, match="no checkout"):
            builder.resolver("chrome")
        builder.cfg.build.start_from["chrome"] = CommitKey(1, 0)
        assert builder.run_cycle(["chrome"], lambda: False) == 0
        assert any("no checkout" in m for m in builder.logs)


class TestFailureClassification:
    def test_a_compile_failure_is_the_commits_fault(self, builder):
        builder.failures = [BuildStepError("compile", 1)]
        result = builder.build_one("v8")
        assert result.status == "compile_failed"
        row = builder.store.get_build_state("v8", 101)
        assert row["kind"] == "compile" and row["log_path"]

    @pytest.mark.parametrize(
        "kind", ["reset", "clean", "checkout", "patch", "gn", "sync"]
    )
    def test_every_other_step_is_infrastructure(self, builder, kind):
        builder.failures = [BuildStepError(kind, 1)]
        result = builder.build_one("v8")
        assert result.status == "infra_retry"
        assert builder.frontier("v8") == K1(100)

    def test_a_packaging_failure_is_infrastructure(self, builder, monkeypatch):
        def boom(*a, **k):
            raise BuildError("run_set entries missing from the build: ['out/d8']")

        monkeypatch.setattr("slipstream.builder.package", boom)
        result = builder.build_one("v8")
        assert result.status == "infra_retry"
        assert builder.bus.keys("v8") == K()

    def test_infra_retries_are_bounded(self, builder):
        """A bad DEPS pin is indistinguishable by exit code from an outage, so
        "never advance" cannot be unbounded."""
        builder.cfg.build.max_infra_attempts = 3
        for attempt in range(1, 4):
            builder.failures = [BuildStepError("sync", 1)]
            result = builder.build_one("v8")
            assert result.key == K1(101)
            assert result.status == ("infra_burned" if attempt == 3 else "infra_retry")
        assert builder.frontier("v8") == K1(101)

    @pytest.mark.parametrize("kind", ["patch", "compile"])
    def test_a_patch_ref_engine_holds_the_commit(self, builder, kind):
        """A patch that stopped merging or compiling fails every later commit
        the same way, so none of them may be given up."""
        builder.cfg.engines["v8"].patch_ref = "refs/changes/01/1/1"
        builder.cfg.build.max_infra_attempts = 1
        for _ in range(3):
            _open_stall_window(builder)
            builder.failures = [BuildStepError(kind, 1)]
            result = builder.build_one("v8")
            assert (result.key, result.status) == (K1(101), "infra_retry")
            state = builder.bus.read_builder_state("v8")
            assert state.stall_retry_after > time.time()
        assert builder.frontier("v8") == K1(100)
        assert state.stalled_since is not None
        assert "refs/changes/01/1/1" in state.last_error
        # Backed off until the window opens; a success then releases it.
        assert builder.build_one("v8").key is None
        _open_stall_window(builder)
        assert builder.build_one("v8").published
        assert builder.bus.read_builder_state("v8").stalled_since is None

    def _hold(self, builder):
        builder.cfg.engines["v8"].patch_ref = "refs/changes/01/1/1"
        builder.cfg.build.max_infra_attempts = 1
        builder.failures = [BuildStepError("patch", 1)]
        assert builder.build_one("v8").status == "infra_retry"

    def test_a_retry_during_a_hold_is_not_held(self, builder):
        """It is attempted at once and given up as usual, so the engine
        returns to the held commit."""
        builder.build_one("v8")  # publishes 101
        builder.failures = [BuildStepError("compile", 1)]
        assert builder.build_one("v8").status == "compile_failed"  # 102
        self._hold(builder)  # 103
        builder.store.request_build_retry("v8", 102)
        builder.failures = [BuildStepError("patch", 1)]
        result = builder.build_one("v8")
        assert (result.key, result.status) == (K1(102), "infra_burned")
        _open_stall_window(builder)
        assert builder.build_one("v8").key == K1(103)

    def test_moving_the_start_past_a_held_commit_ends_the_hold(self, builder):
        """Without waiting out the backoff, and with failures burning again."""
        self._hold(builder)  # 101
        builder.cfg.build.start_from["v8"] = K1(101)
        builder.failures = [BuildStepError("sync", 1)]
        result = builder.build_one("v8")
        assert (result.key, result.status) == (K1(102), "infra_burned")

    def test_other_failures_of_a_patch_ref_engine_still_burn(self, builder):
        builder.cfg.engines["v8"].patch_ref = "refs/changes/01/1/1"
        builder.cfg.build.max_infra_attempts = 1
        builder.failures = [BuildStepError("sync", 1)]
        assert builder.build_one("v8").status == "infra_burned"

    def test_a_failed_retry_of_a_patch_ref_engine_is_not_held(self, builder):
        """An old commit the patch never applied to must not block the engine."""
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.cfg.engines["v8"].patch_ref = "refs/changes/01/1/1"
        builder.store.request_build_retry("v8", 101)
        builder.failures = [BuildStepError("compile", 1)]
        assert builder.build_one("v8").status == "compile_failed"
        assert builder.next_job("v8").key == K1(102)

    def test_a_success_clears_the_failure_row(self, builder):
        builder.failures = [BuildStepError("sync", 1)]
        builder.build_one("v8")
        assert builder.store.get_build_state("v8", 101) is not None
        builder.build_one("v8")
        assert builder.store.get_build_state("v8", 101) is None


def _open_stall_window(builder, engine="v8"):
    """Bring the persisted backoff deadline forward, as waiting it out would."""
    state = builder.bus.read_builder_state(engine)
    state.stall_retry_after = None
    builder.bus.write_builder_state(engine, state)


class TestCircuitBreaker:
    def _burn(self, builder, count):
        builder.cfg.build.max_infra_attempts = 1
        for _ in range(count):
            builder.failures = [BuildStepError("sync", 1)]
            builder.build_one("v8")

    @pytest.mark.parametrize("published", [False, True])
    def test_cutover_excludes_old_infrastructure_burns(self, builder, published):
        if published:
            builder.build_one("v8")
        self._burn(builder, 2)
        assert builder.consecutive_burns("v8") == 2
        builder.cfg.build.start_from["v8"] = K1(103)
        assert builder.consecutive_burns("v8") == 0
        assert builder.build_one("v8").key == K1(104)

    def test_stalls_after_consecutive_burns(self, builder):
        """Three commits failing sync in a row is the machine, not the tree."""
        builder.cfg.build.max_consecutive_burns = 3
        self._burn(builder, 3)
        assert builder.consecutive_burns("v8") == 3
        assert builder.bus.read_builder_state("v8").stalled_since is not None

    def test_a_publish_resets_the_run(self, builder):
        """Consecutive means with no successful publish between them, so three
        unrelated outages months apart must not stall a healthy engine."""
        builder.cfg.build.max_consecutive_burns = 3
        self._burn(builder, 2)
        builder.cfg.build.max_infra_attempts = 5
        builder.build_one("v8")  # publishes 103
        assert builder.consecutive_burns("v8") == 0
        assert builder.bus.read_builder_state("v8").stalled_since is None

    def test_the_backoff_survives_a_fresh_process(self, builder):
        """`build --once` from launchd is a new Builder every invocation, so an
        in-memory deadline would let a stalled engine rebuild every run."""
        builder.cfg.build.max_consecutive_burns = 2
        self._burn(builder, 2)
        state = builder.bus.read_builder_state("v8")
        assert state.stall_retry_after and state.stall_retry_after > time.time()

        from slipstream.builder import Builder

        fresh = Builder(builder.cfg, builder.bus)
        assert fresh._stall_window_open(fresh.bus.read_builder_state("v8")) is False

    def test_a_stalled_builder_backs_off_but_keeps_trying(self, builder):
        builder.cfg.build.max_consecutive_burns = 2
        self._burn(builder, 2)
        assert builder.bus.read_builder_state("v8").stalled_since is not None
        # Backed off: this cycle does nothing at all.
        published_before = builder.bus.keys("v8")
        assert builder.build_one("v8").key is None
        assert builder.bus.keys("v8") == published_before
        # Once the window opens it tries again, and a success un-stalls it.
        _open_stall_window(builder)
        builder.cfg.build.max_infra_attempts = 5
        assert builder.build_one("v8").published
        assert builder.bus.read_builder_state("v8").stalled_since is None

    def test_a_failed_attempt_while_stalled_burns_nothing(self, builder):
        builder.cfg.build.max_consecutive_burns = 2
        self._burn(builder, 2)
        burns = builder.consecutive_burns("v8")
        _open_stall_window(builder)
        builder.failures = [BuildStepError("sync", 1)]
        builder.build_one("v8")
        assert builder.consecutive_burns("v8") == burns


class TestRetry:
    def test_a_retry_is_picked_up_ahead_of_new_work(self, builder):
        """Entries above the failed commit exist by then, so the frontier rule
        would never reach it again."""
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")  # 101 fails
        builder.build_one("v8")  # 102 publishes
        assert builder.store.request_build_retry("v8", 101)
        assert builder.next_job("v8").key == K1(101)

    def test_a_successful_retry_clears_the_allowance(self, builder):
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.store.request_build_retry("v8", 101)
        assert builder.build_one("v8").key == K1(101)
        assert builder.store.get_build_state("v8", 101) is None
        assert builder.next_job("v8").key == K1(102)

    def test_a_failed_retry_is_not_sticky(self, builder):
        """Otherwise one operator action head-of-line blocks the engine."""
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.store.request_build_retry("v8", 101)
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        assert builder.store.get_build_state("v8", 101)["status"] == "compile_failed"
        assert builder.next_job("v8").key == K1(102)

    def test_a_burned_commit_reburns_rather_than_retrying_forever(self, builder):
        builder.cfg.build.max_infra_attempts = 1
        builder.failures = [BuildStepError("sync", 1)]
        builder.build_one("v8")
        assert builder.store.get_build_state("v8", 101)["status"] == "infra_burned"
        builder.store.request_build_retry("v8", 101)
        builder.failures = [BuildStepError("sync", 1)]
        assert builder.build_one("v8").status == "infra_burned"


class TestDiskFloor:
    def test_publishing_stops_below_the_floor(self, builder, monkeypatch):
        monkeypatch.setattr(builder, "free_gb", lambda: 5.0)
        builder.cfg.build.min_free_gb = 100
        assert builder.build_one("v8").published is False
        assert builder.bus.keys("v8") == K()
        state = builder.bus.read_builder_state("v8")
        assert state.publishing_paused_by_floor
        assert "free" in state.last_error

    def test_retention_does_not_shrink_under_pressure(self, builder, monkeypatch):
        """A budget that silently shrank would delete unread entries exactly
        when nobody is watching."""
        builder.build_one("v8")
        monkeypatch.setattr(builder, "free_gb", lambda: 5.0)
        builder.cfg.build.min_free_gb = 100
        builder.build_one("v8")
        assert builder.bus.keys("v8") == K(101)


class TestRetention:
    def test_global_retention_updates_all_engines_while_paused(
        self, builder, tmp_path, monkeypatch
    ):
        builder.cfg.engines["jsc"] = replace(builder.cfg.engines["v8"], name="jsc")
        builder.cfg.build.start_from["jsc"] = K1(100)
        for engine in ("v8", "jsc"):
            for index in range(2):
                (tmp_path / "src/out/d8").write_bytes(f"{engine}-{index}".encode())
                builder.build_one(engine)
        # Neither engine exceeds the budget individually, but together they do.
        builder.cfg.build.retain_gb = builder.bus.footprint("v8") / 1e9
        monkeypatch.setattr(builder, "free_gb", lambda: 5.0)
        builder.cfg.build.min_free_gb = 100
        assert not builder.build_one("v8").published
        for engine in ("v8", "jsc"):
            assert builder.bus.keys(engine) == K(102)
            state = builder.bus.read_builder_state(engine)
            assert state.highest_dropped == K1(101)
            assert state.lowest_retained == state.frontier == K1(102)
        assert builder.bus.read_builder_state("v8").publishing_paused_by_floor

    def test_quota_cleanup_can_clear_the_disk_floor_without_a_new_build(
        self, builder, tmp_path, monkeypatch
    ):
        for index in range(3):
            (tmp_path / "src/out/d8").write_bytes(f"binary-{index}".encode())
            builder.build_one("v8")
        old = builder.bus.read_entry("v8", 101).blobs[0]
        builder.cfg.build.retain_gb = old.bytes / 1e9
        builder.cfg.build.min_free_gb = 10
        builder.history = [100, 101, 102, 103]  # already caught up
        monkeypatch.setattr(
            builder, "free_gb", lambda: 5.0 if builder.bus.has_blob(old.id) else 20.0
        )
        assert builder.build_one("v8").key is None
        assert builder.bus.keys("v8") == K(103)
        assert not builder.bus.has_blob(old.id)
        assert not builder.bus.read_builder_state("v8").publishing_paused_by_floor
        assert len(builder.built) == 3

    def test_prunes_after_publishing(self, builder):
        builder.cfg.build.retain_gb = 30 / 1_000_000_000  # 30 bytes
        for _ in range(3):
            builder.build_one("v8")
        ids = builder.bus.keys("v8")
        assert ids and ids[-1] == K1(103)
        assert builder.bus.read_builder_state("v8").lowest_retained == ids[0]


class TestPackaging:
    def test_round_trip_through_tar_and_zstd(self, tmp_path):
        src = tmp_path / "src"
        (src / "out" / "lib").mkdir(parents=True)
        (src / "out" / "d8").write_bytes(b"\x7fELF fake")
        (src / "out" / "lib" / "icu.dat").write_bytes(b"data")
        (src / "out" / "link").symlink_to("d8")
        (src / "ignored.o").write_bytes(b"junk")

        dest = tmp_path / "a.tar.zst"
        package(src, ["out/d8", "out/lib", "out/link"], dest, caffeinate=False)

        out = tmp_path / "unpacked"
        out.mkdir()
        raw = subprocess.run(
            ["zstd", "-dc", str(dest)], capture_output=True, check=True
        ).stdout
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(out, filter="data")
        assert (out / "out" / "d8").read_bytes() == b"\x7fELF fake"
        assert (out / "out" / "lib" / "icu.dat").read_bytes() == b"data"
        # Symlinks are preserved, not followed: dereferencing a framework
        # bundle would silently change what the archive contains.
        assert (out / "out" / "link").is_symlink()
        assert not (out / "ignored.o").exists()

    def test_a_missing_run_set_entry_is_an_error(self, tmp_path):
        src = tmp_path / "src"
        src.mkdir()
        with pytest.raises(BuildError, match="missing"):
            package(src, ["out/d8"], tmp_path / "a.tar.zst", caffeinate=False)

    def test_no_partial_archive_is_left_behind(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        src.mkdir()
        (src / "f").write_bytes(b"x")
        dest = tmp_path / "a.tar.zst"
        monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
        with pytest.raises((BuildError, OSError, FileNotFoundError)):
            package(src, ["f"], dest, caffeinate=False)
        assert not dest.exists()

    def test_the_archive_holds_no_appledouble_members(self, tmp_path):
        """COPYFILE_DISABLE: a ._ member would change what a codesign proves."""
        src = tmp_path / "src"
        src.mkdir()
        (src / "f").write_bytes(b"x")
        dest = tmp_path / "a.tar.zst"
        package(src, ["f"], dest, caffeinate=False)
        raw = subprocess.run(
            ["zstd", "-dc", str(dest)], capture_output=True, check=True
        ).stdout
        (tmp_path / "a.tar").write_bytes(raw)
        with tarfile.open(tmp_path / "a.tar") as tf:
            assert not any(Path(n).name.startswith("._") for n in tf.getnames())


class TestBuildCfgHash:
    def test_changes_with_the_run_set(self, tmp_path):
        a = _engine(tmp_path, run_set=["out/d8"])
        b = _engine(tmp_path, run_set=["out/d8", "out/icudtl.dat"])
        assert build_cfg_hash(a) != build_cfg_hash(b)

    def test_is_order_independent(self, tmp_path):
        a = _engine(tmp_path, run_set=["out/d8", "out/icu"])
        b = _engine(tmp_path, run_set=["out/icu", "out/d8"])
        assert build_cfg_hash(a) == build_cfg_hash(b)

    def test_changes_with_the_build_args(self, tmp_path):
        a = _engine(tmp_path, gn_args="is_debug = false")
        b = _engine(tmp_path, gn_args="is_debug = true")
        assert build_cfg_hash(a) != build_cfg_hash(b)

    def test_ignores_gn_arg_formatting(self, tmp_path):
        a = _engine(tmp_path, gn_args="is_debug = false\nx = 1")
        b = _engine(tmp_path, gn_args="# a comment\nx=1\nis_debug=false\n")
        assert build_cfg_hash(a) == build_cfg_hash(b)


class TestCycle:
    def test_holds_the_machine_lock_across_the_build(self, builder, monkeypatch):
        from slipstream.lock import MachineLock

        peer = MachineLock("bencher", builder.lock.path)
        held = []
        real = builder.build_one
        monkeypatch.setattr(
            builder,
            "build_one",
            lambda name: (held.append(peer.try_acquire()), real(name))[1],
        )
        assert builder.run_cycle(["v8"], lambda: False) == 4
        # Four builds and the look that finds nothing left, all under the lock.
        assert held == [False] * 5
        assert peer.try_acquire()

    def test_a_cycle_drains_what_is_known(self, builder):
        """A roll is many commits; one per half hour spread it over a day."""
        assert builder.run_cycle(["v8"], lambda: False) == 4
        assert builder.bus.keys("v8") == K(101, 102, 103, 104)
        assert builder.run_cycle(["v8"], lambda: False) == 0

    def test_the_lock_is_held_across_a_batch_of_zero(self, builder):
        """batch = 0: hold until the known work is built, so a peer box
        waiting on the bus gets the whole roll at once."""
        acquires = []
        real = builder.lock.acquire
        builder.lock.acquire = lambda *a, **k: (acquires.append(1), real(*a, **k))[1]
        assert builder.run_cycle(["v8"], lambda: False) == 4
        assert len(acquires) == 1

    def test_a_batch_hands_the_machine_on_between_jobs(self, builder):
        builder.cfg.build.batch = 2
        acquires = []
        real = builder.lock.acquire
        builder.lock.acquire = lambda *a, **k: (acquires.append(1), real(*a, **k))[1]
        assert builder.run_cycle(["v8"], lambda: False) == 4
        # Two holds of two jobs, and one more to find there is nothing left:
        # the same look an old cycle took to learn it was up to date.
        assert len(acquires) == 3

    def test_engines_take_turns(self, builder):
        """One engine's backlog must not starve another's."""
        from dataclasses import replace

        builder.cfg.engines["v8b"] = replace(builder.cfg.engines["v8"], name="v8b")
        builder.cfg.build.start_from["v8b"] = K1(100)
        order = []
        real = builder.build_one
        builder.build_one = lambda name: (order.append(name), real(name))[1]
        assert builder.run_cycle(["v8", "v8b"], lambda: False) == 8
        # Each engine's turn comes after the other's, until both are done.
        assert order[:8] == ["v8", "v8b"] * 4

    def test_a_cycle_is_bounded(self, builder, monkeypatch):
        monkeypatch.setattr("slipstream.builder.MAX_JOBS_PER_CYCLE", 2)
        assert builder.run_cycle(["v8"], lambda: False) == 2
        assert builder.run_cycle(["v8"], lambda: False) == 2
        assert builder.bus.keys("v8") == K(101, 102, 103, 104)

    def test_bounded_cycles_resume_at_the_next_engine(self, builder, monkeypatch):
        from slipstream.builder import BuildResult

        monkeypatch.setattr("slipstream.builder.MAX_JOBS_PER_CYCLE", 1)
        order = []
        monkeypatch.setattr(builder, "resolver", lambda name: builder.resolver_v8)
        builder.resolver_v8 = type("Resolver", (), {"fetch": lambda self: None})()

        def publish(name):
            order.append(name)
            return BuildResult(key=K1(101), published=True)

        monkeypatch.setattr(builder, "build_one", publish)
        for _ in range(6):
            assert builder.run_cycle(["v8", "jsc", "chrome"], lambda: False) == 1
        assert order == ["v8", "jsc", "chrome"] * 2

    def test_interrupted_cycle_resumes_after_the_attempted_engine(self, builder):
        stop = [False]
        real = builder.build_one

        def one_then_stop(name):
            stop[0] = True
            return real(name)

        builder.build_one = one_then_stop
        builder.run_cycle(["v8", "jsc"], lambda: stop[0])
        assert builder.store.rotation_order("build", ["v8", "jsc"]) == ["jsc", "v8"]

    def test_stopping_before_a_turn_does_not_advance_the_rotation(self, builder):
        builder.run_cycle(["v8", "jsc"], lambda: True)
        assert builder.store.rotation_order("build", ["v8", "jsc"]) == ["v8", "jsc"]

    def test_a_failure_ends_the_engines_turns_for_the_cycle(self, builder):
        """An infrastructure failure retried back to back is the same outage
        hit again; the next cycle is when to look."""
        builder.failures = [BuildStepError("sync", 1)]
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert len(builder.built) == 1
        assert builder.run_cycle(["v8"], lambda: False) == 4

    def test_each_engine_fetches_once_per_cycle(self, builder, monkeypatch):
        fetched = []
        monkeypatch.setattr(
            builder.collector,
            "head_commit_id",
            lambda name, fetch=True: fetched.append((name, fetch)) or 999,
        )
        builder.run_cycle(["v8"], lambda: False)
        assert fetched == [("v8", True)]

    def test_a_fetch_failure_skips_the_engine(self, builder, monkeypatch):
        from slipstream.collector import FetchError

        def boom(name, fetch=True):
            raise FetchError(name)

        monkeypatch.setattr(builder.collector, "head_commit_id", boom)
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert any("fetch" in m for m in builder.logs)

    def test_a_stop_request_ends_the_cycle(self, builder):
        assert builder.run_cycle(["v8"], lambda: True) == 0
        assert builder.bus.keys("v8") == K()

    def test_a_stop_request_ends_a_drain_after_the_current_job(self, builder):
        stop = [False]
        real = builder.build_one

        def one_then_stop(name):
            stop[0] = True
            return real(name)

        builder.build_one = one_then_stop
        assert builder.run_cycle(["v8"], lambda: stop[0]) == 1
        assert not builder.lock.held


class TestReportedFrontier:
    def test_a_terminal_failure_moves_the_reported_frontier(self, builder):
        """Otherwise a consumer sees a cursor at the frontier and no reason
        for the gap between it and the newest entry."""
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        assert state.frontier == K1(101)
        assert state.failed[0]["commit_id"] == 101

    def test_a_non_terminal_failure_does_not_move_it(self, builder):
        builder.build_one("v8")  # publish 101
        builder.failures = [BuildStepError("sync", 1)]
        builder.build_one("v8")
        assert builder.bus.read_builder_state("v8").frontier == K1(101)


class TestStatePublishing:
    def test_the_builder_env_is_published(self, builder):
        builder.build_one("v8")
        env = builder.bus.read_builder_state("v8").env
        assert {k: v for k, v in env.items() if k != "since"} == host.builder_env()
        assert env["since"] > 0

    def test_since_moves_only_when_the_env_changes(self, builder, monkeypatch):
        builder.build_one("v8")
        first = builder.bus.read_builder_state("v8").env["since"]
        builder.build_one("v8")
        assert builder.bus.read_builder_state("v8").env["since"] == first
        changed = {**host.builder_env(), "os_version": "99.0"}
        monkeypatch.setattr("slipstream.host.builder_env", lambda: changed)
        builder.build_one("v8")
        env = builder.bus.read_builder_state("v8").env
        assert env["os_version"] == "99.0" and env["since"] > first

    def test_a_stalled_cycle_still_refreshes_the_state_file(self, builder):
        """An operator diagnosing a stall must not keep reading a floor error
        from a disk problem that was fixed days ago."""
        builder.cfg.build.max_consecutive_burns = 2
        builder.cfg.build.max_infra_attempts = 1
        for _ in range(2):
            builder.failures = [BuildStepError("sync", 1)]
            builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        state.publishing_paused_by_floor = True
        state.last_error = "only 40GB free"
        state.in_flight = {"commit_id": 1, "phase": "build", "started_at": 0}
        builder.bus.write_builder_state("v8", state)

        builder.build_one("v8")  # stalled, outside the retry window
        after = builder.bus.read_builder_state("v8")
        assert after.publishing_paused_by_floor is False
        assert after.in_flight is None
        assert after.stalled_since is not None

    def test_retention_records_what_it_dropped(self, builder, tmp_path):
        """The provable dropped-unread signal: commit ids are not contiguous,
        so lowest_retained against a cursor proves nothing."""
        builder.cfg.build.retain_gb = 30 / 1_000_000_000
        for i in range(3):
            # Distinct trees: identical builds share one blob and cost
            # nothing to retain, so retention would drop none of them.
            (tmp_path / "src" / "out" / "d8").write_bytes(f"binary {i}".encode())
            builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        assert state.highest_dropped is not None
        assert state.highest_dropped < state.frontier


class TestDaemonSurvival:
    """A build cycle reports and moves on; it does not exit with a traceback."""

    def test_a_missing_packaging_tool_is_recorded(self, builder, monkeypatch):
        """launchd's PATH is minimal, so tar or zstd going missing is plausible."""

        def no_tar(*a, **k):
            raise FileNotFoundError(2, "No such file or directory", "tar")

        monkeypatch.setattr("slipstream.builder.package", no_tar)
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert builder.store.get_build_state("v8", 101)["status"] == "infra_retry"

    def test_a_full_disk_during_publish_is_recorded(self, builder, monkeypatch):
        def enospc(*a, **k):
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(builder.bus, "publish", enospc)
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert builder.store.get_build_state("v8", 101)["status"] == "infra_retry"

    def test_a_full_or_locked_db_is_recorded(self, builder, monkeypatch):
        """Every build_state write goes through sqlite3, and sqlite3.Error is
        not an OSError."""
        import sqlite3

        def full(*a, **k):
            raise sqlite3.OperationalError("database or disk is full")

        monkeypatch.setattr(type(builder.store), "get_build_state", full)
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert any("disk is full" in m for m in builder.logs)

    def test_an_unreadable_state_file_does_not_kill_the_cycle(self, builder):
        import json

        path = builder.bus.builder_state_path("v8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 99}))
        assert builder.run_cycle(["v8"], lambda: False) == 0
        assert any("version 99" in m for m in builder.logs)


class TestAttemptCounting:
    def test_a_burn_counts_one_attempt_not_two(self, builder):
        builder.cfg.build.max_infra_attempts = 2
        for _ in range(2):
            builder.failures = [BuildStepError("sync", 1)]
            builder.build_one("v8")
        row = builder.store.get_build_state("v8", 101)
        assert row["status"] == "infra_burned" and row["attempts"] == 2


class TestRetryFailureIsNotStranded:
    """A retried commit is below the frontier, so it is only reachable through
    its own allowance; losing that loses the commit with nothing reporting it."""

    def test_an_infra_failure_during_a_retry_keeps_the_allowance(self, builder):
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")  # 101 fails
        builder.build_one("v8")  # 102 publishes, frontier moves past 101
        builder.store.request_build_retry("v8", 101)

        builder.failures = [BuildStepError("sync", 1)]
        assert builder.build_one("v8").key == K1(101)
        assert builder.store.build_retries_requested("v8") == K(101)
        assert builder.next_job("v8").key == K1(101)

    def test_it_still_burns_once_the_attempts_run_out(self, builder):
        builder.cfg.build.max_infra_attempts = 2
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.store.request_build_retry("v8", 101)
        for _ in range(2):
            builder.failures = [BuildStepError("sync", 1)]
            builder.build_one("v8")
        row = builder.store.get_build_state("v8", 101)
        assert row["status"] == "infra_burned"
        assert builder.store.build_retries_requested("v8") == K()
        # Terminal, so it is visible rather than silently gone.
        assert [r["commit_id"] for r in builder.store.build_failures("v8")] == [101]

    def test_a_compile_failure_during_a_retry_is_still_terminal(self, builder):
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        builder.store.request_build_retry("v8", 101)
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")
        assert builder.store.get_build_state("v8", 101)["status"] == "compile_failed"
        assert builder.next_job("v8").key == K1(102)


class TestNoStaleInFlight:
    def test_no_stale_in_flight_on_the_up_to_date_branch(self, builder):
        """A builder killed after publishing but before writing its state."""
        from slipstream.bus import BuilderState

        builder.history = [100]  # nothing new upstream
        builder.bus.write_builder_state(
            "v8",
            BuilderState(
                frontier=K1(100),
                in_flight={"commit_id": 100, "phase": "package", "started_at": 1},
            ),
        )
        builder.build_one("v8")
        assert builder.bus.read_builder_state("v8").in_flight is None

    def test_no_stale_in_flight_on_the_disk_floor_branch(self, builder, monkeypatch):
        from slipstream.bus import BuilderState

        builder.bus.write_builder_state(
            "v8",
            BuilderState(
                in_flight={"commit_id": 100, "phase": "build", "started_at": 1}
            ),
        )
        monkeypatch.setattr(builder, "free_gb", lambda: 5.0)
        builder.cfg.build.min_free_gb = 100
        builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        assert state.in_flight is None and state.publishing_paused_by_floor


class TestBuildCfgHashCoversOverrides:
    """The config template offers build_cmd and sync_cmd as per-box settings,
    so two boxes building differently must not produce the same hash."""

    def _e(self, tmp_path, **kw):
        return _engine(tmp_path, gn_args="is_debug = false", **kw)

    def test_build_cmd_is_covered_even_with_gn_args(self, tmp_path):
        a = self._e(tmp_path)
        b = self._e(tmp_path)
        b.build_cmd = "autoninja -C out/other d8"
        assert build_cfg_hash(a) != build_cfg_hash(b)

    def test_sync_cmd_is_covered(self, tmp_path):
        a = self._e(tmp_path)
        b = self._e(tmp_path)
        b.sync_cmd = "gclient sync --nohooks"
        assert build_cfg_hash(a) != build_cfg_hash(b)

    def test_pre_build_patches_are_covered(self, tmp_path):
        a = self._e(tmp_path)
        b = self._e(tmp_path)
        b.pre_build_patches = ["Source/Base.xcconfig"]
        assert build_cfg_hash(a) != build_cfg_hash(b)

    def test_identical_config_still_matches(self, tmp_path):
        assert build_cfg_hash(self._e(tmp_path)) == build_cfg_hash(self._e(tmp_path))

    def test_an_own_checkout_engine_hashes_as_it_always_did(self, tmp_path):
        """Every v8 and jsc artifact on every bus carries this hash, and the
        consumer's run_env check compares against it; growing the payload
        for embedding must not touch it."""
        import hashlib

        e = self._e(tmp_path, sync_cmd="gclient sync", pre_build_patches=["p"])
        payload = "\n--\n".join(
            [
                "is_debug=false",
                e.build_cmd,
                "gclient sync",
                "p",
                "\n".join(sorted(e.run_set)),
            ]
        )
        expected = "sha256:" + hashlib.sha256(payload.encode()).hexdigest()
        assert build_cfg_hash(e) == expected

    def test_where_the_inner_engine_is_pinned_is_covered(self, tmp_path):
        a = self._e(tmp_path, embeds="v8", pin="src/v8")
        b = self._e(tmp_path, embeds="v8", pin="third_party/v8")
        assert build_cfg_hash(a) != build_cfg_hash(b)
        assert build_cfg_hash(a) != build_cfg_hash(self._e(tmp_path))


class TestStateIsRefreshedOnEveryPublish:
    def test_a_wiped_state_dir_is_rebuilt_without_a_publish(self, builder):
        """The up-to-date branch publishes too; it used to send whatever the
        fields happened to hold, so a wiped bus/state stayed empty forever."""
        builder.build_one("v8")  # publishes 101
        builder.failures = [BuildStepError("compile", 1)]
        builder.build_one("v8")  # 102 fails terminally

        builder.bus.builder_state_path("v8").unlink()
        builder.history = [100, 101, 102]  # nothing new upstream
        builder.build_one("v8")

        state = builder.bus.read_builder_state("v8")
        assert state.frontier == K1(102)
        assert state.lowest_retained == K1(101)
        assert [f["commit_id"] for f in state.failed] == [102]

    def test_the_floor_branch_reports_the_same_facts(self, builder, monkeypatch):
        builder.build_one("v8")
        builder.bus.builder_state_path("v8").unlink()
        monkeypatch.setattr(builder, "free_gb", lambda: 5.0)
        builder.cfg.build.min_free_gb = 100
        builder.build_one("v8")
        state = builder.bus.read_builder_state("v8")
        assert state.frontier == K1(101) and state.publishing_paused_by_floor


class TestBurnsAreCountedAgainstTheTopic:
    """ "Consecutive" means with no successful publish between them, or three
    unrelated outages months apart stall a healthy engine."""

    def test_an_empty_topic_does_not_resurrect_old_burns(self, builder):
        for cid in (10, 20, 30):
            builder.store.record_build_failure("v8", cid, "infra_burned", "sync")
        # The bus root was recreated; start_from says where we are now.
        assert builder.bus.keys("v8") == K()
        assert builder.cfg.build.start_from == {"v8": K1(100)}
        assert builder.consecutive_burns("v8") == 0

    def test_burns_above_the_floor_still_count(self, builder):
        for cid in (101, 102, 103):
            builder.store.record_build_failure("v8", cid, "infra_burned", "sync")
        assert builder.consecutive_burns("v8") == 3

    def test_a_publish_becomes_the_floor(self, builder):
        for cid in (101, 102):
            builder.store.record_build_failure("v8", cid, "infra_burned", "sync")
        builder.history = [100, 101, 102, 103]
        builder.build_one("v8")  # publishes 103
        assert builder.consecutive_burns("v8") == 0

    def test_no_topic_and_no_start_point_counts_nothing(self, builder):
        builder.cfg.build.start_from = {}
        for cid in (10, 20, 30):
            builder.store.record_build_failure("v8", cid, "infra_burned", "sync")
        assert builder.consecutive_burns("v8") == 0


class TestPublicationCleanup:
    def test_contended_cleanup_preserves_publication_and_reconciles_retry(
        self, builder, monkeypatch
    ):
        import sqlite3

        builder.store.record_build_failure("v8", 101, "compile_failed", "compile")
        builder.store.request_build_retry("v8", 101)
        builder.store.conn.execute("PRAGMA busy_timeout=1")
        writer = sqlite3.connect(builder.store.db_path, timeout=0)
        publish = builder.bus.publish

        def publish_then_contend(*args):
            publish(*args)
            writer.execute("BEGIN IMMEDIATE")

        monkeypatch.setattr(builder.bus, "publish", publish_then_contend)
        try:
            result = builder.build_one("v8")
            assert result.published
            state = builder.bus.read_builder_state("v8")
            assert state.frontier == K1(101)
            assert state.in_flight is None
            assert "cleanup deferred" in state.last_error
            assert not builder.store.conn.in_transaction
        finally:
            writer.rollback()
            writer.close()
        monkeypatch.setattr(builder.bus, "publish", publish)
        assert builder.build_one("v8").key == K1(102)
        assert [h for h, _ in builder.built] == ["hash101", "hash102"]
        assert builder.store.get_build_state("v8", 101) is None
        assert builder.bus.read_builder_state("v8").last_error is None


class TestDerivedEngine:
    """safari: a jsc entry's blobs plus the installed app, no compile."""

    @pytest.fixture
    def derived(self, builder, tmp_path):
        import plistlib

        apps = tmp_path / "Applications"
        bundle = apps / "Safari Technology Preview.app" / "Contents"
        (bundle / "MacOS").mkdir(parents=True)
        (bundle / "MacOS" / "Safari Technology Preview").write_bytes(b"stp")
        with open(bundle / "Info.plist", "wb") as f:
            plistlib.dump(
                {
                    "CFBundleName": "Safari Technology Preview",
                    "CFBundleVersion": "22626.1.8.19.2",
                    "CFBundleShortVersionString": "27.0",
                },
                f,
            )
        builder.cfg.engines["safari"] = EngineConfig(
            name="safari",
            src_dir=apps,
            build_cmd="",
            binary_path="/Applications/Safari.app/Contents/MacOS/SafariForWebKitDevelopment",
            id_regex="",
            run_set=["Safari Technology Preview.app"],
            derives="v8",  # the fixture's inner engine; jsc in life
        )
        builder.cfg.build.start_from["safari"] = K1(100)
        # Two inner entries, built the ordinary way.
        builder.build_one("v8")
        builder.build_one("v8")
        return builder, bundle

    def test_publishes_the_inner_blobs_plus_its_own_without_compiling(self, derived):
        builder, _ = derived
        built_before = list(builder.built)
        result = builder.build_one("safari")
        assert result.published and result.key == CommitKey(1, 101)
        assert builder.built == built_before  # no build_at call
        entry = builder.bus.read_entry("safari", CommitKey(1, 101))
        inner = builder.bus.read_entry("v8", K1(101))
        assert entry.blobs[: len(inner.blobs)] == inner.blobs
        assert [b.path for b in entry.blobs[len(inner.blobs) :]] == [
            "Safari Technology Preview.app"
        ]
        assert entry.hash == inner.hash and entry.title == inner.title
        assert entry.embedder == {
            "hash": "22626.1.8.19.2",
            "commit_id": 1,
            "title": "Safari Technology Preview 22626.1.8.19.2 (27.0)",
        }
        assert entry.build_cfg_hash == build_cfg_hash(
            builder.cfg.engines["safari"], inner.build_cfg_hash
        )
        assert entry.build_cfg_hash != inner.build_cfg_hash
        assert any("packaging 1-101 from v8 101" in m for m in builder.logs)

    def test_without_a_from_entry_it_starts_at_the_first_eligible_inner_entry(
        self, derived
    ):
        """Its candidates are bounded by the bus, so there is no reason to
        demand a starting point the way a git-driven engine must."""
        builder, _ = derived
        del builder.cfg.build.start_from["safari"]
        assert builder.frontier("safari") == CommitKey(0, 0)
        first_inner = builder.bus.keys("v8")[0]
        result = builder.build_one("safari")
        assert result.published and result.key == CommitKey(1, first_inner.commit_id)
        assert builder.frontier("safari") == result.key

    def test_the_app_blob_is_archived_once_across_entries(self, derived):
        builder, _ = derived
        builder.build_one("safari")
        builder.build_one("safari")
        a = builder.bus.read_entry("safari", CommitKey(1, 101)).blobs[-1]
        b = builder.bus.read_entry("safari", CommitKey(1, 102)).blobs[-1]
        assert a.id == b.id
        assert (
            builder.bus.read_entry("safari", CommitKey(1, 102)).blobs[0]
            == (builder.bus.read_entry("v8", K1(102)).blobs[0])
        )

    def test_numbers_come_from_the_store_and_survive_a_fresh_builder(self, derived):
        import plistlib

        from slipstream.bus import Bus

        builder, bundle = derived
        builder.build_one("safari")
        assert builder.store.embedder_numbers("safari") == {"22626.1.8.19.2": 1}
        # The updater lands a new build.
        with open(bundle / "Info.plist", "wb") as f:
            plistlib.dump(
                {
                    "CFBundleName": "Safari Technology Preview",
                    "CFBundleVersion": "22627.1",
                },
                f,
            )
        result = builder.build_one("safari")
        assert result.key == CommitKey(2, 101)  # the app-only step
        # A builder with an empty database recovers the numbering from the topic.
        fresh = Builder(builder.cfg, Bus(builder.bus.root))
        fresh.store.conn.execute("DELETE FROM embedders")
        fresh.store.conn.commit()
        fresh.resolver("safari")
        assert fresh.store.embedder_numbers("safari") == {
            "22626.1.8.19.2": 1,
            "22627.1": 2,
        }
        fresh.store.close()

    def test_an_update_during_packaging_is_a_retry_not_an_entry(
        self, derived, monkeypatch
    ):
        import plistlib

        from slipstream import builder as builder_mod

        builder, bundle = derived
        real = builder_mod.store_run_set

        def swap_mid_archive(*a, **kw):
            blobs = real(*a, **kw)
            with open(bundle / "Info.plist", "wb") as f:
                plistlib.dump({"CFBundleVersion": "22627.1"}, f)
            return blobs

        monkeypatch.setattr(builder_mod, "store_run_set", swap_mid_archive)
        result = builder.build_one("safari")
        assert not result.published
        assert builder.bus.keys("safari") == []
        state = builder.bus.read_builder_state("safari")
        assert "while it was being packaged" in state.last_error

    def test_a_derived_engine_needs_the_inner_one_configured(self, derived):
        builder, _ = derived
        builder.cfg.engines["safari"] = replace(
            builder.cfg.engines["safari"], derives="jsc"
        )
        with pytest.raises(ValueError, match=r"no \[engines.jsc\]"):
            builder.resolver("safari")


class TestMigratedBus:
    @pytest.fixture
    def migrated(self, builder):
        from slipstream.bus_protocol import BusProtocol

        protocol = BusProtocol(builder.bus.root)
        protocol.migrate({"v8": protocol.bus_uuid()})
        builder.bus = Bus(builder.bus.root)
        return builder, protocol

    def test_snapshot_links_only_objects_packaging_can_use(self, migrated, monkeypatch):
        builder, protocol = migrated
        binary = builder.cfg.engines["v8"].src_dir / "out/d8"
        monkeypatch.setattr(
            "slipstream.builder.package",
            lambda src, rs, dest, **kw: dest.write_bytes(binary.read_bytes()),
        )
        from slipstream.builder import store_run_set

        seen = []

        def recording(bus, *args, **kwargs):
            seen.append({p.name for p in bus.blobs_dir.glob("*")})
            return store_run_set(bus, *args, **kwargs)

        monkeypatch.setattr("slipstream.builder.store_run_set", recording)
        for content in (b"one", b"two", b"one"):
            binary.write_bytes(content)
            assert builder.build_one("v8").published
        first, second, third = (
            builder.bus.read_entry("v8", k) for k in (101, 102, 103)
        )
        # The third build matches the first tree and bases on the second.
        assert third.blobs == first.blobs
        assert seen[-1] == {
            first.objects()[0].name,
            second.objects()[0].name,
        }
        binary.write_bytes(b"three")
        assert builder.build_one("v8").published
        # Neither the first tree nor anything older than the newest is linked.
        assert seen[-1] == {third.objects()[0].name}

    def test_builder_reinstalls_reuse_captured_before_prune(
        self, migrated, monkeypatch
    ):
        builder, protocol = migrated
        binary = builder.cfg.engines["v8"].src_dir / "out/d8"
        builder.build_one("v8")
        first = builder.bus.read_entry("v8", 101)
        binary.write_bytes(b"different tree")
        # Distinct fake archive bytes as well as distinct trees.
        monkeypatch.setattr(
            "slipstream.builder.package",
            lambda src, rs, dest, **kw: dest.write_bytes(binary.read_bytes()),
        )
        builder.build_one("v8")
        binary.write_bytes(b"binary")
        from slipstream.builder import store_run_set

        def store_during_gc(*args, **kwargs):
            protocol.prune(0)
            protocol.sweep_blobs()
            assert not builder.bus.object_path(first.objects()[0].name).exists()
            return store_run_set(*args, **kwargs)

        monkeypatch.setattr("slipstream.builder.store_run_set", store_during_gc)
        assert builder.build_one("v8").published
        third = builder.bus.read_entry("v8", 103)
        assert third.version == 4 and third.blobs == first.blobs
        assert third.publication_uuid != first.publication_uuid
        assert builder.bus.object_path(first.objects()[0].name).exists()
        assert not list((protocol.root / "staging").glob("*"))

    def test_real_delta_uses_byte_named_base(self, migrated, monkeypatch):
        builder, protocol = migrated
        monkeypatch.setattr("slipstream.builder.package", package)
        builder.cfg.build.delta = DeltaConfig(
            block_mb=1, max_ratio=0.5, min_mb=0, workers=1
        )
        binary = builder.cfg.engines["v8"].src_dir / "out/d8"
        binary.write_bytes(_payload(seed=1))
        assert builder.build_one("v8").published
        first = builder.bus.read_entry("v8", 101)
        binary.write_bytes(_payload(seed=1, edits=20))
        assert builder.build_one("v8").published
        second = builder.bus.read_entry("v8", 102)
        assert second.blobs[0].is_delta
        assert second.objects()[0].name == first.blobs[0].sha256 + ".tar.zst"
        group = builder.bus.read_builder_state("v8").delta_groups["out/d8"]
        assert group == {
            "base_sha256": first.blobs[0].sha256,
            "entries": 2,
            "bytes": first.blobs[0].bytes + second.blobs[0].delta.plan.patch_bytes,
        }
        from slipstream.consumer import _unpack_delta

        with protocol.capture("v8", 102) as capture:
            output = protocol.root / "test-unpack"
            output.mkdir()
            _unpack_delta(
                capture.paths[second.objects()[0].name],
                second.blobs[0].delta,
                lambda sha: capture.paths[sha + ".bsdiff"].read_bytes(),
                output,
            )
        assert (output / "out/d8").read_bytes() == binary.read_bytes()


def test_build_hooks_cover_packaging_under_machine_lock(builder, monkeypatch):
    from slipstream.hooks import Hooks

    events = []
    hooks = Hooks()

    def run(name, env=None):
        assert builder.lock.held
        events.append(name)

    monkeypatch.setattr(hooks, "run", run)
    # Install marker files to enable the lifecycle; execution is recorded above.
    directory = builder.cfg.out_dir / "hooks"
    directory.mkdir()
    for name in ("pre-build", "post-build"):
        (directory / name).touch()
    hooks.directory = directory
    builder.collector.hooks = hooks
    original = builder._package_and_publish

    def package(*args, **kwargs):
        assert builder.lock.held
        events.append("package")
        return original(*args, **kwargs)

    monkeypatch.setattr(builder, "_package_and_publish", package)
    assert builder.run_cycle(["v8"], lambda: False) == 4
    assert events == ["pre-build", "package", "post-build"] * 4
    assert not builder.lock.held


@pytest.fixture
def counted_builder(builder, monkeypatch):
    builder.scans = []

    def commits_after(engine, frontier, *, start_hash=None):
        builder.scans.append(frontier)
        for cid in builder.history:
            if cid > frontier:
                yield _commit(cid)

    monkeypatch.setattr(builder.collector, "commits_after", commits_after)
    return builder


def test_backlog_counts_jobs_and_reuses_snapshot(counted_builder):
    b = counted_builder
    b.history = [100, 101, 110, 150]
    b.build_one("v8")
    b.build_one("v8")
    starts = [line for line in b.logs if ": building " in line]
    assert len(starts) == 2
    assert "3 builds including this one (snapshot)" in starts[0]
    assert "2 builds including this one (snapshot)" in starts[1]
    assert b.scans == [101]


@pytest.mark.parametrize("kind, remaining", [("compile", 3), ("sync", 4)])
def test_backlog_obeys_terminal_failure_frontier(counted_builder, kind, remaining):
    b = counted_builder
    b.failures = [BuildStepError(kind, 1)]
    b.build_one("v8")
    b.build_one("v8")
    starts = [line for line in b.logs if ": building " in line]
    assert f"{remaining} builds including this one" in starts[-1]
    assert b.scans == [101]


def test_explicit_retry_is_not_counted_as_new_work(counted_builder):
    b = counted_builder
    b.failures = [BuildStepError("compile", 1)]
    b.build_one("v8")
    b.build_one("v8")
    assert b.store.request_build_retry("v8", K1(101))
    b.build_one("v8")
    start = [line for line in b.logs if ": building " in line][-1]
    assert "explicit retry" in start and "builds including" not in start
    assert b.built[-1][0] == "hash101"
    assert b.scans == [101]


def test_count_failure_does_not_prevent_selected_build(counted_builder, monkeypatch):
    b = counted_builder

    def broken(frontier, *, selected=None):
        yield K1(101)
        raise ValueError("later job cannot be resolved")

    monkeypatch.setattr(b.resolver("v8"), "pending_keys", broken)
    assert b.build_one("v8").published
    assert any(
        "backlog unavailable: later job cannot be resolved" in line for line in b.logs
    )
    start = [line for line in b.logs if ": building " in line]
    assert len(start) == 1 and "backlog unavailable" in start[0]
    assert b.built[0][0] == "hash101"
    assert b.collector._read_deadline is None


def test_count_budget_does_not_prevent_build(counted_builder, monkeypatch):
    monkeypatch.setattr("slipstream.builder.BACKLOG_BUDGET_SECS", 0)
    b = counted_builder
    assert b.build_one("v8").published
    assert any("backlog unavailable: backlog scan exceeded" in line for line in b.logs)


def test_fetch_refreshes_backlog(counted_builder):
    b = counted_builder
    assert b.run_cycle(["v8"], lambda: False) == 4
    b.history += [120, 130]
    assert b.run_cycle(["v8"], lambda: False) == 2
    starts = [line for line in b.logs if ": building " in line]
    assert "2 builds including this one" in starts[-2]
    assert "1 build including this one" in starts[-1]
    assert b.scans == [101, 120]


class TestCapPause:
    """Under gated retention the budget is a cap: at it, the builder waits."""

    def test_pauses_at_the_cap_and_resumes_below_it(self, builder, monkeypatch):
        full = {"value": True}
        monkeypatch.setattr(
            builder.policy, "over_cap", lambda bus: (full["value"], 600 * GB)
        )
        result = builder.build_one("v8")
        assert result.key is None and not result.published
        assert builder.built == []
        state = builder.bus.read_builder_state("v8")
        assert state.publishing_paused_by_cap and "cap" in state.last_error
        builder.build_one("v8")
        entering = [m for m in builder.logs if "waiting for a release gate" in m]
        assert len(entering) == 1, "logged on entering the state only"

        full["value"] = False
        assert builder.build_one("v8").published
        state = builder.bus.read_builder_state("v8")
        assert not state.publishing_paused_by_cap and state.last_error is None
        assert any("below the cap again" in m for m in builder.logs)

    def test_without_gates_there_is_no_cap(self, builder):
        assert builder.policy.over_cap(builder.bus) == (False, 0)
        assert builder.build_one("v8").published
