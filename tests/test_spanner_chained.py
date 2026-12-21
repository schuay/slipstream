# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

"""The chained Total of a suite whose tests change over time."""

from __future__ import annotations

import math

import pytest

from slipstream import spanner
from tests.test_spanner import T0, FakeDb, _csv

PREFIX = ("b", "walkman", "v8_walkman", "default", 0)


class ChainDb:
    """One walkman group: samples as pushed, aggregates as refresh wrote them."""

    def __init__(self):
        self.samples: dict[int, dict[str, float]] = {}
        self.dirty: set[int] = set()
        self.totals: dict[int, float] = {}
        self.queries: list[str] = []

    def measure(self, commit, **times):
        self.samples[commit] = times
        self.dirty.add(commit)

    def refresh(self, *commits):
        """Refresh with only ``commits`` dirty; all dirty ones by default."""
        held = self.dirty - set(commits) if commits else set()
        self.dirty -= held
        assert spanner.refresh(self, source="samples") is None
        assert not self.dirty
        self.dirty = held

    def query(self, sql, params=None):
        sql = " ".join(sql.split())
        self.queries.append(sql)
        if "finished_at IS NULL" in sql:
            return []
        if "FROM dirty_groups" in sql:
            return [(*PREFIX, c, T0) for c in self.dirty]
        if "FROM samples s" in sql:
            assert tuple(params[:5]) == PREFIX
            return [
                (c, test, "Time", T0, "h", None, v, v, v, 0.0, 3)
                for c in params[5]
                for test, v in self.samples.get(c, {}).items()
            ]
        assert sql.startswith("SELECT commit_number, mean FROM benchmarks_v2 WHERE")
        assert params[:4] == ["b", "walkman.slipstream", "v8_walkman_default", 0]
        if "NOT IN UNNEST" in sql:
            lo, hi, dirty = params[4:]
            return [
                (c, t) for c, t in self.totals.items() if lo < c < hi and c not in dirty
            ]
        if sql.endswith("commit_number < %s ORDER BY commit_number DESC LIMIT 1"):
            found = max((c for c in self.totals if c < params[4]), default=None)
        else:
            assert sql.endswith("commit_number > %s ORDER BY commit_number LIMIT 1")
            found = min((c for c in self.totals if c > params[4]), default=None)
        return [] if found is None else [(found, self.totals[found])]

    def write(self, groups):
        for table, _, rows in groups:
            if table != spanner.AGG_TABLE_V2:
                continue
            for r in rows:
                if r[2] == "Total":
                    assert r[:5] == (
                        "b",
                        "walkman.slipstream",
                        "Total",
                        "Time",
                        "v8_walkman_default",
                    )
                    self.totals[r[5]] = r[9]

    def execute(self, sql, params=None):
        assert sql.startswith("DELETE FROM dirty_groups")
        self.dirty.clear()


class TestChainedTotals:
    def test_first_commit_is_the_plain_geomean(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0)
        db.refresh()
        assert db.totals == {1: pytest.approx(6.0)}

    def test_unchanged_set_moves_with_the_geomean(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0)
        db.refresh()
        db.measure(2, a=8.0, b=9.0)
        db.refresh()
        assert db.totals[2] / db.totals[1] == pytest.approx(math.sqrt(2))

    def test_added_and_removed_tests_do_not_step(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0, gone=1000.0)
        db.refresh()
        # The shared tests did not move, so neither does Total, whatever the
        # removed and the added test weigh.
        db.measure(2, a=4.0, b=9.0, new=0.001)
        db.refresh()
        assert db.totals[2] == pytest.approx(db.totals[1])
        # Within the new set every test counts, the added one included.
        db.measure(3, a=4.0, b=9.0, new=0.008)
        db.refresh()
        assert db.totals[3] / db.totals[2] == pytest.approx(2.0)

    def test_set_change_steps_by_the_shared_tests_ratio(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0, gone=5.0)
        db.refresh()
        db.measure(2, a=8.0, b=18.0, new=7.0)
        db.refresh()
        assert db.totals[2] / db.totals[1] == pytest.approx(2.0)

    def test_one_refresh_over_the_series_equals_one_per_commit(self):
        series = {
            1: dict(a=4.0, b=9.0, c=2.0),
            2: dict(a=5.0, b=8.0, c=2.5),
            3: dict(a=5.0, b=8.0, d=30.0),
            4: dict(a=6.0, d=28.0, e=1.0),
        }
        stepwise, at_once = ChainDb(), ChainDb()
        for commit, times in series.items():
            stepwise.measure(commit, **times)
            stepwise.refresh()
            at_once.measure(commit, **times)
        at_once.refresh()
        assert at_once.totals == pytest.approx(stepwise.totals)
        assert set(at_once.totals) == {1, 2, 3, 4}

    def test_arrival_order_does_not_matter_within_a_set(self):
        forward, backward = ChainDb(), ChainDb()
        series = {1: dict(a=4.0, b=9.0), 2: dict(a=5.0, b=8.0), 3: dict(a=6.0, b=7.0)}
        for commit in (1, 2, 3):
            forward.measure(commit, **series[commit])
            forward.refresh()
        # The first commit seen sets the level; an earlier one links forward.
        for commit in (1, 3, 2):
            backward.measure(commit, **series[commit])
            backward.refresh()
        assert backward.totals == pytest.approx(forward.totals)

    def test_earlier_commit_links_to_the_next_one(self):
        db = ChainDb()
        db.measure(5, a=4.0, b=9.0)
        db.refresh()
        db.measure(3, a=2.0, b=9.0)
        db.refresh()
        assert db.totals[5] == pytest.approx(6.0)
        assert db.totals[3] / db.totals[5] == pytest.approx(math.sqrt(0.5))

    def test_remeasured_commit_keeps_the_level(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0, gone=100.0)
        db.measure(2, a=4.0, b=9.0, new=50.0)
        db.refresh()
        level = db.totals[2]
        # Alone it would restart at divisor 1; it links to its neighbour.
        db.measure(1, a=8.0, b=9.0, gone=100.0)
        db.refresh()
        assert db.totals[2] == level
        assert db.totals[1] / level == pytest.approx(math.sqrt(2))

    def test_same_set_neighbour_wins_over_the_nearer_side(self):
        db = ChainDb()
        db.measure(1, a=2.0, b=9.0, gone=100.0)
        db.measure(2, a=4.0, b=9.0, gone=100.0)
        db.measure(3, a=4.0, b=9.0, new=50.0)
        db.refresh()
        level = db.totals[3]
        # Measured again under the new set, 2 is level with 3 rather than
        # linked afresh to 1, which would put a step between 2 and 3.
        db.measure(2, a=4.0, b=9.0, new=50.0)
        db.refresh()
        assert db.totals[2] == pytest.approx(level)
        assert db.totals[3] == level

    def test_dirty_commits_around_a_clean_one(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0)
        db.measure(5, a=4.0, b=9.0, c=77.0)
        db.refresh()
        level = db.totals[5]
        db.measure(3, a=8.0, b=9.0)
        db.measure(7, a=4.0, b=18.0, c=77.0)
        db.refresh()
        assert db.totals[3] / db.totals[1] == pytest.approx(math.sqrt(2))
        # 7 links to 5, the clean commit inside the dirty span.
        assert db.totals[7] / level == pytest.approx(2 ** (1 / 3))

    def test_no_shared_test_restarts_at_the_plain_geomean(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0)
        db.measure(2, a=8.0, b=18.0, c=3.0)
        db.measure(3, x=2.0, y=8.0)
        db.refresh()
        assert db.totals[3] == pytest.approx(4.0)

    def test_nonpositive_times_are_left_out(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0, zero=0.0)
        db.refresh()
        assert db.totals == {1: pytest.approx(6.0)}

    def test_reads_per_refresh(self):
        db = ChainDb()
        db.measure(1, a=4.0, b=9.0)
        db.refresh()
        db.measure(2, a=4.0, b=9.0)
        db.queries.clear()
        db.refresh()
        # The dirty commit's samples, the Totals on either side of it, and
        # the samples of the one there is.
        assert [q.split(" FROM ")[1].split()[0] for q in db.queries[2:]] == [
            "samples",
            "benchmarks_v2",
            "benchmarks_v2",
            "samples",
        ]

    def test_reads_benchmarks_when_it_is_the_only_table_written(self):
        db = FakeDb([[(*PREFIX, 2, T0)], [], [], []])
        assert spanner.refresh(db, source="samples", into="benchmarks") is None
        totals = [q for q in db.of("query") if "test = 'Total'" in q[1]]
        assert totals and all(" FROM benchmarks WHERE" in q[1] for q in totals)
        assert all("embedder_number" not in q[1] for q in totals)

    def test_other_suites_get_no_chained_total(self):
        row = (1, "x", "Time", T0, "h", None, 2.0, 2.0, 2.0, 0.0, 1)
        db = FakeDb([[("b", "sp3", "chrome", "default", 0, 1, T0)], [row]])
        assert spanner.refresh(db, source="samples") is None
        assert [r[2] for r in db.of("upsert", "benchmarks_v2")[0][3]] == ["x"]


class TestReplaceOnPush:
    def _db(self):
        db = FakeDb()
        db.delete_prefixes = lambda table, prefixes: db.calls.append(
            ("delete", table, prefixes)
        )
        return db

    def test_a_push_replaces_a_chained_group(self):
        db = self._db()
        tape = {"engine": "v8_walkman", "suite": "walkman", "metric": "Total-Time"}
        records = spanner.records_from_csv(
            _csv(
                {**tape, "flags": "v8_walkman_default", "benchmark": "a"},
                {**tape, "flags": "v8_walkman_default", "benchmark": "b"},
                {**tape, "flags": "v8_walkman_default", "commit_id": "101"},
                {},
            )
        )
        spanner.stage_records(db, records, "bot")
        delete = db.of("delete")
        assert delete == [
            (
                "delete",
                "samples",
                [
                    ("bot", "walkman", "v8_walkman", "default", 0, 100),
                    ("bot", "walkman", "v8_walkman", "default", 0, 101),
                ],
            )
        ]
        assert db.calls.index(delete[0]) < db.calls.index(db.of("write")[0])

    def test_other_suites_only_add(self):
        db = self._db()
        spanner.stage_records(db, spanner.records_from_csv(_csv({})), "bot")
        assert db.of("delete") == [] and db.of("write")

    def test_previous_design_alone_deletes_nothing(self):
        db = self._db()
        records = spanner.records_from_csv(
            _csv({"engine": "v8_walkman", "suite": "walkman"})
        )
        spanner.stage_records(db, records, "bot", write="legacy")
        assert db.of("delete") == []
