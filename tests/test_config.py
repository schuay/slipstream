# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest

from slipstream.config import PushTarget, load_config
from slipstream.models import CommitKey


def _write(tmp_path, push_section):
    p = tmp_path / "config.toml"
    p.write_text(f'out_dir = "{tmp_path}"\n{push_section}')
    return p


class TestPushConfig:
    def test_absent(self, tmp_path):
        assert load_config(_write(tmp_path, "")).push is None

    def test_targets_required(self, tmp_path):
        with pytest.raises(ValueError, match="push.targets"):
            load_config(_write(tmp_path, '[push]\nbot_name = "m2"\n'))

    def test_explicit_targets(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m2"\n'
                '[[push.targets]]\nspool_dir = "~/outbox"\n'
                '[[push.targets]]\nspanner = "p/i/d"\n',
            )
        )
        assert cfg.push.targets == [
            PushTarget(spool_dir=Path.home() / "outbox"),
            PushTarget(spanner="p/i/d"),
        ]

    @pytest.mark.parametrize(
        "target", ['command = "skiz-push --bot {bot}"', 'ssh_host = "m1"']
    )
    def test_command_targets_are_rejected(self, tmp_path, target):
        """The old path out was a shell command piping the CSV to skiz."""
        with pytest.raises(ValueError, match="command targets are gone"):
            load_config(
                _write(
                    tmp_path, f'[push]\nbot_name = "m2"\n[[push.targets]]\n{target}\n'
                )
            )

    def test_spool_target(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m2"\n[[push.targets]]\nspool_dir = "~/outbox"\n',
            )
        )
        (t,) = cfg.push.targets
        assert t.spanner is None
        assert t.spool_dir == Path.home() / "outbox"

    def test_spool_retention_default_and_override(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m2"\n'
                '[[push.targets]]\nspool_dir = "~/a"\n'
                '[[push.targets]]\nspool_dir = "~/b"\nretain_days = 30\n',
            )
        )
        assert [t.retain_days for t in cfg.push.targets] == [90, 30]

    @pytest.mark.parametrize(
        "target",
        [
            'spool_dir = "y"\nspanner = "p/i/d"',
            "",
            'spanner = "p/i/d"\nretain_days = 30',
            'spool_dir = "y"\nretain_days = 0',
            'spool_dir = "y"\nretain_days = "week"',
            'spool_dir = "y"\nretain_days = true',
        ],
    )
    def test_invalid_target(self, tmp_path, target):
        with pytest.raises(ValueError, match="push.targets"):
            load_config(
                _write(
                    tmp_path, f'[push]\nbot_name = "m2"\n[[push.targets]]\n{target}\n'
                )
            )


class TestRelayConfig:
    def test_none(self, tmp_path):
        assert load_config(_write(tmp_path, "")).relays == []

    def test_source_with_default_cursor_dir(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[[relay]]\nssh_host = "box2"\nspool_dir = "~/outbox"\nbot_name = "b2"\n',
            )
        )
        (r,) = cfg.relays
        assert (r.ssh_host, r.spool_dir, r.bot_name) == ("box2", "~/outbox", "b2")
        assert r.cursor_dir == tmp_path / "relay"

    def test_explicit_cursor_dir(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[[relay]]\nssh_host = "box2"\nspool_dir = "~/o"\nbot_name = "b2"\n'
                'cursor_dir = "~/cursors"\n',
            )
        )
        assert cfg.relays[0].cursor_dir == Path.home() / "cursors"

    def test_duplicate_cursor_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="must not share"):
            load_config(
                _write(
                    tmp_path,
                    '[[relay]]\nssh_host = "one"\nspool_dir = "~/a"\nbot_name = "b"\n'
                    '[[relay]]\nssh_host = "two"\nspool_dir = "~/b"\nbot_name = "b"\n',
                )
            )

    def test_equivalent_cursor_paths_are_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="must not share"):
            load_config(
                _write(
                    tmp_path,
                    '[[relay]]\nssh_host = "one"\nspool_dir = "~/a"\nbot_name = "b"\n'
                    'cursor_dir = "one/../shared"\n'
                    '[[relay]]\nssh_host = "two"\nspool_dir = "~/b"\nbot_name = "b"\n'
                    'cursor_dir = "shared"\n',
                )
            )

    def test_spanner_target(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m"\n[[push.targets]]\nspanner = "p/i/d"\nrefresh = false\n',
            )
        )
        (t,) = cfg.push.targets
        assert (t.spanner, t.refresh, t.spool_dir) == ("p/i/d", False, None)
        # The transition defaults: write both designs, aggregate from the
        # current one; the previous table keeps every row for a rollback.
        assert (t.write, t.aggregate_from) == ("both", "samples")

    @pytest.mark.parametrize(
        "write, aggregate_from",
        [
            ("legacy", "legacy"),
            ("both", "legacy"),
            ("both", "samples"),
            ("samples", "samples"),
        ],
    )
    def test_staging_modes(self, tmp_path, write, aggregate_from):
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m"\n[[push.targets]]\nspanner = "p/i/d"\n'
                f'write = "{write}"\naggregate_from = "{aggregate_from}"\n',
            )
        )
        (t,) = cfg.push.targets
        assert (t.write, t.aggregate_from) == (write, aggregate_from)

    @pytest.mark.parametrize(
        "lines, message",
        [
            ('write = "legacy"\naggregate_from = "samples"', "does not write"),
            ('write = "samples"\naggregate_from = "legacy"', "does not write"),
            ('write = "all"', "write must be one of"),
            ('aggregate_from = "both"', "aggregate_from must be one of"),
        ],
    )
    def test_incompatible_or_unknown_modes_are_rejected(self, tmp_path, lines, message):
        with pytest.raises(ValueError, match=message):
            load_config(
                _write(
                    tmp_path,
                    f'[push]\nbot_name = "m"\n[[push.targets]]\nspanner = "p/i/d"\n{lines}\n',
                )
            )

    @pytest.mark.parametrize("key", ["write", "aggregate_from"])
    def test_modes_only_for_spanner(self, tmp_path, key):
        with pytest.raises(ValueError, match=f"{key} applies to spanner"):
            load_config(
                _write(
                    tmp_path,
                    f'[push]\nbot_name = "m"\n[[push.targets]]\nspool_dir = "o"\n{key} = "legacy"\n',
                )
            )

    def test_bad_spanner_spec_rejected_at_load(self, tmp_path):
        with pytest.raises(ValueError, match="project/instance/database"):
            load_config(
                _write(
                    tmp_path,
                    '[push]\nbot_name = "m"\n[[push.targets]]\nspanner = "p/i"\n',
                )
            )

    def test_refresh_only_for_spanner(self, tmp_path):
        with pytest.raises(ValueError, match="refresh"):
            load_config(
                _write(
                    tmp_path,
                    '[push]\nbot_name = "m"\n[[push.targets]]\n'
                    'spool_dir = "y"\nrefresh = false\n',
                )
            )


class TestHostConfig:
    def test_defaults_to_warn(self, tmp_path):
        assert load_config(_write(tmp_path, "")).host.preflight == "warn"

    @pytest.mark.parametrize("mode", ["warn", "abort", "off"])
    def test_accepted_modes(self, tmp_path, mode):
        cfg = load_config(_write(tmp_path, f'[host]\npreflight = "{mode}"\n'))
        assert cfg.host.preflight == mode

    def test_unknown_mode_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="host"):
            load_config(_write(tmp_path, '[host]\npreflight = "yes"\n'))


class TestBotName:
    def test_absent_is_none(self, tmp_path):
        assert load_config(_write(tmp_path, "")).bot_name is None

    def test_top_level(self, tmp_path):
        p = tmp_path / "config.toml"
        p.write_text(f'out_dir = "{tmp_path}"\nbot_name = "box2-m4"\n')
        assert load_config(p).bot_name == "box2-m4"

    def test_inherited_from_push(self, tmp_path):
        """Configs written before the bus name the machine only in [push]."""
        cfg = load_config(
            _write(
                tmp_path,
                '[push]\nbot_name = "m2"\n[[push.targets]]\nspool_dir = "~/o"\n',
            )
        )
        assert cfg.bot_name == "m2"

    def test_push_name_must_match(self, tmp_path):
        p = tmp_path / "config.toml"
        p.write_text(
            f'out_dir = "{tmp_path}"\nbot_name = "box1"\n'
            '[push]\nbot_name = "box2"\n[[push.targets]]\nspool_dir = "~/o"\n'
        )
        with pytest.raises(ValueError, match="must match"):
            load_config(p)

    def test_empty_rejected(self, tmp_path):
        p = tmp_path / "config.toml"
        p.write_text(f'out_dir = "{tmp_path}"\nbot_name = "  "\n')
        with pytest.raises(ValueError, match="non-empty"):
            load_config(p)

    def test_collides_with_a_relay_source(self, tmp_path):
        """Two boxes under one bot are averaged together in Spanner, silently."""
        p = tmp_path / "config.toml"
        p.write_text(
            f'out_dir = "{tmp_path}"\nbot_name = "box2"\n'
            '[[relay]]\nssh_host = "h"\nspool_dir = "/s"\nbot_name = "box2"\n'
        )
        with pytest.raises(ValueError, match="relay"):
            load_config(p)

    def test_require_bot_name(self, tmp_path):
        cfg = load_config(_write(tmp_path, ""))
        with pytest.raises(ValueError, match="bot_name"):
            cfg.require_bot_name()


class TestEngineWithoutCheckout:
    def test_a_table_alone_configures_the_engine(self, tmp_path):
        """A box that only benches bus artifacts has no checkout."""
        cfg = load_config(_write(tmp_path, "[engines.v8]\n"))
        assert cfg.engines["v8"].src_dir is None

    def test_no_table_means_not_configured(self, tmp_path):
        assert load_config(_write(tmp_path, "")).engines == {}

    def test_require_src_dir_names_the_engine(self, tmp_path):
        cfg = load_config(_write(tmp_path, "[engines.v8]\n"))
        with pytest.raises(ValueError, match="v8 has no checkout"):
            cfg.engines["v8"].require_src_dir()

    def test_build_inputs_are_overridable(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[engines.v8]\nsrc_dir = "/v8"\nsync_cmd = "mine"\n'
                'gn_args = "is_debug = true"\n',
            )
        )
        assert cfg.engines["v8"].sync_cmd == "mine"
        assert cfg.engines["v8"].gn_args == "is_debug = true"


class TestRunSet:
    def test_defaults_to_the_bundled_set(self, tmp_path):
        cfg = load_config(_write(tmp_path, '[engines.v8]\nsrc_dir = "/v8"\n'))
        assert cfg.engines["v8"].run_set == [
            "out/release-lto/d8",
            "out/release-lto/icudtl.dat",
            "out/release-lto/snapshot_blob.bin",
        ]

    def test_an_explicitly_empty_set_raises_when_used(self, tmp_path):
        cfg = load_config(
            _write(tmp_path, '[engines.v8]\nsrc_dir = "/v8"\nrun_set = []\n')
        )
        with pytest.raises(ValueError, match="no run_set"):
            cfg.engines["v8"].require_run_set()

    def test_configured(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[engines.v8]\nsrc_dir = "/v8"\n'
                'run_set = ["out/release-lto/d8", "out/release-lto/icudtl.dat"]\n',
            )
        )
        assert cfg.engines["v8"].require_run_set() == [
            "out/release-lto/d8",
            "out/release-lto/icudtl.dat",
        ]

    @pytest.mark.parametrize("entry", ["/abs/path", "../escape", "out/../../x", " "])
    def test_entries_may_not_escape_src_dir(self, tmp_path, entry):
        with pytest.raises(ValueError, match="run_set"):
            load_config(
                _write(
                    tmp_path, f'[engines.v8]\nsrc_dir = "/v8"\nrun_set = ["{entry}"]\n'
                )
            )

    def test_must_be_a_list_of_strings(self, tmp_path):
        with pytest.raises(ValueError, match="run_set"):
            load_config(
                _write(tmp_path, '[engines.v8]\nsrc_dir = "/v8"\nrun_set = 3\n')
            )


class TestBusConfig:
    def test_absent(self, tmp_path):
        assert load_config(_write(tmp_path, "")).bus is None

    def test_root_required(self, tmp_path):
        with pytest.raises(ValueError, match="bus.*root"):
            load_config(_write(tmp_path, "[bus]\n"))

    def test_local_and_remote_sources(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                "[engines.v8]\n[engines.jsc]\n"
                '[bus]\nroot = "~/bus"\n'
                '[[bus.sources]]\nname = "local"\nroot = "~/bus"\nengines = ["v8"]\n'
                '[[bus.sources]]\nname = "box2"\nssh_host = "box2"\n'
                'root = "~/slipstream/bus"\nengines = ["jsc"]\nbwlimit = "20000"\n',
            )
        )
        local, remote = cfg.bus.sources
        assert local.is_local and local.local_root == Path.home() / "bus"
        assert not remote.is_local and remote.bwlimit == "20000"
        assert cfg.bus.source_for("jsc") is remote
        with pytest.raises(ValueError, match="box2"):
            remote.local_root

    def test_an_engine_with_no_source_is_git_driven(self, tmp_path):
        cfg = load_config(_write(tmp_path, '[engines.v8]\n[bus]\nroot = "~/bus"\n'))
        assert cfg.bus.source_for("v8") is None

    def test_a_source_without_engines_takes_everything(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                '[engines.v8]\n[bus]\nroot = "~/bus"\n'
                '[[bus.sources]]\nname = "local"\nroot = "~/bus"\n',
            )
        )
        assert cfg.bus.source_for("v8").name == "local"

    def test_two_sources_may_not_claim_one_engine(self, tmp_path):
        with pytest.raises(ValueError, match="claimed by both"):
            load_config(
                _write(
                    tmp_path,
                    '[engines.v8]\n[bus]\nroot = "~/bus"\n'
                    '[[bus.sources]]\nname = "a"\nroot = "~/a"\nengines = ["v8"]\n'
                    '[[bus.sources]]\nname = "b"\nroot = "~/b"\nengines = ["v8"]\n',
                )
            )

    def test_a_catch_all_may_not_share_with_another_source(self, tmp_path):
        with pytest.raises(ValueError, match="only one source may omit engines"):
            load_config(
                _write(
                    tmp_path,
                    '[engines.v8]\n[engines.jsc]\n[bus]\nroot = "~/bus"\n'
                    '[[bus.sources]]\nname = "a"\nroot = "~/a"\nengines = ["v8"]\n'
                    '[[bus.sources]]\nname = "b"\nroot = "~/b"\n',
                )
            )

    def test_duplicate_source_names_are_rejected(self, tmp_path):
        """The name is the cursor path component, so two would share a cursor."""
        with pytest.raises(ValueError, match="used twice"):
            load_config(
                _write(
                    tmp_path,
                    '[engines.v8]\n[engines.jsc]\n[bus]\nroot = "~/bus"\n'
                    '[[bus.sources]]\nname = "a"\nroot = "~/a"\nengines = ["v8"]\n'
                    '[[bus.sources]]\nname = "a"\nroot = "~/b"\nengines = ["jsc"]\n',
                )
            )

    def test_an_unknown_engine_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="no \\[engines.v8\\] table"):
            load_config(
                _write(
                    tmp_path,
                    '[bus]\nroot = "~/bus"\n'
                    '[[bus.sources]]\nname = "a"\nroot = "~/a"\nengines = ["v8"]\n',
                )
            )


class TestBuildAndBenchConfig:
    def test_defaults(self, tmp_path):
        cfg = load_config(_write(tmp_path, ""))
        assert cfg.build.engines == [] and cfg.build.retain_gb == 400.0
        assert cfg.build.max_infra_attempts == 5
        assert cfg.bench.run_roots == 2

    def test_values(self, tmp_path):
        cfg = load_config(
            _write(
                tmp_path,
                "[engines.v8]\n"
                '[build]\nengines = ["v8"]\nretain_gb = 250\nmin_free_gb = 80\n'
                "max_infra_attempts = 2\nmax_consecutive_burns = 4\n"
                "from = { v8 = 109680 }\n"
                "[bench]\nmin_free_gb = 50\nrun_roots = 3\n",
            )
        )
        assert cfg.build.engines == ["v8"] and cfg.build.retain_gb == 250
        assert cfg.build.start_from == {"v8": CommitKey(0, 109680)}
        assert cfg.build.max_consecutive_burns == 4
        assert (cfg.bench.min_free_gb, cfg.bench.run_roots) == (50, 3)

    def test_unknown_engine_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="no \\[engines.v8\\] table"):
            load_config(_write(tmp_path, '[build]\nengines = ["v8"]\n'))

    @pytest.mark.parametrize(
        "section,line",
        [
            ("[build]", "retain_gb = 0"),
            ("[build]", 'min_free_gb = "lots"'),
            ("[build]", "max_infra_attempts = true"),
            ("[bench]", "run_roots = -1"),
        ],
    )
    def test_non_positive_values_rejected(self, tmp_path, section, line):
        with pytest.raises(ValueError, match="positive"):
            load_config(_write(tmp_path, f"{section}\n{line}\n"))

    def test_batch_defaults_to_draining(self, tmp_path):
        assert load_config(_write(tmp_path, "")).build.batch == 0

    def test_batch_value(self, tmp_path):
        assert load_config(_write(tmp_path, "[build]\nbatch = 3\n")).build.batch == 3

    @pytest.mark.parametrize("line", ["batch = -1", "batch = true", "batch = 1.5"])
    def test_batch_must_be_a_whole_number(self, tmp_path, line):
        with pytest.raises(ValueError, match="whole number"):
            load_config(_write(tmp_path, f"[build]\n{line}\n"))

    def test_delta_defaults(self, tmp_path):
        delta = load_config(_write(tmp_path, "")).build.delta
        assert delta.enabled
        assert (delta.block_mb, delta.max_ratio, delta.min_mb, delta.workers) == (
            8,
            0.5,
            4.0,
            0,
        )
        assert delta.block_bytes == 8 << 20 and delta.min_bytes == 4 << 20

    def test_delta_values(self, tmp_path):
        delta = load_config(
            _write(
                tmp_path,
                "[build]\ndelta_block_mb = 4\ndelta_max_ratio = 0.3\n"
                "delta_min_mb = 0\ndelta_workers = 6\n",
            )
        ).build.delta
        assert (delta.block_mb, delta.max_ratio, delta.min_mb, delta.workers) == (
            4,
            0.3,
            0.0,
            6,
        )

    def test_a_zero_ratio_turns_deltas_off(self, tmp_path):
        delta = load_config(_write(tmp_path, "[build]\ndelta_max_ratio = 0\n"))
        assert not delta.build.delta.enabled

    @pytest.mark.parametrize(
        "line,match",
        [
            ("delta_max_ratio = 1.5", "at most 1"),
            ("delta_max_ratio = -0.1", "zero or a positive"),
            ("delta_max_ratio = true", "zero or a positive"),
            ("delta_min_mb = -1", "zero or a positive"),
            ("delta_block_mb = 0", "positive"),
            ("delta_block_mb = 1.5", "whole number"),
            ("delta_workers = 2.5", "whole number"),
            ("delta_workers = -1", "zero or a positive"),
        ],
    )
    def test_delta_values_are_checked(self, tmp_path, line, match):
        with pytest.raises(ValueError, match=match):
            load_config(_write(tmp_path, f"[build]\n{line}\n"))


class TestSpeedometerConfig:
    def _cfg(self, tmp_path, runs='[[run]]\nengine = "chrome"\nsuite = "sp3"\n'):
        return _write(
            tmp_path,
            "[engines.v8]\n[engines.chrome]\n"
            f'[benchmarks.sp3]\ndir = "{tmp_path}"\n'
            f'[benchmarks.js3]\ndir = "{tmp_path}"\n'
            f"{runs}",
        )

    def test_the_bundled_defaults_describe_a_browser_only_suite(self, tmp_path):
        sp3 = load_config(self._cfg(tmp_path)).benchmarks["sp3"]
        assert sp3.cli is None and not sp3.has_shell
        assert sp3.page == "index.html"
        assert sp3.query == "startAutomatically=true"
        assert sp3.inject == "sp3-report.mjs"
        assert sp3.report_format == "speedometer"
        assert sp3.report_metrics == {}
        assert sp3.timeout_seconds == 600
        assert len(sp3.names) == 21 and sp3.names[-1] == "Overall"
        assert "TodoMVC-React-Complex-DOM" in sp3.names
        assert b"didFinishLastIteration" in sp3.inject_bytes()

    def test_jetstream_keeps_its_shell_and_its_report_protocol(self, tmp_path):
        js3 = load_config(self._cfg(tmp_path)).benchmarks["js3"]
        assert js3.has_shell and js3.cli == "cli.js"
        assert (js3.page, js3.query) == ("index.html", "report=true")
        assert js3.inject is None and js3.report_format == "jetstream"
        assert js3.inject_bytes() == b""

    def test_a_shell_engine_cannot_run_it(self, tmp_path):
        with pytest.raises(ValueError, match="has no shell mode"):
            load_config(self._cfg(tmp_path, '[[run]]\nengine = "v8"\nsuite = "sp3"\n'))

    def test_a_browser_engine_can(self, tmp_path):
        cfg = load_config(
            self._cfg(tmp_path, '[[run]]\nengine = "chrome"\nsuite = "sp3"\n')
        )
        assert [(r.engine, r.suite) for r in cfg.runs] == [("chrome", "sp3")]

    def test_an_unknown_report_format_is_rejected(self, tmp_path):
        from slipstream.config import BenchmarkConfig

        with pytest.raises(ValueError, match="report_format"):
            BenchmarkConfig(
                name="x", dir=tmp_path, names=[], timeout="1s", report_format="csv"
            )

    def test_an_inject_must_be_bundled(self, tmp_path):
        from slipstream.config import BenchmarkConfig

        with pytest.raises(ValueError, match="inject"):
            BenchmarkConfig(
                name="x", dir=tmp_path, names=[], timeout="1s", inject="nope.mjs"
            )


def _bench_box(tmp_path, run_section):
    """A config that measures: engines and suites both configured."""
    p = tmp_path / "config.toml"
    p.write_text(
        f'out_dir = "{tmp_path}"\n'
        "[engines.v8]\n[engines.jsc]\n"
        f'[benchmarks.js3]\ndir = "{tmp_path}"\n'
        f"{run_section}"
    )
    return p


class TestRunMatrix:
    def test_entries_become_run_specs(self, tmp_path):
        cfg = load_config(
            _bench_box(
                tmp_path,
                '[[run]]\nengine = "v8"\nsuite = "js3"\n'
                '[[run]]\nengine = "v8"\nsuite = "js3"\n'
                'variant = "per_line_item"\nrun_mode = "per_benchmark"\n',
            )
        )
        assert [(r.engine, r.suite, r.variant, r.run_mode) for r in cfg.runs] == [
            ("v8", "js3", "default", ""),
            ("v8", "js3", "per_line_item", "per_benchmark"),
        ]

    def test_a_single_flag_names_the_variant(self, tmp_path):
        cfg = load_config(
            _bench_box(
                tmp_path,
                '[[run]]\nengine = "v8"\nsuite = "js3"\nflags = ["--turbolev-future"]\n',
            )
        )
        (run,) = cfg.runs
        assert run.variant == "turbolev_future"
        assert run.flags == ("--turbolev-future",)

    def test_several_flags_need_a_name(self, tmp_path):
        with pytest.raises(ValueError, match="name the variant"):
            load_config(
                _bench_box(
                    tmp_path,
                    '[[run]]\nengine = "v8"\nsuite = "js3"\nflags = ["--a", "--b"]\n',
                )
            )

    def test_a_variant_is_restricted_to_what_a_filename_takes(self, tmp_path):
        """It also keys the store and the perf database's variant column."""
        with pytest.raises(ValueError, match="variant"):
            load_config(
                _bench_box(
                    tmp_path,
                    '[[run]]\nengine = "v8"\nsuite = "js3"\nvariant = "../etc"\n',
                )
            )

    def test_an_unconfigured_engine_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="not configured"):
            load_config(_bench_box(tmp_path, '[[run]]\nengine = "v9"\nsuite = "js3"\n'))

    def test_an_unconfigured_suite_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="not configured"):
            load_config(_bench_box(tmp_path, '[[run]]\nengine = "v8"\nsuite = "js2"\n'))

    def test_a_duplicate_would_overwrite_its_own_scores(self, tmp_path):
        with pytest.raises(ValueError, match="already defined"):
            load_config(
                _bench_box(
                    tmp_path,
                    '[[run]]\nengine = "v8"\nsuite = "js3"\n'
                    '[[run]]\nengine = "v8"\nsuite = "js3"\n',
                )
            )

    def test_an_unknown_key_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="unknown keys"):
            load_config(
                _bench_box(
                    tmp_path, '[[run]]\nengine = "v8"\nsuite = "js3"\nflag = "-x"\n'
                )
            )

    def test_a_bad_run_mode_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="run_mode"):
            load_config(
                _bench_box(
                    tmp_path,
                    '[[run]]\nengine = "v8"\nsuite = "js3"\nrun_mode = "each"\n',
                )
            )

    def test_runs_is_per_entry_and_defaults_to_three(self, tmp_path):
        """The suites' noise differs, so the count is the entry's, not the
        machine's or the command line's."""
        cfg = load_config(
            _bench_box(
                tmp_path,
                '[[run]]\nengine = "v8"\nsuite = "js3"\n'
                '[[run]]\nengine = "v8"\nsuite = "js3"\nvariant = "five"\nruns = 5\n',
            )
        )
        assert [(r.variant, r.runs) for r in cfg.runs] == [("default", 3), ("five", 5)]

    @pytest.mark.parametrize("value", ["0", "-1", "2.5", '"3"', "true"])
    def test_runs_must_be_a_positive_integer(self, tmp_path, value):
        with pytest.raises(ValueError, match="runs must be a positive integer"):
            load_config(
                _bench_box(
                    tmp_path,
                    f'[[run]]\nengine = "v8"\nsuite = "js3"\nruns = {value}\n',
                )
            )

    def test_a_box_set_up_to_measure_must_say_what(self, tmp_path):
        with pytest.raises(ValueError, match="nothing to measure"):
            load_config(_bench_box(tmp_path, ""))

    def test_a_box_that_only_relays_needs_no_matrix(self, tmp_path):
        assert load_config(_write(tmp_path, "")).runs == []

    def test_an_engine_with_no_entries_is_refused_at_the_bench(self, tmp_path):
        """Otherwise the session measures nothing and marks the commit failed."""
        cfg = load_config(
            _bench_box(tmp_path, '[[run]]\nengine = "v8"\nsuite = "js3"\n')
        )
        assert [r.engine for r in cfg.require_runs("v8")] == ["v8"]
        with pytest.raises(ValueError, match="would measure nothing"):
            cfg.require_runs("jsc")


class TestStrictKeys:
    """A key slipstream does not read is a config error, not a comment."""

    def test_a_top_level_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['outdir'\]"):
            load_config(_write(tmp_path, 'outdir = "~/x"\n'))

    def test_an_engine_slipstream_does_not_know(self, tmp_path):
        with pytest.raises(ValueError, match="not an engine"):
            load_config(_write(tmp_path, '[engines.spidermonkey]\nsrc_dir = "~/sm"\n'))

    def test_a_suite_slipstream_does_not_know(self, tmp_path):
        with pytest.raises(ValueError, match="not a suite"):
            load_config(_write(tmp_path, '[benchmarks.octane]\ndir = "~/octane"\n'))

    def test_an_engine_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['srcdir'\]"):
            load_config(_write(tmp_path, '[engines.v8]\nsrcdir = "~/v8"\n'))

    def test_a_bundled_engine_key_is_not_the_users_to_set(self, tmp_path):
        """It would be read from the bundled file anyway, so setting it here
        silently does nothing."""
        with pytest.raises(ValueError, match="bundled config"):
            load_config(_write(tmp_path, "[engines.v8]\nid_regex = '#([0-9]+)'\n"))

    def test_an_embedding_is_not_the_users_to_set_either(self, tmp_path):
        for key in ("embeds", "pin", "roll_file", "roll_regex"):
            with pytest.raises(ValueError, match="bundled config"):
                load_config(_write(tmp_path, f'[engines.chrome]\n{key} = "x"\n'))

    def test_a_benchmark_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['directory'\]"):
            load_config(_write(tmp_path, '[benchmarks.js3]\ndirectory = "~/js3"\n'))

    def test_a_push_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['botname'\]"):
            load_config(_write(tmp_path, '[push]\nbotname = "m2"\n'))

    def test_a_push_target_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['spanner_db'\]"):
            load_config(
                _write(
                    tmp_path,
                    '[push]\nbot_name = "m2"\n[[push.targets]]\nspanner_db = "p/i/d"\n',
                )
            )

    def test_a_retired_target_key_keeps_its_own_message(self, tmp_path):
        """The generic rejection would bury the upgrade instruction."""
        with pytest.raises(ValueError, match="command targets are gone"):
            load_config(
                _write(
                    tmp_path,
                    '[push]\nbot_name = "m2"\n[[push.targets]]\ncommand = "scp"\n',
                )
            )

    def test_a_relay_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['host'\]"):
            load_config(
                _write(
                    tmp_path,
                    '[[relay]]\nssh_host = "h"\nspool_dir = "/s"\n'
                    'bot_name = "b"\nhost = "x"\n',
                )
            )

    def test_a_bus_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['rooot'\]"):
            load_config(_write(tmp_path, '[bus]\nroot = "/b"\nrooot = "/b"\n'))

    def test_a_bus_source_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['bw_limit'\]"):
            load_config(
                _write(
                    tmp_path,
                    f'[bus]\nroot = "{tmp_path}"\n'
                    '[[bus.sources]]\nname = "s"\nroot = "/b"\nbw_limit = "20"\n',
                )
            )

    def test_a_build_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['retain'\]"):
            load_config(_write(tmp_path, "[build]\nretain = 400\n"))

    def test_a_bench_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['run_root'\]"):
            load_config(_write(tmp_path, "[bench]\nrun_root = 2\n"))

    def test_a_host_key_typo(self, tmp_path):
        with pytest.raises(ValueError, match=r"unknown keys \['pre_flight'\]"):
            load_config(_write(tmp_path, '[host]\npre_flight = "off"\n'))

    def test_the_shipped_example_still_loads(self, tmp_path):
        """Every key it demonstrates has to survive the strict pass."""
        from importlib.resources import files as pkg_files

        p = tmp_path / "config.toml"
        p.write_text((pkg_files("slipstream.data") / "config.toml.example").read_text())
        assert len(load_config(p).runs) == 5


@pytest.mark.parametrize(
    "settings",
    [
        {"max_units": True},
        {"max_units": 1.5},
        {"max_units": 0},
        {"poll_seconds": float("inf")},
        {"local": "false"},
        {"max_bytes": 100, "max_payload_bytes": 10},
        {"retry_seconds": 10, "max_retry_seconds": 5},
    ],
)
def test_delivery_limits_are_validated(settings):
    from slipstream.config import DeliveryConfig

    with pytest.raises(ValueError, match=r"\[delivery\]"):
        DeliveryConfig(**settings)


@pytest.mark.parametrize("key", ["unknown", "quantum"])
def test_delivery_unknown_keys_rejected_and_remote_only_no_db_created(tmp_path, key):
    from slipstream.delivery import configured_coordinator

    path = tmp_path / "cfg.toml"
    path.write_text(
        f'out_dir = "{tmp_path}"\n[push]\nbot_name = "bot"\n'
        f'[[push.targets]]\nspool_dir = "{tmp_path}/spool"\n'
        "[delivery]\nlocal = false\nmax_units = 3\n"
    )
    cfg = load_config(path)
    c, store = configured_coordinator(cfg, log=lambda msg: None)
    assert c.settings.max_units == 3
    assert store is None and not cfg.metadata_dir.exists()
    path.write_text(path.read_text().replace("max_units = 3", f"{key} = 3"))
    with pytest.raises(ValueError, match="unknown keys"):
        load_config(path)


def test_delivery_identity_collisions_are_rejected(tmp_path):
    from slipstream.config import (
        PushConfig,
        PushTarget,
        RelaySource,
        validate_delivery_identities,
    )

    push = PushConfig(
        "bot", [PushTarget(spanner="/p/i/d/"), PushTarget(spanner="p/i/d")]
    )
    with pytest.raises(ValueError, match="duplicate push target"):
        validate_delivery_identities(push, [])
    sources = [RelaySource("box", "/spool", bot, tmp_path / bot) for bot in ("a", "b")]
    with pytest.raises(ValueError, match="duplicate relay"):
        validate_delivery_identities(None, sources)
    push = PushConfig("bot", [PushTarget(spool_dir=tmp_path / "spool")])
    with pytest.raises(ValueError, match="routes back"):
        validate_delivery_identities(
            push, [RelaySource("localhost", str(tmp_path / "spool"), "other", tmp_path)]
        )


class TestEmbeddedEngine:
    def test_chrome_is_built_around_v8(self, tmp_path):
        import re

        cfg = load_config(_write(tmp_path, '[engines.chrome]\nsrc_dir = "~/cr/src"\n'))
        chrome = cfg.engines["chrome"]
        assert chrome.embeds == "v8" and chrome.pin == "src/v8"
        assert chrome.roll_file == "DEPS"
        sha = "c32b6c79527ce535c28dd68d0a38096229675e9d"
        line = f"  'v8_revision': '{sha}',"  # as chromium's DEPS spells it
        assert re.search(chrome.roll_regex, line).group(1) == sha

    def test_an_own_checkout_engine_embeds_nothing(self, tmp_path):
        cfg = load_config(_write(tmp_path, '[engines.v8]\nsrc_dir = "~/v8"\n'))
        v8 = cfg.engines["v8"]
        assert v8.embeds is None and v8.pin is None and v8.roll_regex is None

    def test_a_bench_only_box_needs_no_inner_engine(self, tmp_path):
        """Whether v8 is configured is the builder's question: a box that
        only runs chrome artifacts from the bus has no use for a V8 tree."""
        cfg = load_config(_write(tmp_path, '[engines.chrome]\nsrc_dir = "~/cr/src"\n'))
        assert set(cfg.engines) == {"chrome"}


class TestBuildDir:
    def test_defaults_to_the_binarys_directory(self, tmp_path):
        cfg = load_config(_write(tmp_path, '[engines.v8]\nsrc_dir = "~/v8"\n'))
        assert cfg.engines["v8"].build_dir == "out/release-lto"

    def test_a_bundled_binary_can_sit_deeper_than_its_build_dir(self, tmp_path):
        """Chromium's binary is inside an app bundle; gn gen must still
        target the out directory, not Contents/MacOS."""
        cfg = load_config(_write(tmp_path, '[engines.chrome]\nsrc_dir = "~/cr/src"\n'))
        chrome = cfg.engines["chrome"]
        assert chrome.build_dir == "out/release-lto"
        assert chrome.binary_path.startswith(chrome.build_dir + "/")
        assert f"-C {chrome.build_dir} " in chrome.build_cmd


@pytest.mark.parametrize(
    "invalid",
    [
        "duplicate",
        "self",
        "two_local",
        "two_remote",
        "owner",
        "wrong_root",
        "legacy_source",
    ],
)
def test_transfer_route_validation(tmp_path, invalid):
    import copy
    from slipstream.config import _parse_bus

    source_id = "00000000-0000-0000-0000-000000000001"
    destination_id = "00000000-0000-0000-0000-000000000002"
    route = {
        "name": "m3-to-m6",
        "engines": ["v8"],
        "source_uuid": source_id,
        "destination_uuid": destination_id,
        "source": {"root": str(tmp_path)},
        "destination": {"root": "/remote", "ssh_host": "m6"},
    }
    data = {"root": str(tmp_path), "owners": {"v8": source_id}, "routes": [route]}
    if invalid == "duplicate":
        data["routes"].append(copy.deepcopy(route))
    elif invalid == "self":
        route["destination_uuid"] = source_id
    elif invalid == "two_local":
        del route["destination"]["ssh_host"]
    elif invalid == "two_remote":
        route["source"]["ssh_host"] = "m3"
    elif invalid == "owner":
        data["owners"]["v8"] = destination_id
    elif invalid == "wrong_root":
        route["source"]["root"] = "/another"
    else:
        data["sources"] = [{"name": "legacy", "root": "/remote", "ssh_host": "m6"}]
    with pytest.raises(ValueError):
        _parse_bus(data, {"v8": object()})


class TestArchiveConfig:
    OWNER = "00000000-0000-0000-0000-000000000001"

    def _parse(self, tmp_path, archive):
        from slipstream.config import _parse_bus

        data = {
            "root": str(tmp_path),
            "owners": {"v8": self.OWNER},
            "archive": archive,
        }
        return _parse_bus(data, {"v8": object(), "jsc": object()}).archive

    def test_absent(self, tmp_path):
        from slipstream.config import _parse_bus

        assert _parse_bus({"root": str(tmp_path)}, {}).archive is None

    def test_parses(self, tmp_path):
        archive = self._parse(
            tmp_path,
            {
                "target": "archive-host:/srv/slipstream",
                "engines": ["v8"],
                "every_hours": 168,
                "at": "03:00",
                "bwlimit": "50m",
                "remote_rsync_path": "/opt/bin/rsync",
                "mac": "00:11:22:33:44:55",
                "wake_wait": 60,
            },
        )
        assert (archive.mac, archive.wake_wait) == ("00:11:22:33:44:55", 60)
        assert archive.host == "archive-host"
        assert archive.remote_rsync_path == "/opt/bin/rsync"
        assert archive.target == "archive-host:/srv/slipstream"
        assert archive.engines == ["v8"]
        assert (archive.every_hours, archive.at, archive.bwlimit) == (
            168,
            "03:00",
            "50m",
        )
        assert archive.at_minutes == 180

    def test_defaults(self, tmp_path):
        archive = self._parse(tmp_path, {"target": "/a", "engines": ["v8"]})
        assert (archive.every_hours, archive.at, archive.bwlimit) == (24, None, None)
        assert archive.remote_rsync_path is None
        assert (archive.mac, archive.wake_wait, archive.host) == (None, 300, None)

    @pytest.mark.parametrize(
        "change, match",
        [
            ({"extra": 1}, "extra"),
            ({"target": ""}, "target"),
            ({"engines": []}, "engines"),
            ({"engines": ["v8", "v8"]}, "engines"),
            ({"engines": ["d8"]}, "no \\[engines.d8\\]"),
            ({"engines": ["jsc"]}, "owners"),
            ({"every_hours": 0}, "every_hours"),
            ({"every_hours": True}, "every_hours"),
            ({"at": "3:00"}, "HH:MM"),
            ({"at": "24:00"}, "HH:MM"),
            ({"at": "03:00", "every_hours": 12}, "whole number of days"),
            ({"bwlimit": 50}, "bwlimit"),
            ({"remote_rsync_path": ""}, "remote_rsync_path"),
            ({"remote_rsync_path": 1}, "remote_rsync_path"),
            ({"target": "nas:/a", "mac": "00:11:22:33:44"}, "MAC address"),
            ({"target": "nas:/a", "mac": 1}, "MAC address"),
            ({"mac": "00:11:22:33:44:55"}, "remote target"),
            ({"target": "./a:b", "mac": "00:11:22:33:44:55"}, "remote target"),
            (
                {"target": "nas:/a", "mac": "00:11:22:33:44:55", "wake_wait": 0},
                "wake_wait",
            ),
        ],
    )
    def test_validation(self, tmp_path, change, match):
        with pytest.raises(ValueError, match=match):
            self._parse(tmp_path, {"target": "/a", "engines": ["v8"], **change})
