# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import platform as _platform
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from importlib.resources import files as pkg_files

from .host import PREFLIGHT_MODES
from .models import CommitKey
from .wol import MAC


def parse_spanner_spec(spec: str) -> tuple[str, str, str]:
    """Split "project/instance/database"."""
    parts = spec.strip("/").split("/")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"spanner target must be project/instance/database: {spec!r}")
    return parts[0], parts[1], parts[2]


# The perf database's staging side is in transition between two designs
# (see spanner.py). A target says which to write and which refresh reads.
WRITE_MODES = ("legacy", "both", "samples")
AGGREGATE_SOURCES = ("legacy", "samples")
# The aggregate side likewise: benchmarks keys on the commit alone,
# benchmarks_v2 on (embedder, commit). Refresh writes one or both.
AGGREGATE_TARGETS = ("benchmarks", "both", "benchmarks_v2")


def check_modes(write: str, aggregate_from: str, aggregate_into: str = "both") -> None:
    """Reject a write/aggregate pair that reads a design nothing writes.

    Aggregating from a table that is no longer written would stage every
    push into one place and look for it in another; the push would appear
    to succeed and the frontends would never see it.
    """
    if write not in WRITE_MODES:
        raise ValueError(f"write must be one of {WRITE_MODES}, not {write!r}")
    if aggregate_from not in AGGREGATE_SOURCES:
        raise ValueError(
            f"aggregate_from must be one of {AGGREGATE_SOURCES}, not {aggregate_from!r}"
        )
    if aggregate_into not in AGGREGATE_TARGETS:
        raise ValueError(
            f"aggregate_into must be one of {AGGREGATE_TARGETS}, not {aggregate_into!r}"
        )
    if write != "both" and write != aggregate_from:
        raise ValueError(
            f"aggregate_from = {aggregate_from!r} reads tables that"
            f" write = {write!r} does not write"
        )


@dataclass
class PushTarget:
    """Where an export CSV goes. Exactly one of spool_dir, spanner.

    spool_dir: the CSV is appended to a sequenced log there, for a machine
    with access to the real target to collect with ``slipstream deliver``.
    ``retain_days`` bounds how long entries are kept.
    spanner: "project/instance/database" of the perf database. ``refresh``
    aggregates once per delivery cycle, including idle cycles. ``write``
    names the staging design(s) a push writes and ``aggregate_from`` the one
    refresh reads; the defaults write both and read the current design, so
    the previous one keeps every row for a rollback (see spanner.py).
    ``aggregate_into`` names the aggregate table(s) refresh writes; the
    default writes both until the frontends read benchmarks_v2.
    """

    spool_dir: Path | None = None
    retain_days: int = 90
    spanner: str | None = None
    refresh: bool = True
    write: str = "both"
    aggregate_from: str = "samples"
    aggregate_into: str = "both"


@dataclass
class PushConfig:
    bot_name: str  # identifies this machine in the perf database
    targets: list[PushTarget]


UPTIME_SERVICES = ("bench", "build", "transfer", "deliver", "archive")


@dataclass
class UptimeConfig:
    """An Uptime Kuma push URL per daemon; a daemon without one pushes nothing."""

    heartbeat_seconds: float = 600.0
    bench: str | None = None
    build: str | None = None
    transfer: str | None = None
    deliver: str | None = None
    archive: str | None = None

    def __post_init__(self):
        import math
        from urllib.parse import urlsplit

        value = self.heartbeat_seconds
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError("[uptime] heartbeat_seconds must be positive and finite")
        for name in UPTIME_SERVICES:
            url = getattr(self, name)
            if url is not None and (
                not isinstance(url, str)
                or urlsplit(url).scheme not in ("http", "https")
            ):
                raise ValueError(f"[uptime] {name} must be an http(s) URL")


@dataclass
class DeliveryConfig:
    local: bool = True
    remote: bool = True
    poll_seconds: float = 600.0
    max_units: int = 16
    max_rows: int = 100_000
    max_bytes: int = 8 * 1024 * 1024
    max_payload_bytes: int = 64 * 1024 * 1024
    cycle_seconds: float = 120.0
    lock_seconds: float = 30.0
    io_seconds: float = 30.0
    shutdown_seconds: float = 15.0
    retry_seconds: float = 5.0
    max_retry_seconds: float = 300.0

    def __post_init__(self):
        import math

        for name, value in vars(self).items():
            if name in ("local", "remote"):
                if not isinstance(value, bool):
                    raise ValueError(f"[delivery] {name} must be boolean")
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"[delivery] {name} must be positive and finite")
            elif name in (
                "max_units",
                "max_rows",
                "max_bytes",
                "max_payload_bytes",
            ) and not isinstance(value, int):
                raise ValueError(f"[delivery] {name} must be an integer")
        if self.max_bytes > self.max_payload_bytes:
            raise ValueError("[delivery] max_bytes exceeds max_payload_bytes")
        if self.retry_seconds > self.max_retry_seconds:
            raise ValueError("[delivery] retry_seconds exceeds max_retry_seconds")


@dataclass
class HostConfig:
    """How `bench` reacts to the macOS host power state after pre-bench.

    ``preflight``: "warn" reports and continues, "abort" refuses to start when a
    blocking check fails, "off" skips the check. Inert off macOS.
    """

    preflight: str = "warn"


@dataclass
class RelaySource:
    """A remote spool log this machine drains into its own push targets."""

    ssh_host: str
    spool_dir: str  # path on ssh_host, as the remote shell expands it
    bot_name: str  # bot the spooled scores belong to
    cursor_dir: Path  # holds <bot_name>.cursor, the last seq delivered


# How an engine's binary is driven on the bench; see EngineConfig.runtime.
RUNTIMES = ("shell", "chromium", "safari", "walkman")


@dataclass
class EngineConfig:
    """An engine this machine knows about.

    ``src_dir`` is optional: a machine that only benches artifacts from the bus
    has no checkout, and an engine is configured by the presence of its table.
    Everything that needs a checkout goes through ``require_src_dir``, because
    subprocess treats cwd=None as the launch directory, so a missing one would
    otherwise run git in whatever repo the daemon was started in.

    ``run_set`` lists what has to be packaged for the binary to run elsewhere,
    relative to src_dir. It is a shared input to both boxes' numbers, so it is
    hashed into the artifact's build_cfg_hash along with the build args.

    An engine built inside another's tree (chrome around v8) names the inner
    one in ``embeds``; its series is then the inner engine's commits as the
    outer tree's ``roll_file`` took them in, found with ``roll_regex``, and
    each build pins the inner engine at ``pin`` under the outer checkout.

    ``runtime`` is how the binary is driven on the bench: a shell is given
    the suite's cli script as argv and prints scores; a browser is pointed
    at a served page and reports them back. It is a fact about the engine,
    bundled with it, and picks the runner.

    An engine that ``derives`` from another (safari from jsc) has no source
    and no compile: each of its entries is an entry of the inner engine plus
    this engine's own ``run_set``. Safari acquires OS-specific STP packages
    independently of ``src_dir``. Its series is ``(B, w)`` with ``w`` the
    inner engine's key and ``B`` a number assigned per public STP release.
    ``binary_path`` may then be absolute: the
    process that hosts the run is provided by the machine, not the artifact.
    """

    name: str
    src_dir: Path | None
    build_cmd: str
    binary_path: str  # relative to src_dir / the run root, or absolute
    id_regex: str
    path_filter: str = ""
    sync_cmd: str | None = None
    # Search directories for DYLD_*_PATH, relative to the run root, in order.
    dyld_lib_path: list[str] = field(default_factory=list)
    pre_build_patches: list[str] = field(default_factory=list)
    gn_args: str | None = None  # GN args for build dir setup
    # Brings the build dir back to a clean state, for a compile retry. Engines
    # with gn_args use `gn clean` instead.
    clean_cmd: str | None = None
    run_set: list[str] = field(default_factory=list)
    embeds: str | None = None  # the inner engine's name
    pin: str | None = None  # gclient dep path of the inner engine, e.g. src/v8
    roll_file: str = "DEPS"  # relative to src_dir
    roll_regex: str | None = None  # group(1) is the inner commit hash
    # Where gn_args go, relative to src_dir. d8 and jsc sit directly in it;
    # a browser's binary is several directories down inside its bundle.
    build_dir: str | None = None
    runtime: str = "shell"
    derives: str | None = None  # the inner engine whose entries this wraps
    # A commit merged onto every commit before it is built, for an engine
    # whose sources have not landed: a Gerrit patchset ref or a full hash,
    # fetched from origin when the checkout lacks it. Neither can move, so
    # the name in build_cfg_hash identifies what was built.
    patch_ref: str | None = None

    def __post_init__(self):
        if self.build_dir is None:
            self.build_dir = str(Path(self.binary_path).parent)
        if self.runtime not in RUNTIMES:
            raise ValueError(
                f"engine {self.name}: runtime must be one of {list(RUNTIMES)}: "
                f"{self.runtime!r}"
            )
        if isinstance(self.dyld_lib_path, str):
            self.dyld_lib_path = [self.dyld_lib_path]
        if self.derives and self.embeds:
            raise ValueError(f"engine {self.name}: derives and embeds are exclusive")

    def dyld_search_path(self, run_root: Path) -> str | None:
        """``DYLD_*_PATH`` for a run root, or None if the engine sets none."""
        if not self.dyld_lib_path:
            return None
        return ":".join(str(Path(run_root) / d) for d in self.dyld_lib_path)

    def resolve_binary(self, run_root: Path) -> Path:
        """The executable for a run: in the root, or the host's if absolute."""
        return Path(run_root) / self.binary_path

    def require_src_dir(self) -> Path:
        if self.src_dir is None:
            raise ValueError(f"engine {self.name} has no checkout on this machine")
        return self.src_dir

    def require_run_set(self) -> list[str]:
        if not self.run_set:
            raise ValueError(
                f"engine {self.name} has no run_set, so its build cannot be "
                f"packaged; list what the binary needs at runtime under "
                f"[engines.{self.name}] run_set"
            )
        return self.run_set


@dataclass
class BusSource:
    """A bus root this machine consumes build entries from.

    ``name`` is the cursor directory component, so the local source is named
    too. ``root`` is a path as the holding machine's shell expands it.
    ``engines`` restricts the source to a subset; empty means all of them.
    """

    name: str
    root: str
    ssh_host: str | None = None
    engines: list[str] = field(default_factory=list)
    bwlimit: str | None = None  # rsync --bwlimit, KB/s

    @property
    def is_local(self) -> bool:
        return self.ssh_host is None

    @property
    def local_root(self) -> Path:
        if not self.is_local:
            raise ValueError(f"bus source {self.name} is on {self.ssh_host}")
        return Path(self.root).expanduser()


@dataclass
class TransferRoute:
    name: str
    engines: list[str]
    source: BusSource
    destination: BusSource
    source_uuid: str
    destination_uuid: str


@dataclass
class ArchiveConfig:
    """Where ``slipstream archive`` keeps every build, and how often it runs.

    ``target`` is an rsync destination (``host:/path`` or a local path).
    With ``mac`` the target host is sent Wake-on-LAN before each transfer and
    given ``wake_wait`` seconds to accept ssh connections and an rsync dry run.
    Without ``at`` a run starts ``every_hours`` after the last successful
    one started; with it, at ``at`` local time on the day that interval
    ends, so a late run does not push every later one back.
    """

    target: str
    engines: list[str]
    every_hours: float = 24
    at: str | None = None  # "HH:MM", local time
    bwlimit: str | None = None  # rsync --bwlimit
    remote_rsync_path: str | None = None  # rsync --rsync-path on the target
    mac: str | None = None  # Wake-on-LAN address of the target host
    wake_wait: float = 300

    @property
    def host(self) -> str | None:
        """The ssh host of a remote target (as rsync reads it), else None."""
        head, colon, _ = self.target.partition(":")
        return head if colon and "/" not in head else None

    @property
    def at_minutes(self) -> int | None:
        if self.at is None:
            return None
        hours, minutes = self.at.split(":")
        return int(hours) * 60 + int(minutes)


@dataclass
class BusConfig:
    root: Path
    sources: list[BusSource] = field(default_factory=list)
    owners: dict[str, str] = field(default_factory=dict)
    routes: list[TransferRoute] = field(default_factory=list)
    transfer_handshake: float = 30
    transfer_inactivity: float = 120
    transfer_deadline: float = 3600
    archive: ArchiveConfig | None = None
    # Gates an entry must pass before retention frees it (D018). Empty: the
    # [build] retain_gb byte budget evicts the oldest builds, as before.
    release_after: list[str] = field(default_factory=list)

    def source_for(self, engine: str) -> BusSource | None:
        """The source an engine is benched from, or None if it is git-driven."""
        for src in self.sources:
            if not src.engines or engine in src.engines:
                return src
        return None


@dataclass
class DeltaConfig:
    """How the builder stores a run set entry against the previous one.

    A delta is accepted when its patches come to at most ``max_ratio`` of
    the full archive; past that the archive is stored whole and becomes the
    base for what follows. ``max_ratio`` 0 turns deltas off. Archives under
    ``min_mb`` are stored whole: the saving is not worth a plan.
    """

    block_mb: int = 8
    max_ratio: float = 0.5
    min_mb: float = 4.0
    workers: int = 0  # 0: one per core, capped

    @property
    def enabled(self) -> bool:
        return self.max_ratio > 0

    @property
    def block_bytes(self) -> int:
        return self.block_mb << 20

    @property
    def min_bytes(self) -> int:
        return int(self.min_mb * (1 << 20))


@dataclass
class BuildConfig:
    """What ``slipstream build`` publishes, and how much of it is kept."""

    engines: list[str] = field(default_factory=list)
    retain_gb: float = 400.0  # global artifact cap, oldest builds dropped first
    min_free_gb: float = 100.0
    max_infra_attempts: int = 5
    max_consecutive_burns: int = 3
    # Jobs built per hold of the machine before a waiting bencher gets a turn.
    # 0 holds it until the known work is built: a roll's commits share a warm
    # build cache, and a bench-only peer box is waiting on the bus for them.
    safari_os_majors: list[int] = field(default_factory=lambda: [26, 27])
    batch: int = 0
    # Exclusive lower bounds for automatic builds, including with older local
    # history. Published entries and terminal failures can advance them further.
    start_from: dict[str, CommitKey] = field(default_factory=dict)
    delta: DeltaConfig = field(default_factory=DeltaConfig)


@dataclass
class BenchProcessConfig:
    """Limits on the bencher, per role rather than per source."""

    timezone: str | None = None
    allowed_windows: list[str] | None = None
    min_free_gb: float = 100.0
    run_roots: int = 2  # unpacked roots kept per engine
    # Consecutive commits that produced no scores at all before the consumer
    # stops. A run set missing a runtime dependency fails every commit, and a
    # cycle drains, so without this one pass marks the whole topic failed.
    max_consecutive_failures: int = 3


@dataclass
class BenchmarkConfig:
    """A suite: where it is, and how each kind of engine drives it.

    Shell: ``cli`` is the script a d8 or jsc is given, and ``score_regex`` /
    ``suite_score_regex`` read its stdout. A suite without ``cli`` has no
    shell mode (Speedometer), and ``load_config`` refuses to pair it with a
    shell engine.

    Browser: the suite directory is served over loopback and the browser is
    pointed at ``page`` with ``query``; the page POSTs its results to
    ``/report``, and ``report_format`` names the parser. A suite whose page
    cannot report on its own names an ``inject`` script, bundled with
    slipstream, that the server appends to ``page``.

    Tapes: a suite with a ``tape_suffix`` is a set of Walkman tapes,
    ``<dir>/<name><tape_suffix>`` for each of ``names``, and runs only on a
    walkman engine, which in turn runs nothing else.

    A browser run of JetStream reports JSON with a ``Score`` per benchmark
    and named sub-scores; the shell prints ``Total-Score`` and
    ``<name>-Score``. That rule is applied by the parser; ``report_metrics``
    lists only the sub-scores a suite prints under a different name, so the
    browser and shell series of one suite share metric names.
    """

    name: str
    dir: Path
    names: list[str]
    cli: str | None = None
    score_regex: str | None = None
    timeout: str = "10m"
    run_mode: str = "suite"
    suite_score_regex: str | None = None
    report_metrics: dict[str, str] = field(default_factory=dict)
    page: str = "index.html"
    query: str = "report=true"
    inject: str | None = None
    report_format: str = "jetstream"
    tape_suffix: str | None = None

    def __post_init__(self):
        if self.report_format not in REPORT_FORMATS:
            raise ValueError(
                f"suite {self.name}: report_format must be one of "
                f"{list(REPORT_FORMATS)}: {self.report_format!r}"
            )
        if self.inject is not None and not (_DATA / self.inject).is_file():
            raise ValueError(
                f"suite {self.name}: inject names {self.inject!r}, which is not "
                f"bundled with slipstream"
            )

    @property
    def has_shell(self) -> bool:
        return self.cli is not None

    @property
    def has_tapes(self) -> bool:
        return self.tape_suffix is not None

    def tape_path(self, name: str) -> Path:
        return self.dir / f"{name}{self.tape_suffix}"

    @property
    def timeout_seconds(self) -> float:
        return parse_duration(self.timeout)

    def inject_bytes(self) -> bytes:
        """The injected script as shipped; empty when the suite has none."""
        if self.inject is None:
            return b""
        return (_DATA / self.inject).read_bytes()


# The parsers a browser report can go to; see runners/report.py.
REPORT_FORMATS = ("jetstream", "speedometer")


_DURATION_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([smh]?)\s*$")


def parse_duration(text: str) -> float:
    """``timeout``'s spelling, which is coreutils ``timeout``'s: a number
    with an optional s/m/h suffix, seconds when bare."""
    m = _DURATION_RE.match(text)
    if not m:
        raise ValueError(f"not a duration: {text!r}")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600}[m.group(2)]


# A variant name keys the flags column in the store, the variant column in the
# perf database, and the stdout file of every run, so it is restricted to what
# is safe in all three.
_VARIANT_RE = re.compile(r"^[A-Za-z0-9_]+$")

# Every section is closed: a key slipstream does not read is a config error,
# not a comment. The engine and benchmark lists are what the user config may
# set, which is narrower than what the bundled defaults hold.
_TOP_LEVEL_KEYS = (
    "out_dir",
    "results_dir",
    "bot_name",
    "engines",
    "benchmarks",
    "run",
    "push",
    "host",
    "relay",
    "bus",
    "build",
    "bench",
    "delivery",
    "uptime",
)
_ENGINE_KEYS = ("src_dir", "build_cmd", "sync_cmd", "gn_args", "run_set", "patch_ref")
_BENCHMARK_KEYS = ("dir",)
_RUN_KEYS = ("engine", "suite", "flags", "variant", "run_mode", "runs")
RUN_MODES = ("suite", "per_benchmark")
# Measurements per commit for a [[run]] entry that does not say.
DEFAULT_RUNS = 3


@dataclass(frozen=True)
class RunSpec:
    """One measurement this machine takes of every commit.

    The matrix is listed rather than derived: an engine's interesting flags are
    a choice about what to watch, not a property of the engine, and a flag
    worth running on one suite is often not worth its hour on another.

    ``run_mode`` overrides the suite default; "" means take it. "per_benchmark"
    invokes the harness once per line item, which prints no overall score, so
    the collector synthesizes one.

    ``runs`` is how many times each commit is measured with this entry. It is
    per entry rather than per machine because the suites' noise differs: a
    count that settles one suite is wasted hours on another.
    """

    engine: str
    suite: str
    flags: tuple[str, ...] = ()
    variant: str = "default"
    run_mode: str = ""
    runs: int = DEFAULT_RUNS

    @property
    def label(self) -> str:
        """How the entry is spelled in provenance and in the bus state's
        ``run_configs``, which `bus status` compares across boxes. The count
        is part of it: two boxes measuring the same series a different number
        of times differ in noise, which is the kind of difference that
        comparison exists to surface."""
        return f"{self.suite}/{self.variant}@{self.runs}"


@dataclass
class Config:
    out_dir: Path
    results_dir: str
    engines: dict[str, EngineConfig]
    benchmarks: dict[str, BenchmarkConfig]
    # Empty only in tests that never bench; load_config refuses a config
    # without a matrix rather than quietly measuring nothing.
    runs: list[RunSpec] = field(default_factory=list)
    # Names this machine wherever its data is compared with another's. Optional
    # at load, because a box benching before it can push has no [push] section
    # to take it from, and an error at use.
    bot_name: str | None = None
    push: PushConfig | None = None
    relays: list[RelaySource] = field(default_factory=list)
    host: HostConfig = field(default_factory=HostConfig)
    bus: BusConfig | None = None
    build: BuildConfig = field(default_factory=BuildConfig)
    bench: BenchProcessConfig = field(default_factory=BenchProcessConfig)
    # CPU architecture of this host, e.g. "arm64". Keys scores and processing
    # state in the store; it is a host property, not a user setting.
    delivery: DeliveryConfig = field(default_factory=DeliveryConfig)
    uptime: UptimeConfig = field(default_factory=UptimeConfig)
    platform: str = field(default_factory=_platform.machine)
    # Origin for local executable hooks; not a TOML setting.
    config_path: Path | None = None

    def require_runs(self, engine: str) -> list[RunSpec]:
        """This engine's matrix, refusing an engine that has none.

        Checked where a bench session starts rather than at load, because an
        engine can legitimately be configured only to build it. Without this
        the session measures nothing and marks every commit failed, which
        reads as a broken engine rather than a missing config line.
        """
        runs = [r for r in self.runs if r.engine == engine]
        if not runs:
            raise ValueError(
                f"no [[run]] entry names engine {engine!r}, so benching it "
                f"would measure nothing"
            )
        return runs

    def release_gates(self, engine: str) -> list[str]:
        """The declared release gates that apply to ``engine`` on this bus.

        ``bench`` when a [[run]] names the engine and a [[bus.sources]] entry
        claims it; ``transfer`` when an outbound route from this bus carries
        it; ``archive`` when [bus.archive] lists it. An engine none of them
        applies to is dead as soon as it is published, newest entry aside.
        """
        bus = self.bus
        if bus is None:
            return []
        gates = []
        for gate in bus.release_after:
            if gate == "bench":
                applies = bus.source_for(engine) is not None and any(
                    r.engine == engine for r in self.runs
                )
            elif gate == "transfer":
                applies = any(
                    route.source.is_local and engine in route.engines
                    for route in bus.routes
                )
            else:
                applies = bus.archive is not None and engine in bus.archive.engines
            if applies:
                gates.append(gate)
        return gates

    def require_bot_name(self) -> str:
        if not self.bot_name:
            raise ValueError(
                "this machine has no bot_name; add a top-level "
                'bot_name = "..." to the config'
            )
        return self.bot_name

    @property
    def valid_names_by_suite(self) -> dict[str, set[str]]:
        return {name: set(bench.names) for name, bench in self.benchmarks.items()}

    @property
    def metadata_dir(self) -> Path:
        return self.out_dir / "metadata"

    @property
    def results_path(self) -> Path:
        return self.out_dir / self.results_dir

    def commit_results_dir(self, engine: str, key) -> Path:
        """Where one commit's stdout and stderr logs live.

        Under the engine, because the two engines' commit id spaces are
        independent: a shared directory has them overwrite each other's logs
        wherever the numbers happen to collide, and makes `clear` delete the
        other engine's along with its own.
        """
        return self.results_path / engine / str(CommitKey.of(key))

    @property
    def logs_dir(self) -> Path:
        return self.out_dir / "logs"


_DEFAULT_CONFIG_PATH = Path.home() / ".config" / "slipstream" / "config.toml"
_DATA = pkg_files("slipstream.data")


def load_config(user_config_path: Path | None = None) -> Config:
    path = user_config_path or _DEFAULT_CONFIG_PATH
    with open(path, "rb") as f:
        user = tomllib.load(f)

    with (_DATA / "engines.toml").open("rb") as f:
        engine_defaults: dict = tomllib.load(f)

    with (_DATA / "benchmarks.toml").open("rb") as f:
        bench_defaults: dict = tomllib.load(f)

    _reject_unknown(user, _TOP_LEVEL_KEYS, str(path))
    for name in user.get("engines", {}):
        if name not in engine_defaults:
            raise ValueError(
                f"[engines.{name}] is not an engine slipstream knows about "
                f"(known: {sorted(engine_defaults)})"
            )
    for name in user.get("benchmarks", {}):
        if name not in bench_defaults:
            raise ValueError(
                f"[benchmarks.{name}] is not a suite slipstream knows about "
                f"(known: {sorted(bench_defaults)})"
            )

    out_dir = Path(user["out_dir"]).expanduser()
    results_dir = user.get("results_dir", "results")

    bot_name = user.get("bot_name")
    if bot_name is not None and (not isinstance(bot_name, str) or not bot_name.strip()):
        raise ValueError("bot_name must be a non-empty string")

    engines: dict[str, EngineConfig] = {}
    for name, defaults in engine_defaults.items():
        user_engine = user.get("engines", {}).get(name)
        if user_engine is None:
            continue
        _reject_unknown(
            user_engine, _ENGINE_KEYS, f"[engines.{name}]", settable=defaults
        )
        src_dir = user_engine.get("src_dir")
        # An embedding is a bundled fact about the engine, checked against the
        # bundled list rather than the user's: a bench-only box can run chrome
        # artifacts from the bus with no V8 checkout, so whether the inner
        # engine is configured here is the builder's question, not load's.
        embeds = defaults.get("embeds")
        if embeds is not None:
            if embeds not in engine_defaults or embeds == name:
                raise ValueError(f"[{name}] embeds {embeds!r}, which is not an engine")
            for required in ("pin", "roll_regex"):
                if not defaults.get(required):
                    raise ValueError(
                        f"[{name}] embeds {embeds!r} but has no {required}"
                    )
        # Likewise a derivation: whether the inner engine is configured on
        # this box matters to the builder, not to a bench box reading its
        # entries off the bus.
        derives = defaults.get("derives")
        if derives is not None and (derives not in engine_defaults or derives == name):
            raise ValueError(f"[{name}] derives {derives!r}, which is not an engine")
        dyld = defaults.get("dyld_lib_path") or []
        if isinstance(dyld, str):
            dyld = [dyld]
        # The build inputs are overridable: the two boxes do not have to build
        # the same way, and run_set is discovered per platform.
        engines[name] = EngineConfig(
            name=name,
            src_dir=Path(src_dir).expanduser() if src_dir else None,
            build_cmd=user_engine.get("build_cmd", defaults.get("build_cmd", "")),
            binary_path=defaults["binary_path"],
            id_regex=defaults.get("id_regex", ""),
            path_filter=defaults.get("path_filter", ""),
            sync_cmd=user_engine.get("sync_cmd", defaults.get("sync_cmd")),
            dyld_lib_path=list(dyld),
            pre_build_patches=defaults.get("pre_build_patches", []),
            gn_args=user_engine.get("gn_args", defaults.get("gn_args")),
            clean_cmd=defaults.get("clean_cmd"),
            run_set=_parse_run_set(
                name, user_engine.get("run_set", defaults.get("run_set", []))
            ),
            embeds=embeds,
            pin=defaults.get("pin"),
            roll_file=defaults.get("roll_file", "DEPS"),
            roll_regex=defaults.get("roll_regex"),
            build_dir=defaults.get("build_dir"),
            runtime=defaults.get("runtime", "shell"),
            derives=derives,
            patch_ref=_parse_patch_ref(name, user_engine.get("patch_ref")),
        )

    benchmarks: dict[str, BenchmarkConfig] = {}
    for name, defaults in bench_defaults.items():
        user_bench = user.get("benchmarks", {}).get(name, {})
        _reject_unknown(
            user_bench, _BENCHMARK_KEYS, f"[benchmarks.{name}]", settable=defaults
        )
        if "dir" not in user_bench:
            continue
        names = (_DATA / defaults["names_file"]).read_text().strip().splitlines()
        benchmarks[name] = BenchmarkConfig(
            name=name,
            dir=Path(user_bench["dir"]).expanduser(),
            names=names,
            cli=defaults.get("cli"),
            score_regex=defaults.get("score_regex"),
            timeout=defaults.get("timeout", "10m"),
            run_mode=defaults.get("run_mode", "suite"),
            suite_score_regex=defaults.get("suite_score_regex"),
            report_metrics=dict(defaults.get("report_metrics", {})),
            page=defaults.get("page", "index.html"),
            query=defaults.get("query", "report=true"),
            inject=defaults.get("inject"),
            report_format=defaults.get("report_format", "jetstream"),
            tape_suffix=defaults.get("tape_suffix"),
        )

    runs = _parse_runs(user.get("run", []), engines, benchmarks, path)

    push_data = user.get("push")
    push_cfg = None
    if push_data is not None:
        _reject_unknown(push_data, ("bot_name", "targets"), "[push]")
    if push_data and "bot_name" in push_data:
        targets = [_parse_target(t) for t in push_data.get("targets", [])]
        if not targets:
            raise ValueError("[push] needs at least one [[push.targets]] entry")
        push_cfg = PushConfig(bot_name=push_data["bot_name"], targets=targets)

    host_data = user.get("host", {})
    _reject_unknown(host_data, ("preflight",), "[host]")
    host_preflight = host_data.get("preflight", "warn")
    if host_preflight not in PREFLIGHT_MODES:
        raise ValueError(
            f"[host] preflight must be one of {list(PREFLIGHT_MODES)}: "
            f"{host_preflight!r}"
        )
    host_cfg = HostConfig(preflight=host_preflight)

    for r in user.get("relay", []):
        _reject_unknown(
            r, ("ssh_host", "spool_dir", "bot_name", "cursor_dir"), "[[relay]]"
        )
    relays = [
        RelaySource(
            ssh_host=r["ssh_host"],
            spool_dir=r["spool_dir"],
            bot_name=r["bot_name"],
            cursor_dir=Path(r["cursor_dir"]).expanduser()
            if "cursor_dir" in r
            else out_dir / "relay",
        )
        for r in user.get("relay", [])
    ]
    cursor_paths = [(r.cursor_dir / f"{r.bot_name}.cursor").resolve() for r in relays]
    if len(cursor_paths) != len(set(cursor_paths)):
        raise ValueError("[[relay]] entries must not share a bot_name and cursor_dir")

    bus_cfg = _parse_bus(user.get("bus"), engines)
    build_cfg = _parse_build(user.get("build", {}), engines)
    bench_cfg = _parse_bench(user.get("bench", {}))

    if push_cfg is not None:
        if bot_name is None:
            # Configs written before the bus name the machine only in [push].
            bot_name = push_cfg.bot_name
        elif push_cfg.bot_name != bot_name:
            raise ValueError(
                f"[push] bot_name {push_cfg.bot_name!r} must match the top-level "
                f"bot_name {bot_name!r}"
            )
    if bot_name is not None and any(r.bot_name == bot_name for r in relays):
        # Two boxes under one bot would be averaged together in the perf
        # database, whose aggregate key has no platform, with no error anywhere.
        raise ValueError(f"bot_name {bot_name!r} is also a [[relay]] source")

    delivery_data = user.get("delivery", {})
    _reject_unknown(delivery_data, DeliveryConfig.__dataclass_fields__, "[delivery]")
    delivery_cfg = DeliveryConfig(**delivery_data)
    validate_delivery_identities(push_cfg, relays)

    uptime_data = user.get("uptime", {})
    _reject_unknown(uptime_data, UptimeConfig.__dataclass_fields__, "[uptime]")
    uptime_cfg = UptimeConfig(**uptime_data)

    cfg = Config(
        config_path=path.absolute(),
        out_dir=out_dir,
        results_dir=results_dir,
        bot_name=bot_name,
        engines=engines,
        benchmarks=benchmarks,
        runs=runs,
        push=push_cfg,
        relays=relays,
        host=host_cfg,
        bus=bus_cfg,
        build=build_cfg,
        bench=bench_cfg,
        delivery=delivery_cfg,
        uptime=uptime_cfg,
    )
    validate_release_after(cfg)
    return cfg


def _reject_unknown(data: dict, allowed, section: str, settable=None) -> None:
    """Refuse keys this section does not read.

    A key that is quietly ignored is the worst kind of config error: the file
    says one thing and the machine does another, and nothing reports it until
    the numbers are already wrong. ``settable`` names keys that exist in the
    bundled defaults but are not the user's to override, so those get told
    apart from a typo.
    """
    unknown = sorted(set(data) - set(allowed))
    if not unknown:
        return
    if settable is not None:
        fixed = [k for k in unknown if k in settable]
        if fixed:
            raise ValueError(
                f"{section} {fixed} come from the bundled config and cannot be set here"
            )
    raise ValueError(f"{section} unknown keys {unknown}")


def _parse_runs(entries, engines, benchmarks, path: Path) -> list[RunSpec]:
    """Read the [[run]] matrix, refusing anything that would measure nothing.

    Every name is checked against what this machine has configured: an engine
    or suite that is only a typo would otherwise drop its rows silently, and a
    gap in a series is far harder to notice than a refusal to start.
    """
    if not entries:
        # Only a machine set up to measure is refused: engines and suites both
        # configured and nothing said about what to run with them is never
        # what was meant. A box that only relays or only builds configures at
        # most one of the two and has no matrix to give.
        if engines and benchmarks:
            raise ValueError(
                f"{path} configures engines and benchmarks but no [[run]] "
                "entries, so there is nothing to measure. Add e.g.:\n\n"
                '  [[run]]\n  engine = "v8"\n  suite = "js3"\n\n'
                "`slipstream config` prints a full example."
            )
        return []
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("[[run]] must be a list of tables")

    runs_out: list[RunSpec] = []
    seen: dict[tuple[str, str, str], int] = {}
    for i, entry in enumerate(entries):
        where = f"[[run]] #{i + 1}"
        unknown = set(entry) - set(_RUN_KEYS)
        if unknown:
            raise ValueError(f"{where}: unknown keys {sorted(unknown)}")

        engine = entry.get("engine")
        if not isinstance(engine, str) or engine not in engines:
            raise ValueError(
                f"{where}: engine {engine!r} is not configured; add "
                f"[engines.{engine}] or fix the name "
                f"(configured: {sorted(engines) or 'none'})"
            )
        suite = entry.get("suite")
        if not isinstance(suite, str) or suite not in benchmarks:
            raise ValueError(
                f"{where}: suite {suite!r} is not configured; add "
                f"[benchmarks.{suite}] with a dir "
                f"(configured: {sorted(benchmarks) or 'none'})"
            )
        if (engines[engine].runtime == "walkman") != benchmarks[suite].has_tapes:
            # Either way round nothing could be measured: a tape is not a
            # script a shell or a browser can load, and the player loads
            # nothing else.
            raise ValueError(
                f"{where}: suite {suite!r} "
                + (
                    "is a set of tapes"
                    if benchmarks[suite].has_tapes
                    else "has no tapes"
                )
                + f", and {engine!r} is a {engines[engine].runtime} engine; "
                "tape suites run on walkman engines and nothing else does"
            )
        if engines[engine].runtime == "shell" and not benchmarks[suite].has_shell:
            # A shell would be handed no script and print nothing; the
            # commit would be marked failed on every run, which reads as a
            # broken engine rather than a matrix entry that cannot exist.
            raise ValueError(
                f"{where}: suite {suite!r} has no shell mode, and {engine!r} is "
                f"a shell engine; run it on a browser engine (chrome, safari)"
            )

        flags = entry.get("flags", [])
        if not isinstance(flags, list) or not all(
            isinstance(f, str) and f.strip() for f in flags
        ):
            raise ValueError(f"{where}: flags must be a list of non-empty strings")

        variant = entry.get("variant")
        if variant is None:
            if not flags:
                variant = "default"
            elif len(flags) == 1:
                variant = flags[0].lstrip("-").replace("-", "_")
            else:
                raise ValueError(
                    f"{where}: name the variant; it cannot be derived from "
                    f"{len(flags)} flags"
                )
        if not isinstance(variant, str) or not _VARIANT_RE.match(variant):
            raise ValueError(
                f"{where}: variant {variant!r} must match {_VARIANT_RE.pattern}"
            )

        run_mode = entry.get("run_mode", "")
        if run_mode not in ("", *RUN_MODES):
            raise ValueError(
                f"{where}: run_mode must be one of {list(RUN_MODES)}: {run_mode!r}"
            )
        if run_mode and benchmarks[suite].has_tapes:
            raise ValueError(
                f"{where}: run_mode does not apply to {suite!r}; a tape suite "
                "is always played one tape per process"
            )

        runs = entry.get("runs", DEFAULT_RUNS)
        # bool is an int in Python; `runs = true` is a typo, not one run.
        if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
            raise ValueError(f"{where}: runs must be a positive integer: {runs!r}")

        key = (engine, suite, variant)
        if key in seen:
            # The three are the store's key for a score row, so a duplicate
            # would run twice and have the second insert overwrite the first.
            raise ValueError(
                f"{where}: {engine}/{suite}/{variant} is already defined by "
                f"[[run]] #{seen[key] + 1}"
            )
        seen[key] = i
        runs_out.append(
            RunSpec(
                engine=engine,
                suite=suite,
                flags=tuple(flags),
                variant=variant,
                run_mode=run_mode,
                runs=runs,
            )
        )
    return runs_out


def _parse_patch_ref(engine: str, ref) -> str | None:
    if ref is None:
        return None
    # It is interpolated into git command lines, and build_cfg_hash names
    # it: a branch would move under the same hash.
    if not isinstance(ref, str) or not re.fullmatch(
        r"refs/changes/\d+/\d+/\d+|[0-9a-f]{40}", ref
    ):
        raise ValueError(
            f"[engines.{engine}] patch_ref must be a patchset ref "
            f"(refs/changes/NN/CHANGE/PATCHSET) or a full commit hash: {ref!r}"
        )
    return ref


def _parse_run_set(engine: str, entries) -> list[str]:
    if not isinstance(entries, list) or not all(isinstance(e, str) for e in entries):
        raise ValueError(f"[engines.{engine}] run_set must be a list of paths")
    for entry in entries:
        path = PurePosixPath(entry)
        if path.is_absolute() or ".." in path.parts or not entry.strip():
            raise ValueError(
                f"[engines.{engine}] run_set entries are relative to src_dir "
                f"and may not escape it: {entry!r}"
            )
    return list(entries)


def _parse_bus(data, engines: dict[str, EngineConfig]) -> BusConfig | None:
    if data is None:
        return None
    _reject_unknown(
        data,
        (
            "root",
            "sources",
            "owners",
            "routes",
            "transfer_handshake",
            "transfer_inactivity",
            "transfer_deadline",
            "archive",
            "release_after",
        ),
        "[bus]",
    )
    if "root" not in data:
        raise ValueError("[bus] needs a root")
    sources: list[BusSource] = []
    claimed: dict[str, str] = {}
    for entry in data.get("sources", []):
        _reject_unknown(
            entry,
            ("name", "ssh_host", "root", "engines", "bwlimit"),
            "[[bus.sources]]",
        )
        for key in ("name", "root"):
            if key not in entry:
                raise ValueError(f"[[bus.sources]] needs a {key}")
        source = BusSource(
            name=entry["name"],
            root=entry["root"],
            ssh_host=entry.get("ssh_host"),
            engines=list(entry.get("engines", [])),
            bwlimit=entry.get("bwlimit"),
        )
        if any(s.name == source.name for s in sources):
            # The name is the cursor path component, so two sources sharing one
            # would share a cursor and skip each other's entries.
            raise ValueError(f"[[bus.sources]] name {source.name!r} is used twice")
        for engine in source.engines:
            if engine not in engines:
                raise ValueError(
                    f"[[bus.sources]] {source.name} claims engine {engine!r}, "
                    f"which has no [engines.{engine}] table"
                )
            if engine in claimed:
                raise ValueError(
                    f"[[bus.sources]] {engine} is claimed by both "
                    f"{claimed[engine]} and {source.name}"
                )
            claimed[engine] = source.name
        sources.append(source)
    # A source with no engine list takes everything, so at most one may exist,
    # and then it must be the only source.
    catch_all = [s for s in sources if not s.engines]
    if len(catch_all) > 1 or (catch_all and len(sources) > 1):
        raise ValueError(
            "[[bus.sources]] only one source may omit engines, and then it must "
            "be the only one"
        )
    import uuid

    root = Path(data["root"]).expanduser().resolve()
    owners = {
        name: str(uuid.UUID(value)) for name, value in data.get("owners", {}).items()
    }
    if set(owners) - engines.keys():
        raise ValueError("bus owners names an unconfigured engine")
    routes = []
    routed = set()
    for item in data.get("routes", []):
        _reject_unknown(
            item,
            (
                "name",
                "engines",
                "source",
                "destination",
                "source_uuid",
                "destination_uuid",
            ),
            "[[bus.routes]]",
        )

        def endpoint(label):
            spec = item[label]
            _reject_unknown(spec, ("root", "ssh_host"), "bus route endpoint")
            return BusSource(
                name=item["name"] + "-" + label,
                root=spec["root"],
                ssh_host=spec.get("ssh_host"),
            )

        source, destination = endpoint("source"), endpoint("destination")
        names = item["engines"]
        src_id, dst_id = (
            str(uuid.UUID(item["source_uuid"])),
            str(uuid.UUID(item["destination_uuid"])),
        )
        if source.is_local == destination.is_local or src_id == dst_id:
            raise ValueError(
                "transfer route needs exactly one local endpoint and distinct bus UUIDs"
            )
        local = source if source.is_local else destination
        if local.local_root.resolve() != root:
            raise ValueError("route local endpoint must be the configured bus root")
        if not names or len(set(names)) != len(names) or routed.intersection(names):
            raise ValueError("empty or duplicate engine routes")
        if any(owners.get(name) != src_id for name in names):
            raise ValueError("route conflicts with configured ownership")
        if any(route.name == item["name"] for route in routes):
            raise ValueError("duplicate route name")
        routed.update(names)
        routes.append(
            TransferRoute(item["name"], names, source, destination, src_id, dst_id)
        )
    if owners and any(
        not source.is_local or source.local_root.resolve() != root for source in sources
    ):
        raise ValueError("migrated buses require bencher sources at the local bus root")
    return BusConfig(
        root=root,
        sources=sources,
        owners=owners,
        routes=routes,
        transfer_handshake=_positive(data, "transfer_handshake", 30, "[bus]"),
        transfer_inactivity=_positive(data, "transfer_inactivity", 120, "[bus]"),
        transfer_deadline=_positive(data, "transfer_deadline", 3600, "[bus]"),
        archive=_parse_archive(data.get("archive"), engines, owners),
        release_after=_parse_release_after(data.get("release_after", [])),
    )


RELEASE_GATES = ("bench", "transfer", "archive")


def _parse_release_after(value) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(g, str) for g in value):
        raise ValueError("[bus] release_after must be a list of gate names")
    unknown = sorted(set(value) - set(RELEASE_GATES))
    if unknown:
        raise ValueError(
            f"[bus] release_after has unknown gates {unknown}; "
            f"known gates are {list(RELEASE_GATES)}"
        )
    if len(set(value)) != len(value):
        raise ValueError("[bus] release_after names a gate twice")
    return list(value)


def validate_release_after(cfg: Config) -> None:
    """Refuse a declared gate that applies to no engine: it is a typo or a
    forgotten section, and silently releasing on fewer gates frees what the
    operator meant to keep."""
    if cfg.bus is None:
        return
    for gate in cfg.bus.release_after:
        if not any(gate in cfg.release_gates(name) for name in cfg.engines):
            raise ValueError(
                f"[bus] release_after gate {gate!r} applies to no engine: "
                + {
                    "bench": "no engine has both a [[run]] entry and a bus source",
                    "transfer": "no [[bus.routes]] entry leaves this bus",
                    "archive": "there is no [bus.archive] section",
                }[gate]
            )


def _parse_archive(data, engines, owners) -> ArchiveConfig | None:
    if data is None:
        return None
    section = "[bus.archive]"
    if not isinstance(data, dict):
        raise ValueError(f"{section} must be a table")
    _reject_unknown(
        data,
        (
            "target",
            "engines",
            "every_hours",
            "at",
            "bwlimit",
            "remote_rsync_path",
            "mac",
            "wake_wait",
        ),
        section,
    )
    target = data.get("target")
    if not isinstance(target, str) or not target:
        raise ValueError(f"{section} needs a target")
    names = data.get("engines")
    if (
        not isinstance(names, list)
        or not names
        or any(not isinstance(n, str) for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError(f"{section} engines must be a non-empty list of names")
    for name in names:
        if name not in engines:
            raise ValueError(
                f"{section} archives {name!r}, which has no [engines.{name}] table"
            )
        if name not in owners:
            raise ValueError(
                f"{section} archives {name!r}, which [bus] owners does not list; "
                f"the archive reads migrated buses only"
            )
    every_hours = _positive(data, "every_hours", 24, section)
    at = data.get("at")
    if at is not None:
        if not isinstance(at, str) or not re.fullmatch(
            r"([01][0-9]|2[0-3]):[0-5][0-9]", at
        ):
            raise ValueError(f"{section} at must be HH:MM, got {at!r}")
        if every_hours % 24:
            raise ValueError(
                f"{section} with at, every_hours must be a whole number of days"
            )
    bwlimit = data.get("bwlimit")
    if bwlimit is not None and (not isinstance(bwlimit, str) or not bwlimit):
        raise ValueError(f"{section} bwlimit must be an rsync --bwlimit string")
    remote_rsync_path = data.get("remote_rsync_path")
    if remote_rsync_path is not None and (
        not isinstance(remote_rsync_path, str) or not remote_rsync_path
    ):
        raise ValueError(
            f"{section} remote_rsync_path must be the rsync program on the target"
        )
    mac = data.get("mac")
    if mac is not None and (not isinstance(mac, str) or not MAC.fullmatch(mac)):
        raise ValueError(f"{section} mac {mac!r} is not a MAC address")
    archive = ArchiveConfig(
        target,
        list(names),
        every_hours,
        at,
        bwlimit,
        remote_rsync_path,
        mac,
        _positive(data, "wake_wait", 300, section),
    )
    if mac is not None and archive.host is None:
        raise ValueError(f"{section} mac needs a remote target (host:/path)")
    return archive


def _parse_build(data: dict, engines: dict[str, EngineConfig]) -> BuildConfig:
    _reject_unknown(
        data,
        (
            "engines",
            "retain_gb",
            "min_free_gb",
            "max_infra_attempts",
            "max_consecutive_burns",
            "batch",
            "from",
            "delta_block_mb",
            "delta_max_ratio",
            "delta_min_mb",
            "delta_workers",
            "safari_os_majors",
        ),
        "[build]",
    )
    names = list(data.get("engines", []))
    for name in names:
        if name not in engines:
            raise ValueError(
                f"[build] engines names {name!r}, which has no [engines.{name}] table"
            )
    start_from = {}
    for name, value in data.get("from", {}).items():
        if name not in engines:
            raise ValueError(f"[build] from names unknown engine {name!r}")
        # An int for an engine that is its own embedder; "<embedder>-<commit>"
        # for one that is not. bool is an int subclass, and from = { v8 = true }
        # would silently mean commit 1.
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(
                f"[build] from {name} must be a commit id or an "
                f"embedder-commit pair, not {value!r}"
            )
        try:
            start_from[name] = CommitKey.of(value)
        except ValueError as e:
            raise ValueError(f"[build] from {name}: {e}") from e
    batch = data.get("batch", 0)
    # Zero is meaningful here (hold until drained), so not _positive.
    if isinstance(batch, bool) or not isinstance(batch, int) or batch < 0:
        raise ValueError("[build] batch must be a whole number; 0 means unbounded")
    majors = data.get("safari_os_majors", [26, 27])
    if (
        not isinstance(majors, list)
        or not majors
        or any(type(n) is not int or n not in (26, 27) for n in majors)
        or len(set(majors)) != len(majors)
    ):
        raise ValueError(
            "[build] safari_os_majors must be a nonempty unique list of 26 and/or 27"
        )
    return BuildConfig(
        safari_os_majors=sorted(majors),
        engines=names,
        retain_gb=_positive(data, "retain_gb", 400.0, "[build]"),
        min_free_gb=_positive(data, "min_free_gb", 100.0, "[build]"),
        max_infra_attempts=int(_positive(data, "max_infra_attempts", 5, "[build]")),
        max_consecutive_burns=int(
            _positive(data, "max_consecutive_burns", 3, "[build]")
        ),
        batch=batch,
        start_from=start_from,
        delta=_parse_delta(data),
    )


def _parse_delta(data: dict) -> DeltaConfig:
    """The ``delta_*`` keys of ``[build]``. Zero is meaningful for all but the
    block size: it turns deltas off, drops the size floor, or leaves the
    worker count to the machine."""
    ratio = _non_negative(data, "delta_max_ratio", 0.5, "[build]")
    if ratio > 1:
        raise ValueError(
            "[build] delta_max_ratio must be at most 1; 0 turns deltas off"
        )
    workers = _non_negative(data, "delta_workers", 0, "[build]")
    if not isinstance(workers, int):
        raise ValueError("[build] delta_workers must be a whole number")
    block_mb = _positive(data, "delta_block_mb", 8, "[build]")
    if not isinstance(block_mb, int):
        raise ValueError("[build] delta_block_mb must be a whole number of MiB")
    return DeltaConfig(
        block_mb=block_mb,
        max_ratio=float(ratio),
        min_mb=float(_non_negative(data, "delta_min_mb", 4.0, "[build]")),
        workers=workers,
    )


def _parse_bench(data: dict) -> BenchProcessConfig:
    _reject_unknown(
        data,
        (
            "min_free_gb",
            "run_roots",
            "max_consecutive_failures",
            "timezone",
            "allowed_windows",
        ),
        "[bench]",
    )
    from .bench_window import validate

    validate(data.get("timezone"), data.get("allowed_windows"))
    return BenchProcessConfig(
        timezone=data.get("timezone"),
        allowed_windows=data.get("allowed_windows"),
        min_free_gb=_positive(data, "min_free_gb", 100.0, "[bench]"),
        run_roots=int(_positive(data, "run_roots", 2, "[bench]")),
        max_consecutive_failures=int(
            _positive(data, "max_consecutive_failures", 3, "[bench]")
        ),
    )


def _positive(data: dict, key: str, default, section: str):
    value = data.get(key, default)
    # bool is an int subclass, and a true here would silently mean one.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{section} {key} must be a positive number")
    return value


def _non_negative(data: dict, key: str, default, section: str):
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ValueError(f"{section} {key} must be zero or a positive number")
    return value


def _parse_target(t: dict) -> PushTarget:
    if "command" in t or "ssh_host" in t:
        raise ValueError(
            "[[push.targets]] command targets are gone; push to spanner "
            "directly, or to a spool_dir for a machine that can"
        )
    _reject_unknown(
        t,
        (
            "spool_dir",
            "retain_days",
            "spanner",
            "refresh",
            "write",
            "aggregate_from",
            "aggregate_into",
        ),
        "[[push.targets]]",
    )
    kinds = [k for k in ("spool_dir", "spanner") if k in t]
    if len(kinds) != 1:
        raise ValueError("[[push.targets]] needs exactly one of spool_dir, spanner")
    kind = kinds[0]
    for key in ("refresh", "write", "aggregate_from", "aggregate_into"):
        if kind != "spanner" and key in t:
            raise ValueError(f"[[push.targets]] {key} applies to spanner targets only")
    if kind != "spool_dir" and "retain_days" in t:
        raise ValueError("[[push.targets]] retain_days applies to spool targets only")
    if kind == "spool_dir":
        retain_days = t.get("retain_days", 90)
        # bool is an int subclass, and retain_days = true would silently
        # mean one day.
        if isinstance(retain_days, bool) or not isinstance(retain_days, int):
            raise ValueError("[[push.targets]] retain_days must be a positive integer")
        if retain_days < 1:
            raise ValueError("[[push.targets]] retain_days must be a positive integer")
        return PushTarget(
            spool_dir=Path(t["spool_dir"]).expanduser(), retain_days=retain_days
        )
    parse_spanner_spec(t["spanner"])
    write = t.get("write", "both")
    aggregate_from = t.get("aggregate_from", "samples")
    aggregate_into = t.get("aggregate_into", "both")
    try:
        check_modes(write, aggregate_from, aggregate_into)
    except ValueError as e:
        raise ValueError(f"[[push.targets]] {e}") from e
    return PushTarget(
        spanner=t["spanner"],
        refresh=t.get("refresh", True),
        write=write,
        aggregate_from=aggregate_from,
        aggregate_into=aggregate_into,
    )


def validate_delivery_identities(push, sources):
    from .delivery_targets import target_identity

    if push is not None:
        if not isinstance(push.bot_name, str) or not push.bot_name.strip():
            raise ValueError("[push] bot_name must be non-empty")
        identities = [target_identity(t) for t in push.targets]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate push target identity")
    bots, spools, cursors = set(), set(), set()
    for src in sources:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", src.bot_name) or src.bot_name in (
            ".",
            "..",
        ):
            raise ValueError("[[relay]] bot_name must be a safe cursor filename")
        if not src.ssh_host or src.ssh_host.startswith("-") or not src.spool_dir:
            raise ValueError("invalid [[relay]] SSH host or spool path")
        spool = (src.ssh_host, str(PurePosixPath(src.spool_dir)))
        cursor = (src.cursor_dir / f"{src.bot_name}.cursor").resolve()
        if src.bot_name in bots or spool in spools or cursor in cursors:
            raise ValueError("duplicate relay bot, spool or cursor identity")
        bots.add(src.bot_name)
        spools.add(spool)
        cursors.add(cursor)
        if push and src.bot_name == push.bot_name:
            raise ValueError("local bot is also a relay source")
        if push and src.ssh_host in ("localhost", "127.0.0.1", "::1"):
            path = Path(src.spool_dir).expanduser().resolve()
            if any(t.spool_dir and t.spool_dir.resolve() == path for t in push.targets):
                raise ValueError("spool target routes back to its input")
