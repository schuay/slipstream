# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import re
import subprocess
import time as time_mod
import tomllib
from pathlib import Path
from typing import Annotated, Optional

import typer

from .config import load_config
from .durability import report_lock_holds
from .models import CommitKey
from .service_logging import EventLog, warning
from .uptime import Monitor
from .uptime import monitor as uptime_monitor

app = typer.Typer(
    name="slipstream",
    help="JS engine benchmark builder, bencher and publisher.",
    no_args_is_help=True,
)


def _load_config(path: Optional[Path]):
    """load_config with a one-line error instead of a traceback."""
    try:
        return load_config(path)
    except (OSError, ValueError, KeyError, tomllib.TOMLDecodeError) as e:
        typer.echo(f"Config error: {e}", err=True)
        raise typer.Exit(1)


def _open_collector(cfg, **kwargs):
    """BenchCollector, reporting an identity mismatch in one line.

    Its constructor opens the store, so the D014 "db file copied between
    machines" guard reaches bench, watch, build and bus status through here
    rather than as a traceback.
    """
    from .collector import BenchCollector
    from .store import StoreError

    try:
        return BenchCollector(cfg, **kwargs)
    except StoreError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


def _open_store(cfg, **kwargs):
    """Open this machine's store, reporting an identity mismatch in one line."""
    from .store import CommitStore, StoreError

    try:
        return CommitStore(
            cfg.metadata_dir / "slipstream.db", bot=cfg.bot_name, **kwargs
        )
    except StoreError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


def _open_readonly_store(cfg):
    """Open an existing store read-only for status commands, migrating only if
    the db predates the current schema."""
    from .store import SCHEMA_VERSION

    db = cfg.metadata_dir / "slipstream.db"
    if not db.exists():
        return None
    store = _open_store(cfg, readonly=True)
    if store.get_meta("schema_version") != SCHEMA_VERSION:
        store.close()
        return _open_store(cfg, backup=False)
    return store


def _shutdown_flag(label: str = "current commit", log=None):
    """Install SIGINT/SIGTERM handlers; returns a callable reading the flag.

    A callable rather than a variable so the flag reaches the collector's
    per-commit path, where a wait for the machine lock can last hours.

    Also where the process takes a process group of its own: every command
    that installs this may hold the machine lock, and the next holder finds
    what a crashed one left running by that group.
    """
    import signal

    from .lock import own_process_group

    own_process_group()
    state = {"stop": False}

    def handle(signum, frame):
        if state["stop"]:
            raise SystemExit(1)
        state["stop"] = True
        (log or EventLog("bench"))(
            warning(f"Shutdown requested; finishing {label} (^C again to force)")
        )

    signal.signal(signal.SIGINT, handle)
    signal.signal(signal.SIGTERM, handle)
    return lambda: state["stop"]


window_app = typer.Typer(
    help="Control benchmark admission; admitted commits finish normally."
)
app.add_typer(window_app, name="window")


def _show_window(cfg, path):
    from .status import window_status, render_window

    render_window(
        window_status(cfg, str(path or "~/.config/slipstream/config.toml")),
        typer.echo,
    )


def _window_mutation(mode, duration, config):
    from .bench_window import write_override

    cfg = _load_config(config)
    seconds = _parse_interval(duration) if duration is not None else None
    try:
        write_override(mode, seconds)
    except (OSError, ValueError, TimeoutError) as exc:
        typer.echo(f"Window error: {exc}", err=True)
        raise typer.Exit(1)
    _show_window(cfg, config)


@window_app.command("open")
def window_open(
    duration: str = typer.Option(..., "--for", help="Positive duration, e.g. 6h"),
    config: Optional[Path] = typer.Option(None),
):
    """Permit new commits for a duration. Does not start bench."""
    _window_mutation("open", duration, config)


@window_app.command("close")
def window_close(
    duration: Optional[str] = typer.Option(None, "--for"),
    config: Optional[Path] = typer.Option(None),
):
    """Deny new commits until reset, replaced, or the duration expires."""
    _window_mutation("close", duration, config)


@window_app.command("reset")
def window_reset(config: Optional[Path] = typer.Option(None)):
    """Remove the override and return to the configured schedule."""
    _window_mutation(None, None, config)


@window_app.command("status")
def window_status_cmd(config: Optional[Path] = typer.Option(None)):
    """Report selected policy and actual activity without opening a database."""
    _show_window(_load_config(config), config)


def _parse_interval(value: str) -> int:
    """Parse an interval string like '30m', '2h', '90s' into seconds."""
    m = re.match(r"^(\d+)\s*([smh]?)$", value.strip())
    if not m:
        raise typer.BadParameter(f"Invalid interval: {value!r} (use e.g. 30m, 2h, 90s)")
    amount, unit = int(m.group(1)), m.group(2) or "m"
    return amount * {"s": 1, "m": 60, "h": 3600}[unit]


@app.command()
def bench(
    engines: Annotated[
        Optional[list[str]],
        typer.Argument(
            help="Engines to benchmark (default: engines with [[run]] entries)"
        ),
    ] = None,
    interval: str = typer.Option(
        "30m", help="Git fetch interval; bus builds use notifications"
    ),
    step: int = typer.Option(1, help="Sample every N-th commit"),
    once: bool = typer.Option(False, "--once", help="Single poll cycle then exit"),
    no_push: bool = typer.Option(
        False,
        "--no-push",
        help="Accepted for old service definitions; bench only collects",
    ),
    reset_cursor: Optional[str] = typer.Option(
        None,
        "--reset-cursor",
        metavar="ENGINE[=KEY]",
        help="Re-bench a bus-driven engine from above KEY (default: from the start)",
    ),
    config: Optional[Path] = typer.Option(None, help="User config path"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would run"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show build output"),
):
    """Watch for new commits and benchmark them incrementally.

    An engine claimed by a bus source is bus-driven: it benches published
    artifacts in commit order from its cursor. An engine without one is
    git-driven and builds what it measures, which is how a single box runs.
    Engines take turns one commit at a time when reacquiring the machine lock.
    """
    import time

    from .admission import StopReason
    from .collector import FetchError
    from .hooks import HookError

    cfg = _load_config(config)
    interval_secs = _parse_interval(interval)
    measured = {run.engine for run in cfg.runs}
    engine_names = engines or [name for name in cfg.engines if name in measured]

    for name in engine_names:
        if name not in cfg.engines:
            typer.echo(f"Error: engine '{name}' not configured.", err=True)
            raise typer.Exit(1)

    if reset_cursor is None:
        if not engine_names:
            typer.echo("Error: no engines with [[run]] entries to bench.", err=True)
            raise typer.Exit(1)
        for name in engine_names:
            try:
                cfg.require_runs(name)
            except ValueError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(1)

    def source_for(name):
        return cfg.bus.source_for(name) if cfg.bus else None

    if step != 1 and any(source_for(name) for name in engine_names):
        # In git mode --step samples the commit list. A cursor equivalent would
        # advance past unbenched entries irreversibly, destroying the commit
        # overlap between the two boxes, which is the whole deliverable.
        typer.echo(
            "Error: --step does not apply to bus-driven engines; "
            "use --reset-cursor to re-bench a range.",
            err=True,
        )
        raise typer.Exit(1)

    collector = _open_collector(
        cfg, dry_run=dry_run, verbose=verbose, role="bench", wait_for_lock=True
    )

    consumer = None
    if cfg.bus is not None and cfg.bus.sources:
        # Built whenever the machine has any bus source, not only when a
        # watched engine has one: --reset-cursor names an engine of its own.
        from .consumer import BusConsumer, ConsumerError

        try:
            consumer = BusConsumer(
                cfg,
                collector,
                log=EventLog("bench"),
                dry_run=dry_run,
            )
        except ConsumerError as e:
            typer.echo(f"Error: {e}", err=True)
            raise typer.Exit(1)

    if reset_cursor is not None:
        name, _, raw = reset_cursor.partition("=")
        source = source_for(name) if name in cfg.engines else None
        if source is None or consumer is None:
            typer.echo(
                f"Error: '{name}' has no bus source, so it has no cursor.", err=True
            )
            raise typer.Exit(1)
        try:
            # (0, 0) is below every key, including an embedded engine's, whose
            # embedder id is a position and so never 0.
            cursor = CommitKey.parse(raw) if raw else CommitKey(0, 0)
        except ValueError:
            raise typer.BadParameter("--reset-cursor takes ENGINE or ENGINE=KEY")
        if dry_run:
            typer.echo(
                f"{name}: would reset the cursor to {cursor} (source {source.name})"
            )
            return
        consumer.set_cursor(source, name, cursor)
        typer.echo(f"{name}: cursor reset to {cursor} (source {source.name})")
        typer.echo(
            "Entries at or below it are still skipped unless their scores are "
            f"cleared: slipstream clear {name} <first> <last>"
        )
        return

    for name in engine_names:
        if source_for(name) is None:
            try:
                cfg.engines[name].require_src_dir()
            except ValueError as exc:
                typer.echo(f"Error: {exc}", err=True)
                raise typer.Exit(1)

    log = EventLog("bench")
    report_lock_holds("bench", log.warning)
    if no_push:
        log("bench only collects; --no-push has no effect")

    should_stop = _shutdown_flag(log=log)

    log(f"Benchmarking {', '.join(engine_names)} (interval={interval}, step={step})")

    health = (
        Monitor(None, log) if once or dry_run else uptime_monitor(cfg, "bench", log)
    )
    health.start()

    from .consumer import MAX_BENCHES_PER_CYCLE
    from .window_hooks import WindowHooks

    schedule = subscriptions = None
    hooks = WindowHooks(config, dry_run=dry_run, log=log)
    deferred = False
    was_closed = False
    last_policy = None
    try:
        if not once and not dry_run:
            from .bus import BusError
            from .notifications import RETRY_SECS, Subscriptions, WorkSchedule

            bus_names = [name for name in engine_names if source_for(name) is not None]
            git_names = [name for name in engine_names if source_for(name) is None]
            schedule = WorkSchedule(bus_names, git_names, interval_secs)
            sources = [
                (source, [name for name in bus_names if source_for(name) == source])
                for source in (cfg.bus.sources if cfg.bus else [])
            ]
            subscriptions = Subscriptions(
                [(source, names) for source, names in sources if names],
                schedule,
                log,
            )
        while not should_stop():
            decision = collector.admission().decision()
            hooks.update(decision.allowed)
            policy = (decision.allowed, decision.reason, decision.error)
            if policy != last_policy:
                (log if decision.allowed else log.warning)(
                    f"Benchmark window: {decision.error or decision.reason}"
                )
                last_policy = policy
            if not decision.allowed:
                was_closed = True
                if once or dry_run:
                    deferred = not dry_run
                    break
                time.sleep(1)
                continue
            if was_closed:
                if schedule is not None:
                    schedule.rescan()
                was_closed = False
            # A pre-window hook can take time or change the live override.
            if should_stop() or not collector.admission().decision().allowed:
                continue
            if schedule is not None:
                # Wake for policy even when no source has pending work.
                schedule.wait(
                    lambda: (
                        should_stop() or not collector.admission().decision().allowed
                    )
                )
                if should_stop():
                    break
                if not collector.admission().decision().allowed:
                    continue
            t0 = time.monotonic()
            rotation = collector.store.rotation_order("watch", engine_names)
            if schedule is not None:
                ready = schedule.ready()
                rotation = [name for name in rotation if name in ready]
            turns = {name: 0 for name in engine_names}
            git_frontiers = {}
            while rotation:
                name = rotation.pop(0)
                if should_stop():
                    break
                if not dry_run:
                    collector.store.record_rotation_turn("watch", name)
                source = source_for(name)
                if source is not None:
                    generation = (
                        schedule.snapshot(name) if schedule is not None else None
                    )
                    result = consumer.drain(
                        source,
                        name,
                        should_stop,
                        max_benches=1,
                    )
                    if result.reason == StopReason.DEFERRED:
                        hooks.update(False)
                        deferred = True
                        was_closed = True
                        break
                    if result.reason == StopReason.SHUTDOWN:
                        break
                    if schedule is not None:
                        retry = None
                        if result.error:
                            retry = RETRY_SECS
                            try:
                                state = consumer.bus.read_bench_state(name)
                                retry = max(
                                    retry, (state.stall_retry_after or 0) - time.time()
                                )
                            except (OSError, ValueError, BusError):
                                pass
                        schedule.finished(
                            name, generation, more=bool(result.benched), retry=retry
                        )
                    health.result(name, not result.error, result.error or "")
                    if dry_run:
                        # It has already said what it would do.
                        continue
                    if result.benched:
                        log(f"  {name}: {result.benched} benched from {source.name}")
                        turns[name] += 1
                        if not result.error and turns[name] < MAX_BENCHES_PER_CYCLE:
                            rotation.append(name)
                    elif result.error:
                        # Reported already; do not follow it with "up to date".
                        pass
                    else:
                        log(f"  {name}: up to date with {source.name}")
                    continue
                try:
                    if name not in git_frontiers:
                        if schedule is not None:
                            schedule.git_finished(name)
                        git_frontiers[name] = collector.find_frontier(name)
                    # Keep the cycle's range fixed: rebuilding it from the
                    # new frontier each turn would reset --step sampling.
                    last_done, head_id = git_frontiers[name]
                except FetchError:
                    log.warning(f"{name}: skipping until fetch succeeds")
                    health.result(name, False, "fetch failed")
                    continue
                except ValueError as e:
                    log.error(f"{name}: {e}")
                    health.result(name, False, str(e))
                    continue
                if last_done is None or head_id is None:
                    log.warning(f"{name}: could not determine frontier, skipping")
                    health.result(name, False, "could not determine frontier")
                    continue
                if head_id <= last_done:
                    log(f"  {name}: up to date at {last_done}")
                    health.result(name, True)
                    continue

                log(f"  {name}: new commits {last_done + 1}..{head_id}")
                result = collector.collect(
                    name,
                    last_done,
                    head_id,
                    step=step,
                    include_start=False,
                    should_stop=should_stop,
                    max_commits=1,
                )
                if result.reason == StopReason.DEFERRED:
                    hooks.update(False)
                    deferred = True
                    was_closed = True
                    break
                if result.reason == StopReason.SHUTDOWN:
                    break
                health.result(name, not result.error, result.error or "")
                if result.benched and not dry_run:
                    turns[name] += result.benched
                    if turns[name] < MAX_BENCHES_PER_CYCLE:
                        rotation.append(name)

            if once:
                break

            if schedule is not None:
                continue

            # Interruptible sleep, accounting for time spent working
            work_time = time.monotonic() - t0
            sleep_secs = int(interval_secs - min(interval_secs, work_time))
            for _ in range(sleep_secs):
                if should_stop():
                    break
                time.sleep(1)
    except HookError as exc:
        log.error(f"{exc}")
        health.result("bench", False, str(exc))
        raise typer.Exit(1)
    finally:
        if subscriptions is not None:
            subscriptions.close()
        try:
            # A final commit may have overrun closing, including in --once
            # mode or during shutdown. Exiting an open window isn't a close.
            if not collector.admission().decision().allowed:
                hooks.update(False)
        except HookError as exc:
            log.error(f"{exc}")
            health.result("bench", False, str(exc))
            raise typer.Exit(1)
        finally:
            collector.store.close()
            health.close()

    if once and deferred:
        log.warning("Remaining benchmark work deferred by benchmark window")
        raise typer.Exit(75)
    log("Bencher stopped.")


@app.command()
def clear(
    engine: Annotated[str, typer.Argument(help="Engine name (v8, jsc)")],
    start: Annotated[
        str, typer.Argument(help="First key to clear, e.g. 109680 or 1534000-109680")
    ],
    end: Annotated[
        Optional[str], typer.Argument(help="Last key (default: just start)")
    ] = None,
    config: Optional[Path] = typer.Option(None, help="User config path"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask"),
):
    """Forget a range of commits so they can be measured again.

    Drops their scores, processing state, push state, provenance and stdout
    directories. Pair it with 'bench --reset-cursor' on a bus-driven engine:
    the reset alone does nothing, because a consumer skips a commit that is
    already done without fetching it.

    Not 'bench --clear' for a commit that came off the bus: that rebuilds
    locally, so the repaired commit's numbers would come from a different
    binary than its neighbours, and an archive defect would then look like a
    microarchitecture difference.
    """
    import shutil as _shutil

    cfg = _load_config(config)
    if engine not in cfg.engines:
        typer.echo(f"Error: engine '{engine}' not configured.", err=True)
        raise typer.Exit(1)
    try:
        first = CommitKey.parse(start)
        last = CommitKey.parse(end) if end is not None else first
    except ValueError as e:
        raise typer.BadParameter(str(e))
    if last < first:
        typer.echo("Error: end must not be below start.", err=True)
        raise typer.Exit(1)

    store = _open_store(cfg)
    keys = [
        key
        for r in store.get_commits_in_range(engine, first.before(), last)
        if store.is_done(engine, cfg.platform, key := CommitKey.from_commit(r))
    ]
    if not keys:
        typer.echo(f"Nothing done for {engine} in {first}..{last}.")
        store.close()
        return
    if not yes:
        typer.confirm(
            f"Clear {len(keys)} commits of {engine} ({keys[0]}..{keys[-1]})?",
            abort=True,
        )

    try:
        with store.result_locks(engine, cfg.platform, keys):
            store.clear_range(engine, cfg.platform, keys)
            for key in keys:
                path = cfg.commit_results_dir(engine, key)
                if path.exists():
                    _shutil.rmtree(path)
        typer.echo(f"Cleared {len(keys)} commits. They will be measured again.")
    except (RuntimeError, OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1)
    finally:
        store.close()


@app.command()
def deliver(
    once: bool = typer.Option(
        False, "--once", help="One bounded cycle, including idle refresh"
    ),
    rebuild: Optional[str] = typer.Option(
        None,
        "--rebuild",
        metavar="BOT",
        help="Wipe remote BOT staging and aggregates, then replay retained spool",
    ),
    reset_cursor: Optional[str] = typer.Option(
        None, "--reset-cursor", metavar="BOT[=SEQ]"
    ),
    reconcile_legacy: Optional[str] = typer.Option(
        None,
        "--reconcile-legacy",
        metavar="BOT",
        help="After verified full replay: explicitly clear only BOT's old per-bot marker",
    ),
    force: bool = typer.Option(
        False, "--force", help="Allow rebuild from a retained suffix"
    ),
    config: Optional[Path] = typer.Option(None, help="User config path"),
    log_file: Optional[Path] = typer.Option(
        None, "--log-file", help="Rotating plain event log (default: stderr)"
    ),
):
    """Deliver local results and remote SSH spools under one machine owner."""
    from .delivery import configured_coordinator
    from .delivery_maintenance import maintain_remote

    if sum(bool(v) for v in (rebuild, reset_cursor, reconcile_legacy)) > 1:
        typer.echo(
            "Error: --rebuild, --reset-cursor and --reconcile-legacy are exclusive",
            err=True,
        )
        raise typer.Exit(1)
    if force and not rebuild:
        typer.echo("Error: --force applies to --rebuild", err=True)
        raise typer.Exit(1)
    cfg = _load_config(config)

    echo = EventLog("deliver", log_file)
    report_lock_holds("deliver", echo.warning)
    should_stop = _shutdown_flag("delivery unit", log=echo)
    health = uptime_monitor(cfg, "deliver", echo)

    store = None
    try:
        echo(
            f"Deliver starting local={cfg.delivery.local} remote={cfg.delivery.remote} poll_seconds={cfg.delivery.poll_seconds}"
        )
        coordinator, store = configured_coordinator(
            cfg, log=echo, should_stop=should_stop
        )
        if rebuild or reset_cursor or reconcile_legacy:
            with coordinator.ownership():
                maintain_remote(
                    coordinator,
                    cfg,
                    rebuild=rebuild,
                    reset=reset_cursor,
                    legacy=reconcile_legacy,
                    force=force,
                )
            return
        echo(
            f"Deliver started bot={cfg.push.bot_name} sources={len(coordinator.sources)} targets={coordinator.identities} poll_seconds={cfg.delivery.poll_seconds}"
        )
        if not once:
            health.start()
        if not coordinator.run(once=once, health=health):
            raise typer.Exit(1)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        echo.error(f"Error: {exc}")
        health.result("deliver", False, str(exc))
        raise typer.Exit(1)
    finally:
        health.close()
        if store is not None:
            store.close()
        echo("Deliver stopped")
        echo.close()


def _parse_engine_key(value: str, flag: str) -> tuple[str, CommitKey]:
    """Parse an ENGINE=KEY argument."""
    engine, _, raw = value.partition("=")
    try:
        if not engine:
            raise ValueError(value)
        return engine, CommitKey.parse(raw)
    except ValueError:
        raise typer.BadParameter(
            f"{flag} takes ENGINE=KEY, e.g. v8=109680 or chrome=1534000-109680"
        )


@app.command()
def build(
    engines: Annotated[
        Optional[list[str]],
        typer.Argument(help="Engines to build (default: the configured build engines)"),
    ] = None,
    interval: str = typer.Option("30m", help="Poll interval, e.g. 30m, 2h"),
    once: bool = typer.Option(False, "--once", help="Single cycle then exit"),
    retry: Optional[str] = typer.Option(
        None,
        "--retry",
        metavar="ENGINE=KEY",
        help="Allow one more attempt at a commit whose build failed",
    ),
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Check this machine can build and publish; builds nothing",
    ),
    config: Optional[Path] = typer.Option(None, help="User config path"),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Echo each build command; its output goes to the per-commit log",
    ),
):
    """Build commits and publish the artifacts to the bus."""
    import time

    from .hooks import HookError

    from .builder import Builder
    from .bus import Bus

    cfg = _load_config(config)
    if cfg.bus is None:
        typer.echo("Error: no [bus] section in config.", err=True)
        raise typer.Exit(1)
    engine_names = engines or cfg.build.engines
    if not engine_names:
        typer.echo("Error: no engines to build; set [build] engines.", err=True)
        raise typer.Exit(1)
    for name in engine_names:
        if name not in cfg.engines:
            typer.echo(f"Error: engine '{name}' not configured.", err=True)
            raise typer.Exit(1)

    from .store import StoreError

    interval_secs = _parse_interval(interval)
    log = EventLog("build")
    report_lock_holds("build", log.warning)
    health = uptime_monitor(cfg, "build", log)
    try:
        builder = Builder(
            cfg,
            Bus(cfg.bus.root),
            verbose=verbose,
            log=log,
            interval_secs=interval_secs,
            health=health,
        )
    except StoreError as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)

    if retry:
        engine, key = _parse_engine_key(retry, "--retry")
        if not builder.store.request_build_retry(engine, key):
            typer.echo(
                f"Error: {engine} {key} has no recorded build failure.", err=True
            )
            raise typer.Exit(1)
        typer.echo(f"{engine} {key} will be attempted again.")
        # A key cursor cannot see anything at or below it, so a republished
        # entry sits unread unless every consumer is reset.
        typer.echo(
            f"Each consumer needs: slipstream bench --reset-cursor "
            f"{engine}={key.before()}"
        )
        return

    if probe:
        _build_probe(builder, engine_names)
        return

    should_stop = _shutdown_flag("current build", log=log)
    log(f"Building {', '.join(engine_names)} (interval={interval})")
    builder.migrate(should_stop)

    if not once:
        health.start()
    try:
        while not should_stop():
            t0 = time.monotonic()
            builder.run_cycle(engine_names, should_stop)
            if once:
                break
            sleep_secs = int(interval_secs - min(interval_secs, time.monotonic() - t0))
            for _ in range(sleep_secs):
                if should_stop():
                    break
                time.sleep(1)
    except HookError as exc:
        log.error(f"{exc}")
        health.result("build", False, str(exc))
        raise typer.Exit(1)
    finally:
        builder.store.close()
        health.close()
    log("Builder stopped.")


def _build_probe(builder, engine_names: list[str]) -> None:
    """Everything the builder needs, checked without building anything."""
    import shutil as _shutil

    ok = True
    root = builder.bus.root
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe_file = root / ".probe"
        probe_file.write_text("")
        probe_file.unlink()
        typer.echo(f"bus root {root}: writable")
    except OSError as e:
        typer.echo(f"bus root {root}: {e}", err=True)
        ok = False
    for tool in ("tar", "zstd"):
        found = _shutil.which(tool)
        typer.echo(f"{tool}: {found or 'NOT FOUND'}")
        ok = ok and bool(found)
    free = builder.free_gb()
    floor = builder.cfg.build.min_free_gb
    typer.echo(f"free space: {free:.0f}GB (floor {floor:.0f}GB)")
    ok = ok and free >= floor
    for name in engine_names:
        engine = builder.cfg.engines[name]
        try:
            engine.require_src_dir()
            engine.require_run_set()
            # Constructing the resolver is what checks the inner checkout.
            builder.resolver(name)
            typer.echo(f"{name}: frontier {builder.frontier(name)}")
        except ValueError as e:
            typer.echo(f"{name}: {e}", err=True)
            ok = False
        if engine.embeds:
            found = _shutil.which("gclient")
            typer.echo(
                f"{name}: pins {engine.embeds} at {engine.pin} via gclient: {found or 'NOT FOUND'}"
            )
            ok = ok and bool(found)
    if not ok:
        raise typer.Exit(1)


bus_app = typer.Typer(
    name="bus", help="Inspect and gate the build bus.", no_args_is_help=True
)
app.add_typer(bus_app)


@bus_app.command("identity")
def bus_identity(root: Annotated[Path, typer.Argument(help="Bus root")]):
    """Create or print this bus's persistent UUID, before configuring owners."""
    from .bus_protocol import BusProtocol

    typer.echo(BusProtocol(root).bus_uuid())


@bus_app.command("migrate")
def bus_migrate(config: Optional[Path] = typer.Option(None, help="User config path")):
    """Offline migration. Stop all builders, consumers and endpoint sessions first."""
    from .bus_protocol import BusProtocol
    from .durability import FileLock
    from .lock import MachineLock

    cfg = _load_config(config)
    if cfg.bus is None or not cfg.bus.owners:
        raise typer.BadParameter("migration requires [bus.owners]")
    machine = MachineLock("bus migration")
    machine.acquire(wait=False)
    protocol = BusProtocol(cfg.bus.root)
    try:
        with FileLock(protocol.root / ".coordinator.lock", timeout=0):
            migrated = protocol.migrate(cfg.bus.owners, cfg.bus.routes)
    finally:
        machine.release()
    typer.echo(f"Migrated {len(migrated)} entries; bus {protocol.ready()['uuid']}")


@bus_app.command("endpoint", hidden=True)
def bus_endpoint(
    root: Path,
    retain_bytes: int = 400_000_000_000,
    deadline: float = 3600,
    inactivity: float = 120,
    handshake: float = 30,
):
    """Serve one bounded transfer session; never takes the machine lock.

    With [bus] release_after in this machine's config, retention follows its
    gates and [build] retain_gb cap, and --retain-bytes, which a peer passes
    from its config, is ignored. Without it (or without a config file) the
    peer's budget applies as before. Opens no database.
    """
    import sys
    from .config import _DEFAULT_CONFIG_PATH
    from .retention import Policy
    from .transfer import serve

    if not _DEFAULT_CONFIG_PATH.exists():
        policy = Policy(retain_bytes=retain_bytes)
        cfg = None
    else:
        cfg = _load_config(None)
        # Ungated, the peer's budget applies as it always did; gated, this
        # machine's cap and gates do.
        policy = Policy(cfg) if Policy(cfg).gated else Policy(retain_bytes=retain_bytes)
    if (
        cfg is not None
        and cfg.bus is not None
        and cfg.bus.release_after
        and cfg.bus.root != root.expanduser().resolve()
    ):
        typer.echo(
            f"Error: endpoint root {root} is not this machine's bus root "
            f"{cfg.bus.root}, whose gates it would release by",
            err=True,
        )
        raise typer.Exit(1)
    serve(
        root,
        sys.stdin.fileno(),
        sys.stdout.fileno(),
        retain_bytes,
        deadline=deadline,
        inactivity=inactivity,
        handshake=handshake,
        policy=policy,
    )


@app.command("transfer")
def transfer(config: Optional[Path] = typer.Option(None), once: bool = False):
    """Transfer owned artifacts independently of building and benchmarking."""
    from .transfer import Coordinator

    cfg = _load_config(config)
    if cfg.bus is None or not cfg.bus.routes:
        raise typer.BadParameter("transfer requires [[bus.routes]]")
    log = EventLog("transfer")
    report_lock_holds("transfer", log.warning)
    stopped = _shutdown_flag("transfer", log=log)
    health = uptime_monitor(cfg, "transfer", log)
    if not once:
        health.start()
    try:
        success = Coordinator(cfg, log=log, health=health).run(
            once=once, should_stop=stopped
        )
    except (OSError, RuntimeError) as exc:
        log.error(f"Transfer failed: {exc}")
        health.result("transfer", False, str(exc))
        raise typer.Exit(1)
    finally:
        health.close()
        log.close()
    if once and not success:
        raise typer.Exit(1)


@app.command("kumatest")
def kumatest(
    services: Annotated[
        Optional[list[str]],
        typer.Argument(help="Daemons to test (default: every one with a URL)"),
    ] = None,
    down: bool = typer.Option(False, "--down", help="Push down instead of up"),
    config: Optional[Path] = typer.Option(None),
):
    """Send a test push to the [uptime] monitors."""
    from .config import UPTIME_SERVICES
    from .uptime import push

    cfg = _load_config(config)
    for name in services or ():
        if name not in UPTIME_SERVICES:
            raise typer.BadParameter(
                f"{name!r} is not one of {', '.join(UPTIME_SERVICES)}"
            )
    targets = [
        (name, getattr(cfg.uptime, name)) for name in services or UPTIME_SERVICES
    ]
    if not services:
        targets = [(name, url) for name, url in targets if url]
        if not targets:
            typer.echo("Error: no [uptime] URLs configured", err=True)
            raise typer.Exit(1)
    failed = False
    for name, url in targets:
        error = (
            push(url, not down, "test from slipstream kumatest") if url else "no URL"
        )
        typer.echo(f"{name}: {error or 'ok'}")
        failed = failed or error is not None
    if failed:
        raise typer.Exit(1)


@app.command("archive")
def archive(config: Optional[Path] = typer.Option(None), once: bool = False):
    """Keep every build on the [bus.archive] target, on its own schedule.

    Takes no machine lock: like transfer, a run is disk and network I/O.
    --once archives every engine now, regardless of the schedule.
    """
    from .archive import Archiver

    cfg = _load_config(config)
    if cfg.bus is None or cfg.bus.archive is None:
        raise typer.BadParameter("archive requires a [bus.archive] section")
    log = EventLog("archive")
    report_lock_holds("archive", log.warning)
    stopped = _shutdown_flag("archive", log=log)
    health = uptime_monitor(cfg, "archive", log)
    if not once:
        health.start()
    try:
        success = Archiver(cfg, log=log, health=health).run(
            once=once, should_stop=stopped
        )
    except (OSError, RuntimeError) as exc:
        log.error(f"Archive failed: {exc}")
        health.result("archive", False, str(exc))
        raise typer.Exit(1)
    finally:
        health.close()
        log.close()
    if once and not success:
        raise typer.Exit(1)


@bus_app.command("subscribe")
def bus_subscribe(
    root: Annotated[Path, typer.Argument(help="Bus root on this machine")],
    engine: Annotated[
        list[str], typer.Option("--engine", help="Engine to watch; repeatable")
    ],
    role: str = "bench",
):
    """Stream build-directory changes as JSON lines (macOS/BSD)."""
    import sys

    from .notifications import serve

    if any(not name or name in (".", "..") or "/" in name for name in engine):
        raise typer.BadParameter("engine must be a directory name")
    should_stop = _shutdown_flag("subscription", log=EventLog("transfer"))
    try:
        serve(root, engine, should_stop, sys.stdout, sys.stdin.fileno(), role=role)
    except EOFError:
        pass
    except BrokenPipeError:
        # The SSH client went away. Avoid a second flush at interpreter exit.
        import os

        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
    except (OSError, RuntimeError) as exc:
        typer.echo(f"Subscription failed: {exc}", err=True)
        raise typer.Exit(1)


@bus_app.command("status")
def bus_status(
    engines: Annotated[
        Optional[list[str]], typer.Argument(help="Engines (default: all configured)")
    ] = None,
    config: Optional[Path] = typer.Option(None, help="User config path"),
):
    """Report what the bus and this machine's bench state look like."""
    from .status import collect_status, render

    cfg = _load_config(config)
    for name in engines or []:
        if name not in cfg.engines:
            typer.echo(f"Error: engine '{name}' not configured.", err=True)
            raise typer.Exit(1)
    # Policy status must also work on a fresh host without creating a DB.
    store = _open_readonly_store(cfg)
    try:
        render(
            collect_status(
                cfg,
                store,
                engines,
                str(config or "~/.config/slipstream/config.toml"),
            ),
            typer.echo,
        )
    finally:
        if store is not None:
            store.close()


@bus_app.command("gc")
def bus_gc(
    config: Optional[Path] = typer.Option(None, help="User config path"),
):
    """Delete blobs nothing names, left by a crash mid-publish or mid-prune.

    Takes the machine lock: an unreferenced blob is also what a build in
    progress looks like from outside, both while zstd is writing its tmp file
    and in the window between the blobs landing and their entry being written.
    """
    from .bus import Bus
    from .lock import EXIT_BUSY, LockBusy, MachineLock

    cfg = _load_config(config)
    if cfg.bus is None:
        typer.echo("Error: no [bus] section in config.", err=True)
        raise typer.Exit(1)
    lock = MachineLock("bus gc")
    try:
        lock.acquire(wait=False)
    except LockBusy as e:
        typer.echo(f"Error: {e}", err=True)
        typer.echo(
            "Run 'slipstream bus pause' to have the daemons stand down.", err=True
        )
        raise typer.Exit(EXIT_BUSY)
    try:
        removed = Bus(cfg.bus.root).gc()
    finally:
        lock.release()
    for path in removed:
        typer.echo(f"  removed {path}")
    typer.echo(f"{len(removed)} unreferenced files removed.")


@bus_app.command("pause")
def bus_pause(
    ttl: str = typer.Option(
        "4h", help="How long the pause lasts before it expires on its own"
    ),
):
    """Ask the daemons to stop taking the machine lock, so an operator can.

    It does not preempt: whoever holds the lock keeps it until the commit it
    is working on is finished, which can be hours.
    """
    from .lock import pause as do_pause

    until = do_pause(_parse_interval(ttl))
    typer.echo(
        f"Paused until {time_mod.strftime('%H:%M', time_mod.localtime(until))}. "
        "Run 'slipstream bus resume' when done."
    )


@bus_app.command("resume")
def bus_resume():
    """Let the daemons take the machine lock again."""
    from .lock import paused_until, resume as do_resume

    was = paused_until()
    do_resume()
    typer.echo("Resumed." if was else "Was not paused.")


@app.command()
def config():
    """Print the config template."""
    from importlib.resources import files as pkg_files

    typer.echo(
        (pkg_files("slipstream.data") / "config.toml.example").read_text(),
        nl=False,
    )


@app.command()
def push(
    engines: Annotated[
        Optional[list[str]],
        typer.Argument(help="Engines to push (default: all configured)"),
    ] = None,
    config: Optional[Path] = typer.Option(None, help="User config path"),
    log_file: Optional[Path] = typer.Option(
        None, "--log-file", help="Rotating plain event log (default: stderr)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print CSV to stdout"),
    rebuild: bool = typer.Option(
        False,
        "--rebuild",
        help="Re-send the full history; spanner targets wipe this bot first",
    ),
    probe: bool = typer.Option(
        False,
        "--probe",
        help="Send an empty push through every target to verify them; marks nothing",
    ),
):
    """Push unpushed scores to the configured push targets."""
    import subprocess

    from .push import build_export_csv, probe as do_probe, push as do_push

    cfg = _load_config(config)
    if not cfg.push:
        typer.echo("Error: no [push] section in config.", err=True)
        raise typer.Exit(1)

    if probe:
        events = EventLog("push", log_file)
        try:
            do_probe(
                cfg.push,
                events,
                state_dir=cfg.out_dir / "delivery",
                settings=cfg.delivery,
            )
        except Exception as e:
            events.error(f"Probe failed: {e}")
            raise typer.Exit(1)
        finally:
            events.close()
        return

    engine_names = engines or list(cfg.engines.keys())
    # Push now writes to push_state on success; open the store read/write so
    # the backup hook runs and mark_pushed() persists.
    store = _open_store(cfg)

    if dry_run:
        for name in engine_names:
            csv_data, count = build_export_csv(
                store, name, cfg.platform, cfg.valid_names_by_suite
            )
            if csv_data:
                typer.echo(csv_data, nl=False)
            typer.echo(f"# {name}: {count} rows", err=True)
        store.close()
        return

    events = EventLog("push", log_file)
    try:
        n = do_push(
            store,
            engine_names,
            cfg.push,
            cfg.valid_names_by_suite,
            cfg.platform,
            rebuild=rebuild,
            log=events,
            settings=cfg.delivery,
            state_dir=cfg.out_dir / "delivery",
            should_stop=_shutdown_flag("delivery unit", log=events),
        )
        typer.echo(f"Pushed {n} scores")
    except (subprocess.SubprocessError, OSError, ValueError, RuntimeError) as e:
        events.error(f"Push failed: {e}")
        raise typer.Exit(1)
    finally:
        store.close()
        events.close()


@app.command(name="host")
def host_cmd(
    apply: bool = typer.Option(
        False, "--apply", help="Apply the settings; prompts for sudo"
    ),
    restore: bool = typer.Option(
        False, "--restore", help="Restore the settings saved by the last --apply"
    ),
    raw: bool = typer.Option(
        False, "--raw", help="Dump the command output the report is parsed from"
    ),
    config: Optional[Path] = typer.Option(None, help="User config path"),
):
    """Check (or configure) this machine's power state for unattended benchmarking."""
    import subprocess

    from . import host as host_mod

    cfg = _load_config(config)
    if not host_mod.is_macos():
        typer.echo("Nothing to check: host power settings are macOS-only.")
        return

    backup = cfg.metadata_dir / "host_settings.bak.json"
    state = host_mod.read_state()

    if raw:
        for name, text in state.raw.items():
            typer.echo(f"--- {name} ---")
            typer.echo(text, nl=False)
        return

    if apply and restore:
        typer.echo("Error: --apply and --restore are mutually exclusive.", err=True)
        raise typer.Exit(1)

    if apply or restore:
        if restore:
            if not backup.exists():
                typer.echo(f"Error: no saved settings at {backup}.", err=True)
                raise typer.Exit(1)
            cmds = host_mod.restore_commands(host_mod.load_snapshot(backup))
        else:
            host_mod.save_snapshot(backup, state)
            typer.echo(f"Saved current settings to {backup}")
            cmds = host_mod.apply_commands(state)

        # A key this hardware rejects must not cost the settings after it;
        # what actually took effect is decided by the re-read below.
        failed = []
        for cmd in cmds:
            typer.echo(f"  $ {' '.join(cmd)}")
            try:
                returncode = subprocess.run(cmd).returncode
            except OSError as e:
                typer.echo(f"    {e}", err=True)
                returncode = -1
            # `defaults delete` exits non-zero when the key is already absent,
            # which for a restore is the wanted end state, not a failure. The
            # common case is a machine that never had the key set.
            if returncode != 0 and "delete" not in cmd:
                failed.append(" ".join(cmd))
        # pmset accepts settings the hardware does not implement and silently
        # does nothing, so the report below is built from state read afterwards.
        state = host_mod.read_state()
        typer.echo("")
        for cmd in failed:
            typer.echo(f"Warning: failed: {cmd}", err=True)

    results = host_mod.checks(state)
    host_mod.report(state, results, lambda msg: typer.echo(msg))
    if host_mod.failures(results):
        raise typer.Exit(1)
