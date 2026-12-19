# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

"""The walkman runtime: V8's tape player, one tape per invocation."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..service_logging import error

from ..config import EngineConfig
from ..models import Score
from .base import Log, Progress, RunRequest, RunResult, cfg_digest
from .shell import ShellRunner, wrapper_argv

# The player's summary line, one per iteration:
#   walkman[1/1] sync=drain OK: ops=1 callbacks=2 main_active_ms=3.000 ...
_SUMMARY_RE = re.compile(r"^walkman\[\d+/\d+\] .* OK: (.*)$")
_FIELD_RE = re.compile(r"(\w+)=([0-9.]+)")
# main_active_ms is the headline: the time the main thread spent in V8,
# without the waits the player inserts to keep background work in step.
METRICS = {
    "main_active_ms": "Total-Time",
    "sync_wait_ms": "Sync-Wait-Time",
    "wall_ms": "Wall-Time",
    "total_cpu_ms": "CPU-Time",
}


def parse_summary(stdout: str) -> dict[str, float] | None:
    """The metrics of a tape's one summary line, or None.

    None unless there is exactly one line carrying every metric: a player
    asked for several iterations prints several, and which of them is the
    measurement is not this parser's to pick.
    """
    lines = [m for line in stdout.splitlines() if (m := _SUMMARY_RE.match(line))]
    if len(lines) != 1:
        return None
    fields = dict(_FIELD_RE.findall(lines[0].group(1)))
    try:
        return {metric: float(fields[key]) for key, metric in METRICS.items()}
    except (KeyError, ValueError):
        return None


class WalkmanRunner:
    def __init__(self, *, log: Log, progress: Progress):
        self._log = log
        self._progress = progress
        self._shell = ShellRunner(log=log, progress=progress)

    def cfg_hash(self) -> str:
        return cfg_digest(
            "walkman",
            "caffeinate -im; timeout <bench.timeout>",
            "<binary> <flags> <bench.dir>/<name><bench.tape_suffix>",
            "scores: the summary line, "
            + " ".join(f"{key}={metric}" for key, metric in METRICS.items()),
            "no Overall",
        )

    def host_env(self, engine: EngineConfig, run_root: Path) -> dict[str, str]:
        return {}

    def run(self, req: RunRequest) -> RunResult:
        """Play every tape of the suite once.

        All or nothing: the tapes that played before a failure are not
        reported, as a run with fewer tapes is what a changed tape set looks
        like. No ``Overall`` either; the tape set changes over time, and the
        suite total is chained across the changes where the series is read.
        """
        binary = req.engine.resolve_binary(req.run_root)
        bench = req.bench
        suite = req.spec.suite
        stdout_file = req.artifact("stdout", "txt")
        stderr_file = req.artifact("stderr", "txt")
        missing = [n for n in bench.names if not bench.tape_path(n).is_file()]
        if missing:
            # Before the first tape plays: the run is lost either way.
            self._log(error(f"    No tape in {bench.dir} for: {', '.join(missing)}"))
            return RunResult(False, [])
        scores: list[Score] = []
        with open(stdout_file, "w") as out_f, open(stderr_file, "w") as err_f:
            for i, name in enumerate(bench.names):
                if i % 5 == 0:
                    self._progress()
                label = f"{suite}/{name}"
                out_f.write(f"# {name}\n")
                out_f.flush()
                start = os.fstat(out_f.fileno()).st_size
                argv = [
                    *wrapper_argv(bench.timeout),
                    str(binary),
                    *req.spec.flags,
                    str(bench.tape_path(name)),
                ]
                if not self._shell.exec(
                    argv, bench.dir, os.environ.copy(), out_f, err_f, stderr_file, label
                ):
                    return RunResult(False, [])
                # The child wrote through the shared descriptor; move past it.
                out_f.seek(0, os.SEEK_END)
                with open(stdout_file) as f:
                    f.seek(start)
                    metrics = parse_summary(f.read())
                if metrics is None:
                    self._log(error(f"    No single summary line [{label}]"))
                    return RunResult(False, [])
                scores.extend(
                    Score(suite, req.spec.variant, name, metric, req.run, value)
                    for metric, value in metrics.items()
                )
        return RunResult(True, scores)
