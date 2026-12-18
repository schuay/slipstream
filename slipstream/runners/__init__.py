# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

from .base import (
    Log,
    Progress,
    RunRequest,
    RunResult,
    Runner,
    geomean_overall,
    suite_cfg_hash,
)
from .browser import BrowserRunner, Command, Verdict
from .chromium import ChromiumRunner
from .safari import SafariRunner
from .server import BenchServer
from .shell import ShellRunner
from .walkman import WalkmanRunner

__all__ = [
    "BenchServer",
    "BrowserRunner",
    "ChromiumRunner",
    "Command",
    "Log",
    "Progress",
    "RunRequest",
    "RunResult",
    "Runner",
    "SafariRunner",
    "ShellRunner",
    "Verdict",
    "WalkmanRunner",
    "geomean_overall",
    "runner_for",
    "suite_cfg_hash",
]


def runner_for(runtime: str, *, log: Log, progress: Progress) -> Runner:
    """The runner for an engine's ``runtime``.

    The runtimes the config accepts and the ones this can drive are two
    lists on purpose: an engine whose runtime is known but not yet driven is
    a configuration this box cannot bench, which is this error, not a
    rejected config file.
    """
    if runtime == "shell":
        return ShellRunner(log=log, progress=progress)
    if runtime == "chromium":
        return ChromiumRunner(log=log, progress=progress)
    if runtime == "safari":
        return SafariRunner(log=log, progress=progress)
    if runtime == "walkman":
        return WalkmanRunner(log=log, progress=progress)
    raise ValueError(f"no runner for runtime {runtime!r}")
