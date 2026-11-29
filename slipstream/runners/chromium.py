# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

"""Chromium: the built bundle from the run root, a fresh profile per run."""

from __future__ import annotations

import shutil
import signal
import tempfile
from pathlib import Path

from ..config import EngineConfig
from ..hostapp import bundle_of, describe
from .base import RunRequest
from .browser import BrowserRunner, Command

# What every Chromium run gets, before the [[run]] flags. A change here is
# a change to every chrome series, and shows up in provenance as such.
#
# The field-trial pair is the one that matters for the numbers. A
# non-branded build applies fieldtrial_testing_config.json by default,
# and that file moves with the tree, so a series would otherwise record
# experiment churn as engine changes; --disable-field-trial-config turns
# it off (--enable-benchmarking used to imply that, and since M139 does
# not). --enable-benchmarking is still benchmarking mode: no updater,
# metrics, Chrome Labs, model downloads. The background pair keeps the
# page at full speed if the window is ever not in front.
# Crossbench limits its temporary suppression switches (search engine
# choice, model downloads, crashpad metrics, translate trigger) to the
# milestones that need them; none apply to current trunk, so neither are
# they passed here.
#
# The window size is crossbench's default viewport. Headless's own default
# is 800x600, which is exactly Speedometer's workload frame with no room
# for the page around it; a clipped frame changes the layout and paint
# being measured. JetStream does not care, but it gets the same window
# so that one chrome launch serves both suites.
#
# --use-mock-keychain keeps the Safe Storage key in memory. Otherwise a
# build reads it from the login keychain at startup, and a build whose ad
# hoc signature the item's access list does not name blocks on the
# keychain access prompt before it loads the page.
CHROMIUM_FLAGS = (
    "--headless=new",
    "--window-size=1500,1000",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-field-trial-config",
    "--enable-benchmarking",
    "--disable-component-update",
    "--disable-sync",
    "--disable-background-networking",
    "--disable-extensions",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
    "--disable-backgrounding-occluded-windows",
    "--use-mock-keychain",
)


class ChromiumRunner(BrowserRunner):
    runtime = "chromium"
    # On macOS SIGTERM takes Chromium's SessionEnding path, which exits
    # immediately without running the code-sign clone manager's destructor.
    # SIGINT runs normal shutdown and launches the clone cleanup helper.
    shutdown_signal = signal.SIGINT

    def __init__(self, **kw):
        super().__init__(**kw)
        self._profile: str | None = None

    def conventions(self) -> tuple[str, ...]:
        return ("--user-data-dir=<fresh per run>", *CHROMIUM_FLAGS)

    def host_env(self, engine: EngineConfig, run_root: Path) -> dict[str, str]:
        # The bundle is the artifact, so this names the build itself; it is
        # here so a chrome row reads like a safari row.
        app = bundle_of(engine.resolve_binary(run_root))
        return {"host_app": describe(app)} if app else {}

    def command(self, req: RunRequest, url: str) -> Command:
        # A fresh profile per run: no cache, no state from the previous
        # commit, and nothing a crashed run leaves behind.
        self._profile = tempfile.mkdtemp(prefix="slipstream-chromium-")
        argv = [
            str(req.engine.resolve_binary(req.run_root)),
            f"--user-data-dir={self._profile}",
            *CHROMIUM_FLAGS,
            *req.spec.flags,
            url,
        ]
        return Command(argv)

    def cleanup(self, req: RunRequest) -> None:
        if self._profile is not None:
            shutil.rmtree(self._profile, ignore_errors=True)
            self._profile = None
