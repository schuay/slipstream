# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import platform
import subprocess
import time
from collections import namedtuple
from contextlib import contextmanager
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from .service_logging import EventLog, message, warning, error, prefixed

from .admission import Admission, AdmissionStopped, CollectionResult, StopReason
from . import host
from .commit_filter import V8CommitFilter
from .config import Config, EngineConfig, RunSpec
from .lock import MachineLock
from .hooks import HookError, Hooks
from .models import CommitKey
from .runners import RunRequest, RunResult, Runner, runner_for, suite_cfg_hash
from .store import CommitIdCollision, CommitStore


class FetchError(RuntimeError):
    """A git fetch failed, so the remote frontier cannot be trusted.

    Raised rather than returned so callers can't confuse it with the
    legitimate "no commits yet" case.
    """


# What one commit's benchmark session produced. ``scores`` is the total number
# of score rows parsed across every run and config; zero means the commit was
# not measured at all, which no count of configs can express.
BenchOutcome = namedtuple("BenchOutcome", ["configs_ok", "configs_total", "scores"])


# Which build step failed. "compile" is the commit's fault; every other kind
# is infrastructure, to be retried without advancing the frontier.
BuildStepError = namedtuple("BuildStepError", ["kind", "returncode"])

# Engines built from V8's own tree, whose commits V8CommitFilter can judge.
_V8_TREE_ENGINES = ("v8", "v8_walkman")

_HASH_RE = re.compile(r"[0-9a-f]{40}")


def outcome_status(outcome: BenchOutcome) -> str:
    if outcome.scores == 0:
        return "failed"
    return "ok" if outcome.configs_ok == outcome.configs_total else "partial"


class BenchCollector:
    def __init__(
        self,
        config: Config,
        dry_run: bool = False,
        verbose: bool = False,
        *,
        role: str = "bench",
        wait_for_lock: bool = False,
        backup: bool = True,
    ):
        """``role`` names this process in the machine lock file.

        ``wait_for_lock`` distinguishes a daemon, which waits out its peer,
        from an ad-hoc command, which reports the holder and gives up rather
        than blocking for hours behind a bench. ``backup`` is off for reporting
        commands, which should not snapshot the db and rotate its backups on
        every run; they still open it read/write, because they read columns a
        db that predates them does not have.
        """
        self.cfg = config
        self.dry_run = dry_run
        self.verbose = verbose
        self.lock = MachineLock(role)
        self.wait_for_lock = wait_for_lock
        self.hooks = Hooks(config.config_path, dry_run=dry_run, log=self._log)
        self.cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = (
            self.cfg.logs_dir / f"bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        self.output = EventLog(
            role, mirror_path=None if self.dry_run else self.log_file
        )
        self.store = CommitStore(
            self.cfg.metadata_dir / "slipstream.db",
            bot=self.cfg.bot_name,
            backup=backup,
        )
        # Before every measurement; a seam so tests do not read pmset.
        self.cool_down: Callable[[Callable[[str], None]], float] = host.cool_down
        self._commit_relevance: dict[tuple, bool] = {}
        # suite -> (the tapes' sizes and mtimes, the digest read at those)
        self._tape_revs: dict[str, tuple[list, str]] = {}

    def _log(self, text):
        self.output(text)

    def _run(
        self,
        cmd: str,
        cwd: Path | None = None,
        env: dict | None = None,
        capture: bool = False,
        caffeinate: bool = True,
    ) -> subprocess.CompletedProcess:
        if caffeinate and not self.dry_run and platform.system() == "Darwin":
            cmd = f"caffeinate -im {cmd}"
        if self.dry_run and not capture:
            self._log(message(("Would run: ", "yellow"), cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        deadline = getattr(self, "_read_deadline", None)
        if self.verbose and deadline is None:
            self._log(message((f"$ {cmd}", "dim")))
        # An unattended collector has nobody to answer a git credential prompt,
        # and a blocked git blocks the whole watch loop. Fail fast instead.
        child_env = dict(os.environ if env is None else env)
        child_env.setdefault("GIT_TERMINAL_PROMPT", "0")
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("backlog scan exceeded its time budget")
            argv = shlex.split(cmd)
            if argv[0] != "git" or argv[1] not in {
                "log",
                "show",
                "diff-tree",
                "merge-base",
                "cat-file",
                "rev-parse",
            }:
                raise ValueError("backlog scan attempted a non-read-only command")
            result = subprocess.run(
                argv,
                cwd=cwd,
                env=child_env,
                capture_output=True,
                text=True,
                timeout=remaining,
            )
            if result.returncode and not (
                argv[1] in {"cat-file", "merge-base"} and result.returncode == 1
            ):
                raise ValueError(f"backlog git read failed: {result.stderr.strip()}")
            return result
        return subprocess.run(
            cmd, shell=True, cwd=cwd, env=child_env, capture_output=capture, text=True
        )

    @contextmanager
    def read_budget(self, seconds):
        """Bound optional backlog reads without changing normal selection."""
        previous = getattr(self, "_read_deadline", None)
        self._read_deadline = time.monotonic() + seconds
        try:
            yield
        finally:
            self._read_deadline = previous

    # --- Commit resolution ---

    def _commit_hash_from_id(self, engine: EngineConfig, commit_id: int) -> str:
        src = engine.require_src_dir()
        # The capture group becomes the literal id. git's --grep is a substring
        # match, so #5003 alone would also find #50031 and, newest first,
        # return it: when nothing follows the group, close the id with a
        # non-digit or end of line. When the pattern goes on (jsc's `@`), that
        # tail already delimits it, and a boundary in front of it would eat
        # the character the tail then fails to find. ERE for the alternation;
        # the bundled patterns read the same either way.
        group = re.search(r"\(\[0-9\](?:[+?]|\{6\})\)", engine.id_regex)
        if group is None:
            grep_pattern = engine.id_regex
        else:
            tail = engine.id_regex[group.end() :]
            literal = str(commit_id) if tail else f"{commit_id}([^0-9]|$)"
            grep_pattern = engine.id_regex[: group.start()] + literal + tail
        res = self._run(
            f"git log origin/main --pretty=format:%H --extended-regexp"
            f' --grep="{grep_pattern}" -n 5',
            cwd=src,
            capture=True,
            caffeinate=False,
        )
        # Bounded so git stops at the first hits rather than walking all of
        # history, and verified so the pattern's precision is not the contract.
        for candidate in res.stdout.split():
            if self._commit_id_from_hash(engine, candidate) == str(commit_id):
                return candidate
        return ""

    def _commit_id_from_hash(
        self, engine: EngineConfig, commit_hash: str
    ) -> str | None:
        res = self._run(
            f"git show -s {commit_hash}",
            cwd=engine.require_src_dir(),
            capture=True,
            caffeinate=False,
        )
        # Use the last match: reverts/relands copy the original commit message, so
        # the commit's own ID always appears last.
        matches = re.findall(engine.id_regex, res.stdout, re.MULTILINE)
        return matches[-1] if matches else None

    _METADATA_FORMAT = "%H|%cs|%ct|%s|%b%n--END-COMMIT--"

    def commit_is_relevant(
        self, engine: EngineConfig, commit_hash: str, *, build_engine=None
    ) -> bool:
        """Whether a V8 commit changes inputs this benchmark build measures.

        Unknown changes and failed reads are measured. The outer engine's GN
        args govern V8 when it is built inside Chromium.
        """
        if engine.name not in _V8_TREE_ENGINES:
            return True
        build_engine = build_engine or engine
        key = (engine.src_dir, commit_hash, build_engine.gn_args, self.cfg.platform)
        if key in self._commit_relevance:
            return self._commit_relevance[key]
        sha = shlex.quote(commit_hash)
        changes = self._run(
            f"git diff-tree --root --no-commit-id --name-only --no-renames -r -z {sha}",
            cwd=engine.require_src_dir(),
            capture=True,
            caffeinate=False,
        )
        if changes.returncode:
            return True
        paths = [p for p in changes.stdout.split("\0") if p]
        policy = V8CommitFilter(build_engine.gn_args or "", self.cfg.platform)
        relevant = not paths
        for path in paths:
            if policy.ignores_path(path):
                continue
            if path == "DEPS":
                versions = [
                    self._run(
                        f"git show {sha}{suffix}:DEPS",
                        cwd=engine.require_src_dir(),
                        capture=True,
                        caffeinate=False,
                    )
                    for suffix in ("^", "")
                ]
                if all(
                    v.returncode == 0 for v in versions
                ) and policy.ignores_deps_change(
                    versions[0].stdout, versions[1].stdout
                ):
                    continue
            relevant = True
            break
        self._commit_relevance[key] = relevant
        return relevant

    def _parse_commit_metadata(self, engine: EngineConfig, raw: str) -> dict | None:
        """One --END-COMMIT-- record into a commit dict, or None if it has no id."""
        parts = raw.strip().split("|", 4)
        if len(parts) < 5:
            return None
        commit_hash, date_str, ts, subject, body = parts
        # Use the last match: reverts and relands copy the original commit
        # message, so the commit's own id always appears last.
        matches = re.findall(engine.id_regex, subject + "\n" + body, re.MULTILINE)
        if not matches:
            return None
        return {
            "hash": commit_hash,
            "commit_id": int(matches[-1]),
            "date": date_str,
            "timestamp": int(ts),
            "title": subject.replace('"', ""),
        }

    def next_commit_after(self, engine: EngineConfig, commit_id: int) -> dict | None:
        """The oldest commit above ``commit_id`` that touches this engine.

        For the builder, which walks history itself rather than reading what
        this machine has benched. Honours path_filter, so jsc does not build a
        commit that changed nothing it measures.
        """
        return next(self.commits_after(engine, commit_id), None)

    def commits_after(self, engine: EngineConfig, commit_id: int, *, start_hash=None):
        """Eligible history in build order, read once for selection or counting."""
        src = engine.require_src_dir()
        start_hash = start_hash or self._commit_hash_from_id(engine, commit_id)
        if not start_hash:
            raise ValueError(f"cannot resolve {engine.name} commit {commit_id}")
        path_filter = engine.path_filter or ""
        res = self._run(
            f'git log --reverse --pretty=format:"{self._METADATA_FORMAT}"'
            f" {start_hash}..origin/main -- {path_filter}",
            cwd=src,
            capture=True,
            caffeinate=False,
        )
        for raw in res.stdout.split("--END-COMMIT--"):
            if not raw.strip():
                continue
            commit = self._parse_commit_metadata(engine, raw)
            if (
                commit
                and commit["commit_id"] > commit_id
                and self.commit_is_relevant(engine, commit["hash"])
            ):
                yield commit
                commit_id = commit["commit_id"]

    def commit_metadata_for_id(
        self, engine: EngineConfig, commit_id: int
    ) -> dict | None:
        """Full metadata for one commit id, resolved from the checkout."""
        commit_hash = self._commit_hash_from_id(engine, commit_id)
        if not commit_hash:
            return None
        res = self._run(
            f'git log -1 --pretty=format:"{self._METADATA_FORMAT}" {commit_hash}',
            cwd=engine.require_src_dir(),
            capture=True,
            caffeinate=False,
        )
        return self._parse_commit_metadata(engine, res.stdout)

    # --- Commit list & metadata ---

    def get_commit_list(
        self,
        engine: EngineConfig,
        start_id: int,
        end_id: int,
        include_start: bool = True,
    ) -> list[dict]:
        src = engine.require_src_dir()
        start_hash = self._commit_hash_from_id(engine, start_id)
        end_hash = self._commit_hash_from_id(engine, end_id)
        if not start_hash or not end_hash:
            raise ValueError(f"Could not resolve hashes for range {start_id}..{end_id}")

        path_filter = engine.path_filter or ""
        res = self._run(
            f'git log --reverse --pretty=format:"%H %s" {start_hash}..{end_hash} {path_filter}',
            cwd=src,
            capture=True,
            caffeinate=False,
        )
        commits = []
        for line in res.stdout.strip().splitlines():
            if not line:
                continue
            parts = line.split(" ", 1)
            if not self.commit_is_relevant(engine, parts[0]):
                continue
            commits.append(
                {"hash": parts[0], "title": parts[1] if len(parts) > 1 else ""}
            )

        if include_start:
            # Prepend the start commit itself
            res_start = self._run(
                f'git log --pretty=format:"%H %s" -1 {start_hash}',
                cwd=src,
                capture=True,
                caffeinate=False,
            )
            if res_start.stdout.strip():
                parts = res_start.stdout.strip().split(" ", 1)
                commits.insert(
                    0, {"hash": parts[0], "title": parts[1] if len(parts) > 1 else ""}
                )

        self.store.insert_commits(engine.name, commits)
        return commits

    def populate_commit_metadata(self, engine: EngineConfig, commits: list[dict]):
        """Extract and cache commit metadata (IDs, dates, titles) in the DB."""
        hashes = [c["hash"] for c in commits]
        if not hashes:
            return
        src = engine.require_src_dir()

        missing = self.store.count_missing_metadata(engine.name, hashes)
        if missing:
            self._log(
                f"Extracting metadata for {missing}/{len(hashes)} commits "
                f"(rest already cached)..."
            )
            start_hash, end_hash = hashes[0], hashes[-1]
            res = self._run(
                f"git log {start_hash}^..{end_hash}"
                f' --pretty=format:"{self._METADATA_FORMAT}"',
                cwd=src,
                capture=True,
                caffeinate=False,
            )

            for raw in res.stdout.strip().split("--END-COMMIT--"):
                if not raw.strip():
                    continue
                commit = self._parse_commit_metadata(engine, raw)
                if commit is None:
                    self._log(
                        warning(f"no commit ID found in {raw.strip()[:8]}, skipping.")
                    )
                    continue
                self.store.update_commit_metadata(
                    engine.name,
                    commit["hash"],
                    commit["commit_id"],
                    commit["date"],
                    commit["timestamp"],
                    commit["title"],
                )
            self.store.conn.commit()
        else:
            self._log(f"Using cached metadata for all {len(hashes)} commits")

    # --- Build ---

    def _patched_commit(
        self, engine: EngineConfig, commit_hash: str, log: Path | None
    ) -> str | None:
        """A commit holding ``commit_hash`` with ``patch_ref`` merged onto it.

        Built in the object database, not in the tree: checking out one
        patched commit after another then rewrites only the files upstream
        changed between them, where applying the patch to a fresh checkout
        would touch the patch's files on every commit and rebuild whatever
        includes them. None if the ref cannot be had or no longer merges;
        the remedy for the latter is a newer ``patch_ref``.
        """
        src = engine.require_src_dir()
        ref = engine.patch_ref
        # A fixed identity and date for commit-tree: the same inputs give the
        # same commit, and the box needs no git identity of its own.
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "slipstream",
            "GIT_AUTHOR_EMAIL": "slipstream@localhost",
            "GIT_AUTHOR_DATE": "@0 +0000",
            "GIT_COMMITTER_NAME": "slipstream",
            "GIT_COMMITTER_EMAIL": "slipstream@localhost",
            "GIT_COMMITTER_DATE": "@0 +0000",
        }

        def git(args: str, expected: bool = False):
            res = self._run(
                f"git {args}", cwd=src, env=env, capture=True, caffeinate=False
            )
            if res.returncode != 0 and not expected and log is not None:
                with open(log, "a") as f:
                    f.write(f"$ git {args}\n{res.stdout}{res.stderr}\n")
            return res

        def fail(what: str) -> None:
            self._log(error(f"  patch_ref {ref}: {what}"))

        patch = git(f"rev-parse --verify --quiet {ref}^{{commit}}", expected=True)
        if patch.returncode != 0:
            # A hash is fetched as such; it has no ref to land in.
            refspec = ref if _HASH_RE.fullmatch(ref) else f"+{ref}:{ref}"
            if git(f"fetch origin {refspec}").returncode != 0:
                fail("cannot be fetched from origin")
                return None
            patch = git(f"rev-parse --verify {ref}^{{commit}}")
            if patch.returncode != 0:
                fail("is not a commit")
                return None
        patch_hash = patch.stdout.strip()
        tree = git(
            f"merge-tree --write-tree --merge-base={patch_hash}^ "
            f"{commit_hash} {patch_hash}"
        )
        if tree.returncode != 0:
            # 1 is a conflict; anything else, merge-tree itself failed.
            fail(
                f"does not merge onto {commit_hash[:8]}"
                if tree.returncode == 1
                else f"merge-tree failed (exit {tree.returncode})"
            )
            return None
        commit = git(
            f"commit-tree {tree.stdout.split()[0]} -p {commit_hash} "
            f"-m {shlex.quote(f'{commit_hash} with {patch_hash}')}"
        )
        if commit.returncode != 0:
            fail("commit-tree failed")
            return None
        return commit.stdout.strip()

    def _apply_pre_build_patches(self, engine: EngineConfig):
        """Replace GCC_TREAT_WARNINGS_AS_ERRORS=YES with NO in xcconfig files."""
        src = engine.require_src_dir()
        if self.dry_run:
            self._log(
                message(
                    ("Would patch: ", "yellow"), ", ".join(engine.pre_build_patches)
                )
            )
            return
        for rel_path in engine.pre_build_patches:
            path = src / rel_path
            if path.exists():
                text = path.read_text()
                patched = text.replace(
                    "GCC_TREAT_WARNINGS_AS_ERRORS = YES",
                    "GCC_TREAT_WARNINGS_AS_ERRORS = NO",
                )
                if patched != text:
                    path.write_text(patched)

    @staticmethod
    def _normalize_gn_args(text: str) -> list[str]:
        """Normalize GN args to sorted non-blank, non-comment, whitespace-stripped lines."""
        return sorted(
            line
            for raw in text.splitlines()
            if (line := raw.split("#")[0].replace(" ", "").strip())
        )

    def _ensure_gn_args(self, engine: EngineConfig, log: Path | None = None) -> int:
        """Set up the GN build directory if gn_args are configured.

        Runs `gn gen` if the build dir doesn't exist or if args.gn differs.
        """
        if not engine.gn_args:
            return 0
        src = engine.require_src_dir()
        build_dir = engine.build_dir
        args_path = src / build_dir / "args.gn"
        desired = engine.gn_args.strip() + "\n"
        desired_norm = self._normalize_gn_args(desired)

        # build.ninja as well as the args: args.gn is written before gn gen
        # runs, so a failed gn gen leaves the args looking current with no
        # build dir behind them. The next attempt would skip gn gen, the
        # compile would fail, and the commit would be blamed for it.
        if (
            args_path.exists()
            and (args_path.parent / "build.ninja").exists()
            and self._normalize_gn_args(args_path.read_text()) == desired_norm
        ):
            return 0

        self._log(message((f"  gn gen {build_dir}", "dim")))
        if self.dry_run:
            self._log(message(("Would write: ", "yellow"), str(args_path)))
            return self._run(
                f"gn gen {build_dir}{self._quiet(log)}", cwd=src
            ).returncode
        args_path.parent.mkdir(parents=True, exist_ok=True)
        args_path.write_text(desired)
        return self._run(f"gn gen {build_dir}{self._quiet(log)}", cwd=src).returncode

    def _quiet(self, log: Path | None) -> str:
        """Redirection suffix for a build command: to a log, or to nowhere."""
        if log is not None:
            return f" >>{shlex.quote(str(log))} 2>&1"
        return "" if self.verbose else " >/dev/null 2>&1"

    def _provision(self, engine: EngineConfig, commit_hash: str) -> Path | None:
        """Put a runnable build in place and return the root it lives under.

        On a machine with a checkout that is the checkout, built at the given
        commit. A bus consumer unpacks an archive instead and returns that
        directory; ``binary_path`` and ``dyld_lib_path`` resolve against
        whichever it is, so the run path does not know the difference.
        Returns None if the build failed.
        """
        if self.build_at(engine, commit_hash) is not None:
            return None
        return engine.require_src_dir()

    def build_at(self, engine, commit_hash, log=None, *, pins=None):
        with self.job_hooks("build", engine.name, commit_hash):
            return self._build_at(engine, commit_hash, log, pins=pins)

    def job_hooks(self, kind, engine, key):
        return self.hooks.job(
            kind, self.cfg.metadata_dir / "hook-state", engine=engine, key=key
        )

    def _build_at(
        self,
        engine: EngineConfig,
        commit_hash: str,
        log: Path | None = None,
        *,
        pins: dict[str, str] | None = None,
    ) -> BuildStepError | None:
        """Check out and build one commit. Returns the first step that failed.

        The steps are checked separately because only one of them is the
        commit's fault. A wedged tree, a full disk or a DEPS fetch outage all
        fail here, and collapsing them into one bool would let the builder
        blame the commit and burn it permanently. sync runs before the compile
        rather than instead of it, for the same reason.

        ``pins`` maps gclient dep paths to the revisions this build wants
        under the checkout, written into the deps file before sync so that
        sync is what moves them; the checkout at the start of the next build
        takes the edit back out.
        """
        src = engine.require_src_dir()
        target = commit_hash
        if engine.patch_ref:
            if self.dry_run:
                self._log(message(("Would merge: ", "yellow"), engine.patch_ref))
            else:
                target = self._patched_commit(engine, commit_hash, log)
                if target is None:
                    return BuildStepError("patch", 1)
        steps: list[tuple[str, str, bool]] = [
            # Move directly to the target revision, discarding tracked edits
            # from patches/pins without an intermediate reset. Keep untracked
            # build and package-manager state; clean -fd deletes Xcode's
            # xcshareddata/swiftpm even though WebKitBuild itself is ignored.
            ("checkout", f"git checkout --force {target}", False),
        ]
        for kind, cmd, caffeinate in steps:
            res = self._run(cmd + self._quiet(log), cwd=src, caffeinate=caffeinate)
            if res.returncode != 0:
                return BuildStepError(kind, res.returncode)

        try:
            self._apply_pre_build_patches(engine)
        except OSError as exc:
            self._log(error(f"  patch step failed: {exc}"))
            return BuildStepError("patch", 1)

        for dep, rev in (pins or {}).items():
            cmd = f"gclient setdep --deps-file={engine.roll_file} -r {dep}@{rev}"
            rc = self._run(cmd + self._quiet(log), cwd=src, caffeinate=False).returncode
            if rc != 0:
                return BuildStepError("pin", rc)

        if engine.sync_cmd:
            rc = self._run(engine.sync_cmd + self._quiet(log), cwd=src).returncode
            if rc != 0:
                return BuildStepError("sync", rc)

        # After sync: gn reads build/config and the toolchain, and sync is
        # what puts those at the commit's revision.
        rc = self._ensure_gn_args(engine, log)
        if rc != 0:
            return BuildStepError("gn", rc)

        rc = self._run(engine.build_cmd + self._quiet(log), cwd=src).returncode
        if rc == 0:
            return None
        # An incremental build can fail on state left by earlier builds, e.g.
        # a stale copied header. Only a failure from a clean build dir is
        # the commit's fault.
        clean_cmd = self._clean_cmd(engine)
        if clean_cmd is None:
            return BuildStepError("compile", rc)
        self._log(warning("  compile failed; retrying from a clean build dir"))
        rc = self._run(clean_cmd + self._quiet(log), cwd=src).returncode
        if rc != 0:
            return BuildStepError("clean", rc)
        rc = self._run(engine.build_cmd + self._quiet(log), cwd=src).returncode
        if rc != 0:
            return BuildStepError("compile", rc)
        self._log(warning("  compile passed only from a clean build dir"))
        return None

    @staticmethod
    def _clean_cmd(engine: EngineConfig) -> str | None:
        if engine.gn_args:
            return f"gn clean {shlex.quote(engine.build_dir)}"
        return engine.clean_cmd

    # --- Benchmark runs ---

    def _runner(self, engine: EngineConfig) -> Runner:
        return runner_for(
            engine.runtime,
            log=self._log,
            progress=self.output.dot,
        )

    def _run_benchmarks(
        self, engine: EngineConfig, key: CommitKey, run_root: Path
    ) -> BenchOutcome:
        """Run every benchmark configuration and record what came back.

        Counts are over (run, config) pairs, so a suite that fails on one run
        of three shows as partial rather than as a clean pass.

        Each [[run]] entry has its own count. The rounds stay interleaved
        across configs rather than finishing one config before the next, so a
        drift in the machine over the hour lands on every series alike; a
        config past its count simply sits out the remaining rounds.

        A config whose first run fails sits out the rest as well: a broken
        binary or host fails every run, each only after the suite's timeout.
        The skipped runs still count towards the total, as failures.
        """
        res_dir = self.cfg.commit_results_dir(engine.name, key)
        res_dir.mkdir(parents=True, exist_ok=True)

        runner = self._runner(engine)
        run_configs = self.run_configs(engine)
        rounds = self.max_runs(engine)

        configs_ok = 0
        configs_total = 0
        score_total = 0
        failed_first: set[RunSpec] = set()
        for run in range(1, rounds + 1):
            self._log(message("  Run ", (f"{run}/{rounds}", "bold"), ":"))
            for rc in run_configs:
                if run > rc.runs:
                    continue
                if rc in failed_first:
                    configs_total += 1
                    self._log(f"    {rc.suite} ({rc.variant}): skipped, run 1 failed")
                    continue
                # Before the config's progress line, so the wait's log lines
                # stand on their own and the elapsed time is the measurement's.
                if not self.dry_run:
                    self.cool_down(self._log)
                with self.output.progress(f"    {rc.suite} ({rc.variant}):"):
                    t0 = time.time()
                    configs_total += 1
                    if self.dry_run:
                        for _ in range(5):
                            self.output.dot()
                        result = RunResult(True, [])
                    else:
                        result = runner.run(
                            RunRequest(
                                engine=engine,
                                run_root=run_root,
                                bench=self.cfg.benchmarks[rc.suite],
                                spec=rc,
                                run=run,
                                res_dir=res_dir,
                            )
                        )
                    elapsed = int(time.time() - t0)
                    scores = result.scores if result.ok else []
                    if scores:
                        self.store.insert_scores(
                            engine.name,
                            self.cfg.platform,
                            key,
                            int(time.time()),
                            [s._asdict() for s in scores],
                        )
                    score_total += len(scores)
                    if result.ok:
                        configs_ok += 1
                        self.output.finish(f"OK ({elapsed}s)")
                    else:
                        self.output.finish(f"ERRORS ({elapsed}s)", failed=True)
                        if run == 1:
                            failed_first.add(rc)

        return BenchOutcome(configs_ok, configs_total, score_total)

    def admission(self):
        return Admission(
            self.cfg.bench,
            self.lock,
            wait=self.wait_for_lock,
            dry_run=self.dry_run,
            log=lambda m: self._log(prefixed("  ", m)),
        )

    def bench_at_root(self, engine, commit, run_root, provenance=None):
        with self.job_hooks("bench", engine.name, CommitKey.from_commit(commit)):
            if not self.dry_run:
                ready = host.preflight(
                    self.cfg.host.preflight, self._log, engine.runtime
                )
                if not ready and self.cfg.host.preflight == "abort":
                    raise HookError("host is not benchmark-ready after pre-bench")
            return self._bench_with_result_lock(engine, commit, run_root, provenance)

    def _bench_with_result_lock(self, engine, commit, run_root, provenance=None):
        if self.dry_run:
            return self._bench_at_root(engine, commit, run_root, provenance)
        key = CommitKey.from_commit(commit)
        with self.store.result_locks(engine.name, self.cfg.platform, [key]):
            self.store.check_pending(engine.name, self.cfg.platform, [key])
            return self._bench_at_root(engine, commit, run_root, provenance)

    def _bench_at_root(
        self,
        engine: EngineConfig,
        commit: dict,
        run_root: Path,
        provenance: dict | None = None,
    ) -> BenchOutcome:
        """Measure one commit from a provisioned run root, and record it.

        The caller holds the machine lock and decides where the run root came
        from: a checkout on a git-driven engine, an unpacked archive on a bus
        consumer. Everything after that is identical, which is what stops an
        archive defect from masquerading as a microarchitecture difference.

        ``provenance`` describes where the binary came from; it defaults to
        "built here", which is what a git-driven engine and an ad-hoc bench
        range both are.
        """
        key = CommitKey.from_commit(commit)
        # Scores of a commit interrupted part way through must go before it is
        # measured again: insert_scores is INSERT OR IGNORE with run in the
        # primary key, so the surviving rows would win for the configs they
        # cover and leave a run number half measured on each side of the
        # interrupt. Both the git path and the bus path arrive here.
        if not self.dry_run:
            self.store.clear_scores(engine.name, self.cfg.platform, [key])
        outcome = BenchOutcome(0, 0, 0)
        try:
            outcome = self._run_benchmarks(engine, key, run_root)
        except KeyboardInterrupt:
            self._log(warning(f"  Interrupted on {key}; will retry on next run"))
            raise
        except Exception as exc:
            # Still marked done, as before, but now recorded as failed: this
            # path used to be indistinguishable from a clean run. The scores
            # written before it died go too -- outcome is (0, 0, 0) here, so
            # the commit is labelled failed while whatever runs completed would
            # otherwise still be exported and pushed as if the commit were
            # measured. "failed" means no scores everywhere else.
            self._log(error(f"  Fatal error during benchmarks: {exc}"))
            if not self.dry_run:
                self.store.clear_scores(engine.name, self.cfg.platform, [key])

        if self.dry_run:
            return outcome

        status = outcome_status(outcome)
        try:
            self.store.record_done(
                engine.name,
                self.cfg.platform,
                commit,
                status=status,
                configs_ok=outcome.configs_ok,
                configs_total=outcome.configs_total,
            )
        except CommitIdCollision as e:
            # An anomaly, not routine, but it must not wedge a consumer: record
            # the commit as failed and let the caller move on. The scores go
            # with it -- the id belongs to another hash, so export_scores would
            # join them to that commit's metadata and ship this commit's
            # numbers under the other one's git hash. The missing-commit-row
            # guard cannot see that, because a row for the id does exist.
            self._log(error(f"  {e}"))
            self.store.clear_scores(engine.name, self.cfg.platform, [key])
            self.store.mark_done(engine.name, self.cfg.platform, key, status="failed")
            # Zero scores, because they were just deleted. The caller's circuit
            # breaker reads this: returning the original outcome would look
            # like a clean run, and systematic collisions (a restored db, a
            # changed id_regex) would march the whole topic into failed with
            # the breaker never firing.
            return BenchOutcome(0, outcome.configs_total, 0)
        self.store.record_run_env(
            engine.name,
            key,
            provenance or self.local_provenance(engine, run_root),
        )
        return outcome

    def local_provenance(
        self, engine: EngineConfig, run_root: Path | None = None
    ) -> dict:
        """What produced the numbers when the binary was built on this machine.

        Recorded so the mixture is visible: a repair with `bench` puts a
        locally built commit among archive-built neighbours, which is exactly
        the case the re-bench rules refuse for one command and permit for
        another.

        Two of the fields are the runner's. ``runner_cfg_hash`` is how the
        engine was driven, beside ``build_cfg_hash`` for how it was built;
        ``host_env`` is what the run went through on this machine that is
        neither -- for a browser, the application around the engine and the
        launcher that started it -- and needs the run root to read it.
        ``suite_cfg_hash`` is the suites' side of the same question, one
        hash per suite this engine ran.

        ``runs`` is the number of rounds, which is the largest count among
        the engine's entries; a single column cannot hold one count per
        entry, and the rounds are what the score rows' run numbers go up to.
        """
        from . import __version__
        from .builder import build_cfg_hash

        identity = host.identity()
        runner = self._runner(engine)
        host_env = runner.host_env(engine, run_root) if run_root is not None else {}
        runner_hash = runner.cfg_hash()
        if engine.runtime == "safari":
            from .runners.base import cfg_digest

            runner_hash = cfg_digest(
                "safari-environment", runner_hash, json.dumps(host_env, sort_keys=True)
            )
        return {
            "source": "local",
            "runs": self.max_runs(engine),
            "run_configs": json.dumps(self.run_config_labels(engine)),
            "harness_revs": json.dumps(self.harness_revs(), sort_keys=True),
            "hw_model": identity["hw_model"],
            "os_version": identity["os_version"],
            "toolchain": identity["toolchain"],
            "build_cfg_hash": build_cfg_hash(engine),
            "runner_cfg_hash": runner_hash,
            "suite_cfg_hash": json.dumps(self.suite_cfg_hashes(engine), sort_keys=True),
            "host_env": json.dumps(host_env, sort_keys=True),
            "slipstream_version": __version__,
        }

    def run_configs(self, engine: EngineConfig) -> list[RunSpec]:
        """This engine's share of the configured [[run]] matrix.

        The one place the matrix is read: the bench loop, both provenance
        records, and the cross-box divergence check all come through here.
        """
        return [r for r in self.cfg.runs if r.engine == engine.name]

    def run_config_labels(self, engine: EngineConfig) -> list[str]:
        """The matrix as provenance and `bus status` spell it, sorted:
        ``suite/variant@runs`` per entry."""
        return sorted(c.label for c in self.run_configs(engine))

    def max_runs(self, engine: EngineConfig) -> int:
        """How many rounds a commit of this engine takes: the largest count
        among its [[run]] entries, 0 for an engine with none."""
        return max((r.runs for r in self.run_configs(engine)), default=0)

    def suite_cfg_hashes(self, engine: EngineConfig) -> dict[str, str]:
        """``suite -> suite_cfg_hash`` for the suites this engine runs: how
        each is driven and read, which is per suite where ``runner_cfg_hash``
        is per engine. A change to one suite's protocol shows on that suite
        and no other."""
        return {
            suite: suite_cfg_hash(self.cfg.benchmarks[suite])
            for suite in sorted({c.suite for c in self.run_configs(engine)})
        }

    def harness_revs(self) -> dict[str, str]:
        """Each benchmark suite's checked-out revision.

        A harness update is a shared input to both boxes' numbers, so a change
        landing on one box first shifts one series while everything else about
        the two still matches.
        """
        revs = {}
        for name, bench_cfg in self.cfg.benchmarks.items():
            if bench_cfg.has_tapes:
                revs[name] = self._tapes_rev(bench_cfg)
                continue
            try:
                res = self._run(
                    "git rev-parse --short HEAD",
                    cwd=bench_cfg.dir,
                    capture=True,
                    caffeinate=False,
                )
            except OSError:
                # A missing or unreadable benchmark dir is worth an empty
                # revision, not an exception: this is provenance, and it runs
                # after a bench that has already produced its scores.
                revs[name] = ""
                continue
            revs[name] = res.stdout.strip() if res.returncode == 0 else ""
        return revs

    def _tapes_rev(self, bench_cfg) -> str:
        """A digest of the tapes' contents, as the revision of a suite that
        is a directory of files: a tape recorded again under its old name
        moves it. Empty if a tape cannot be read."""
        stamps = []
        try:
            for name in bench_cfg.names:
                st = bench_cfg.tape_path(name).stat()
                stamps.append((name, st.st_size, st.st_mtime_ns))
            cached = self._tape_revs.get(bench_cfg.name)
            if cached and cached[0] == stamps:
                return cached[1]
            total = hashlib.sha256()
            for name in bench_cfg.names:
                with open(bench_cfg.tape_path(name), "rb") as f:
                    digest = hashlib.file_digest(f, "sha256").hexdigest()
                total.update(f"{name} {digest}\n".encode())
        except OSError:
            return ""
        rev = total.hexdigest()[:12]
        self._tape_revs[bench_cfg.name] = (stamps, rev)
        return rev

    # --- Frontier detection ---

    def find_frontier(
        self, engine_name: str, fetch: bool = True
    ) -> tuple[int | None, int | None]:
        """Return (last_done_id, head_id) for an engine.

        Scalar ids: this is the git-driven path, which builds the engine from
        its own checkout and so is embedder 0 by construction.
        """
        last_done = self.store.max_done_key(
            engine_name, self.cfg.platform, embedder_id=0
        )
        head = self.head_commit_id(engine_name, fetch=fetch)
        return (
            last_done.commit_id
            if last_done
            else (head - 1 if head is not None else None),
            head,
        )

    def head_commit_id(self, engine_name: str, fetch: bool = True) -> int | None:
        """The newest commit id on origin/main for this engine.

        Split out of find_frontier because the builder's frontier comes from
        what it has published, not from what this machine has benched.
        """
        engine = self.cfg.engines[engine_name]
        src = engine.require_src_dir()

        if fetch:
            res = self._run(
                "git fetch origin main",
                cwd=src,
                capture=True,
                caffeinate=False,
            )
            # Without this the stale origin/main below reads as "up to date"
            # and the engine silently stops advancing.
            if res.returncode != 0:
                self._log(error(f"{engine_name}: git fetch failed"))
                if res.stderr:
                    self._log(message((res.stderr.strip(), "dim")))
                raise FetchError(engine_name)

        path_filter = engine.path_filter or ""
        res = self._run(
            f"git log -1 --pretty=format:%H origin/main -- {path_filter}",
            cwd=src,
            capture=True,
            caffeinate=False,
        )
        head_hash = res.stdout.strip()
        if not head_hash:
            return None
        head_id = self._commit_id_from_hash(engine, head_hash)
        return int(head_id) if head_id else None

    # --- Main entry point ---

    def collect(
        self,
        engine_name: str,
        start_id: int,
        end_id: int,
        step: int = 1,
        clear: bool = False,
        include_start: bool = True,
        should_stop: Callable[[], bool] | None = None,
        max_commits: int | None = None,
    ):
        """Benchmark commits in (start_id, end_id].

        Returns the count and an explicit stop reason. ``max_commits`` bounds
        attempts per turn so watch can hand the next lock acquisition to another engine.

        ``should_stop`` lets a shutdown request reach the per-commit path,
        where the wait for the machine lock can otherwise last hours. It
        defaults to never stopping, so an ad-hoc run needs no handler.
        """
        should_stop = should_stop or (lambda: False)
        engine = self.cfg.engines[engine_name]
        self.cfg.require_runs(engine_name)
        if self.dry_run:
            decision = self.admission().decision()
            self._log(f"Window: {decision.error or decision.reason}")

        commits = self.get_commit_list(
            engine, start_id, end_id, include_start=include_start
        )
        self.populate_commit_metadata(engine, commits)

        sampled = list(
            self.store.get_commits_with_metadata(
                engine.name, [c["hash"] for c in commits]
            )
        )[::step]

        t_start = time.time()
        total = len(sampled)
        attempted = 0
        completed = 0
        failed = no_scores = False
        for idx, row in enumerate(sampled):
            if max_commits is not None and attempted >= max_commits:
                break
            key = CommitKey.from_commit(row)
            commit_id = str(key)
            commit_hash = row["hash"]

            eta = ""
            if idx > 0:
                remaining = (time.time() - t_start) / idx * (total - idx)
                eta = str(timedelta(seconds=int(remaining)))

            self._log(
                message(
                    (f"=== [{idx + 1}/{total}] ID: {commit_id}", "bold"),
                    (f" ({commit_hash[:8]}) | ETA: {eta or 'N/A'}", "dim"),
                )
            )

            if not clear and self.store.is_done(engine_name, self.cfg.platform, key):
                self._log(warning("  Skipping: already done"))
                continue

            # The build and every run of this commit happen under one hold, so
            # a peer's build cannot land between two of its runs.
            try:
                with self.admission().commit(f"{engine_name} {key}", should_stop):
                    attempted += 1
                    if clear and not self.dry_run:
                        with self.store.result_locks(
                            engine_name, self.cfg.platform, [key]
                        ):
                            self.store.clear_range(
                                engine_name, self.cfg.platform, [key]
                            )
                            path = self.cfg.commit_results_dir(engine_name, key)
                            if path.exists():
                                shutil.rmtree(path)
                    t0 = time.time()
                    with self.output.progress("  Building..."):
                        run_root = self._provision(engine, commit_hash)
                        if run_root is None:
                            self.output.finish(
                                f"FAILED ({int(time.time() - t0)}s)", failed=True
                            )
                            failed = True
                            continue
                        self.output.finish(f"OK ({int(time.time() - t0)}s)")
                    outcome = self.bench_at_root(engine, dict(row), run_root)
                    completed += 1
                    if outcome_status(outcome) == "failed":
                        no_scores = True
            except AdmissionStopped as exc:
                self._log(f"  {exc.reason.value}: {exc}")
                return CollectionResult(completed, reason=exc.reason)
            if should_stop():
                return CollectionResult(completed, reason=StopReason.SHUTDOWN)
        errors = [
            *(["provisioning failed"] if failed else []),
            *(["a commit produced no scores"] if no_scores else []),
        ]
        return CollectionResult(
            completed,
            "; ".join(errors) or None,
            StopReason.FAILURE if errors else StopReason.COMPLETE,
        )
