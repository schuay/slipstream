# slipstream

Slipstream measures JavaScript engine performance commit by commit. It builds
V8 or JavaScriptCore at each commit, runs JetStream2, JetStream3 or
Speedometer 3, stores every raw score in SQLite, and delivers the series to
the perf database, where the analysis lives.

It is built for unattended operation: a `bench` daemon benchmarks new commits as
they land, and two machines can split the work, one building and both measuring
the same artifacts.

## Requirements

Python 3.11.4 or newer (the bus consumer needs PEP 706 tar extraction filters),
plus a local checkout of whatever engine you want to measure and of the
benchmark suites. Building V8 needs `depot_tools`; building JSC needs the WebKit
build scripts. The defaults are tuned for arm64 macOS, which is what the bots
run; the bundled V8 `gn_args` set `use_remoteexec = true`, so override them if
you have no RBE backend.

For the untrusted RBE setup, each V8/Chromium checkout's `.gclient` solution
needs these `custom_vars` before running `gclient runhooks`:

```python
"custom_vars": {
    "download_remoteexec_cfg": True,
    "rbe_instance": "projects/rbe-chromium-untrusted/instances/default_instance",
},
```

Without the download flag, Chromium's hooks skip fetching the rewrapper
configuration. `gn gen` then fails with a missing `rewrapper_mac.cfg`, even
after a successful `gclient sync`. RBE credentials and service access are
also required; successful GN generation alone does not verify remote execution.

## Install

```sh
uv tool install .
slipstream config > ~/.config/slipstream/config.toml
```

Then edit the config: it needs `out_dir`, a `bot_name`, an `[engines.*]` table
per engine with its `src_dir`, a `[benchmarks.*]` table per suite with its
`dir`, and the `[[run]]` entries naming what this machine measures. The config
is closed -- an unknown key is a startup error, not a comment -- so the template
is the reference for what can be set.

For upgrades, stop all running `build`, `bench`, `transfer`, and `deliver` processes before
`uv tool install --force .`, then restart them. A running process keeps
its loaded code after reinstalling; leaving an old daemon running across a
schema migration can cause incompatible writes and retained SQLite locks.

On a dedicated macOS benchmark account, disable the media and photo analysis
agents; they can take a core for minutes at a time next to a running engine.

JSC archives include matching WebKit frameworks, XPC helpers and MiniBrowser,
selecting commits that touch `Source/JavaScriptCore`. Builds target `arm64e` to
use the pointer-authentication ABI and JIT paths used by Safari on Apple Silicon.
Results keep the host architecture label `arm64` and the existing series. The
build command and archived set are in `slipstream/data/engines.toml` and can be
overridden per engine in `config.toml`.

`[build.from]` sets an exclusive lower bound per engine, including when older
local build history exists. Automatic builds start above the newest of that
bound, published builds, and terminal build failures. Lowering the bound does
not rewind completed work; explicit `build --retry ENGINE=KEY` requests can
still select historical failures below it.

## macOS services

Run daemons as LaunchAgents from the templates in `launchd/`. Fill in the
paths, create the log directory (launchd does not), and install:

```sh
mkdir -p ~/Library/Logs/slipstream
cp com.slipstream.deliver.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.slipstream.deliver.plist
```

With `svc=gui/$(id -u)/com.slipstream.deliver`:

| Task | Command |
| --- | --- |
| Stop | `launchctl bootout $svc` |
| Start | `launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.slipstream.deliver.plist` |
| Restart | `launchctl kickstart -k $svc` |
| Status | `launchctl print $svc` (state, pid, last exit code) |
| Logs | `tail -F ~/Library/Logs/slipstream/*.log` |

`bench` must run in the GUI session (Safari, screen-lock checks) and is
`Interactive` so measurements are not throttled. launchd kills an agent 60s
after a stop request, which is shorter than a commit and skips the post-bench
hook. Drain it first:

```sh
slipstream window close
slipstream window status   # wait for "machine activity: no active holder"
launchctl bootout gui/$(id -u)/com.slipstream.bench
slipstream window reset    # after restarting
```

To upgrade, stop all services, run `uv tool install --force .`, and start
them again. Unattended recovery after a reboot needs automatic login.

## Independent artifact transfer

`slipstream transfer` supports building on either machine while both benchmark
local artifacts. It requires a coordinated offline bus migration.
Transfer negotiates missing SHA-addressed objects for each publication: shared
bases and patches already installed at the destination are reused without
resending or rehashing them. Newly received objects are verified and durably
stored before publication. Objects are immutable; transfer trusts objects
verified at installation rather than checking for later disk corruption.
Both endpoints must run the same transfer protocol version; update both
machines before restarting transfer. This upgrade does not require another
bus migration.

To add an engine to a migrated bus, name its owner in `[bus.owners]` on both
machines and add it to the routes that carry it, stop all services on both,
and run `slipstream bus migrate` on each. Restart services only after both
are migrated: transfer started against a peer that does not know the engine
records an ownership conflict for it, which a later migrate does not clear.
Only engines with no entries on the bus can be added; the owners of existing
engines cannot change.

## Artifact archive

`slipstream archive` keeps every build of a migrated bus forever on dumb
storage, written with rsync over ssh (no slipstream on the target):

```toml
[bus.archive]
target = "archive-host:/srv/slipstream"   # rsync destination; must exist
engines = ["v8", "jsc", "chrome", "safari"]
every_hours = 24                     # 168 for weekly
at = "03:00"                         # optional, local time; whole days only
bwlimit = "50m"                      # optional, rsync --bwlimit
remote_rsync_path = "/opt/bin/rsync" # optional, rsync --rsync-path on the target
mac = "00:11:22:33:44:55"            # optional, send Wake-on-LAN first
wake_wait = 300                      # seconds until the target must be ready
```

Objects land under `objects/<aa>/<name>` and the exact manifest bytes under
`manifests/<engine>/<key>/<sha256>.json`; deltas stay deltas, so restoring
needs slipstream's delta reader. Objects are uploaded before manifests, so a
manifest on the target never names a missing object, and nothing is ever
deleted there. The per-engine cursor is `state/archive/<engine>.json`; a
changed target refuses to start. rsync 3.2.4 or later (for `--fsync`) is
needed on both ends, which macOS's own `/usr/bin/rsync` is not: put
Homebrew's first on the service's `PATH`. A target whose default rsync is
older (Synology's) needs `remote_rsync_path` naming a newer one there. With
`mac`, a target that sleeps between runs is sent Wake-on-LAN before every
transfer (it must be on this machine's broadcast domain) and given
`wake_wait` seconds to accept connections on the address and port ssh
resolves for it and then to take an rsync dry run into the target: sshd
accepts connections before a booting NAS serves logins. A target that is
not ready in time fails the run, which is retried with backoff. Run
`slipstream archive --once`
for the first upload, then the daemon from `launchd/`.

## Gated retention

By default `[build] retain_gb` is a byte budget: the oldest builds are
evicted once it is exceeded. Declaring release gates frees a build when it is
dead instead:

```toml
[bus]
release_after = ["transfer", "archive"]   # a builder that only delivers
# release_after = ["bench"]               # a bencher
```

A build is dead once every declared gate that applies to its engine has
passed it: `bench` (a `[[run]]` entry and a bus source name the engine; this
machine's consumer cursor), `transfer` (an outbound route carries it; the
transfer cursor) and `archive` (`[bus.archive]` lists it; the archive
cursor). An unreadable cursor frees nothing; an engine no gate applies to
keeps only its newest build; the newest build of every engine is always kept,
and so is every build a derived engine built here (Safari) has not packaged
yet. `retain_gb` becomes a cap: at it the builder pauses and transfer accept
refuses, retried until a gate frees something. `bus status` names the gate
holding each engine's oldest build. A receiving machine with
`release_after` set applies its own gates and cap to transfers, ignoring the
sender's budget; upgrade and configure the receiving side first.

## Measuring

```sh
slipstream bench
slipstream bench v8 --once
```

`bench` is a daemon that picks up where the last run left off, measures each
new commit, and persists the scores. A git-driven engine with no benchmark
history starts with the newest commit; a bus-driven engine starts at its cursor.
The old `watch` command and range-based `bench ENGINE START END` command are
removed; update service definitions to use `bench`. Without engine arguments,
`bench` selects engines named by `[[run]]` entries, leaving build-only engines
out of collection. An explicitly requested engine must have a run entry.
Run `slipstream deliver` separately to send scores onward.

Bus-driven `bench` uses macOS/BSD filesystem notifications for new builds.
Local sources are watched directly; SSH sources use a persistent
`slipstream bus subscribe` connection, then fetch artifacts as usual. Install
this version on the source machine first. The SSH command adds `~/.local/bin`
(the default `uv tool install` location) to PATH; custom installation directories
must be on the noninteractive SSH PATH. Startup and reconnect scan from the
cursor; there is no build-polling fallback. `--interval` controls git fetches.
Consumer errors and disk-floor
recovery retry after one minute; repeated benchmark failures use a two-hour
stall deadline. `--once` performs one bounded scan/drain without subscribing.
Notifications wake discovery immediately; local benchmarking still waits for
the builder's configured batch and the existing machine lock.

Daily benchmark admission is optional. Configure each bencher with an explicit
IANA timezone and a union of local daily windows:

```toml
[bench]
timezone = "Europe/Berlin"
allowed_windows = ["22:00-06:00"]
```

Starts are inclusive and ends exclusive; overnight windows cross midnight.
Omitting `allowed_windows` permits benchmarking at any time; `[]` permits none
until an override opens admission. DST follows the local clock, including both
occurrences of a repeated time. Restart affected benchers after changing TOML.
Every bencher must use the intended policy; schedules are per config.

```sh
slipstream window close               # until reset or replaced
slipstream window close --for 2h
slipstream window open --for 6h        # duration required; does not start bench
slipstream window reset               # return to the configured schedule
slipstream window status --config /path/to/config.toml
```

The single override applies to all configs/out_dirs for this local user. It is
stored durably in `~/.cache/slipstream/locks/bench-window.json`; a new override
replaces the old one, and expiry returns to the schedule. Durations are elapsed
time, stored as UTC expiry instants. A corrupt/unreadable override closes
admission and is reported until repaired with `window reset`.

Closing prevents the next engine commit. An admitted commit finishes its build
or unpacking, all rounds, cooldown and teardown under the machine lock, so it
can overrun the window end. Queued benchmark requests withdraw when admission
closes. `bench` keeps subscriptions alive while closed and rescans on reopening,
including when no new artifact arrived. `bench --once` returns exit
75 if work is deferred, preserving any completed commits. `--dry-run` reports
the policy without executing hooks or jobs.

`bench` supports Git-style executable hooks named `hooks/pre-window` and
`hooks/post-window` beside the selected config file (by default,
`~/.config/slipstream/hooks/`). `pre-window` runs synchronously once when bench
observes an opening, before any jobs, including when bench starts in an open
window. `post-window` runs once when bench observes closing, after the last
admitted job finishes. Hooks also run for live override transitions, even if
there is no pending work; they do not run between jobs in the same open window.
Stopping bench while the window is open does not run `post-window`.

Hooks need a shebang and executable permission (`chmod +x`), receive no arguments,
and run with the config directory as their working directory and inherited
environment and output. Missing hooks are skipped; non-executable files are
ignored with a message. A hook that fails stops bench with an error; a failed
`pre-window` prevents jobs from starting. `--dry-run` skips hooks. Hooks belong
to each bench process; the `window` commands do not execute them.

Build and measurement jobs also support `pre-build` / `post-build` and
`pre-bench` / `post-bench` in the same hooks directory. They run once per job
under the machine lock. Build hooks cover compilation, packaging and publication;
git-driven benchmarking restores the build state before entering its bench hooks.
Benchmark preflight runs after `pre-bench`, before scores are changed or measured.
Successful preflight checks are silent; a blocking failure prints the host report
and fixes (`warn` continues, `abort` stops). Hook execution is still logged.
Post-hooks also run after a failed pre-hook or job, so partial setup can be undone.
A failing hook stops the daemon without treating the commit as a build failure.

Each pair receives `SLIPSTREAM_HOOK_STATE_DIR` (a private, unique directory),
`SLIPSTREAM_ENGINE`, and `SLIPSTREAM_COMMIT`. The state directory is removed after
a successful post-hook; a failed post-hook retains it under
`<out_dir>/metadata/hook-state/` and prints its path for recovery.

Portable templates for all six hooks live in [packaging/hooks](packaging/hooks),
with an exact-command [sudoers template](packaging/sudoers/slipstream-power.example).
See the [packaging guide](packaging/README.md) for installation.
Copy the desired `.example` files beside your config under `hooks/`, removing
the `.example` suffix and making each executable. Merge with any existing hooks.
The window templates are empty customization points; the four job templates use
the macOS power helper. The runner supplies `SLIPSTREAM_PYTHON`, the interpreter
running slipstream, so the templates need no installation-specific Python path.
Replace the sudoers account placeholder and retain only commands supported on
the target host before validating and installing the rule.

For quieter macOS builds and full-speed measurements, install the provided hooks
from the checkout (requires `uv`):

```sh
./scripts/install-default-hooks.sh
```

Pass `--config /path/to/config.toml` for a different config. Alternatively, use
`python -m slipstream.power_hooks install` in slipstream's Python environment.

The installer creates the four job hooks and validates a `hooks/pmset.sudoers`
fragment. Run its printed `sudo install` command once to authorize only the exact
AC power-mode commands this host supports. Hooks use `sudo -n`; no general sudo
access or privileged Python process is required. Build hooks select Low Power;
bench hooks disable Low Power and request High Power where supported, falling
back to Automatic when High Power is unavailable. Each post-hook restores the
previous AC settings, with read-back verification. Battery settings are untouched.
Use the installer separately on each bot, since their supported settings differ.

Ordinary errors and graceful shutdown restore state. A killed process cannot run
its post-hook; recover from its retained snapshot before restarting workers:

```sh
python -m slipstream.power_hooks restore --state-dir /path/to/retained/hook-state
```

`window status` and `bus status` identify the selected config and distinguish
benchmarking permitted, finishing a current commit, and normal use permitted
while admission is closed. Actual activity comes from the machine lock;
unknown ownership is reported as unknown. Benchers retain their startup
configuration until restarted, so the configured-policy summary assumes all
benchers use that policy. `bus pause` remains an independent daemon blocker;
opening a window does not resume a pause. Builds, transfer, delivery and artifact retention
continue outside benchmark windows. Ensure bus capacity covers the backlog;
retention can drop builds before a closed bencher reads them.

`[build] retain_gb` is one global cap on published artifacts across every engine
in the local bus (default 400 GB, decimal). Retention runs before the free-space
check and after each publish, removing the oldest eligible builds by build time
until their combined footprint fits. Shared archives and delta dependencies
count once. Each engine keeps its newest build; a just-published retry also
keeps the suffix starting at that commit for the current operation. Those
protections can exceed a cap smaller than the required artifacts. Retention
does not wait for consumers; status reports builds dropped before measurement.
Compiler caches, source checkouts and unpacked benchmark roots are outside this
cap, and cached artifacts still referenced by benchmark state remain protected.
`bus gc` removes unreferenced files; it does not retire published builds.

V8 selection skips commits whose changes are entirely in `tools/`, `test/`,
`agents/`, `docs/`, ownership metadata, or CPU backends unused by the host and
target build. DEPS changes are skipped when limited to test dependencies,
those excluded directories, or Android packages for a non-Android build;
variables used exclusively by those dependencies are included in the check.
Changes to runtime dependencies, hooks, build settings, and unknown inputs
remain candidates. This applies to V8 inside Chromium rolls too, preserving
each roll's first measurement. An explicitly requested range start or V8 build
retry is still measured even if it would otherwise be skipped.

`clear` forgets a range so it can be measured again, which is also how you
backfill history for a `[[run]]` entry added after the fact.

Chrome runs use `--headless=new` (Chromium 112 or newer), without opening a
browser window or requiring a display, with a 1500x1000 window, the viewport
crossbench gives it. Headless mode changes the browser's rendering
environment; compare scores against a headed baseline before joining the two
into one performance series.

The local benchmark server uses Crossbench's cross-origin isolation headers
(`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`), enabling high-resolution timers
where the browser supports them. It also sends `Cache-Control: no-store` and
speaks HTTP/1.1 with keep-alive, as Crossbench's server does. Chrome's flags
follow Crossbench's defaults for current milestones: its version-limited
suppression switches (search engine choice, model downloads, crashpad metrics,
translate trigger) do not apply to current trunk and are not passed. HTTP policy and
Chrome flags are included in the runner configuration hash; adopting them
changes the measurement baseline for existing browser results.

Safari publications contain one public STP release with packages for each
configured macOS major (`[build] safari_os_majors = [26, 27]`). The producer
resolves an immutable Homebrew cask revision, downloads the Apple DMGs, verifies
their SHA-256 hashes, and extracts their app payloads without installing them.
Neither an installed STP nor a Safari `src_dir` is required. The producer adopts
only complete releases, allocating one embedder number after storing all objects.
`bus/state/safari/safari.json` durably pins the release and protects its objects
from retention even when no publications remain. Keep this state with bus backups.

An upstream outage, incomplete release, lower public release, or changed metadata
for the adopted release leaves the pinned release active. Acquisition errors are
logged and exposed as `safari_acquisition_error` in the builder state. Equal
releases cannot receive a new identity; active OS-list changes take effect on the
next higher release. The DMG checksum, app tree hash, and compressed archive hash
identify distinct representations and are recorded separately.

Upgrade producer, transfer endpoints, and consumers together: these Safari
publications use entry version 5, while other engines retain their existing
format. Old consumers reject version 5; new Safari consumers skip legacy
single-app publications as permanent publication errors and advance the cursor.
The consumer logs each skip, records its last key and reason in bench state,
and reports it in `bus status`, without recording benchmark results. Only
explicitly classified permanent publication errors, including unsupported
publication format versions for every engine, are skipped; transport,
checksum, host and configuration errors remain pending for repair.
Historical publication identities are preserved.
A host OS upgrade selects the new package at the existing cursor;
there is no automatic reset or backfill. A missing OS package or a failed object
checksum leaves the publication pending. After the last macOS 26 host upgrades,
set `safari_os_majors = [27]` for future releases.

Before resuming production, validate extraction on the producer and run both JS3
and SP3 on each target OS against the same publication. Unit tests and package
extraction alone do not establish compatibility with a custom WebKit build.

Safari runs require a dedicated benchmark account. The runner stops that
account's Safari launchers and WebKit helpers attributed to their launchd PID
domains before and after each measurement. It retains attributed process start
times through teardown, rescans for late helpers, and rechecks identity before
signaling. Unrelated WebKit clients (including Software Update's documentation
renderer) and unattributed orphan helpers are left alone. Cleanup uses bounded
TERM/KILL waits and waits for Safari's processes to become quiet. A launch or
engine provenance failure gets one fresh attempt after cleanup; the first
attempt's stderr is kept as `stderr-recovery`. Workload failures are not retried.

Safari provenance checks inspect owned WebContent workers and the launcher with
`vmmap -w`, which includes system dyld shared-cache libraries that `lsof` can
omit and preserves full paths under home directories that `sample` redacts.
The launcher must map the selected app's exact Safari.framework image, and every
owned WebContent worker must map the publication's exact
`WebKitBuild/Release/JavaScriptCore.framework` image. At least one worker must
exist. Comparisons resolve symlinks; bundled STP JSC is rejected even inside the
run root. Missing images and inspection errors fail verification. The selected
archive hash and app build, host OS, and launcher are recorded in run metadata
and included in runner configuration identity. The early inspection can overlap
measurement.
Safari startup can still trigger Software Update activity; scoped cleanup does
not establish a background-free measurement environment.

Speedometer 3 (`sp3`) runs in a browser only; a `[[run]]` pairing it with a
shell engine is refused. A run is one page load with Speedometer's own ten
iterations. Each suite's mean time is stored as `Total-Time` (milliseconds,
lower is better) and Speedometer's `Score` as `Overall`'s `Total-Score`, the
same numbers crossbench reports. The page cannot report on its own, so the
local server appends a small module to `index.html` that POSTs the metrics
back; the checkout is never modified.

Walkman tapes (`walkman`) are played by the `v8_walkman` engine, V8's tape
player, one tape per process; the pairing is refused with any other engine or
suite. Each tape's main-thread active time is stored as `Total-Time`, and its
sync wait, wall and CPU times as `Sync-Wait-Time`, `Wall-Time` and `CPU-Time`.
A tape that fails to play fails the run, and there is no `Overall`: the tape
set is expected to change. Spanner gets a `Total` instead, a chained geomean
of the tapes' `Total-Time`: across a change of the tape set it moves by the
geomean of the ratios of the tapes on both sides, so adding or removing a tape
does not step the series. Its level has no unit; only ratios within the series
mean anything. Until Walkman has landed in V8, `[engines.v8_walkman]`
takes a `patch_ref`, the change that is merged onto each commit before it is
built, and a checkout of its own. Once the patch no longer merges or compiles,
the builder holds that commit and stalls until `patch_ref` names a newer
patchset. The tapes' contents are recorded as the suite's harness revision.

How many times each commit is measured is a property of the `[[run]]` entry,
`runs = N` (default 3), so `chrome`/`sp3` can take five rounds while
`chrome`/`js3` takes three. Rounds are interleaved across an engine's entries.

## Two machines

`build` and `bench` can be split across a pair of boxes over a shared directory
called the bus. One box runs `slipstream build`, which checks out each commit,
builds it, packages the engine's `run_set`, and publishes it. Both boxes run
`slipstream bench`, which unpacks published artifacts and measures them. This
keeps the two sets of numbers comparable, since they come from the same binary,
and it keeps a slow build off the critical path of the faster box.

`bus status` reports what each side has done and flags a `[[run]]` matrix that
the two boxes do not agree on. `bus pause`, `bus resume`, and `bus gc` handle
the rest.

Consecutive builds of an engine differ little, so the builder stores a changed
`run_set` entry as bsdiff patches against the newest full archive at that
path, and a watcher that already holds the archive moves only the patches.
Patches that would come to more than `delta_max_ratio` of the full archive
(default half) make it a new full archive instead, which is what the next
builds are patched against; `delta_max_ratio = 0` turns this off. Any trouble
on the delta path stores the archive whole, so a publish never fails because
of it. Entries carrying patches are version 3: when upgrading, restart the
watchers before the builder, since an old watcher refuses an entry it cannot
read and the builder will not go back to rewrite it.

## Sending scores somewhere

`deliver` continuously drains bounded cycles of local results and remote SSH
spools. `push` performs one bounded local cycle through the same pipeline.
Both deliver scores to every entry in `[[push.targets]]`, tracked per commit
so a cycle only sends what is new. A target is either a Spanner database
(`spanner = "project/instance/database"`, with the DDL in
`slipstream/data/spanner_schema.sql`) or a `spool_dir`, which appends to a
sequenced log for a machine that has no route to the database. The receiving
machine configures `[[relay]]` sources and runs one `slipstream deliver` owner
for both its local DB and remote spools. The `relay` command is removed.
`slipstream deliver --help` lists the maintenance switches (explicit replay,
rebuild, legacy reconciliation); the `launchd/` example keeps it running.

## Process logs

Human process logs go to stderr as `HH:MM:SS role message`, with explicit
`WARNING:` and `ERROR:` labels when needed. Colors and benchmark progress dots
are terminal-only; redirected output contains complete, flushed lines suitable
for launchd's `StandardErrorPath`. `NO_COLOR` disables styling. Stdout remains
available for command results and machine protocols. `--log-file` on delivery
and push selects the existing rotating file sink instead of stderr; collector
logs retain their existing console and file destinations.

Build starts include a snapshot count of eligible jobs, including the current
one. Explicit retries are labeled separately. Counting uses a two-second read
budget and never fetches or blocks an otherwise valid build on a counting error;
those cases report `backlog unavailable`. Git snapshots are reused until the
next fetch; derived engines refresh their retained inputs at each start.

## Uptime monitoring

Each daemon (`bench`, `build`, `transfer`, `deliver`, `archive`) can report to
its own Uptime Kuma push monitor, set under `[uptime]` (the push URL as Kuma
displays it; its `status`, `msg` and `ping` are replaced). A background thread
pushes every `heartbeat_seconds` and at once when the health changes, so
heartbeats continue during long builds and benches. The daemon is `down`
while any engine's latest attempt failed, with those engines' errors as the
message, and `up` again after each one's next success:

| Daemon | A failure is |
|---|---|
| `bench` | bus: a transport or state error, or the breaker tripping on commits without scores; git: a commit without scores, a failed build, fetch or frontier |
| `build` | a failed compile or packaging step, an error writing state, a failed fetch |
| `transfer` | an attempt that raised, or an ownership conflict |
| `deliver` | a cycle with errors |
| `archive` | a failed archive run |

A fatal error pushes `down` before the daemon exits. A hung daemon keeps its
heartbeat going; set the monitor's interval to hours, longer than
`heartbeat_seconds`, so a dead process or machine shows up as a missing push.

`slipstream kumatest [--down] [daemon ...]` sends a test push to every
configured monitor, or to the named daemons', and exits 1 if one fails.

## Development

```sh
uv sync
uv run pytest            # parallel by default; -n0 for a single process
uv run ruff check slipstream tests && uv run ruff format slipstream tests
scripts/install-hooks
```

`install-hooks` points `core.hooksPath` at `.githooks`, which runs ruff, checks
that every source file carries its SPDX header, and scans staged content
against the pattern files in `.git/private-hooks/` (untracked, one regex per
line, empty when you have no such patterns).

The Spanner tests run against the emulator and skip unless
`SPANNER_EMULATOR_HOST` is set.

## License

MIT. See `LICENSE`.
