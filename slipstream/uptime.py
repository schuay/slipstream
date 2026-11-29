# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

"""Daemon health as an Uptime Kuma push monitor, one per service.

A background thread pushes on a timer, so the push goes out while the main
thread is idle or blocked in a long job. Each push carries the latest
outcome per engine: a heartbeat repeats a failure until that engine's next
success. A hung main thread keeps the heartbeat going; only the failures it
reports are seen.
"""

from __future__ import annotations

import threading
import urllib.error
import urllib.parse
import urllib.request

from .service_logging import warning

PUSH_TIMEOUT = 10
# Uptime Kuma shows the message on the monitor; keep it readable.
MSG_MAX = 250


class Monitor:
    """Without a URL, every call is a no-op."""

    def __init__(self, url: str | None, log, every: float = 600.0):
        self.url, self.log, self.every = url, log, every
        self.failures: dict[str, str] = {}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopped = threading.Event()
        self.thread = None
        self.pushed = None
        self.push_failed = False

    def start(self) -> Monitor:
        if self.url and self.thread is None:
            self.thread = threading.Thread(target=self._run, name="uptime", daemon=True)
            self.thread.start()
        return self

    def result(self, key: str, ok: bool, msg: str = "") -> None:
        """Record ``key``'s latest outcome; a change of health pushes at once."""
        with self.lock:
            was_ok = not self.failures
            if ok:
                self.failures.pop(key, None)
            else:
                self.failures[key] = f"{key}: {msg}" if msg else key
            changed = was_ok != (not self.failures)
        if changed:
            self.wake.set()

    def close(self) -> None:
        """Stop the thread. A change of health since the last push is pushed
        first, so a fatal error recorded just before exit still goes out."""
        if self.thread is None:
            return
        self.stopped.set()
        self.wake.set()
        self.thread.join(PUSH_TIMEOUT + 1)
        self.thread = None

    def status(self) -> tuple[bool, str]:
        with self.lock:
            if self.failures:
                return False, "; ".join(self.failures.values())
            return True, "ok"

    def _run(self) -> None:
        while not self.stopped.is_set():
            # Read after the clear below, so a change that woke us is in it.
            self._push(*self.status())
            self.wake.wait(self.every)
            self.wake.clear()
        ok, msg = self.status()
        if self.pushed is None or ok != self.pushed[0]:
            self._push(ok, msg)

    def _push(self, ok: bool, msg: str) -> None:
        reason = push(self.url, ok, msg)
        if reason is None:
            self.pushed = (ok, msg)
            if self.push_failed:
                self.log("uptime push recovered")
            self.push_failed = False
        else:
            # Once per streak: a down monitor is retried every heartbeat.
            if not self.push_failed:
                self.log(warning(f"uptime push failed: {reason}"))
            self.push_failed = True


def push_request_url(url: str, ok: bool, msg: str) -> str:
    """``url`` with this push's status and message.

    Kuma displays a push URL with ``?status=up&msg=OK&ping=``; those are
    replaced, not appended to, since Kuma reads a repeated ``status`` as down.
    """
    parts = urllib.parse.urlsplit(url)
    query = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if k not in ("status", "msg", "ping")
    ]
    query += [("status", "up" if ok else "down"), ("msg", msg[:MSG_MAX])]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def push(url: str, ok: bool, msg: str) -> str | None:
    """One push to an Uptime Kuma push URL; the error, or None."""
    try:
        with urllib.request.urlopen(
            push_request_url(url, ok, msg), timeout=PUSH_TIMEOUT
        ):
            pass
    # Unlike the URL, the error text carries no token.
    except urllib.error.HTTPError as exc:
        exc.close()
        return str(exc)
    except OSError as exc:
        return str(exc)
    return None


def monitor(cfg, service: str, log) -> Monitor:
    """The monitor for ``service``, a no-op without a configured URL.

    It pushes nothing until started, so one-shot modes can share the code
    that records outcomes."""
    uptime = cfg.uptime
    return Monitor(getattr(uptime, service), log, uptime.heartbeat_seconds)
