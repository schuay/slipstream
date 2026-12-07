# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

"""Wake-on-LAN for a host that sleeps between runs."""

from __future__ import annotations

import re
import socket
import subprocess
import time

MAC = re.compile(r"[0-9A-Fa-f]{2}([:-][0-9A-Fa-f]{2}){5}")


def magic_packet(mac: str) -> bytes:
    return b"\xff" * 6 + bytes.fromhex(re.sub("[:-]", "", mac)) * 16


def send(mac: str) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.sendto(magic_packet(mac), ("255.255.255.255", 9))


def ssh_endpoint(host: str, runner=subprocess.run) -> tuple[str, int]:
    """The address and port ssh connects to for ``host``, per the ssh config."""
    result = runner(
        ["ssh", "-G", host], stdin=subprocess.DEVNULL, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise OSError(f"ssh -G {host} failed: {(result.stderr or '').strip()}")
    options = dict(
        line.split(None, 1) for line in result.stdout.splitlines() if " " in line
    )
    try:
        return options["hostname"], int(options["port"])
    except (KeyError, ValueError) as exc:
        raise OSError(f"ssh -G {host} names no hostname and port") from exc


def wake(
    mac: str,
    address: str,
    port: int,
    wait: float,
    log=print,
    *,
    interval: float = 5.0,
) -> bool:
    """Send magic packets until ``address`` accepts connections on ``port``.

    Returns False if it does not within ``wait`` seconds.
    """
    deadline = time.monotonic() + wait
    waiting = False
    while True:
        # Resending is harmless and covers a packet lost while booting.
        try:
            send(mac)
        except OSError as exc:
            log(f"wol: {exc}")
        try:
            with socket.create_connection((address, port), timeout=interval):
                return True
        except OSError:
            if time.monotonic() >= deadline:
                return False
            if not waiting:
                log(f"waiting up to {wait:.0f}s for {address}:{port} to wake")
                waiting = True
            time.sleep(interval)
