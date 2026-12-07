# Copyright 2026 The slipstream developers
# SPDX-License-Identifier: MIT

import socket
import subprocess

import pytest

from slipstream import wol


def test_magic_packet():
    packet = wol.magic_packet("00:11:22:33:44:55")
    assert packet == b"\xff" * 6 + bytes.fromhex("001122334455") * 16
    assert packet == wol.magic_packet("00-11-22-33-44-55")


def test_ssh_endpoint_follows_the_ssh_config():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        out = "host nas\nuser me\nhostname 192.0.2.7\nport 2222\nidentityfile ~/a b\n"
        return subprocess.CompletedProcess(command, 0, out, "")

    assert wol.ssh_endpoint("me@nas", runner) == ("192.0.2.7", 2222)
    assert calls == [["ssh", "-G", "me@nas"]]


@pytest.mark.parametrize("code, out", [(255, ""), (0, "hostname nas\n")])
def test_ssh_endpoint_failure(code, out):
    def runner(command, **kwargs):
        return subprocess.CompletedProcess(command, code, out, "bad config")

    with pytest.raises(OSError, match="ssh -G nas"):
        wol.ssh_endpoint("nas", runner)


@pytest.fixture
def sent(monkeypatch):
    sent = []
    monkeypatch.setattr(wol, "send", sent.append)
    return sent


def test_wake_returns_once_the_host_listens(sent):
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        logs = []
        assert wol.wake("00:11:22:33:44:55", "127.0.0.1", port, 5, logs.append)
    assert sent == ["00:11:22:33:44:55"] and not logs


def test_wake_resends_until_the_wait_ends_and_logs_once(sent):
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    logs = []
    assert not wol.wake(
        "00:11:22:33:44:55", "127.0.0.1", port, 0.3, logs.append, interval=0.05
    )
    assert len(sent) > 1
    assert logs == [f"waiting up to 0s for 127.0.0.1:{port} to wake"]


def test_wake_survives_a_failed_send(monkeypatch):
    def send(mac):
        raise OSError("network is unreachable")

    monkeypatch.setattr(wol, "send", send)
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        port = server.getsockname()[1]
        logs = []
        assert wol.wake("00:11:22:33:44:55", "127.0.0.1", port, 5, logs.append)
    assert logs == ["wol: network is unreachable"]


def test_send_broadcasts_the_packet_to_the_discard_port(monkeypatch):
    seen = {}

    class Socket:
        def __init__(self, family, kind):
            seen["socket"] = (family, kind)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def setsockopt(self, *args):
            seen["option"] = args

        def sendto(self, data, address):
            seen["sent"] = (data, address)

    monkeypatch.setattr(wol.socket, "socket", Socket)
    wol.send("00:11:22:33:44:55")
    assert seen == {
        "socket": (socket.AF_INET, socket.SOCK_DGRAM),
        "option": (socket.SOL_SOCKET, socket.SO_BROADCAST, 1),
        "sent": (wol.magic_packet("00:11:22:33:44:55"), ("255.255.255.255", 9)),
    }
