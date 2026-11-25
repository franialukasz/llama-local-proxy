import logging
import signal
import socket
import subprocess
import sys
import time

from runners.net import (
    ensure_port_free,
    is_port_in_use,
    port_socket_states,
    signal_pid,
)

# ensure_port_free logs what it does; a quiet logger keeps the test output clean.
logger = logging.getLogger("test_port_cleanup")


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start_listener(port):
    return subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _stop(proc):
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _make_time_wait(port):
    """Creates a TIME_WAIT socket on the given port: the server side closes
    the connection first, so the 2-minute TIME_WAIT lands on the server port."""
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", port))
    srv.listen(1)
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.connect(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()
    srv.close()
    cli.close()
    time.sleep(0.2)


def test_is_port_in_use_detects_listener():
    port = _free_port()
    proc = _start_listener(port)
    try:
        assert is_port_in_use(port) is True
    finally:
        _stop(proc)


def test_port_states_detects_listen():
    port = _free_port()
    proc = _start_listener(port)
    try:
        deadline = time.time() + 5  # interpreter startup takes a moment
        while time.time() < deadline and port_socket_states(port).get("0A", 0) == 0:
            time.sleep(0.1)
        assert port_socket_states(port).get("0A", 0) >= 1
    finally:
        _stop(proc)


def test_port_states_detects_time_wait():
    port = _free_port()
    _make_time_wait(port)
    assert port_socket_states(port).get("06", 0) >= 1


def test_ensure_port_free_reports_stuck_time_wait():
    # TIME_WAIT cannot be killed - with a short timeout the function must give up
    port = _free_port()
    _make_time_wait(port)
    assert ensure_port_free(port, logger, time_wait_timeout=1) is False


def test_ensure_port_free_kills_listener():
    port = _free_port()
    proc = _start_listener(port)
    try:
        assert is_port_in_use(port) is True
        assert ensure_port_free(port, logger) is True
        assert is_port_in_use(port) is False
    finally:
        _stop(proc)


def test_signal_pid_only_kills_the_target():
    # The child shares our process group - signal_pid must kill only it,
    # never the whole group (the old killpg version killed the test run itself).
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        signal_pid(proc.pid, signal.SIGTERM)
        proc.wait(timeout=5)
        assert proc.returncode != 0
    finally:
        _stop(proc)
    # Reaching this point means our own process group survived.
