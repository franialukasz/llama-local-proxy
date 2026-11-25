"""Low-level port and process helpers shared by every engine runner and the proxy.

These were extracted from llama_proxy.py so that a runner owns its own backend
port and process lifecycle without duplicating the socket bookkeeping. Every
function takes an explicit `logger` so the helpers stay dependency-injection
friendly and write to whichever logger the caller uses."""

import os
import re
import signal
import socket
import subprocess
import time


def port_socket_states(port):
    """Counts sockets bound to the given local port, keyed by TCP state
    (from /proc/net/tcp): '0A' = LISTEN, '06' = TIME_WAIT, ..."""
    states = {}
    hex_port = f"{port:04X}"
    for path in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            with open(path, "r") as f:
                lines = f.readlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4:
                continue
            if parts[1].rsplit(":", 1)[-1] == hex_port:
                states[parts[3]] = states.get(parts[3], 0) + 1
    return states


def connectable(port, host, attempts=10, timeout=0.2):
    for _ in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def is_port_in_use(port, host="127.0.0.1"):
    """True when the port cannot be bound: a LISTEN socket exists (even one
    that no longer accepts connections - a hung or shutting-down process)
    or something is actively accepting."""
    if port_socket_states(port).get("0A", 0) > 0:
        return True
    return connectable(port, host)


def find_pids_bound_to_port(port):
    pids = set()
    try:
        out = subprocess.check_output(["ss", "-lntp", f"sport = :{port}"],
                                      stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.CalledProcessError):
        out = ""
    for line in out.splitlines():
        match = re.search(r"pid=(\d+)", line)
        if match:
            pids.add(int(match.group(1)))
    if pids:
        return sorted(pids)
    try:
        out = subprocess.check_output(["lsof", "-n", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
                                      stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    for item in out.splitlines():
        try:
            pids.add(int(item.strip()))
        except ValueError:
            continue
    return sorted(pids)


def signal_pid(pid, sig):
    try:
        pgid = os.getpgid(pid)
        if pgid == pid:
            # The process leads its own group (started via setsid) -
            # signaling the group is safe.
            os.killpg(pgid, sig)
            return
    except (AttributeError, OSError, ProcessLookupError):
        pass
    try:
        os.kill(pid, sig)
    except OSError:
        pass


def ensure_port_free(port, logger, host="127.0.0.1", time_wait_timeout=65):
    """Makes sure the port is bindable: kills stale listeners (including hung
    ones that no longer accept connections) and waits out leftover TIME_WAIT
    sockets - llama-server does not set SO_REUSEADDR, so a recent server-side
    close blocks a fresh bind for up to ~60s."""
    while True:
        states = port_socket_states(port)
        if states.get("0A", 0) == 0 and not connectable(port, host):
            if states.get("06", 0) > 0:
                logger.warning(f"Port {port} has leftover TIME_WAIT sockets - "
                               f"waiting up to {time_wait_timeout}s for them to clear...")
                deadline = time.time() + time_wait_timeout
                while time.time() < deadline:
                    if port_socket_states(port).get("06", 0) == 0:
                        return True
                    time.sleep(1)
                logger.error(f"Port {port} is still in TIME_WAIT after {time_wait_timeout}s.")
                return False
            return True
        pids = find_pids_bound_to_port(port)
        if not pids:
            logger.warning(f"Port {port} is busy, but no PID could be identified; "
                           f"cannot safely reclaim it.")
            return False
        logger.warning(f"Port {port} is already in use by PID(s): {pids}. Cleaning up stale process.")
        for pid in pids:
            signal_pid(pid, signal.SIGTERM)
        deadline = time.time() + 5
        while time.time() < deadline and is_port_in_use(port, host):
            time.sleep(0.2)
        if is_port_in_use(port, host):
            for pid in find_pids_bound_to_port(port):
                signal_pid(pid, signal.SIGKILL)
            time.sleep(0.5)
        if is_port_in_use(port, host):
            logger.error(f"Port {port} is still occupied after cleanup attempt.")
            return False


def terminate_process_group(process, logger, label, stop_timeout=10, kill_timeout=5):
    """Stops a process started with setsid: SIGTERM to the whole group, then
    SIGKILL after `stop_timeout`. Safe to call on an already-exited process."""
    if process is None:
        return
    if process.poll() is not None:
        logger.info(f"{label} already exited (code {process.returncode})")
        return
    logger.info(f"Stopping {label}...")
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        process.wait(timeout=stop_timeout)
    except subprocess.TimeoutExpired:
        logger.warning(f"{label} did not stop within {stop_timeout}s - forcing it (SIGKILL)")
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
            process.wait(timeout=kill_timeout)
        except Exception as e:
            logger.error(f"Error while stopping {label}: {e}")
    except Exception as e:
        logger.error(f"Error while stopping {label}: {e}")


def log_tail(path, n=40):
    """Last n lines of a log file (for error reporting)."""
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""
