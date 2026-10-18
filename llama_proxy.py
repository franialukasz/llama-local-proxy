import http.server
import hmac
import secrets
import socketserver
import subprocess
import json
import os
import shutil
import time
import signal
import sys
import urllib.request
import urllib.error
import threading
import logging
import socket
import re
from collections import deque
from mlflow_tracker import MLflowTracker
import llama_updater
import llama_benchy

# --- VENV BOOTSTRAP ---
# Launched with the system python and .venv exists? Re-exec inside the venv (mlflow).
# To skip: LLAMA_PROXY_NO_VENV=1
_base_dir = os.path.dirname(os.path.abspath(__file__))
_venv_py = os.path.join(_base_dir, ".venv", "bin", "python3")
if (
    "LLAMA_PROXY_NO_VENV" not in os.environ
    and os.path.exists(_venv_py)
    and sys.prefix == sys.base_prefix  # not yet running inside any venv
):
    try:
        os.execv(_venv_py, [_venv_py] + sys.argv)
    except OSError:
        pass  # venv broken - keep running with the current interpreter

# --- CONFIGURATION ---
base_dir = _base_dir
with open(os.path.join(base_dir, "config.json"), "r") as f:
    CFG = json.load(f)

MODEL_DIR = CFG["paths"]["model_dir"]
PROXY_PORT = CFG["ports"]["proxy"]
SERVER_PORT = CFG["ports"]["server"]
MCP_PORT = CFG["ports"]["mcp"]
LOG_FILE = CFG["logs"]["proxy_file"]
if not os.path.isabs(LOG_FILE):
    LOG_FILE = os.path.join(base_dir, LOG_FILE)
SERVER_STDERR_FILE = CFG["logs"]["server_stderr_file"]
if not os.path.isabs(SERVER_STDERR_FILE):
    SERVER_STDERR_FILE = os.path.join(base_dir, SERVER_STDERR_FILE)
LOG_DIR = os.path.dirname(LOG_FILE)
os.makedirs(LOG_DIR, exist_ok=True)
DEFAULT_MODEL = CFG["defaults"]["model"]
DEFAULT_CONTEXT = CFG["defaults"]["context"]
MODEL_CONTEXTS = CFG["model_contexts"]
SAMPLING = CFG["sampling"]
SPEC = CFG["speculation"]
SERVER_OPTS = CFG["server"]

# --- STRATA (second backend: the 125B MoE runner) ---
STRATA_CFG = CFG.get("strata", {})
STRATA_ENABLED = bool(STRATA_CFG.get("enabled", False))
STRATA_PATH = STRATA_CFG.get("path", "")
STRATA_MODEL = STRATA_CFG.get("model", "")
STRATA_MODEL_ID = STRATA_CFG.get("model_id", "qwen3.8-flash-next")
STRATA_PORT = int(STRATA_CFG.get("port", 8080))
STRATA_READY_TIMEOUT = int(STRATA_CFG.get("ready_timeout_s", 900))
STRATA_STOP_TIMEOUT = int(STRATA_CFG.get("stop_timeout_s", 60))
STRATA_LOG_FILE = os.path.join(LOG_DIR, "strata.log")
# The engine's own config file (run-<model>.sh reads it). config.json is the source of truth for
# the engine's command line: strata.engine_args + strata.context are written into it before start.
STRATA_CONFIG_FILE = STRATA_CFG.get("config") or (
    os.path.join(STRATA_PATH, f"strata-{STRATA_MODEL.lower()}.json") if STRATA_PATH else "")
STRATA_ENGINE_ARGS = STRATA_CFG.get("engine_args") or []
STRATA_CONTEXT = STRATA_CFG.get("context") or {}
STRATA_SERVE = STRATA_CFG.get("serve") or {}
# Both Strata logs (the engine's own and the proxy's copy of its stdout) are appended to forever.
# These two numbers say how much of the past to keep when the engine is about to start.
STRATA_LOG_KEEP_LAUNCHES = int(STRATA_CFG.get("log_keep_launches", 3))
STRATA_LOG_KEEP_DAYS = int(STRATA_CFG.get("log_keep_days", 7))
STRATA_START_MARK = re.compile(r"^===== (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) Strata start =====")
STRATA_ENGINE_START_MARK = re.compile(r"^\[strata\] (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) engine started:")

# --- SECURITY ---
# Access mode: "local" = no auth/limits, "internet" = API key + limits.
# Picked at startup (security.mode in config.json or an interactive prompt)
# and applied by configure_security() below.
SEC = CFG.get("security", {})
API_KEY = (SEC.get("api_key") or "").strip() or None
MAX_BODY_MB = int(SEC.get("max_body_mb", 10))
RATE_LIMIT_PER_MIN = int(SEC.get("rate_limit_per_minute", 60))
MAX_BODY_BYTES = MAX_BODY_MB * 1024 * 1024

# --- LOGGING ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ProxyDebug")

# --- MLFLOW TRACKING (separate module, bool flag in config.json) ---
TRACKER = MLflowTracker(CFG.get("mlflow", {}))
CAPTURE_LIMIT = 2 * 1024 * 1024  # max bytes of the response kept for logging

# --- STATE ---
current_model_path = None
server_process = None
strata_process = None
strata_log_file = None
backend = "llama"  # "llama" (llama.cpp) or "strata" - picked at startup
mcp_process = None
mcp_log_file = None
mlflow_server_process = None
lock = threading.Lock()

class FIFOTurn:
    """FIFO queueing - only one request at a time, in arrival order.
    A model switch can happen only after the current request finishes."""
    def __init__(self):
        self._lock = threading.Lock()
        self._value = 1
        self._waiters = deque()

    def acquire(self, desc="request"):
        """Takes the right to run. Returns the queue position (0 = did not wait)."""
        with self._lock:
            if self._value > 0:
                self._value -= 1
                return 0
            ev = threading.Event()
            self._waiters.append(ev)
            pos = len(self._waiters)
            logger.info(f"{desc} - entered the queue (position {pos})")
        ev.wait()
        return pos

    def release(self):
        with self._lock:
            if self._waiters:
                self._waiters.popleft().set()
            else:
                self._value += 1

    def queued(self):
        with self._lock:
            return len(self._waiters)

    def active(self):
        with self._lock:
            return self._value == 0

turn = FIFOTurn()

class RateLimiter:
    """Sliding window per client IP: at most N requests per 60 seconds."""
    def __init__(self, max_per_minute):
        self._max = max_per_minute
        self._hits = {}
        self._lock = threading.Lock()

    def allow(self, ip):
        if not self._max:
            return True
        now = time.time()
        with self._lock:
            dq = self._hits.get(ip)
            if dq is None:
                dq = self._hits[ip] = deque()
            while dq and now - dq[0] > 60:
                dq.popleft()
            if len(dq) >= self._max:
                return False
            dq.append(now)
            if len(self._hits) > 1000:
                stale = [k for k, v in self._hits.items() if not v or now - v[-1] > 120]
                for k in stale:
                    del self._hits[k]
            return True

rate_limiter = RateLimiter(RATE_LIMIT_PER_MIN)

def _save_api_key(key):
    """Persists a generated API key to config.json (security.api_key)."""
    path = os.path.join(base_dir, "config.json")
    try:
        with open(path, "r") as f:
            data = json.load(f)
        data.setdefault("security", {})["api_key"] = key
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
    except Exception as e:
        logger.error(f"Failed to save the API key to config.json: {e}")

def _pick_security_mode():
    """security.mode from config.json, else an interactive prompt (TTY),
    else 'local' with a warning (non-interactive start, e.g. systemd)."""
    mode = str(SEC.get("mode") or "").strip().lower()
    if mode in ("local", "internet"):
        return mode
    if sys.stdin.isatty():
        try:
            ans = input("[security] Access mode? [l]ocal (no auth) / [i]nternet (API key + limits) [i]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "i"
        return "local" if ans in ("l", "local") else "internet"
    logger.warning("security.mode not set in config.json and no TTY - defaulting to 'local' (no auth)!")
    return "local"

def _pick_backend():
    """'llama' (llama.cpp via llama-server) or 'strata' (the 125B MoE runner).
    strata.backend in config.json wins; else an interactive prompt (TTY);
    else 'llama' (non-interactive start, e.g. systemd)."""
    if not STRATA_ENABLED:
        return "llama"
    forced = str(STRATA_CFG.get("backend") or "").strip().lower()
    if forced in ("llama", "strata"):
        return forced
    if sys.stdin.isatty():
        try:
            ans = input("[backend] Which backend? [l]lama.cpp (llama-proxy) / [s]trata (Qwen 125B MoE) [l]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "l"
        return "strata" if ans in ("s", "strata") else "llama"
    logger.warning("strata is enabled but strata.backend is not set in config.json and there is no TTY - defaulting to 'llama'")
    return "llama"

def configure_security(mode):
    """Applies the access mode: 'local' = no auth/limits, 'internet' = API key + limits."""
    global API_KEY, MAX_BODY_BYTES, RATE_LIMIT_PER_MIN, rate_limiter
    if mode == "internet":
        if not API_KEY:
            API_KEY = secrets.token_hex(24)
            _save_api_key(API_KEY)
            logger.info("No security.api_key in config.json - generated a new one and saved it to config.json")
        MAX_BODY_BYTES = MAX_BODY_MB * 1024 * 1024
        RATE_LIMIT_PER_MIN = int(SEC.get("rate_limit_per_minute", 60))
    else:
        API_KEY = None
        MAX_BODY_BYTES = 0
        RATE_LIMIT_PER_MIN = 0
    rate_limiter = RateLimiter(RATE_LIMIT_PER_MIN)

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "N/A"


def _port_socket_states(port):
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

def _connectable(port, host, attempts=10, timeout=0.2):
    for _ in range(attempts):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            time.sleep(0.1)
    return False

def _is_port_in_use(port, host="127.0.0.1"):
    """True when the port cannot be bound: a LISTEN socket exists (even one
    that no longer accepts connections - a hung or shutting-down process)
    or something is actively accepting."""
    if _port_socket_states(port).get("0A", 0) > 0:
        return True
    return _connectable(port, host)


def _find_pids_bound_to_port(port):
    pids = set()
    try:
        out = subprocess.check_output(["ss", "-lntp", f"sport = :{port}"], stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.CalledProcessError):
        out = ""
    for line in out.splitlines():
        match = re.search(r"pid=(\d+)", line)
        if match:
            pids.add(int(match.group(1)))
    if pids:
        return sorted(pids)
    try:
        out = subprocess.check_output(["lsof", "-n", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], stderr=subprocess.DEVNULL, text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    for item in out.splitlines():
        try:
            pids.add(int(item.strip()))
        except ValueError:
            continue
    return sorted(pids)


def _signal_pid(pid, sig):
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


def _ensure_port_free(port, host="127.0.0.1", time_wait_timeout=65):
    """Makes sure the port is bindable: kills stale listeners (including hung
    ones that no longer accept connections) and waits out leftover TIME_WAIT
    sockets - llama-server does not set SO_REUSEADDR, so a recent server-side
    close blocks a fresh bind for up to ~60s."""
    while True:
        states = _port_socket_states(port)
        if states.get("0A", 0) == 0 and not _connectable(port, host):
            if states.get("06", 0) > 0:
                logger.warning(f"Port {port} has leftover TIME_WAIT sockets - waiting up to {time_wait_timeout}s for them to clear...")
                deadline = time.time() + time_wait_timeout
                while time.time() < deadline:
                    if _port_socket_states(port).get("06", 0) == 0:
                        return True
                    time.sleep(1)
                logger.error(f"Port {port} is still in TIME_WAIT after {time_wait_timeout}s.")
                return False
            return True
        pids = _find_pids_bound_to_port(port)
        if not pids:
            logger.warning(f"Port {port} is busy, but no PID could be identified; cannot safely reclaim it.")
            return False
        logger.warning(f"Port {port} is already in use by PID(s): {pids}. Cleaning up stale process.")
        for pid in pids:
            _signal_pid(pid, signal.SIGTERM)
        deadline = time.time() + 5
        while time.time() < deadline and _is_port_in_use(port, host):
            time.sleep(0.2)
        if _is_port_in_use(port, host):
            for pid in _find_pids_bound_to_port(port):
                _signal_pid(pid, signal.SIGKILL)
            time.sleep(0.5)
        if _is_port_in_use(port, host):
            logger.error(f"Port {port} is still occupied after cleanup attempt.")
            return False


def get_models_map():
    models = {}
    for root, _, files in os.walk(MODEL_DIR):
        for f in files:
            if f.endswith(".gguf") and not f.startswith("mmproj"):
                full_path = os.path.join(root, f)
                name = os.path.splitext(f)[0]
                models[name] = full_path
                models[f] = full_path
    return models

def start_llama_server(model_path):
    global server_process, current_model_path

    # A stale llama-server may keep the port alive after the proxy process was restarted.
    if server_process is None or server_process.poll() is not None:
        if not _ensure_port_free(SERVER_PORT, SERVER_OPTS.get("host", "127.0.0.1")):
            logger.error(f"Cannot start llama-server because port {SERVER_PORT} is still occupied by another process.")
            return False

    # Dynamic path to llama.cpp (an update does not require restarting the proxy)
    llama_server_path, llama_server_dir = llama_updater.resolve_llama_server()
    if not llama_server_path:
        logger.error("llama-server not found - no bin/llama.cpp/current and no fallback in config.json")
        return False

    context = DEFAULT_CONTEXT
    for pattern, ctx in MODEL_CONTEXTS.items():
        if pattern in model_path:
            context = ctx
            break

    spec_type = "ngram-mod,ngram-map-k4v"
    spec_extra = []
    if "MTP" in model_path or "Qwen3.6" in model_path or "Qwen3.8" in model_path:
        spec_type = "draft-mtp,ngram-mod,ngram-map-k4v"
        spec_extra = ["--spec-draft-n-max", str(SPEC["mtp_draft_n_max"]), "--spec-draft-p-min", str(SPEC["mtp_draft_p_min"])]

    cmd = [
        llama_server_path,
        "-m", model_path,
        "-c", str(context),
        "-ctv", SERVER_OPTS["cache_type_v"],
        "-ctk", SERVER_OPTS["cache_type_k"],
        "-fa", str(SERVER_OPTS["flash_attention"]),
        "-ngl", SERVER_OPTS["n_gpu_layers"],
        "-b", str(SERVER_OPTS["batch_size"]),
        "-ub", str(SERVER_OPTS["ubatch_size"]),
        "--cache-reuse", str(SERVER_OPTS["cache_reuse"]),
        "--spec-type", spec_type
    ]
    if SERVER_OPTS["no_warmup"]:
        cmd.append("--no-warmup")
    cmd.extend(["-np", str(SERVER_OPTS["n_parallel"])])
    cmd += spec_extra + [
        "--spec-ngram-mod-n-match", str(SPEC["ngram_mod_n_match"]),
        "--spec-ngram-mod-n-min", str(SPEC["ngram_mod_n_min"]),
        "--spec-ngram-mod-n-max", str(SPEC["ngram_mod_n_max"]),
        "--spec-ngram-map-k4v-size-n", str(SPEC["ngram_map_k4v_size_n"]),
        "--spec-ngram-map-k4v-size-m", str(SPEC["ngram_map_k4v_size_m"]),
        "--spec-ngram-map-k4v-min-hits", str(SPEC["ngram_map_k4v_min_hits"]),
    ]
    if SERVER_OPTS["jinja"]:
        cmd.append("--jinja")
    cmd += [
        "--temp", str(SAMPLING["temp"]),
        "--top-k", str(SAMPLING["top_k"]),
        "--top-p", str(SAMPLING["top_p"]),
        "--min-p", str(SAMPLING["min_p"]),
        "--repeat-penalty", str(SAMPLING["repeat_penalty"]),
        "--presence-penalty", str(SAMPLING["presence_penalty"]),
        "--host", SERVER_OPTS["host"],
        "--port", str(SERVER_PORT)
    ]
    
    if not os.path.exists(llama_server_path):
        logger.error(f"llama-server DOES NOT EXIST: {llama_server_path}")
        return False
    if not os.access(llama_server_path, os.X_OK):
        logger.error(f"llama-server IS NOT EXECUTABLE: {llama_server_path}")
        logger.info("Fix: chmod +x " + llama_server_path)
        return False

    ver, _, bt = llama_updater.get_installed_version()
    logger.info(f"llama.cpp: {ver or '?'} ({bt}) -> {llama_server_path}")
    logger.info(f"Starting llama-server: {os.path.basename(model_path)} [context: {context}]")
    logger.info(f"CMD: {' '.join(cmd)}")

    # Set LD_LIBRARY_PATH so it can find the .so libraries
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = llama_server_dir + ":" + env.get("LD_LIBRARY_PATH", "")

    host = SERVER_OPTS.get("host", "127.0.0.1")
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        stderr_file = open(SERVER_STDERR_FILE, "w")
        server_process = subprocess.Popen(
            cmd, preexec_fn=os.setsid, env=env,
            stdout=stderr_file, stderr=subprocess.STDOUT
        )

        # Check whether the process died right away
        time.sleep(0.5)
        poll_result = server_process.poll()
        if poll_result is None:
            break
        stderr_file.close()
        with open(SERVER_STDERR_FILE, "r") as f:
            err_content = f.read()
        if "couldn't bind" in err_content and attempt < max_attempts:
            logger.warning(f"llama-server could not bind port {SERVER_PORT} (attempt {attempt}/{max_attempts}) - waiting for the port to be fully free and retrying...")
            _ensure_port_free(SERVER_PORT, host, time_wait_timeout=15)
            continue
        logger.error(f"llama-server exited immediately! Return code: {poll_result}")
        logger.error(f"STDERR:\n{err_content}")
        logger.error(f"Try running it manually: {' '.join(cmd)}")
        return False

    stderr_file.close()
    
    ready_timeout = int(CFG.get("defaults", {}).get("ready_timeout_s", 300))
    logger.info(f"Waiting for the server to be ready (timeout: {ready_timeout}s)...")
    for i in range(ready_timeout):
        try:
            with urllib.request.urlopen(f"http://localhost:{SERVER_PORT}/v1/models", timeout=1) as resp:
                if resp.getcode() == 200:
                    logger.info("Server ready!")
                    current_model_path = model_path
                    return True
        except Exception as e:
            if i % 10 == 0:
                logger.debug(f"Waiting... ({i}s)")
        time.sleep(1)
    logger.error(f"Server did not start in {ready_timeout}s - killing it.")
    try:
        os.killpg(os.getpgid(server_process.pid), signal.SIGKILL)
    except Exception:
        pass
    server_process = None
    return False

def stop_llama_server():
    global server_process, current_model_path
    if server_process:
        proc = server_process
        if proc.poll() is None:
            logger.info("Stopping the current server...")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                logger.warning("llama-server did not stop within 10s - forcing it (SIGKILL)")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=5)
                except Exception as e:
                    logger.error(f"Error while stopping: {e}")
            except Exception as e:
                logger.error(f"Error while stopping: {e}")
        else:
            logger.info(f"llama-server already exited (code {proc.returncode})")
        server_process = None
    current_model_path = None

def _log_tail(path, n=40):
    """Last n lines of a log file (for error reporting)."""
    try:
        with open(path, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""

def _strata_engine_log():
    """The engine's own log file (the one with the per-request "prompt ... tokens" lines).
    It is the "log" key of the engine config; the conventional name is the fallback."""
    try:
        with open(STRATA_CONFIG_FILE, "r") as f:
            path = json.load(f).get("log")
        if path:
            return path
    except (OSError, ValueError):
        pass
    return os.path.join(STRATA_PATH, f"strata-{STRATA_MODEL.lower()}.log")

def _trim_launch_log(path, marker_re, keep_launches, keep_days, label):
    """Drops the oldest launches from a log the engine keeps appending to.

    keep_launches: how many marker sections (launches) to keep.
    keep_days: also drop anything older than this, even inside a kept launch.
    A trim must never block a start, so every problem is only a warning."""
    try:
        if not path or not os.path.exists(path):
            return
        with open(path, "r", errors="replace") as f:
            lines = f.readlines()
        marks = []
        for i, line in enumerate(lines):
            m = marker_re.match(line)
            if m:
                marks.append((i, time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))))
        if len(marks) <= 1:
            return  # one launch in there: nothing to cut
        cut = marks[max(0, len(marks) - max(1, keep_launches))][0]
        if keep_days:
            cutoff = time.time() - keep_days * 86400
            fresh = [i for i, ts in marks if ts >= cutoff]
            cut = max(cut, fresh[0] if fresh else len(lines))
        if cut <= 0:
            return
        tmp = path + ".trim"
        with open(tmp, "w") as f:
            f.writelines(lines[cut:])
        os.replace(tmp, path)
        kept = len([i for i, _ in marks if i >= cut])
        logger.info(f"{label}: dropped {cut} of {len(lines)} lines, kept {kept} launch "
                    f"section(s), {os.path.getsize(path) // 1024} KiB left")
    except Exception as e:
        logger.warning(f"{label}: log trim skipped ({e})")

def _strata_live():
    """What the running engine actually says about itself (a few fields of its /metrics) and whether
    that matches strata.context from config.json. None when the engine is not answering.
    config.json is what the next start will use; this is what is live right now - the two differ
    until the engine is restarted, and that is worth seeing instead of guessing."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{STRATA_PORT}/metrics", timeout=2) as resp:
            eng = json.loads(resp.read().decode()).get("engine") or {}
    except Exception:
        return None
    live = {k: eng.get(k) for k in ("max_context", "kv", "kv_resident", "expert_slots", "prefill_cap")}
    differs = {}
    for key in ("max_context", "kv"):
        want = STRATA_CONTEXT.get(key)
        if want is not None and live.get(key) != want:
            differs[key] = {"config": want, "live": live.get(key)}
    want_res = int(STRATA_CONTEXT.get("kv_resident") or 0)
    if int(live.get("kv_resident") or 0) != want_res:
        differs["kv_resident"] = {"config": want_res, "live": live.get("kv_resident")}
    return {"engine": live, "matches_config": not differs, "differs": differs}

def _strata_engine_args():
    """The engine's command line from config.json: engine_args plus the context block
    (max_context / kv / kv_resident / kv_grow), so raising the context is one number here."""
    args = list(STRATA_ENGINE_ARGS)
    ctx = STRATA_CONTEXT
    if ctx.get("max_context"):
        args += ["--max-context", str(int(ctx["max_context"]))]
    if ctx.get("kv"):
        args += ["--kv", str(ctx["kv"])]
    if int(ctx.get("kv_resident") or 0) > 0:
        args += ["--kv-resident", str(int(ctx["kv_resident"]))]
    if ctx.get("kv_grow"):
        args.append("--kv-grow")
    return args

def sync_strata_config():
    """Writes the engine args from config.json into Strata's config file (the one run-<model>.sh uses).
    Idempotent: it writes only when something differs, and keeps the previous file as <config>.bak."""
    if not STRATA_CONFIG_FILE or not STRATA_ENGINE_ARGS:
        return
    try:
        with open(STRATA_CONFIG_FILE, "r") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        logger.warning(f"Strata config {STRATA_CONFIG_FILE} unreadable - keeping it as it is: {e}")
        return
    args = _strata_engine_args()
    wanted = dict(cfg)
    wanted["args"] = args
    for key, value in STRATA_SERVE.items():
        wanted[key] = value
    if wanted == cfg:
        return
    try:
        shutil.copy2(STRATA_CONFIG_FILE, STRATA_CONFIG_FILE + ".bak")
        with open(STRATA_CONFIG_FILE, "w") as f:
            json.dump(wanted, f, indent=1)
            f.write("\n")
        logger.info(f"Strata engine args synced from config.json into {STRATA_CONFIG_FILE} "
                    f"(previous kept as {STRATA_CONFIG_FILE}.bak): {' '.join(args)}")
    except OSError as e:
        logger.warning(f"Cannot write the Strata config {STRATA_CONFIG_FILE}: {e}")

def start_strata():
    """Starts Strata (run-<model>.sh) and waits until the model is loaded."""
    global strata_process, strata_log_file

    # llama-server and Strata cannot share this machine (RAM + VRAM) - free it first
    if server_process is not None and server_process.poll() is None:
        logger.info("Stopping llama-server first (Strata needs its RAM and VRAM)")
        stop_llama_server()
    if _is_port_in_use(SERVER_PORT, SERVER_OPTS.get("host", "127.0.0.1")):
        logger.info("A stale llama-server holds the RAM and the GPU - cleaning up port " + str(SERVER_PORT))
        _ensure_port_free(SERVER_PORT, SERVER_OPTS.get("host", "127.0.0.1"))

    if strata_process is None or strata_process.poll() is not None:
        if not _ensure_port_free(STRATA_PORT):
            logger.error(f"Cannot start Strata because port {STRATA_PORT} is still occupied by another process.")
            return False

    run_script = os.path.join(STRATA_PATH, f"run-{STRATA_MODEL.lower()}.sh")
    if not os.path.exists(run_script):
        logger.error(f"Strata run script not found: {run_script}")
        logger.error(f"Strata is not set up yet - run: cd {STRATA_PATH} && ./setup.sh --setup --model {STRATA_MODEL} --gguf-dir <GGUF folder> --yes")
        return False

    sync_strata_config()
    _trim_launch_log(STRATA_LOG_FILE, STRATA_START_MARK,
                     STRATA_LOG_KEEP_LAUNCHES, STRATA_LOG_KEEP_DAYS, "Strata log")
    _trim_launch_log(_strata_engine_log(), STRATA_ENGINE_START_MARK,
                     STRATA_LOG_KEEP_LAUNCHES, STRATA_LOG_KEEP_DAYS, "Strata engine log")

    logger.info(f"Starting Strata: {run_script}")
    strata_log_file = open(STRATA_LOG_FILE, "a")
    strata_log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} Strata start =====\n")
    strata_log_file.flush()
    strata_process = subprocess.Popen(
        ["sh", run_script], preexec_fn=os.setsid,
        stdout=strata_log_file, stderr=subprocess.STDOUT
    )

    logger.info(f"Waiting for Strata to load the model (timeout: {STRATA_READY_TIMEOUT}s)...")
    deadline = time.time() + STRATA_READY_TIMEOUT
    waited = 0
    while time.time() < deadline:
        if strata_process.poll() is not None:
            logger.error(f"Strata exited early (code {strata_process.poll()}) - last lines of {STRATA_LOG_FILE}:\n{_log_tail(STRATA_LOG_FILE)}")
            strata_process = None
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{STRATA_PORT}/health", timeout=2) as resp:
                data = json.loads(resp.read().decode())
                if data.get("loaded"):
                    logger.info(f"Strata ready! (context: {data.get('max_context')}, vision: {data.get('images')})")
                    return True
        except Exception:
            pass
        waited += 2
        if waited % 30 == 0:
            logger.info(f"Still waiting for Strata... ({waited}s)")
        time.sleep(2)
    logger.error(f"Strata was not ready in {STRATA_READY_TIMEOUT}s - killing it. Last lines:\n{_log_tail(STRATA_LOG_FILE)}")
    stop_strata()
    return False

def stop_strata():
    """Stops Strata. SIGTERM takes a while: the engine releases page-locked RAM (tens of GB)."""
    global strata_process
    if strata_process:
        proc = strata_process
        if proc.poll() is None:
            logger.info("Stopping Strata...")
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=STRATA_STOP_TIMEOUT)
            except subprocess.TimeoutExpired:
                logger.warning(f"Strata did not stop within {STRATA_STOP_TIMEOUT}s - forcing it (SIGKILL)")
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    proc.wait(timeout=5)
                except Exception as e:
                    logger.error(f"Error while stopping Strata: {e}")
            except Exception as e:
                logger.error(f"Error while stopping Strata: {e}")
        else:
            logger.info(f"Strata already exited (code {proc.returncode})")
        strata_process = None

def _tracking_reachable(uri):
    try:
        urllib.request.urlopen(uri, timeout=2)
        return True
    except urllib.error.HTTPError:
        return True  # server responded (even 404 = working)
    except Exception:
        return False

def start_mlflow_server():
    """Auto-start the tracking server (when enabled and not yet running)."""
    global mlflow_server_process
    cfg = CFG.get("mlflow", {})
    if not TRACKER.is_enabled():
        return
    if not cfg.get("auto_start_server", True):
        return

    from urllib.parse import urlparse
    p = urlparse(TRACKER.tracking_uri)
    host = p.hostname or "127.0.0.1"
    port = p.port or 5000

    if _tracking_reachable(TRACKER.tracking_uri):
        logger.info(f"MLflow server already running: {TRACKER.tracking_uri}")
        return

    venv_py = os.path.join(base_dir, ".venv", "bin", "python3")
    if not os.path.exists(venv_py):
        logger.error(".venv/bin/python3 not found - cannot start the mlflow server")
        return

    backend = cfg.get("backend_store_uri", "sqlite:///mlflow.db")
    if backend.startswith("sqlite:///") and not backend.startswith("sqlite:////"):
        rel = backend[len("sqlite:///"):]
        if not os.path.isabs(rel):
            backend = "sqlite:///" + os.path.join(base_dir, rel)

    log_file = os.path.join(base_dir, "logs", "mlflow_server.log")
    cmd = [venv_py, "-m", "mlflow", "server",
           "--backend-store-uri", backend,
           "--host", host, "--port", str(port)]
    logger.info(f"Starting mlflow server: {' '.join(cmd)}")
    with open(log_file, "a") as lf:
        mlflow_server_process = subprocess.Popen(
            cmd, preexec_fn=os.setsid, stdout=lf, stderr=subprocess.STDOUT
        )

    for i in range(60):
        if mlflow_server_process.poll() is not None:
            logger.error(f"mlflow server died (rc={mlflow_server_process.poll()}) - check {log_file}")
            mlflow_server_process = None
            return
        if _tracking_reachable(TRACKER.tracking_uri):
            logger.info("MLflow server ready!")
            return
        time.sleep(1)
    logger.error("MLflow server did not respond in time - check mlflow_server.log")

def stop_mlflow_server():
    global mlflow_server_process
    if mlflow_server_process and mlflow_server_process.poll() is None:
        logger.info("Stopping mlflow server...")
        try:
            os.killpg(os.getpgid(mlflow_server_process.pid), signal.SIGTERM)
            mlflow_server_process.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(mlflow_server_process.pid), signal.SIGKILL)
            except Exception:
                pass
    mlflow_server_process = None

def resolve_model_path(model_name):
    if not model_name:
        return None
    models = get_models_map()
    if model_name in models:
        return models[model_name]
    for name, path in models.items():
        if model_name in name:
            return path
    return None

def _is_strata_model(model_name):
    """True when the requested model name refers to the Strata model."""
    if not STRATA_ENABLED or not model_name:
        return False
    name = str(model_name).strip().lower()
    mid = STRATA_MODEL_ID.lower()
    return name == mid or mid in name

def ensure_server(target_path):
    """Makes sure the right backend is running with the right model.
    target_path: None (keep the current one), a llama.cpp model path, or "strata".
    Call with the lock held and the turn taken (nobody is generating)."""
    global current_model_path, server_process, backend

    # --- Backend switch: llama.cpp -> Strata ---
    if target_path == "strata" and backend != "strata":
        logger.info("Switching backend: llama.cpp -> Strata (stopping llama-server, loading the 125B model - this takes a few minutes)")
        prev_model = current_model_path
        stop_llama_server()
        backend = "strata"
        if not start_strata():
            logger.error("Strata failed to start - switching back to llama.cpp")
            backend = "llama"
            if prev_model:
                start_llama_server(prev_model)
            return False, "Failed to start Strata (switched back to llama.cpp)"
        return True, None

    # --- Backend switch: Strata -> llama.cpp ---
    if target_path is not None and target_path != "strata" and backend == "strata":
        logger.info(f"Switching backend: Strata -> llama.cpp ({os.path.basename(target_path)}) - stopping Strata first (RAM release can take up to {STRATA_STOP_TIMEOUT}s)")
        stop_strata()
        backend = "llama"
        if not start_llama_server(target_path):
            logger.error("llama-server failed to start - switching back to Strata")
            backend = "strata"
            start_strata()
            return False, "Failed to start llama-server (switched back to Strata)"
        return True, None

    if backend == "strata":
        # One model, no switching - just make sure Strata is alive
        if strata_process is None or strata_process.poll() is not None:
            logger.warning("Strata is not running - starting it")
            if not start_strata():
                return False, "Failed to start Strata"
        return True, None

    # Did the server die in the meantime?
    if server_process is not None and server_process.poll() is not None:
        logger.warning("llama-server is not running - restarting")
        stop_llama_server()

    if server_process is None:
        if target_path is None:
            models = get_models_map()
            if not models:
                return False, "No models found in the model directory"
            target_path = list(models.values())[0]
            logger.info(f"No model name in the request - starting the first one: {os.path.basename(target_path)}")
        if not start_llama_server(target_path):
            return False, "Failed to start llama-server"
        return True, None

    # Server is running - possibly switch the model (only now, between requests)
    if target_path is not None and target_path != current_model_path:
        logger.info(f"Switching model: {os.path.basename(current_model_path or '?')} -> {os.path.basename(target_path)}")
        stop_llama_server()
        if not start_llama_server(target_path):
            return False, "Failed to start llama-server"
    return True, None

class ProxyHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def send_json_error(self, status_code, message):
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({"error": message}).encode('utf-8'))

    def send_json(self, status_code, data):
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode('utf-8'))

    def _authorized(self):
        """True when the request carries the configured API key
        ('Authorization: Bearer <key>' or 'X-API-Key: <key>').
        Always True when no key is configured."""
        if not API_KEY:
            return True
        key = None
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        if not key:
            key = self.headers.get("X-API-Key")
        if not key:
            return False
        try:
            return hmac.compare_digest(key.encode('utf-8'), API_KEY.encode('utf-8'))
        except Exception:
            return False

    def _check_access(self):
        """Auth + rate limit gate. Returns True when the request may proceed."""
        if not self._authorized():
            logger.warning(f"401 Unauthorized: {self.client_address[0]} {self.command} {self.path}")
            self.send_json_error(401, "Unauthorized - missing or invalid API key")
            return False
        if not rate_limiter.allow(self.client_address[0]):
            logger.warning(f"429 Rate limit exceeded: {self.client_address[0]} {self.path}")
            self.send_json_error(429, "Rate limit exceeded - too many requests")
            return False
        return True

    def handle_forward(self, method, body=None):
        """Forwards the request to the backend (llama-server or Strata).
        Returns a dict with the status and the response body (for mlflow logging)."""
        backend_port = STRATA_PORT if backend == "strata" else SERVER_PORT
        url = f"http://localhost:{backend_port}{self.path}"
        logger.info(f"[{method}] {self.path} -> {url}")

        req = urllib.request.Request(url, data=body, method=method)
        for key, value in self.headers.items():
            if key.lower() != 'host':
                req.add_header(key, value)

        capture = TRACKER.is_enabled()
        chunks = []
        captured = 0
        status = None
        content_type = ""

        def finish(aborted=False):
            return {
                "status": status,
                "content_type": content_type,
                "body": b"".join(chunks),
                "aborted": aborted,
            }

        try:
            with urllib.request.urlopen(req) as response:
                status = response.status
                content_type = response.headers.get("Content-Type", "") or ""
                self.send_response(response.status)
                # Pass headers through, but drop the ones that may conflict with streaming
                for key, value in response.getheaders():
                    if key.lower() not in ('transfer-encoding', 'content-length'):
                        self.send_header(key, value)
                self.end_headers()

                # Stream the response chunk by chunk.
                # urllib's addinfourl.read(8192) waits for the whole body, which makes
                # SSE arrive in bursts (measured on a 40-delta stream: 1 read, 1612 ms
                # gap). The http.client.HTTPResponse behind it has read1(), which hands
                # over whatever the socket already has (same stream: 40 reads, max 40 ms).
                fp = getattr(response, "fp", None)
                reader = getattr(response, "read1", None) or getattr(fp, "read1", None) or response.read
                try:
                    while True:
                        chunk = reader(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        if capture and captured < CAPTURE_LIMIT:
                            chunks.append(chunk)
                            captured += len(chunk)
                    logger.info("Response streamed successfully.")
                except (BrokenPipeError, ConnectionResetError) as e:
                    logger.info(f"Client cancelled the request: {e}")
                    return finish(aborted=True)

        except urllib.error.HTTPError as e:
            logger.error(f"HTTP Error: {e.code} {e.reason}")
            err_bytes = b""
            try:
                err_bytes = e.read()
                err_body = err_bytes.decode('utf-8')
                logger.error(f"Error Body: {err_body}")
                self.send_json_error(e.code, err_body)
            except:
                self.send_json_error(e.code, e.reason)
            return {"status": e.code, "content_type": "application/json", "body": err_bytes, "aborted": False}
        except (BrokenPipeError, ConnectionResetError) as e:
            logger.info(f"Client cancelled the request (broken pipe): {e}")
            return finish(aborted=True)
        except Exception as e:
            logger.error(f"Proxy Error: {e}")
            try:
                self.send_json_error(500, str(e))
            except (BrokenPipeError, ConnectionResetError):
                pass
            return {"status": 500, "content_type": "application/json", "body": b"", "aborted": False}

        return finish()

    def do_GET(self):
        logger.debug(f"GET {self.path}")

        if not self._check_access():
            return

        # Health check endpoint
        if self.path == "/global/health" or self.path == "/health":
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode('utf-8'))
            return

        # llama.cpp version status (installed vs latest on GitHub)
        # force=1 = always ask GitHub (default: cached result, no query)
        if self.path == "/proxy/llama-status":
            force = "force=1" in self.path
            try:
                data = llama_updater.check_update(force=force)
                data["update_state"] = llama_updater.get_state()
            except Exception as e:
                logger.error(f"llama-status: {e}")
                data = {"error": str(e)}
            self.send_json(200, data)
            return

        # Progress of an ongoing llama.cpp update
        if self.path == "/proxy/llama-update-status":
            self.send_json(200, llama_updater.get_state())
            return

        # Models that can be benchmarked (all .gguf on disk)
        if self.path == "/proxy/bench-models":
            models = get_models_map()
            seen = set()
            unique = []
            for name in sorted(models.keys()):
                base = name.removesuffix(".gguf")
                if base not in seen:
                    seen.add(base)
                    preferred = name
                    if not name.endswith(".gguf") and (name + ".gguf") in models:
                        preferred = name + ".gguf"
                    unique.append(preferred)
            self.send_json(200, {"models": unique})
            return

        # State of the current/last llama-benchy run
        if self.path == "/proxy/bench-status":
            self.send_json(200, llama_benchy.get_state())
            return

        # Last saved benchmark result (if any)
        if self.path.startswith("/proxy/bench-result"):
            st = llama_benchy.get_state()
            rf = st.get("result_file")
            if not rf or not os.path.exists(rf):
                self.send_json_error(404, "No benchmark result available yet")
                return
            try:
                with open(rf, "r") as f:
                    self.send_json(200, json.load(f))
            except Exception as e:
                self.send_json_error(500, f"Failed to read result: {e}")
            return

        # Proxy status: current model + queue
        if self.path == "/proxy/status":
            with lock:
                proc = strata_process if backend == "strata" else server_process
                on_strata = backend == "strata"
                status = {
                    "backend": backend,
                    "current_model": STRATA_MODEL_ID if backend == "strata" else (os.path.basename(current_model_path) if current_model_path else None),
                    "server_alive": bool(proc is not None and proc.poll() is None),
                    "in_flight": 1 if turn.active() else 0,
                    "queued": turn.queued(),
                    "mlflow": TRACKER.status(),
                    "strata_context": STRATA_CONTEXT if backend == "strata" else None,
                    "strata_args": _strata_engine_args() if backend == "strata" else None,
                }
            if on_strata:
                # outside the lock: a status request must not hold the queue behind a network call
                status["strata_live"] = _strata_live()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(status).encode('utf-8'))
            return

        # Override /v1/models - return ALL models from disk, not just loaded one
        # (Strata mode: forward - Strata lists its own model)
        if self.path == "/v1/models":
            if backend == "strata":
                self.handle_forward('GET')
                return
            models = get_models_map()
            seen = set()
            unique_models = []
            for name in sorted(models.keys()):
                # Strip .gguf if present for dedup
                base = name.removesuffix(".gguf")
                if base not in seen:
                    seen.add(base)
                    # Prefer version WITH .gguf as the id
                    preferred = name
                    if not name.endswith(".gguf") and (name + ".gguf") in models:
                        preferred = name + ".gguf"
                    unique_models.append({
                        "id": preferred,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "local",
                    })
            if STRATA_ENABLED and STRATA_MODEL_ID not in seen:
                unique_models.append({
                    "id": STRATA_MODEL_ID,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "local-strata",
                })
            response = {
                "object": "list",
                "data": unique_models,
            }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(response).encode('utf-8'))
            logger.info(f"[GET /v1/models] Returned {len(unique_models)} models from disk")
            return

        self.handle_forward('GET')

    def do_POST(self):
        if not self._check_access():
            return

        # Update llama.cpp from GitHub releases (force=1 = force re-download)
        if self.path == "/proxy/llama-update":
            force = "force=1" in self.path
            st = llama_updater.update(force=force)
            running = st["status"] in ("checking", "downloading", "extracting")
            self.send_json(202 if running else 200, {"started": running, "state": st})
            return

        # Install llama-benchy in the background (no-op if already available)
        if self.path.split("?")[0] == "/proxy/bench-setup":
            st = llama_benchy.setup()
            running = st["status"] in ("installing", "running")
            self.send_json(202 if running else 200, {"started": running, "state": st})
            return

        # Start a llama-benchy benchmark.
        # Query params: model (required), depths/pp/tg/concurrency (comma-separated ints),
        # runs, tokenizer, format, book_url, latency_mode, and bools: exact_tg, no_cache,
        # no_warmup, skip_coherence. Lists/ints fall back to benchy defaults in config.json.
        if self.path.split("?")[0] == "/proxy/bench":
            from urllib.parse import urlparse, parse_qs
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            model = q.get("model")
            if not model:
                self.send_json_error(400, "Missing required query param: model")
                return

            def as_int_list(key):
                v = q.get(key)
                if not v:
                    return None
                try:
                    return [int(x) for x in str(v).split(",") if x.strip()]
                except ValueError:
                    raise ValueError(f"Param '{key}' must be comma-separated ints")

            def as_bool(key):
                return str(q.get(key, "")).lower() in ("1", "true", "yes")

            runs = None
            if q.get("runs"):
                try:
                    runs = int(q["runs"])
                except ValueError:
                    self.send_json_error(400, "Param 'runs' must be an int")
                    return

            try:
                st = llama_benchy.start(
                    model=model,
                    depths=as_int_list("depths"),
                    pp=as_int_list("pp"),
                    tg=as_int_list("tg"),
                    runs=runs,
                    concurrency=as_int_list("concurrency"),
                    tokenizer=q.get("tokenizer"),
                    exact_tg=as_bool("exact_tg"),
                    no_cache=as_bool("no_cache"),
                    latency_mode=q.get("latency_mode"),
                    no_warmup=as_bool("no_warmup"),
                    skip_coherence=as_bool("skip_coherence"),
                    book_url=q.get("book_url"),
                    result_format=q.get("format"),
                )
            except ValueError as e:
                self.send_json_error(400, str(e))
                return
            running = st["status"] == "running"
            self.send_json(202 if running else 200, {"started": running, "state": st})
            return

        content_length = int(self.headers.get('Content-Length', 0) or 0)
        if MAX_BODY_BYTES and content_length > MAX_BODY_BYTES:
            logger.warning(f"413 Body too large: {content_length} bytes from {self.client_address[0]}")
            self.send_json_error(413, f"Request body too large (max {MAX_BODY_BYTES // (1024 * 1024)} MB)")
            return
        body = self.rfile.read(content_length)

        logger.info(f"POST {self.path} | Len: {content_length}")

        model_name = None
        request_data = None
        try:
            request_data = json.loads(body.decode('utf-8'))
            model_name = request_data.get("model")
            if model_name:
                logger.info(f"Model: {model_name}")
        except Exception as e:
            logger.warning(f"JSON parse error: {e}")

        if backend == "strata":
            if model_name is None or _is_strata_model(model_name):
                target_path = None  # Strata stays
            else:
                target_path = resolve_model_path(model_name)
                if target_path is None:
                    self.send_json_error(404, f"Unknown model: {model_name} (not a llama.cpp model on disk, and not the Strata model '{STRATA_MODEL_ID}')")
                    return
        else:
            target_path = "strata" if _is_strata_model(model_name) else resolve_model_path(model_name)
        desc = f"POST {self.path} [model: {model_name}, IP: {self.client_address[0]}]"

        # --- QUEUING: one request at a time; model switch only between requests ---
        pos = turn.acquire(desc)
        try:
            with lock:
                ok, err = ensure_server(target_path)
                if not ok:
                    self.send_json_error(500, err)
                    return
            if pos > 0:
                logger.info(f"{desc} - starting from the queue (waited at position {pos})")
            t0 = time.time()
            result = self.handle_forward('POST', body)
            TRACKER.submit(
                path=self.path,
                model_name=model_name,
                request_data=request_data,
                result=result,
                duration_s=time.time() - t0,
                client_ip=self.client_address[0],
            )
        finally:
            turn.release()

def signal_handler(sig, frame):
    global mcp_process
    logger.info("Received stop signal (Ctrl+C).")
    print("\n[Proxy] Shutting down...")
    if mcp_process and mcp_process.poll() is None:
        try:
            os.killpg(os.getpgid(mcp_process.pid), signal.SIGTERM)
            mcp_process.wait(timeout=3)
        except Exception:
            try:
                os.killpg(os.getpgid(mcp_process.pid), signal.SIGKILL)
            except Exception:
                pass
    llama_benchy.stop()
    TRACKER.shutdown()
    stop_mlflow_server()
    stop_strata()
    stop_llama_server()
    print("[Proxy] Stopped. Press ENTER to exit...")
    try:
        input()
    except Exception:
        pass
    sys.exit(0)

def run_proxy():
    import sys
    global mcp_process, backend
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Backend: llama.cpp (llama-server) or Strata (125B MoE)
    backend = _pick_backend()
    logger.info(f"Backend: {backend}")

    # Access mode (before the MCP server starts, so it can read a freshly
    # generated key from config.json)
    mode = _pick_security_mode()
    configure_security(mode)
    if API_KEY:
        logger.info(f"Access mode: INTERNET (API key auth, rate limit: {RATE_LIMIT_PER_MIN or 'off'} req/min/IP, max body: {MAX_BODY_BYTES // (1024*1024)} MB)")
    else:
        logger.info("Access mode: LOCAL (no authentication, no limits)")

    # Auto-start MCP server if venv exists
    base_dir = os.path.dirname(os.path.abspath(__file__))
    mcp_script = os.path.join(base_dir, "llama_mcp_server.py")
    venv_python = os.path.join(base_dir, "mcp_venv", "bin", "python3")
    if os.path.exists(venv_python) and os.path.exists(mcp_script):
        # A stale MCP server from a previous proxy run may still hold the port
        _ensure_port_free(MCP_PORT)
        logger.info(f"Starting MCP server in the background (port {MCP_PORT})...")
        global mcp_log_file
        mcp_log_file = open(os.path.join(base_dir, "logs", "mcp_server.log"), "a")
        mcp_process = subprocess.Popen([venv_python, mcp_script], preexec_fn=os.setsid, stdout=mcp_log_file, stderr=subprocess.STDOUT)

    # Auto-start MLflow tracking server
    start_mlflow_server()

    if backend == "llama":
        # llama.cpp version check at startup: one query to GitHub,
        # optionally an interactive prompt whether to fetch the new version (before starting the server)
        try:
            chk = llama_updater.startup_check()
            if not chk.get("checked"):
                logger.info(f"llama.cpp: version check failed ({chk.get('error')})")
            elif chk.get("updated"):
                logger.info(f"llama.cpp: updated to {chk['state'].get('to_version')}")
            elif chk.get("declined"):
                logger.info(f"llama.cpp: version {chk['info']['latest']} available - user declined the update")
            elif chk.get("skipped"):
                logger.info(f"llama.cpp: version {chk['info'].get('latest')} available "
                            f"- no prompt ({chk['skipped']})")
            else:
                logger.info(f"llama.cpp up to date: {chk['info']['installed']}")
        except Exception as e:
            logger.info(f"llama.cpp: startup check failed: {e}")

        # Load default model on startup
        models = get_models_map()
        default_path = None
        if DEFAULT_MODEL in models:
            default_path = models[DEFAULT_MODEL]
        else:
            for name, path in models.items():
                if DEFAULT_MODEL in name:
                    default_path = path
                    break

        if default_path:
            logger.info(f"Loading default model: {DEFAULT_MODEL}")
            if not start_llama_server(default_path):
                logger.error("Failed to load the default model")
        else:
            logger.warning(f"Default model not found: {DEFAULT_MODEL}")

        llama_bin, _ = llama_updater.resolve_llama_server()
        llama_ver, _, llama_bt = llama_updater.get_installed_version()
        local_ip = get_local_ip()
        print(f"=== Llama Dynamic Proxy ===")
        print(f"Local IP:    {local_ip}")
        print(f"Proxy:       http://{local_ip}:{PROXY_PORT}")
        print(f"Target Port: {SERVER_PORT}")
        print(f"llama.cpp:   {llama_ver or '?'} ({llama_bt}) -> {llama_bin}")
        print(f"Default Model: {DEFAULT_MODEL}")
        if STRATA_ENABLED:
            print(f"Strata:      {STRATA_MODEL_ID} (auto-switches on request)")
        print(f"MLflow:      {TRACKER.status()} ({TRACKER.tracking_uri})")
        print(f"Access:      {'INTERNET - API key required' if API_KEY else 'LOCAL - no authentication, no limits'}")
        print(f"Logs: {LOG_FILE}")
        print(f"===========================\n")
    else:
        # Strata: start the 125B MoE runner (the model loads in 30-90 s)
        if not start_strata():
            logger.error("Failed to start Strata")
        local_ip = get_local_ip()
        print(f"=== Llama Dynamic Proxy (Strata) ===")
        print(f"Local IP:    {local_ip}")
        print(f"Proxy:       http://{local_ip}:{PROXY_PORT}")
        print(f"Target Port: {STRATA_PORT}")
        print(f"Backend:     Strata {STRATA_MODEL} (Qwen3.8-Flash-Next 125B MoE)")
        print(f"llama.cpp:   {DEFAULT_MODEL} (auto-switches on request)")
        print(f"MLflow:      {TRACKER.status()} ({TRACKER.tracking_uri})")
        print(f"Access:      {'INTERNET - API key required' if API_KEY else 'LOCAL - no authentication, no limits'}")
        print(f"Logs: {LOG_FILE} / {STRATA_LOG_FILE}")
        print(f"====================================\n")

    # HTTP server in a background thread - the main thread stays free for
    # the interactive benchmark prompt below
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    httpd = socketserver.ThreadingTCPServer(("", PROXY_PORT), ProxyHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Optional benchmark right after startup (TTY only, benchy.prompt_at_startup, llama.cpp only)
    if backend == "llama" and sys.stdin.isatty() and CFG.get("benchy", {}).get("prompt_at_startup", True):
        try:
            ans = input("[bench] Run a benchmark now? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans in ("y", "yes"):
            llama_benchy.run_interactive()
        print("[Proxy] The proxy keeps running - press Ctrl+C to stop.\n")

    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        print("\n[Proxy] Shutting down...")
    finally:
        llama_benchy.stop()
        httpd.shutdown()
        if mcp_process and mcp_process.poll() is None:
            try:
                os.killpg(os.getpgid(mcp_process.pid), signal.SIGTERM)
                mcp_process.wait(timeout=3)
            except Exception:
                pass
        TRACKER.shutdown()
        stop_mlflow_server()
        stop_strata()
        stop_llama_server()

if __name__ == "__main__":
    try:
        run_proxy()
    except Exception as e:
        logger.error(f"FATAL ERROR: {e}", exc_info=True)
        print(f"\n!!! ERROR: {e} !!!")
        print(f"Check {LOG_FILE} and {SERVER_STDERR_FILE}")
        input("Press ENTER to close...")
        sys.exit(1)
    print("\nProxy stopped. Press ENTER to close...")
    input()
