import http.server
import hmac
import secrets
import socketserver
import subprocess
import json
import os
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

def ensure_server(target_path):
    """Makes sure the server is running with the right model.
    Call with the lock held and the turn taken (nobody is generating)."""
    global current_model_path, server_process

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
        """Forwards the request to llama-server.
        Returns a dict with the status and the response body (for mlflow logging)."""
        url = f"http://localhost:{SERVER_PORT}{self.path}"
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

                # Stream the response chunk by chunk
                try:
                    while True:
                        chunk = response.read(8192)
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
                status = {
                    "current_model": os.path.basename(current_model_path) if current_model_path else None,
                    "server_alive": bool(server_process is not None and server_process.poll() is None),
                    "in_flight": 1 if turn.active() else 0,
                    "queued": turn.queued(),
                    "mlflow": TRACKER.status(),
                }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(status).encode('utf-8'))
            return

        # Override /v1/models - return ALL models from disk, not just loaded one
        if self.path == "/v1/models":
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

        target_path = resolve_model_path(model_name)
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
    stop_llama_server()
    print("[Proxy] Stopped. Press ENTER to exit...")
    try:
        input()
    except Exception:
        pass
    sys.exit(0)

def run_proxy():
    import sys
    global mcp_process
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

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
    print(f"MLflow:      {TRACKER.status()} ({TRACKER.tracking_uri})")
    print(f"Access:      {'INTERNET - API key required' if API_KEY else 'LOCAL - no authentication, no limits'}")
    print(f"Logs: {LOG_FILE}")
    print(f"===========================\n")

    # HTTP server in a background thread - the main thread stays free for
    # the interactive benchmark prompt below
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    httpd = socketserver.ThreadingTCPServer(("", PROXY_PORT), ProxyHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Optional benchmark right after startup (TTY only, benchy.prompt_at_startup)
    if sys.stdin.isatty() and CFG.get("benchy", {}).get("prompt_at_startup", True):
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
