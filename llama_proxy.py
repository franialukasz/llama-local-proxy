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
from collections import deque
from mlflow_tracker import MLflowTracker
import llama_benchy
from runners import build_runners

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
MCP_PORT = CFG["ports"]["mcp"]
LOG_FILE = CFG["logs"]["proxy_file"]
if not os.path.isabs(LOG_FILE):
    LOG_FILE = os.path.join(base_dir, LOG_FILE)
LOG_DIR = os.path.dirname(LOG_FILE)
os.makedirs(LOG_DIR, exist_ok=True)
DEFAULT_MODEL = CFG["defaults"]["model"]

# --- SECURITY ---
# Access mode: "local" = no auth/limits, "internet" = API key + limits.
# Picked at startup (security.mode in config.json or an interactive prompt)
# and applied by configure_security() below.
SEC = CFG.get("security", {})
API_KEY = (SEC.get("api_key") or "").strip() or None
MAX_BODY_MB = int(SEC.get("max_body_mb", 10))
RATE_LIMIT_PER_MIN = int(SEC.get("rate_limit_per_minute", 60))
MAX_BODY_BYTES = MAX_BODY_MB * 1024 * 1024
# Read-only status endpoints. A client watching them (Strata's Monitor tab polls /metrics
# every second) must not spend the budget of real model requests, and their polling is not
# worth an INFO line every time.
MONITORING_PATHS = ("/metrics", "/health", "/global/health", "/props", "/slots", "/v1/status",
                    "/proxy/status", "/proxy/llama-status", "/proxy/llama-update-status",
                    "/proxy/engine-status", "/proxy/engine-update-status",
                    "/proxy/bench-status", "/proxy/bench-models", "/proxy/bench-result")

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

# --- ENGINE RUNNERS (dependency injection) ---
# The proxy talks to backends only through the EngineRunner interface. build_runners
# reads config.json and returns {id: runner}; "llama" is always present, "strata" only
# when strata.enabled. Cross-engine switching lives in BackendManager below.
RUNNERS = build_runners(CFG, base_dir, logger, LOG_DIR)

mlflow_server_process = None

class BackendManager:
    """Owns the runner registry and which backend is active, and keeps the right
    engine running between requests. It is the only place that knows about more than
    one engine at a time (it stops one before starting the other); each runner still
    owns its own process and port."""

    def __init__(self, runners, logger):
        self.runners = runners
        self.logger = logger
        self.active = "llama"
        self.lock = threading.Lock()

    def active_runner(self):
        return self.runners[self.active]

    def ensure_server(self, target_path):
        """Makes sure the right backend is running with the right model.
        target_path: None (keep the current one), a llama.cpp model path, or "strata".
        Call with self.lock held and the turn taken (nobody is generating)."""
        strata = self.runners.get("strata")
        llama = self.runners["llama"]

        if self.active == "strata":
            # Keep Strata (no target, or an explicit Strata target): just make sure it is alive.
            if target_path is None or target_path == "strata":
                if not strata.is_alive():
                    self.logger.warning("Strata is not running - starting it")
                    if not strata.start():
                        return False, "Failed to start Strata"
                return True, None
            # --- Backend switch: Strata -> llama.cpp ---
            self.logger.info(f"Switching backend: Strata -> llama.cpp ({os.path.basename(target_path)}) - "
                             f"stopping Strata first (RAM release can take a while)")
            strata.stop()
            self.active = "llama"
            if not llama.start(target_path):
                self.logger.error("llama-server failed to start - switching back to Strata")
                self.active = "strata"
                strata.start()
                return False, "Failed to start llama-server (switched back to Strata)"
            return True, None

        # active == llama
        if target_path == "strata":
            # --- Backend switch: llama.cpp -> Strata ---
            self.logger.info("Switching backend: llama.cpp -> Strata (stopping llama-server, "
                             "loading the model - this takes a few minutes)")
            prev_model = llama.current_target()
            llama.stop()
            self.active = "strata"
            if not strata.start():
                self.logger.error("Strata failed to start - switching back to llama.cpp")
                self.active = "llama"
                if prev_model:
                    llama.start(prev_model)
                return False, "Failed to start Strata (switched back to llama.cpp)"
            return True, None

        if not llama.is_alive():
            llama.stop()  # clean up a process that died in the meantime
            if target_path is None:
                models = get_models_map()
                if not models:
                    return False, "No models found in the model directory"
                target_path = list(models.values())[0]
                self.logger.info(f"No model name in the request - starting the first one: "
                                 f"{os.path.basename(target_path)}")
            if not llama.start(target_path):
                return False, "Failed to start llama-server"
            return True, None

        # llama is running - possibly switch the model (only now, between requests)
        if target_path is not None and target_path != llama.current_target():
            self.logger.info(f"Switching model: {os.path.basename(llama.current_target() or '?')} -> "
                             f"{os.path.basename(target_path)}")
            llama.stop()
            if not llama.start(target_path):
                return False, "Failed to start llama-server"
        return True, None

    def stop_all(self):
        for runner in self.runners.values():
            runner.stop()


BACKENDS = BackendManager(RUNNERS, logger)

class FIFOTurn:
    """FIFO queueing - up to `capacity` requests at a time, in arrival order.
    capacity 1 (llama.cpp, or Strata without "parallel"): only one request runs, as before.
    A request that needs a model/backend switch (barrier=True) first drains every running
    request: the switch still happens only when nobody is generating. After the switch it
    calls downgrade() and keeps running as a normal request."""
    def __init__(self, capacity=1):
        self._lock = threading.Lock()
        self._capacity = max(1, int(capacity))
        self._free = self._capacity      # permits nobody is using
        self._active = 0                 # requests that acquired and have not released
        self._barriers = 0               # of those: the ones holding the exclusive switch
        self._waiters = deque()

    def _admit_locked(self):
        while self._waiters:
            ev, barrier = self._waiters[0]
            take = self._capacity if barrier else 1
            if self._free < take:
                break
            self._waiters.popleft()
            self._free -= take
            self._active += 1
            if barrier:
                self._barriers += 1
            ev.set()

    def acquire(self, desc="request", barrier=False):
        """Takes the right to run (every permit at once when barrier).
        Returns the queue position (0 = did not wait)."""
        need = self._capacity if barrier else 1
        with self._lock:
            barrier_ahead = any(b for _, b in self._waiters)
            if self._free >= need and not (barrier_ahead and not barrier):
                self._free -= need
                self._active += 1
                if barrier:
                    self._barriers += 1
                return 0
            ev = threading.Event()
            self._waiters.append((ev, barrier))
            pos = len(self._waiters)
            logger.info(f"{desc} - entered the queue (position {pos}{', exclusive' if barrier else ''})")
        ev.wait()
        return pos

    def downgrade(self):
        """A barrier request whose switch is done (ensure_server returned) gives back the
        extra permits and keeps one, like a normal request: only the switch itself is exclusive."""
        with self._lock:
            if self._barriers:
                self._barriers -= 1
                self._free += self._capacity - 1
                self._admit_locked()

    def release(self):
        with self._lock:
            self._active -= 1
            if self._barriers:
                # a barrier request (switching or already downgraded) returns every permit it took
                self._free += self._capacity
                self._barriers -= 1
            else:
                self._free += 1
            self._admit_locked()

    def queued(self):
        with self._lock:
            return len(self._waiters)

    def active(self):
        with self._lock:
            return self._active > 0

    def in_flight(self):
        with self._lock:
            return self._active - self._barriers

_strata_runner = RUNNERS.get("strata")
turn = FIFOTurn(_strata_runner.parallel if _strata_runner else 1)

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
    """'llama' (llama.cpp via llama-server) or 'strata' (the MoE runner).
    strata.backend in config.json wins; else an interactive prompt (TTY);
    else 'llama' (non-interactive start, e.g. systemd)."""
    if "strata" not in RUNNERS:
        return "llama"
    forced = str(CFG.get("strata", {}).get("backend") or "").strip().lower()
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

def _route_target(model_name):
    """Maps a requested model name to an ensure_server target: "strata", a llama.cpp
    model path, or None (no specific model). Routing to Strata is decided by the Strata
    runner itself (handles_model); everything else is resolved as a .gguf on disk."""
    strata = RUNNERS.get("strata")
    if strata and strata.handles_model(model_name):
        return "strata"
    return resolve_model_path(model_name)

def _engine_from_query(path):
    """Parses ?engine=llama|strata from a request path; defaults to the active backend."""
    from urllib.parse import urlparse, parse_qs
    q = parse_qs(urlparse(path).query)
    engine = (q.get("engine") or [""])[0].strip().lower()
    if engine in RUNNERS:
        return RUNNERS[engine]
    return BACKENDS.active_runner()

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

    def _is_monitoring(self):
        return any(self.path.startswith(p) for p in MONITORING_PATHS)

    def _check_access(self):
        """Auth + rate limit gate. Returns True when the request may proceed."""
        if not self._authorized():
            logger.warning(f"401 Unauthorized: {self.client_address[0]} {self.command} {self.path}")
            self.send_json_error(401, "Unauthorized - missing or invalid API key")
            return False
        if self._is_monitoring():
            return True   # status polling is not model traffic: auth yes, rate limit no
        if not rate_limiter.allow(self.client_address[0]):
            logger.warning(f"429 Rate limit exceeded: {self.client_address[0]} {self.path}")
            self.send_json_error(429, "Rate limit exceeded - too many requests")
            return False
        return True

    def handle_forward(self, method, body=None):
        """Forwards the request to the active backend (llama-server or Strata).
        Returns a dict with the status and the response body (for mlflow logging)."""
        backend_port = BACKENDS.active_runner().port()
        url = f"http://localhost:{backend_port}{self.path}"
        is_monitoring = self._is_monitoring()
        log = logger.debug if is_monitoring else logger.info
        log(f"[{method}] {self.path} -> {url}")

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
                    log("Response streamed successfully.")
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

        # Engine version status (installed vs latest). ?engine=llama|strata (default: active).
        # force=1 = always ask GitHub (default: cached result, no query).
        if self.path.startswith("/proxy/engine-status"):
            runner = _engine_from_query(self.path)
            force = "force=1" in self.path
            try:
                data = runner.check_update(force=force)
            except Exception as e:
                logger.error(f"engine-status ({runner.name}): {e}")
                data = {"error": str(e)}
            self.send_json(200, data)
            return

        # Progress of an ongoing engine update (?engine=..., default: active)
        if self.path.startswith("/proxy/engine-update-status"):
            self.send_json(200, _engine_from_query(self.path).update_state())
            return

        # llama.cpp compatibility aliases (kept for existing clients / the MCP server)
        if self.path == "/proxy/llama-status":
            force = "force=1" in self.path
            try:
                data = RUNNERS["llama"].check_update(force=force)
            except Exception as e:
                logger.error(f"llama-status: {e}")
                data = {"error": str(e)}
            self.send_json(200, data)
            return
        if self.path == "/proxy/llama-update-status":
            self.send_json(200, RUNNERS["llama"].update_state())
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

        # Proxy status: active backend + queue
        if self.path == "/proxy/status":
            with BACKENDS.lock:
                runner = BACKENDS.active_runner()
                status = {
                    "in_flight": turn.in_flight(),
                    "queued": turn.queued(),
                    "mlflow": TRACKER.status(),
                }
                status.update(runner.status())
            if runner.name == "strata":
                # outside the lock: a status request must not hold the queue behind a network call
                status["strata_live"] = runner.live()
            self.send_json(200, status)
            return

        # Override /v1/models - return ALL models from disk, not just loaded one
        # (Strata mode: forward - Strata lists its own model)
        if self.path == "/v1/models":
            if BACKENDS.active == "strata":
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
            strata = RUNNERS.get("strata")
            if strata and strata.model_id not in seen:
                unique_models.append({
                    "id": strata.model_id,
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

        # Update an engine from its source (?engine=llama|strata, default: active; force=1 = re-download).
        # llama.cpp downloads a build; Strata reports the manual update command (it rebuilds via ./update.sh).
        if self.path.startswith("/proxy/engine-update"):
            runner = _engine_from_query(self.path)
            force = "force=1" in self.path
            st = runner.start_update(force=force)
            running = st.get("status") in ("checking", "downloading", "extracting")
            self.send_json(202 if running else 200, {"started": running, "state": st})
            return

        # llama.cpp compatibility alias (kept for existing clients / the MCP server)
        if self.path == "/proxy/llama-update":
            force = "force=1" in self.path
            st = RUNNERS["llama"].start_update(force=force)
            running = st.get("status") in ("checking", "downloading", "extracting")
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

        if BACKENDS.active == "strata":
            strata = RUNNERS.get("strata")
            if model_name is None or (strata and strata.handles_model(model_name)):
                target_path = None  # Strata stays
            else:
                target_path = resolve_model_path(model_name)
                if target_path is None:
                    self.send_json_error(404, f"Unknown model: {model_name} (not a llama.cpp model on disk, "
                                              f"and not the Strata model '{strata.model_id}')")
                    return
        else:
            target_path = _route_target(model_name)
        desc = f"POST {self.path} [model: {model_name}, IP: {self.client_address[0]}]"

        # --- QUEUING: up to `parallel` requests at once for Strata, one at a time for llama.cpp;
        # a request that would switch the model or the backend waits for all running ones to finish ---
        active = BACKENDS.active
        current = BACKENDS.active_runner().current_target()
        needs_switch = (
            target_path == "strata" and active != "strata"
        ) or (
            active == "strata" and target_path is not None and target_path != "strata"
        ) or (
            active != "strata" and target_path is not None and target_path != current
        )
        pos = turn.acquire(desc, barrier=needs_switch)
        try:
            with BACKENDS.lock:
                ok, err = BACKENDS.ensure_server(target_path)
                if not ok:
                    self.send_json_error(500, err)
                    return
            if needs_switch:
                turn.downgrade()  # the switch is done: keep one permit, let others run beside this request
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
    BACKENDS.stop_all()
    print("[Proxy] Stopped. Press ENTER to exit...")
    try:
        input()
    except Exception:
        pass
    sys.exit(0)

mcp_process = None

def _log_startup_check(runner_name, chk):
    """Logs the result of a runner's startup version check (shared by both engines)."""
    if not chk.get("checked"):
        logger.info(f"{runner_name}: version check failed ({chk.get('error')})")
    elif chk.get("updated"):
        logger.info(f"{runner_name}: updated to {chk['state'].get('to_version')}")
    elif chk.get("skipped"):
        logger.info(f"{runner_name}: version {chk['info'].get('latest')} available - {chk['skipped']}")
    elif chk.get("declined"):
        logger.info(f"{runner_name}: version {chk['info']['latest']} available - user declined the update")
    else:
        logger.info(f"{runner_name} up to date: {chk['info'].get('installed')}")

def run_proxy():
    global mcp_process
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Backend: llama.cpp (llama-server) or Strata (MoE)
    BACKENDS.active = _pick_backend()
    logger.info(f"Backend: {BACKENDS.active}")

    # Access mode (before the MCP server starts, so it can read a freshly
    # generated key from config.json)
    mode = _pick_security_mode()
    configure_security(mode)
    if API_KEY:
        logger.info(f"Access mode: INTERNET (API key auth, rate limit: {RATE_LIMIT_PER_MIN or 'off'} req/min/IP, "
                    f"max body: {MAX_BODY_BYTES // (1024*1024)} MB)")
    else:
        logger.info("Access mode: LOCAL (no authentication, no limits)")

    # Auto-start MCP server if venv exists
    mcp_script = os.path.join(base_dir, "llama_mcp_server.py")
    venv_python = os.path.join(base_dir, "mcp_venv", "bin", "python3")
    if os.path.exists(venv_python) and os.path.exists(mcp_script):
        # A stale MCP server from a previous proxy run may still hold the port
        from runners import net
        net.ensure_port_free(MCP_PORT, logger)
        logger.info(f"Starting MCP server in the background (port {MCP_PORT})...")
        mcp_log_file = open(os.path.join(base_dir, "logs", "mcp_server.log"), "a")
        mcp_process = subprocess.Popen([venv_python, mcp_script], preexec_fn=os.setsid,
                                       stdout=mcp_log_file, stderr=subprocess.STDOUT)

    # Auto-start MLflow tracking server
    start_mlflow_server()

    active_runner = BACKENDS.active_runner()

    # Engine version check at startup: one query, then start the active engine.
    try:
        _log_startup_check(active_runner.name, active_runner.startup_check())
    except Exception as e:
        logger.info(f"{active_runner.name}: startup check failed: {e}")

    local_ip = get_local_ip()
    if BACKENDS.active == "llama":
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
            if not active_runner.start(default_path):
                logger.error("Failed to load the default model")
        else:
            logger.warning(f"Default model not found: {DEFAULT_MODEL}")

        llama_bin, _ = active_runner.resolve_binary()
        llama_ver, _, llama_bt = active_runner.installed_version()
        print(f"=== Llama Dynamic Proxy ===")
        print(f"Local IP:    {local_ip}")
        print(f"Proxy:       http://{local_ip}:{PROXY_PORT}")
        print(f"Target Port: {active_runner.port()}")
        print(f"llama.cpp:   {llama_ver or '?'} ({llama_bt}) -> {llama_bin}")
        print(f"Default Model: {DEFAULT_MODEL}")
        if "strata" in RUNNERS:
            print(f"Strata:      {RUNNERS['strata'].model_id} (auto-switches on request)")
        print(f"MLflow:      {TRACKER.status()} ({TRACKER.tracking_uri})")
        print(f"Access:      {'INTERNET - API key required' if API_KEY else 'LOCAL - no authentication, no limits'}")
        print(f"Logs: {LOG_FILE}")
        print(f"===========================\n")
    else:
        # Strata: start the MoE runner (the model loads in 30-90 s)
        if not active_runner.start():
            logger.error("Failed to start Strata")
        print(f"=== Llama Dynamic Proxy (Strata) ===")
        print(f"Local IP:    {local_ip}")
        print(f"Proxy:       http://{local_ip}:{PROXY_PORT}")
        print(f"Target Port: {active_runner.port()}")
        print(f"Backend:     Strata {active_runner.model} ({active_runner.model_id})")
        print(f"llama.cpp:   {DEFAULT_MODEL} (auto-switches on request)")
        print(f"MLflow:      {TRACKER.status()} ({TRACKER.tracking_uri})")
        print(f"Access:      {'INTERNET - API key required' if API_KEY else 'LOCAL - no authentication, no limits'}")
        print(f"Logs: {LOG_FILE} / {active_runner.log_file}")
        print(f"====================================\n")

    # HTTP server in a background thread - the main thread stays free for
    # the interactive benchmark prompt below
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    httpd = socketserver.ThreadingTCPServer(("", PROXY_PORT), ProxyHandler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Optional benchmark right after startup (TTY only, benchy.prompt_at_startup, llama.cpp only)
    if BACKENDS.active == "llama" and sys.stdin.isatty() and CFG.get("benchy", {}).get("prompt_at_startup", True):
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
        BACKENDS.stop_all()

if __name__ == "__main__":
    try:
        run_proxy()
    except Exception as e:
        logger.error(f"FATAL ERROR: {e}", exc_info=True)
        print(f"\n!!! ERROR: {e} !!!")
        print(f"Check {LOG_FILE}")
        input("Press ENTER to close...")
        sys.exit(1)
    print("\nProxy stopped. Press ENTER to close...")
    input()
