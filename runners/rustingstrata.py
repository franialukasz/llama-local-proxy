"""RustingStrata engine runner and its updater.

RustingStrata (github.com/RustingStudio/RustingStrata) is a pure-Rust inference
engine for GGUF models: a single binary (no C++/ggml build step) that runs MoE
models bigger than VRAM on CUDA/Vulkan and serves an OpenAI/Anthropic-compatible
server. It is installed as a binary (install.sh -> ~/.local/bin, the AUR package,
or `cargo build --release`) and self-updates with `rustingstrata update`.

`RustingStrataUpdater` compares the installed binary (`rustingstrata --version`)
with the newest GitHub release and can run `rustingstrata update` in the background.
It never updates on its own: `update()` runs only after an explicit startup "yes"
(when `update_prompt` is on and stdin is a terminal) or an explicit POST to the
engine-update endpoint.

`RustingStrataRunner` is the EngineRunner the proxy uses: it starts
`rustingstrata serve --model <path> --gpu --addr 127.0.0.1:<port>` for the model
configured in the block, waits for the server to answer, and owns its process and
port. Like the other MoE runners it is a fixed-model backend (it serves the one
model named in config.json)."""

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

from . import net
from .base import EngineRunner, is_newer

DEFAULT_REPO = "RustingStudio/RustingStrata"
GITHUB_API = "https://api.github.com/repos"


def _default_binary_names():
    return ("rustingstrata",)


class RustingStrataUpdater:
    """Checks the installed RustingStrata binary against the newest GitHub release, and
    can run `rustingstrata update` in the background.

    It never updates on its own: `update()` is only called from an explicit startup "yes"
    (when `update_prompt` is enabled and stdin is a terminal) or an explicit POST to the
    engine-update endpoint."""

    def __init__(self, rs_cfg, binary_path, logger):
        self.cfg = rs_cfg or {}
        self.binary = binary_path
        self.logger = logger
        self.repo = (self.cfg.get("update_repo") or DEFAULT_REPO).strip()
        self.update_prompt = bool(self.cfg.get("update_prompt", True))
        self._latest_cache = {"ts": 0.0, "data": None}
        self._lock = threading.Lock()
        self._state = {
            "status": "idle",  # idle | updating | done | error
            "progress": 0.0,
            "message": "",
            "error": None,
            "from_version": None,
            "to_version": None,
        }

    # --- installed version -----------------------------------------------------

    def installed_version(self):
        """The installed version, read from `rustingstrata --version` (falling back to
        `-V` / `version`). Any of them may be None when the binary is missing or silent."""
        if not self.binary or not os.path.exists(self.binary):
            return None
        for flag in ("--version", "-V", "version"):
            try:
                out = subprocess.run([self.binary, flag], capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                continue
            text = (out.stdout or "") + (out.stderr or "")
            m = re.search(r"\d+\.\d+(?:\.\d+)?", text)
            if m:
                return m.group(0)
        return None

    # --- newest release --------------------------------------------------------

    def get_latest_release(self):
        """The newest published release tag (e.g. 'v1.8.6'). Cached after the first query."""
        with self._lock:
            if self._latest_cache["data"] is not None:
                return self._latest_cache["data"]
        req = urllib.request.Request(f"{GITHUB_API}/{self.repo}/releases/latest",
                                     headers={"User-Agent": "llama-proxy-updater"})
        with urllib.request.urlopen(req, timeout=20) as r:
            rel = json.load(r)
        latest = {
            "tag": rel.get("tag_name"),
            "name": rel.get("name"),
            "published": rel.get("published_at"),
            "url": rel.get("html_url"),
        }
        with self._lock:
            self._latest_cache["ts"] = time.time()
            self._latest_cache["data"] = latest
        return latest

    def check_update(self, force=False):
        """Compares the installed binary with the newest release. GitHub is queried only on
        force or when the cache is empty (once at startup)."""
        latest = None
        error = None
        if force or self._latest_cache["data"] is None:
            try:
                latest = self.get_latest_release()
            except Exception as e:
                error = str(e)
        else:
            latest = self._latest_cache["data"]

        installed = self.installed_version()
        up_to_date = (latest is not None and installed is not None
                      and not is_newer(latest.get("tag"), installed))
        result = {
            "supported": True,
            "installed": installed,
            "binary": self.binary,
            "latest": latest.get("tag") if latest else None,
            "latest_release": latest,
            "up_to_date": up_to_date,
            "update_mode": f"{os.path.basename(self.binary) or 'rustingstrata'} update",
            "update_hint": self.update_hint(),
        }
        if error:
            result["error"] = error
        return result

    # --- update execution ------------------------------------------------------

    def _set_state(self, **kw):
        with self._lock:
            self._state.update(kw)

    def get_state(self):
        with self._lock:
            return dict(self._state)

    def update(self, force=False):
        """Runs `rustingstrata update` in the background. Non-blocking - returns the current
        state. Calling again during an ongoing update does not start a second one."""
        with self._lock:
            if self._state["status"] == "updating":
                return dict(self._state)
            self._state.update(status="updating", progress=0.0, error=None,
                               message="Starting update...", from_version=None, to_version=None)
        threading.Thread(target=self._do_update, daemon=True).start()
        return self.get_state()

    def _do_update(self):
        try:
            if not self.binary or not os.path.exists(self.binary):
                raise RuntimeError(f"rustingstrata binary not found: {self.binary}")
            installed = self.installed_version()
            self._set_state(status="updating", progress=0.0,
                            message="Running rustingstrata update...",
                            from_version=installed, to_version=None)
            log_path = os.path.join(os.path.dirname(os.path.abspath(self.binary)), "rustingstrata-update.log") \
                if os.path.dirname(os.path.abspath(self.binary)) else "rustingstrata-update.log"
            self.logger.info(f"RustingStrata update: running rustingstrata update (log: {log_path})")
            with open(log_path, "w") as lf:
                proc = subprocess.run([self.binary, "update"],
                                      stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
            if proc.returncode != 0:
                raise RuntimeError(f"rustingstrata update exited with code {proc.returncode} (see {log_path})")

            with self._lock:
                self._latest_cache["data"] = None
            new_version = self.installed_version()
            self._set_state(status="done", progress=100.0,
                            message=f"RustingStrata updated to {new_version or '?'} (see rustingstrata-update.log)",
                            to_version=new_version)
        except Exception as e:
            self._set_state(status="error", error=str(e), message=str(e))
            self.logger.error(f"RustingStrata update failed: {e}")

    def startup_check(self):
        """One check at proxy startup. If the binary is behind the newest release, print it.
        When update_prompt is on and stdin is a terminal, offer to run `rustingstrata update`
        and only act after an explicit 'yes'. Without a terminal it stays a report."""
        try:
            info = self.check_update(force=True)
        except Exception as e:
            return {"checked": False, "updated": False, "error": str(e)}

        if info.get("up_to_date") or not info.get("latest"):
            return {"checked": True, "updated": False, "info": info}

        print(f"\n[rustingstrata] Update available: {info['latest']} (installed {info['installed'] or '?'})")
        if not self.update_prompt or not sys.stdin.isatty():
            print(f"[rustingstrata] To update: {info['update_hint']}")
            return {"checked": True, "updated": False,
                    "skipped": "no prompt (update_prompt off or not a terminal)", "info": info}

        try:
            ans = input("[rustingstrata] Update now (rustingstrata update)? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return {"checked": True, "updated": False, "skipped": "interrupted", "info": info}
        if ans not in ("y", "yes"):
            return {"checked": True, "updated": False, "declined": True, "info": info}

        self.update(force=False)
        while True:
            s = self.get_state()
            sys.stdout.write(f"\r[rustingstrata] {s['status']:>10} {s['progress']:5.1f}%  {s['message'][:80]}")
            sys.stdout.flush()
            if s["status"] in ("done", "error"):
                break
            time.sleep(1)
        print()
        return {"checked": True, "updated": s["status"] == "done", "state": s, "info": info}

    def update_state(self):
        return dict(self.get_state(), supported=True)

    def start_update(self, force=False):
        return self.update(force=force)

    def update_hint(self):
        return "rustingstrata update"


class RustingStrataRunner(EngineRunner):
    """Runs `rustingstrata serve` for one configured GGUF model and owns its process and port."""

    name = "rustingstrata"
    fixed_model = True

    def __init__(self, cfg, base_dir, logger, log_dir):
        self.cfg = cfg or {}
        self.base_dir = base_dir
        self.logger = logger
        self.log_dir = log_dir

        r = self.cfg.get("rustingstrata", {}) or {}
        self._r = r
        self.binary = self._resolve_binary(r)
        self.model = r.get("model", "")
        self.model_id = r.get("model_id", "qwen3.8-flash-next")
        # Extra names this engine also answers (e.g. "qwen3.8-flash-next" so clients
        # configured for the Strata model keep working when RustingStrata is active).
        self.model_aliases = tuple(str(a).strip().lower() for a in (r.get("model_aliases") or []))
        self.port_num = int(r.get("port", 8081))
        self.host = r.get("host", "127.0.0.1")
        self.ready_timeout = int(r.get("ready_timeout_s", 900))
        self.stop_timeout = int(r.get("stop_timeout_s", 60))
        self.log_file = os.path.join(log_dir, "rustingstrata.log")
        self.health_path = r.get("health_path", "/health")
        self.parallel = max(1, min(8, int(r.get("parallel") or 1)))
        self.gpu = bool(r.get("gpu", True))
        self.backend = r.get("backend")  # cuda | vulkan | hip, or None (let the engine pick)
        self.extra_args = [str(a) for a in (r.get("extra_args") or [])]
        # Extra environment variables for the engine process (e.g. STRATA_NVRTC when the
        # CUDA toolkit is not on the loader path, STRATA_KV_GROW_MOE, STRATA_WARMUP).
        self.env_extra = {str(k): str(v) for k, v in (r.get("env") or {}).items()}

        self.updater = RustingStrataUpdater(r, self.binary, logger)
        self._process = None
        self._log_handle = None

    # --- binary resolution -----------------------------------------------------

    def _resolve_binary(self, r):
        """The rustingstrata binary: an explicit config path, else ~/.local/bin, else PATH."""
        explicit = r.get("path")
        if explicit:
            p = explicit if os.path.isabs(explicit) else os.path.join(self.base_dir, explicit)
            return p
        local = os.path.join(os.path.expanduser("~"), ".local", "bin", "rustingstrata")
        if os.path.exists(local):
            return local
        return shutil.which("rustingstrata")

    # --- lifecycle -------------------------------------------------------------

    def port(self):
        return self.port_num

    def is_alive(self):
        return self._process is not None and self._process.poll() is None

    def current_target(self):
        return self.model_id if self.is_alive() else None

    def handles_model(self, model_name):
        """True when the requested model name refers to the RustingStrata model:
        its model_id (exact or as a fragment) or one of its model_aliases (exact)."""
        if not model_name:
            return False
        name = str(model_name).strip().lower()
        mid = self.model_id.lower()
        return name == mid or mid in name or name in self.model_aliases

    def build_cmd(self):
        cmd = [self.binary, "serve", "--model", self.model,
               "--addr", f"{self.host}:{self.port_num}"]
        if self.gpu:
            cmd.append("--gpu")
        if self.backend:
            cmd += ["--backend", self.backend]
        cmd += self.extra_args
        return cmd

    def start(self, target=None):
        if not self.binary or not os.path.exists(self.binary):
            self.logger.error("rustingstrata binary not found - install it "
                              "(curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh) "
                              "or set rustingstrata.path in config.json.")
            return False
        if not self.model:
            self.logger.error("rustingstrata.model is not set in config.json (a path to a .gguf).")
            return False
        if self._process is None or self._process.poll() is not None:
            if not net.ensure_port_free(self.port_num, self.logger, self.host):
                self.logger.error(f"Cannot start RustingStrata because port {self.port_num} "
                                  f"is still occupied by another process.")
                return False

        cmd = self.build_cmd()
        ver = self.updater.installed_version()
        self.logger.info(f"RustingStrata: {ver or '?'} -> {self.binary}")
        self.logger.info(f"Starting RustingStrata: {' '.join(cmd)}")
        self._log_handle = open(self.log_file, "a")
        self._log_handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} RustingStrata start =====\n")
        self._log_handle.flush()
        env = os.environ.copy()
        env.update(self.env_extra)
        self._process = subprocess.Popen(
            cmd, preexec_fn=os.setsid, env=env,
            stdout=self._log_handle, stderr=subprocess.STDOUT,
        )

        self.logger.info(f"Waiting for RustingStrata to load the model (timeout: {self.ready_timeout}s)...")
        if not self._wait_ready():
            self.logger.error(f"RustingStrata was not ready in {self.ready_timeout}s - killing it. "
                              f"Last lines:\n{net.log_tail(self.log_file)}")
            self.stop()
            return False
        return True

    def _wait_ready(self):
        deadline = time.time() + self.ready_timeout
        waited = 0
        while time.time() < deadline:
            if self._process is not None and self._process.poll() is not None:
                self.logger.error(f"RustingStrata exited early (code {self._process.poll()}) - "
                                  f"last lines of {self.log_file}:\n{net.log_tail(self.log_file)}")
                self._process = None
                return False
            if self._probe_ready():
                self.logger.info("RustingStrata ready!")
                return True
            waited += 2
            if waited % 30 == 0:
                self.logger.info(f"Still waiting for RustingStrata... ({waited}s)")
            time.sleep(2)
        return False

    def _probe_ready(self):
        base = f"http://{self.host}:{self.port_num}"
        try:
            with urllib.request.urlopen(base + self.health_path, timeout=2) as resp:
                if resp.getcode() == 200:
                    return True
        except Exception:
            pass
        # Fallback: an OpenAI-compatible server is up once /v1/models answers.
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=2) as resp:
                return resp.getcode() == 200
        except Exception:
            return False

    def stop(self):
        net.terminate_process_group(self._process, self.logger, "RustingStrata",
                                    stop_timeout=self.stop_timeout, kill_timeout=5)
        self._process = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    # --- status ----------------------------------------------------------------

    def status(self):
        return {
            "backend": "rustingstrata",
            "current_model": self.model_id if self.is_alive() else None,
            "server_alive": self.is_alive(),
            "rustingstrata_cmd": self.build_cmd() if self.binary else None,
        }

    # --- updates (delegates to RustingStrataUpdater) ---------------------------

    def check_update(self, force=False):
        data = self.updater.check_update(force=force)
        data["update_state"] = self.updater.update_state()
        return data

    def start_update(self, force=False):
        return self.updater.start_update(force=force)

    def update_state(self):
        return self.updater.update_state()

    def startup_check(self):
        return self.updater.startup_check()
