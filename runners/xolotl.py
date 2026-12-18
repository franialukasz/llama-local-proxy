"""Xolotl engine runner and its updater.

Xolotl (github.com/Indras-Mirror/Xolotl) is a frontier-MoE engine grown from Strata:
a git clone whose engine is built locally (cmake + ninja), serving several models
behind one OpenAI/Anthropic-compatible server. Like Strata it is not a downloadable
binary, so an update means `git pull` + a rebuild through the repo's own update
script; the runner only *checks* for a newer version and reports it, and rebuilds
only after an explicit "yes" at startup (or an explicit POST to engine-update).

Unlike Strata, Xolotl has no single fixed launch script: how a model is served
depends on the model (a per-model run script, `serve.server --config`, a shell
wrapper). So the runner is driven by a configurable `serve_cmd` in config.json: a
command list whose entries may contain the placeholders {port}, {model}, {pack},
{config}, {path} and {model_id}, substituted from the config block before the start.
`engine_args` are appended verbatim. The readiness probe polls the server's health
endpoint (Strata-style {"loaded": true}) and falls back to /v1/models.

`XolotlUpdater` compares the installed clone (git tag, falling back to the commit)
with the newest GitHub release and can run the repo's update command in the
background. Xolotl keeps the app at the repo root (setup.sh / update.sh), not in a
terminal/ subfolder like newer Strata clones."""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

from . import net
from .base import EngineRunner, is_newer

DEFAULT_REPO = "Indras-Mirror/Xolotl"
GITHUB_API = "https://api.github.com/repos"


def _update_command(repo_root):
    """The command that updates Xolotl (git pull + rebuild), run from the repo root.
    Newer clones deleted update.sh and use `setup.sh --update`; older ones had update.sh."""
    if repo_root and os.path.isfile(os.path.join(repo_root, "update.sh")):
        return ["sh", "update.sh"]
    return ["sh", "setup.sh", "--update"]


class XolotlUpdater:
    """Checks the installed Xolotl clone against the newest GitHub release, and can run
    the repo's update command (git pull + rebuild) in the background.

    It never rebuilds on its own: `update()` is only called from an explicit startup
    "yes" (when `update_prompt` is enabled and stdin is a terminal) or an explicit POST
    to the engine-update endpoint. When the repo publishes no releases the check reports
    the manual update command instead of a version comparison."""

    def __init__(self, xolotl_cfg, xolotl_path, logger):
        self.cfg = xolotl_cfg or {}
        self.path = xolotl_path
        self.logger = logger
        self.repo = (self.cfg.get("update_repo") or DEFAULT_REPO).strip()
        self.update_cmd = _update_command(xolotl_path)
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

    def installed_release(self):
        """The installed Xolotl release = the git tag of the clone, or the short commit
        when there is no tag. None when the path is not a git clone."""
        if self.path and os.path.isdir(os.path.join(self.path, ".git")):
            try:
                out = subprocess.check_output(["git", "-C", self.path, "describe", "--tags", "--always"],
                                              stderr=subprocess.DEVNULL, text=True).strip()
                return out or None
            except (OSError, subprocess.CalledProcessError):
                return None
        return None

    # --- newest release --------------------------------------------------------

    def get_latest_release(self):
        """The newest published release tag, or None when the repo has no releases.
        Cached after the first query so status polling does not hit GitHub repeatedly."""
        with self._lock:
            if self._latest_cache["data"] is not None:
                return self._latest_cache["data"]
        req = urllib.request.Request(f"{GITHUB_API}/{self.repo}/releases/latest",
                                     headers={"User-Agent": "llama-proxy-updater"})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                rel = json.load(r)
        except urllib.error.HTTPError as e:
            # 404 = the repository has no published releases: nothing to compare against.
            if e.code == 404:
                latest = {"tag": None, "name": None, "published": None, "url": None, "no_releases": True}
            else:
                raise
        else:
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
        """Compares the installed clone with the newest release. GitHub is queried only
        on force or when the cache is empty (once at startup). When the repo publishes no
        releases the result carries no_releases and up_to_date stays None (a manual update)."""
        latest = None
        error = None
        if force or self._latest_cache["data"] is None:
            try:
                latest = self.get_latest_release()
            except Exception as e:
                error = str(e)
        else:
            latest = self._latest_cache["data"]

        release = self.installed_release()
        has_release = bool(latest and latest.get("tag"))
        up_to_date = (has_release and release is not None
                      and not is_newer(latest.get("tag"), release))
        result = {
            "supported": True,
            "installed": release,
            "latest": latest.get("tag") if latest else None,
            "latest_release": latest,
            "no_releases": bool(latest and latest.get("no_releases")),
            "up_to_date": up_to_date if has_release else None,
            "update_mode": " ".join(self.update_cmd),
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
        """Runs the update in the background (git pull + rebuild). Non-blocking - returns
        the current state. Calling again during an ongoing update does not start a second."""
        with self._lock:
            if self._state["status"] == "updating":
                return dict(self._state)
            self._state.update(status="updating", progress=0.0, error=None,
                               message="Starting update...", from_version=None, to_version=None)
        threading.Thread(target=self._do_update, daemon=True).start()
        return self.get_state()

    def _do_update(self):
        try:
            if not self.path or not os.path.isdir(self.path):
                raise RuntimeError(f"Xolotl path not found: {self.path}")
            cmd = self.update_cmd
            if not os.path.isfile(os.path.join(self.path, cmd[1])):
                raise RuntimeError(f"{cmd[1]} not found in {self.path}")

            installed = self.installed_release()
            self._set_state(status="updating", progress=0.0,
                            message=f"Running {' '.join(cmd)} (git pull + rebuild)...",
                            from_version=installed, to_version=None)
            log_path = os.path.join(self.path, "xolotl-update.log")
            self.logger.info(f"Xolotl update: running {' '.join(cmd)} (log: {log_path})")
            with open(log_path, "w") as lf:
                proc = subprocess.run(cmd, cwd=self.path,
                                      stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
            if proc.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} exited with code {proc.returncode} (see {log_path})")

            with self._lock:
                self._latest_cache["data"] = None
            new_version = self.installed_release()
            self._set_state(status="done", progress=100.0,
                            message=f"Xolotl updated to {new_version or '?'} (see xolotl-update.log)",
                            to_version=new_version)
        except Exception as e:
            self._set_state(status="error", error=str(e), message=str(e))
            self.logger.error(f"Xolotl update failed: {e}")

    def startup_check(self):
        """One check at proxy startup. If the clone is behind the newest release, print it.
        When update_prompt is on and stdin is a terminal, offer to run the update and only
        act after an explicit 'yes'. Without a terminal it stays a report."""
        try:
            info = self.check_update(force=True)
        except Exception as e:
            return {"checked": False, "updated": False, "error": str(e)}

        if info.get("no_releases"):
            print(f"[xolotl] No published releases to compare against - to update: {info['update_hint']}")
            return {"checked": True, "updated": False, "skipped": "no releases", "info": info}
        if info.get("up_to_date") or not info.get("latest"):
            return {"checked": True, "updated": False, "info": info}

        print(f"\n[xolotl] Update available: {info['latest']} (installed {info['installed'] or '?'})")
        if not self.update_prompt or not sys.stdin.isatty():
            print(f"[xolotl] To update (git pull + rebuild): {info['update_hint']}")
            return {"checked": True, "updated": False,
                    "skipped": "no prompt (update_prompt off or not a terminal)", "info": info}

        try:
            ans = input("[xolotl] Update now (git pull + rebuild)? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return {"checked": True, "updated": False, "skipped": "interrupted", "info": info}
        if ans not in ("y", "yes"):
            return {"checked": True, "updated": False, "declined": True, "info": info}

        self.update(force=False)
        while True:
            s = self.get_state()
            sys.stdout.write(f"\r[xolotl] {s['status']:>10} {s['progress']:5.1f}%  {s['message'][:90]}")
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
        if not self.path:
            return "run ./setup.sh --update in the Xolotl folder"
        return f"cd {self.path} && {' '.join(self.update_cmd)}"


class XolotlRunner(EngineRunner):
    """Runs Xolotl for one configured model and owns its process and port.

    The serve command is configurable (`serve_cmd`) because Xolotl serves different
    models through different commands; its entries may contain {port}, {model}, {pack},
    {config}, {path} and {model_id}, filled from the config block."""

    name = "xolotl"
    fixed_model = True

    def __init__(self, cfg, base_dir, logger, log_dir):
        self.cfg = cfg or {}
        self.base_dir = base_dir
        self.logger = logger
        self.log_dir = log_dir

        x = self.cfg.get("xolotl", {}) or {}
        self._x = x
        self.path = x.get("path", "")
        self.model_id = x.get("model_id", "qwen3.8-flash-next")
        # Extra names this engine also answers (see rustingstrata.model_aliases).
        self.model_aliases = tuple(str(a).strip().lower() for a in (x.get("model_aliases") or []))
        self.model = x.get("model", "")
        self.pack = x.get("pack", "")
        self.config = x.get("config", "")
        self.port_num = int(x.get("port", 8099))
        self.ready_timeout = int(x.get("ready_timeout_s", 900))
        self.stop_timeout = int(x.get("stop_timeout_s", 60))
        self.log_file = os.path.join(log_dir, "xolotl.log")
        self.health_path = x.get("health_path", "/health")
        self.parallel = max(1, min(8, int(x.get("parallel") or 1)))
        # The command that starts the server. Placeholders are substituted from the block.
        self.serve_cmd = list(x.get("serve_cmd") or [])
        self.engine_args = [str(a) for a in (x.get("engine_args") or [])]
        # Extra environment variables for the engine process (same idea as rustingstrata.env).
        self.env_extra = {str(k): str(v) for k, v in (x.get("env") or {}).items()}

        self.updater = XolotlUpdater(x, self.path, logger)
        self._process = None
        self._log_handle = None

    # --- lifecycle -------------------------------------------------------------

    def port(self):
        return self.port_num

    def is_alive(self):
        return self._process is not None and self._process.poll() is None

    def current_target(self):
        return self.model_id if self.is_alive() else None

    def handles_model(self, model_name):
        """True when the requested model name refers to the Xolotl model."""
        if not model_name:
            return False
        name = str(model_name).strip().lower()
        mid = self.model_id.lower()
        return name == mid or mid in name

    def _substitute(self, token):
        """Fills the {placeholders} in one serve_cmd entry from the config block."""
        return (token.replace("{port}", str(self.port_num))
                    .replace("{model}", self.model)
                    .replace("{pack}", self.pack)
                    .replace("{config}", self.config)
                    .replace("{path}", self.path)
                    .replace("{model_id}", self.model_id))

    def build_cmd(self):
        cmd = [self._substitute(str(a)) for a in self.serve_cmd]
        cmd += [self._substitute(str(a)) for a in self.engine_args]
        return cmd

    def _process_env(self):
        env = os.environ.copy()
        env.update(self.env_extra)
        return env

    def start(self, target=None):
        if not self.serve_cmd:
            self.logger.error("Xolotl serve_cmd is empty - set xolotl.serve_cmd in config.json "
                              "(the command that starts Xolotl's server, e.g. its run script or "
                              "serve.server --config).")
            return False
        if self._process is None or self._process.poll() is not None:
            if not net.ensure_port_free(self.port_num, self.logger):
                self.logger.error(f"Cannot start Xolotl because port {self.port_num} "
                                  f"is still occupied by another process.")
                return False

        cmd = self.build_cmd()
        self.logger.info(f"Starting Xolotl: {' '.join(cmd)}")
        self._log_handle = open(self.log_file, "a")
        self._log_handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} Xolotl start =====\n")
        self._log_handle.flush()
        self._process = subprocess.Popen(
            cmd, cwd=self.path or None, preexec_fn=os.setsid, env=self._process_env(),
            stdout=self._log_handle, stderr=subprocess.STDOUT,
        )

        self.logger.info(f"Waiting for Xolotl to load the model (timeout: {self.ready_timeout}s)...")
        if not self._wait_ready():
            self.logger.error(f"Xolotl was not ready in {self.ready_timeout}s - killing it. "
                              f"Last lines:\n{net.log_tail(self.log_file)}")
            self.stop()
            return False
        return True

    def _wait_ready(self):
        """Polls the health endpoint until the model is loaded. Ready when the health JSON
        reports loaded:true, or (fallback) when /v1/models answers 200."""
        deadline = time.time() + self.ready_timeout
        waited = 0
        while time.time() < deadline:
            if self._process is not None and self._process.poll() is not None:
                self.logger.error(f"Xolotl exited early (code {self._process.poll()}) - "
                                  f"last lines of {self.log_file}:\n{net.log_tail(self.log_file)}")
                self._process = None
                return False
            if self._probe_ready():
                self.logger.info("Xolotl ready!")
                return True
            waited += 2
            if waited % 30 == 0:
                self.logger.info(f"Still waiting for Xolotl... ({waited}s)")
            time.sleep(2)
        return False

    def _probe_ready(self):
        base = f"http://127.0.0.1:{self.port_num}"
        try:
            with urllib.request.urlopen(base + self.health_path, timeout=2) as resp:
                try:
                    data = json.loads(resp.read().decode())
                except (ValueError, UnicodeDecodeError):
                    data = {}
                # Strata-style health: {"loaded": true}. Otherwise a 200 is enough.
                if "loaded" in data:
                    return bool(data.get("loaded"))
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
        net.terminate_process_group(self._process, self.logger, "Xolotl",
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
            "backend": "xolotl",
            "current_model": self.model_id if self.is_alive() else None,
            "server_alive": self.is_alive(),
            "xolotl_cmd": self.build_cmd(),
        }

    # --- updates (delegates to XolotlUpdater) ----------------------------------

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
