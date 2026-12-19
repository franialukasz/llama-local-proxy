"""Strata engine runner and its updater.

Strata is installed as a git clone (the engine is built locally, its version is
recorded in engine/BUILD.json and a git tag). Unlike llama.cpp it is not a
downloadable binary: an update means `git pull` + a rebuild through the repo's own
`update.sh`. Rebuilding CUDA code is heavy, so the runner never rebuilds on its
own. It always *checks* for a newer version and reports it (status + a startup
line). When `strata.update_prompt` is enabled (default) and a newer version is
found at startup with a terminal attached, it *offers* to run `./update.sh` and
only rebuilds after an explicit "yes". Without a terminal it stays a report.

`StrataUpdater` compares the installed version (engine/BUILD.json, falling back
to `git describe`) with the newest GitHub release, and can run `./update.sh` in
the background with progress. `StrataRunner` is the EngineRunner the proxy uses:
it starts `run-<model>.sh`, waits for the model to load, syncs the engine config
from the proxy's config.json, and trims the logs."""

import json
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

DEFAULT_REPO = "Niko1221/Strata"
GITHUB_API = "https://api.github.com/repos"


def _app_dir(repo_root):
    """The directory that holds the app (venv, serve, the built engine, the run script and
    the engine config). Since the v0.2.16 layout, Strata keeps all of that in <repo>/terminal
    instead of the repo root; older clones keep it at the root. This detects which layout is
    installed the same way setup.sh does (presence of terminal/setup.py), so the proxy works
    with both without any config change."""
    if repo_root and os.path.isfile(os.path.join(repo_root, "terminal", "setup.py")):
        return os.path.join(repo_root, "terminal")
    return repo_root


def _update_command(repo_root):
    """The command that updates Strata (git pull + rebuild), run from the repo root. Newer
    clones (v0.2.16+) deleted update.sh and use `setup.sh --update`; older ones had update.sh."""
    if repo_root and os.path.isfile(os.path.join(repo_root, "update.sh")):
        return ["sh", "update.sh"]
    return ["sh", "setup.sh", "--update"]


class StrataUpdater:
    """Checks the installed Strata against the newest release on GitHub, and can run
    the repo's `./update.sh` (git pull + rebuild) in the background.

    It never rebuilds on its own: `update()` is only called from an explicit startup
    "yes" (when `update_prompt` is enabled and stdin is a terminal) or an explicit
    POST to the engine-update endpoint."""

    def __init__(self, strata_cfg, strata_path, logger):
        self.cfg = strata_cfg or {}
        self.path = strata_path
        # The app (engine, run script, config) may live in <path>/terminal on the v0.2.16+ layout.
        self.app_dir = _app_dir(strata_path)
        self.update_cmd = _update_command(strata_path)
        self.logger = logger
        self.repo = (self.cfg.get("update_repo") or DEFAULT_REPO).strip()
        # Offer to run the update at startup when a newer version is found (TTY only).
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
        """(version, source_commit, source) read from engine/BUILD.json, falling
        back to `git describe --tags`. Any of them may be None."""
        build_json = os.path.join(self.app_dir, "engine", "BUILD.json") if self.app_dir else ""
        if build_json and os.path.exists(build_json):
            try:
                with open(build_json, "r") as f:
                    info = json.load(f)
                return (info.get("version"), info.get("src"), info.get("source"))
            except (OSError, ValueError) as e:
                self.logger.debug(f"Strata BUILD.json unreadable: {e}")
        # fallback: the git tag of the clone
        if self.path and os.path.isdir(os.path.join(self.path, ".git")):
            try:
                out = subprocess.check_output(["git", "-C", self.path, "describe", "--tags", "--always"],
                                              stderr=subprocess.DEVNULL, text=True).strip()
                return (out, None, "git")
            except (OSError, subprocess.CalledProcessError):
                pass
        return (None, None, None)

    # --- newest release --------------------------------------------------------

    def get_latest_release(self):
        """The newest published release tag (e.g. 'v0.2.20'). Cached after the first
        query so status polling does not hit GitHub repeatedly."""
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

    def installed_release(self):
        """The installed Strata release = the git tag of the clone (the 0.2.x app version,
        the same numbering as the GitHub releases). The engine's own build version in
        BUILD.json is a different series (0.1.x) and is not comparable to a release tag."""
        if self.path and os.path.isdir(os.path.join(self.path, ".git")):
            try:
                out = subprocess.check_output(["git", "-C", self.path, "describe", "--tags", "--always"],
                                              stderr=subprocess.DEVNULL, text=True).strip()
                return out or None
            except (OSError, subprocess.CalledProcessError):
                return None
        return None

    def min_engine(self):
        """The engine version the installed Strata release requires, read from MIN_ENGINE in
        setup.py (e.g. '0.1.46'). Strata keeps the engine (0.1.x) and the app (0.2.x) on
        separate version tracks, so an engine older than this is stale even when the repo is
        at the newest release. Returns None if setup.py has no such constant."""
        setup_py = os.path.join(self.app_dir, "setup.py") if self.app_dir else ""
        if not setup_py or not os.path.exists(setup_py):
            return None
        try:
            with open(setup_py, "r") as f:
                m = re.search(r"MIN_ENGINE\s*=\s*\(([^)]*)\)", f.read())
            if not m:
                return None
            nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
            return ".".join(str(n) for n in nums) if nums else None
        except (OSError, ValueError):
            return None

    def check_update(self, force=False):
        """Compares the installed Strata with the newest release. Two separate checks, because
        Strata versions the app (git tag, 0.2.x) and the built engine (BUILD.json, 0.1.x) on
        different tracks:
          - repo_up_to_date:   installed git tag vs the newest GitHub release tag;
          - engine_up_to_date: installed engine (BUILD.json) vs MIN_ENGINE the release wants.
        GitHub is queried only on force or when the cache is empty (once at startup)."""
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
        engine, src, source = self.installed_version()
        min_engine = self.min_engine()
        repo_up_to_date = (latest is not None and release is not None
                           and not is_newer(latest.get("tag"), release))
        engine_up_to_date = (min_engine is None or (engine is not None
                           and not is_newer(min_engine, engine)))
        up_to_date = repo_up_to_date and engine_up_to_date
        result = {
            "supported": True,
            "installed": release,
            "installed_engine": engine,
            "min_engine": min_engine,
            "installed_commit": src,
            "install_source": source,
            "latest": latest.get("tag") if latest else None,
            "latest_release": latest,
            "up_to_date": up_to_date,
            "repo_up_to_date": repo_up_to_date,
            "engine_up_to_date": engine_up_to_date,
            "update_mode": " ".join(self.update_cmd),
            "update_hint": self.update_hint(),
        }
        if error:
            result["error"] = error
        return result

    # --- update execution (build-tool repair + the repo's update command) --------

    def _set_state(self, **kw):
        with self._lock:
            self._state.update(kw)

    def get_state(self):
        with self._lock:
            return dict(self._state)

    def update(self, force=False):
        """Runs the update in the background (build-tool repair + git pull + rebuild).
        Non-blocking - returns the current state. Calling again during an ongoing update
        does not start a second one."""
        with self._lock:
            if self._state["status"] == "updating":
                return dict(self._state)
            self._state.update(status="updating", progress=0.0, error=None,
                               message="Starting update...", from_version=None, to_version=None)
        threading.Thread(target=self._do_update, daemon=True).start()
        return self.get_state()

    def _venv_python(self):
        """The venv's python (where the engine's build tools live), or None if there is no
        venv yet - setup.sh creates one in that case."""
        py = os.path.join(self.app_dir, ".venv", "bin", "python") if self.app_dir else ""
        return py if py and os.path.exists(py) else None

    def _tool_ok(self, tool):
        """True when the venv's build tool actually runs. After the v0.2.16 layout move the
        pip launchers kept the old .venv path in their shebang and stopped executing, so a
        plain existence check is not enough - we run --version."""
        exe = os.path.join(self.app_dir, ".venv", "bin", tool) if self.app_dir else ""
        if not exe or not os.path.exists(exe):
            return False
        try:
            subprocess.run([exe, "--version"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30)
            return True
        except Exception:
            return False

    def _ensure_build_tools(self):
        """Make sure the venv's cmake/ninja run before a rebuild, so `setup.sh --update`
        does not stop with 'cmake / ninja not found after installing them'. A broken
        launcher (stale shebang after the venv moved) is fixed with a force-reinstall from
        requirements-build.txt; a healthy install is left untouched."""
        py = self._venv_python()
        if not py:
            return  # no venv yet: setup.sh will build one and install the tools itself
        broken = [t for t in ("cmake", "ninja") if not self._tool_ok(t)]
        if not broken:
            return
        req = os.path.join(self.app_dir, "requirements-build.txt")
        cmd = ([py, "-m", "pip", "install", "--force-reinstall", "-r", req]
               if os.path.exists(req) else
               [py, "-m", "pip", "install", "--force-reinstall", "cmake", "ninja"])
        self.logger.info(f"Strata update: repairing build tools ({', '.join(broken)}) in the venv ...")
        subprocess.run(cmd, cwd=self.app_dir, timeout=600)

    def _do_update(self):
        try:
            if not self.path or not os.path.isdir(self.path):
                raise RuntimeError(f"Strata path not found: {self.path}")
            cmd = self.update_cmd
            if not os.path.isfile(os.path.join(self.path, cmd[1])):
                raise RuntimeError(f"{cmd[1]} not found in {self.path}")

            installed, _, _ = self.installed_version()
            self._set_state(status="updating", progress=0.0,
                            message="Checking build tools (cmake/ninja)...",
                            from_version=installed, to_version=None)
            # A rebuild needs working build tools in the venv; repair them first so the
            # whole update is one automatic step (no manual pip install afterwards).
            self._ensure_build_tools()

            self._set_state(status="updating", progress=0.0,
                            message=f"Running {' '.join(cmd)} (git pull + rebuild)...")
            log_path = os.path.join(self.app_dir or self.path, "strata-update.log")
            self.logger.info(f"Strata update: running {' '.join(cmd)} (log: {log_path})")
            # The update does `git pull` then rebuilds the engine and refreshes Python
            # packages. It is non-interactive; give it an hour.
            with open(log_path, "w") as lf:
                proc = subprocess.run(cmd, cwd=self.path,
                                      stdout=lf, stderr=subprocess.STDOUT, timeout=3600)
            if proc.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} exited with code {proc.returncode} (see {log_path})")

            # The rebuild changed engine/BUILD.json: drop the cached "latest" so the next
            # check re-reads the freshly installed version.
            with self._lock:
                self._latest_cache["data"] = None
            new_version, _, _ = self.installed_version()
            self._set_state(status="done", progress=100.0,
                            message=f"Strata updated to {new_version or '?'} (see strata-update.log)",
                            to_version=new_version)
        except Exception as e:
            self._set_state(status="error", error=str(e), message=str(e))
            self.logger.error(f"Strata update failed: {e}")

    def startup_check(self):
        """One check at proxy startup. If the repo is behind the newest release, or the built
        engine is older than the release requires, print it. When update_prompt is on and
        stdin is a terminal, offer to run the whole update (build-tool repair + git pull +
        rebuild) and only act after an explicit 'yes'. Without a terminal it stays a report."""
        try:
            info = self.check_update(force=True)
        except Exception as e:
            return {"checked": False, "updated": False, "error": str(e)}

        if info.get("up_to_date") or not info.get("latest"):
            return {"checked": True, "updated": False, "info": info}

        reasons = []
        if not info.get("repo_up_to_date"):
            reasons.append(f"new release {info['latest']} (installed {info['installed'] or '?'})")
        if not info.get("engine_up_to_date"):
            reasons.append(f"engine {info['installed_engine'] or '?'} behind the required {info['min_engine']}")
        print(f"\n[strata] Update available: {', '.join(reasons)}")

        if not self.update_prompt or not sys.stdin.isatty():
            print(f"[strata] To update (repairs build tools, git pull + rebuild): {info['update_hint']}")
            return {"checked": True, "updated": False,
                    "skipped": "no prompt (update_prompt off or not a terminal)", "info": info}

        try:
            ans = input("[strata] Update now (build tools + git pull + rebuild)? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return {"checked": True, "updated": False, "skipped": "interrupted", "info": info}
        if ans not in ("y", "yes"):
            return {"checked": True, "updated": False, "declined": True, "info": info}

        self.update(force=False)
        while True:
            s = self.get_state()
            sys.stdout.write(f"\r[strata] {s['status']:>10} {s['progress']:5.1f}%  {s['message'][:90]}")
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
            return "run ./setup.sh --update in the Strata folder"
        return f"cd {self.path} && {' '.join(self.update_cmd)}"


class StrataRunner(EngineRunner):
    """Runs Strata (run-<model>.sh) and owns its process and port. Single-model by
    default; with a "models" registry in config.json it becomes model-switching: a
    request for another build's name stops this engine and starts that build instead."""

    name = "strata"
    fixed_model = True

    def __init__(self, cfg, base_dir, logger, log_dir):
        self.cfg = cfg or {}
        self.base_dir = base_dir
        self.logger = logger
        self.log_dir = log_dir

        s = self.cfg.get("strata", {}) or {}
        self._s = s
        self.path = s.get("path", "")
        # On the v0.2.16+ layout the app (run script, engine config, engine) lives in <path>/terminal.
        self.app_dir = _app_dir(self.path)
        self.model = s.get("model", "")
        self.model_id = s.get("model_id", "qwen3.8-flash-next")
        # Extra names this engine also answers (see rustingstrata.model_aliases).
        self.model_aliases = tuple(str(a).strip().lower() for a in (s.get("model_aliases") or []))
        self.port_num = int(s.get("port", 8080))
        self.ready_timeout = int(s.get("ready_timeout_s", 900))
        self.stop_timeout = int(s.get("stop_timeout_s", 60))
        self.log_file = os.path.join(log_dir, "strata.log")
        # The engine's own config file (run-<model>.sh reads it). config.json is the source of truth for
        # the engine's command line: engine_args + context are written into it before start.
        self.config_file = s.get("config") or (
            os.path.join(self.app_dir, f"strata-{self.model.lower()}.json") if self.app_dir else "")
        self.engine_args = s.get("engine_args") or []
        self.context = s.get("context") or {}
        self.serve = s.get("serve") or {}
        # "user_args": flags the person wants verbatim. Strata's server applies them over the arguments it
        # generates itself (strata_control/user_args.py), so a hand-picked --draft-conf or --spec survives
        # the start; the same flags inside engine_args alone are normalized away by the server.
        self.user_args = [str(a) for a in (s.get("user_args") or [])]
        # "parallel": N - the proxy lets N requests reach Strata at once (the engine's batch slots).
        self.parallel = max(1, min(8, int(s.get("parallel") or 1)))
        # How much of the past to keep in the two append-only logs when the engine starts.
        self.log_keep_launches = int(s.get("log_keep_launches", 3))
        self.log_keep_days = int(s.get("log_keep_days", 7))

        # "models": optional registry of the builds this engine can switch between at
        # request time. The top-level fields above describe the default build; an entry
        # with the same id replaces it. An entry's engine_args/context default to empty,
        # which means "keep the args the engine's own config file already has" (sync_config
        # then leaves that file untouched).
        self._registry = {}
        self._by_name = {}
        self._registry[self.model_id] = {
            "id": self.model_id, "model": self.model, "config": self.config_file,
            "engine_args": list(self.engine_args), "context": dict(self.context),
            "user_args": list(self.user_args), "aliases": list(self.model_aliases),
        }
        for entry in (s.get("models") or []):
            if not isinstance(entry, dict):
                continue
            build_id = str(entry.get("id") or "").strip().lower()
            if not build_id:
                continue
            model = str(entry.get("model") or self.model)
            self._registry[build_id] = {
                "id": build_id,
                "model": model,
                "config": entry.get("config") or (
                    os.path.join(self.app_dir, f"strata-{model.lower()}.json") if self.app_dir else ""),
                "engine_args": [str(a) for a in (entry.get("engine_args") or [])],
                "context": dict(entry.get("context") or {}),
                "user_args": [str(a) for a in (entry.get("user_args") or [])],
                "aliases": [str(a).strip().lower() for a in (entry.get("aliases") or []) if str(a).strip()],
            }
        for build_id, entry in self._registry.items():
            self._by_name[build_id] = build_id
            for alias in entry["aliases"]:
                self._by_name.setdefault(alias, build_id)
        # The top-level model_aliases always reach the default build - even when a
        # registry entry with the same id replaced it (that entry's aliases win, these
        # only fill the gaps).
        for alias in self.model_aliases:
            self._by_name.setdefault(str(alias).strip().lower(), self.model_id)
        self.model_switching = len(self._registry) > 1
        self._active_build = self.model_id

        self.updater = StrataUpdater(s, self.path, logger)
        self._process = None
        self._log_handle = None

    # --- lifecycle -------------------------------------------------------------

    def port(self):
        return self.port_num

    def is_alive(self):
        return self._process is not None and self._process.poll() is None

    def current_target(self):
        return self._active_build if self.is_alive() else None

    def handles_model(self, model_name):
        """True when the requested model name is one of this engine's builds (a registry
        id, an alias, or a run-script model name) or a fragment of its default model id
        (Strata serves variant tags like "qwen3.8-flash-next-iq3_xxs" itself)."""
        if not model_name:
            return False
        name = str(model_name).strip().lower()
        if name in self._by_name:
            return True
        for entry in self._registry.values():
            if entry["model"].lower() == name:
                return True
        mid = self.model_id.lower()
        return bool(mid) and mid in name

    def resolve_target(self, target):
        """The canonical build id a request target names, or None when it is not one of
        this engine's builds."""
        build = self._resolve_build(target)
        return build["id"] if build else None

    def model_names(self):
        names = []
        for entry in self._registry.values():
            names.append(entry["id"])
            names += entry["aliases"]
        for alias in self.model_aliases:
            if alias not in names:
                names.append(alias)
        return names

    def _resolve_build(self, target):
        """The registry entry a start() target names: None (or empty) -> the build the
        engine was last asked for (the default at startup); an id, an alias or a
        run-script model name -> its entry; anything else -> None."""
        if target is None or not str(target).strip():
            return self._registry.get(self._active_build) or self._registry.get(self.model_id)
        key = str(target).strip().lower()
        build_id = self._by_name.get(key)
        if build_id:
            return self._registry.get(build_id)
        for entry in self._registry.values():
            if entry["model"].lower() == key:
                return entry
        return None

    def start(self, target=None):
        # Resolve the requested build first: an unknown name must fail without touching
        # the port or the engine's config file.
        build = self._resolve_build(target)
        if build is None:
            self.logger.error(f"Strata: no build named '{target}' - known builds: "
                              f"{', '.join(sorted(self._registry))}")
            return False
        self._active_build = build["id"]
        self.model = build["model"] or self.model
        self.config_file = build["config"] or self.config_file
        self.engine_args = list(build["engine_args"])
        self.context = dict(build["context"])
        self.user_args = list(build["user_args"])

        # llama-server and Strata cannot share this machine (RAM + VRAM) - the proxy
        # stops the other backend before calling us; here we only guard our own port.
        if self._process is None or self._process.poll() is not None:
            if not net.ensure_port_free(self.port_num, self.logger):
                self.logger.error(f"Cannot start Strata because port {self.port_num} "
                                  f"is still occupied by another process.")
                return False

        run_script = os.path.join(self.app_dir, f"run-{self.model.lower()}.sh")
        if not os.path.exists(run_script):
            self.logger.error(f"Strata run script not found: {run_script}")
            self.logger.error(f"Strata is not set up yet - run: cd {self.path} && "
                              f"./setup.sh --setup --model {self.model} --gguf-dir <GGUF folder> --yes")
            return False

        self.sync_config()
        self._trim_launch_log(self.log_file, self._START_MARK, "Strata log")
        self._trim_launch_log(self._engine_log(), self._ENGINE_START_MARK, "Strata engine log")

        self.logger.info(f"Starting Strata: {run_script}")
        self._log_handle = open(self.log_file, "a")
        self._log_handle.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} Strata start =====\n")
        self._log_handle.flush()
        self._process = subprocess.Popen(
            ["sh", run_script], preexec_fn=os.setsid,
            stdout=self._log_handle, stderr=subprocess.STDOUT,
        )

        self.logger.info(f"Waiting for Strata to load the model (timeout: {self.ready_timeout}s)...")
        deadline = time.time() + self.ready_timeout
        waited = 0
        while time.time() < deadline:
            if self._process.poll() is not None:
                self.logger.error(f"Strata exited early (code {self._process.poll()}) - "
                                  f"last lines of {self.log_file}:\n{net.log_tail(self.log_file)}")
                self._process = None
                return False
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port_num}/health", timeout=2) as resp:
                    data = json.loads(resp.read().decode())
                    if data.get("loaded"):
                        self.logger.info(f"Strata ready! (context: {data.get('max_context')}, "
                                         f"vision: {data.get('images')})")
                        return True
            except Exception:
                pass
            waited += 2
            if waited % 30 == 0:
                self.logger.info(f"Still waiting for Strata... ({waited}s)")
            time.sleep(2)
        self.logger.error(f"Strata was not ready in {self.ready_timeout}s - killing it. "
                          f"Last lines:\n{net.log_tail(self.log_file)}")
        self.stop()
        return False

    def stop(self):
        """SIGTERM takes a while: the engine releases page-locked RAM (tens of GB)."""
        net.terminate_process_group(self._process, self.logger, "Strata",
                                    stop_timeout=self.stop_timeout, kill_timeout=5)
        self._process = None
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except OSError:
                pass
            self._log_handle = None

    # --- engine config / logs --------------------------------------------------

    _START_MARK = re.compile(r"^===== (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) Strata start =====")
    _ENGINE_START_MARK = re.compile(r"^\[strata\] (\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) engine started:")

    def _engine_log(self):
        """The engine's own log file (the one with the per-request "prompt ... tokens" lines).
        It is the "log" key of the engine config; the conventional name is the fallback."""
        try:
            with open(self.config_file, "r") as f:
                path = json.load(f).get("log")
            if path:
                return path
        except (OSError, ValueError):
            pass
        return os.path.join(self.path, f"strata-{self.model.lower()}.log")

    def _trim_launch_log(self, path, marker_re, label):
        """Drops the oldest launches from a log the engine keeps appending to.

        log_keep_launches: how many marker sections (launches) to keep.
        log_keep_days: also drop anything older than this, even inside a kept launch.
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
            cut = marks[max(0, len(marks) - max(1, self.log_keep_launches))][0]
            if self.log_keep_days:
                cutoff = time.time() - self.log_keep_days * 86400
                fresh = [i for i, ts in marks if ts >= cutoff]
                cut = max(cut, fresh[0] if fresh else len(lines))
            if cut <= 0:
                return
            tmp = path + ".trim"
            with open(tmp, "w") as f:
                f.writelines(lines[cut:])
            os.replace(tmp, path)
            kept = len([i for i, _ in marks if i >= cut])
            self.logger.info(f"{label}: dropped {cut} of {len(lines)} lines, kept {kept} launch "
                             f"section(s), {os.path.getsize(path) // 1024} KiB left")
        except Exception as e:
            self.logger.warning(f"{label}: log trim skipped ({e})")

    def engine_args_full(self):
        """The engine's command line from config.json: engine_args plus the context block
        (max_context / kv / kv_resident / kv_grow), so raising the context is one number here."""
        args = list(self.engine_args)
        ctx = self.context
        if ctx.get("max_context"):
            args += ["--max-context", str(int(ctx["max_context"]))]
        if ctx.get("kv"):
            args += ["--kv", str(ctx["kv"])]
        if int(ctx.get("kv_resident") or 0) > 0:
            args += ["--kv-resident", str(int(ctx["kv_resident"]))]
        if ctx.get("kv_grow"):
            args.append("--kv-grow")
        return args

    def sync_config(self):
        """Writes the engine args from config.json into Strata's config file (the one run-<model>.sh uses).
        Idempotent: it writes only when something differs, and keeps the previous file as <config>.bak."""
        if not self.config_file or not self.engine_args:
            return
        try:
            with open(self.config_file, "r") as f:
                cfg = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            self.logger.warning(f"Strata config {self.config_file} unreadable - keeping it as it is: {e}")
            return
        args = self.engine_args_full()
        wanted = dict(cfg)
        wanted["args"] = args
        for key, value in self.serve.items():
            wanted[key] = value
        # "parallel" (the engine's batch slots) belongs to Strata's own config: the server turns
        # it into --batch N. Written from the proxy's config.json; removed when it is 1 or absent.
        if self.parallel > 1:
            wanted["parallel"] = self.parallel
        else:
            wanted.pop("parallel", None)
        # "user_args" is Strata's channel for flags the person insists on: its server merges them over
        # the arguments it generates (strata_control/user_args.py), so they survive the start's own
        # normalization of the drafter. Written only when config.json asks for them.
        if self.user_args:
            wanted["user_args"] = self.user_args
        else:
            wanted.pop("user_args", None)
        if wanted == cfg:
            return
        try:
            shutil.copy2(self.config_file, self.config_file + ".bak")
            with open(self.config_file, "w") as f:
                json.dump(wanted, f, indent=1)
                f.write("\n")
            self.logger.info(f"Strata engine args synced from config.json into {self.config_file} "
                             f"(previous kept as {self.config_file}.bak): {' '.join(args)}")
        except OSError as e:
            self.logger.warning(f"Cannot write the Strata config {self.config_file}: {e}")

    def live(self):
        """What the running engine actually says about itself (a few fields of its /metrics) and whether
        that matches strata.context from config.json. None when the engine is not answering.
        config.json is what the next start will use; this is what is live right now - the two differ
        until the engine is restarted, and that is worth seeing instead of guessing."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port_num}/metrics", timeout=2) as resp:
                eng = json.loads(resp.read().decode()).get("engine") or {}
        except Exception:
            return None
        live = {k: eng.get(k) for k in ("max_context", "kv", "kv_resident", "expert_slots", "prefill_cap")}
        differs = {}
        for key in ("max_context", "kv"):
            want = self.context.get(key)
            if want is not None and live.get(key) != want:
                differs[key] = {"config": want, "live": live.get(key)}
        want_res = int(self.context.get("kv_resident") or 0)
        if int(live.get("kv_resident") or 0) != want_res:
            differs["kv_resident"] = {"config": want_res, "live": live.get("kv_resident")}
        return {"engine": live, "matches_config": not differs, "differs": differs}

    # --- status ----------------------------------------------------------------

    def status(self):
        return {
            "backend": "strata",
            "current_model": self._active_build if self.is_alive() else None,
            "server_alive": self.is_alive(),
            "strata_models": sorted(self._registry),
            "strata_context": self.context,
            "strata_args": self.engine_args_full(),
        }

    # --- updates (delegates to StrataUpdater) ------------------------------------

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
