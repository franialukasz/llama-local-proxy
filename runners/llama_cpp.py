"""llama.cpp engine runner (llama-server) and its GitHub-releases updater.

`LlamaCppUpdater` is the former llama_updater.py turned into a class: it checks
the installed build against the newest release on ggml-org/llama.cpp, downloads
the matching asset, verifies the binary and repoints the `current` symlink. All
of its state lives on the instance, so several runners (or a test) never share
globals.

`LlamaCppRunner` is the EngineRunner the proxy uses: it starts llama-server with
a model, stops it, and delegates every update question to the updater."""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import zipfile

from . import net
from .base import EngineRunner

GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp"
KEEP_VERSIONS = 2  # how many old versions to keep on disk


class LlamaCppUpdater:
    """Checks and installs llama.cpp builds from GitHub releases."""

    def __init__(self, cfg, base_dir, logger):
        self.cfg = cfg or {}
        self.base_dir = base_dir
        self.logger = logger
        self._state = {
            "status": "idle",  # idle | checking | downloading | extracting | done | error
            "progress": 0.0,
            "message": "",
            "error": None,
            "from_version": None,
            "to_version": None,
        }
        self._lock = threading.Lock()
        self._latest_cache = {"ts": 0.0, "data": None}

    # --- install layout --------------------------------------------------------

    def _llama_home(self):
        p = self.cfg.get("paths", {}).get("llama_home", "bin/llama.cpp")
        if not os.path.isabs(p):
            p = os.path.join(self.base_dir, p)
        return p

    def _current_link(self):
        return os.path.join(self._llama_home(), "current")

    def resolve_server(self):
        """Returns (path to llama-server, install dir) or (None, None).
        First the managed 'current' dir, optional fallback from config.json."""
        link = self._current_link()
        try:
            if os.path.islink(link):
                d = os.path.realpath(link)
                b = os.path.join(d, "llama-server")
                if os.path.exists(b):
                    return b, d
        except OSError:
            pass
        paths = self.cfg.get("paths", {})
        p, d = paths.get("llama_server_path"), paths.get("llama_server_dir")
        if p and d:
            return p, d
        return None, None

    def _detect_build_type(self, install_dir):
        """Detects the build type from the libraries in the directory: vulkan/cuda/rocm/plain."""
        try:
            files = set(os.listdir(install_dir))
        except OSError:
            return "plain"
        if any(f.startswith("libggml-vulkan") for f in files):
            return "vulkan"
        if any(f.startswith("libggml-cuda") for f in files):
            return "cuda"
        if any(f.startswith(("libggml-hip", "libggml-rocm")) for f in files):
            return "rocm"
        return "plain"

    def get_installed_version(self):
        """Returns (version bXXXX or None, install dir or None, build type)."""
        link = self._current_link()
        if os.path.islink(link):
            d = os.path.realpath(link)
            m = re.search(r"llama-(b\d+)", os.path.basename(d))
            if m:
                return m.group(1), d, self._detect_build_type(d)
        cfg_dir = self.cfg.get("paths", {}).get("llama_server_dir")
        if cfg_dir:
            real = os.path.realpath(cfg_dir)
            m = re.search(r"llama-(b\d+)", os.path.basename(real))
            return (m.group(1) if m else None), real, self._detect_build_type(real)
        return None, None, None

    # --- release lookup --------------------------------------------------------

    @staticmethod
    def _arch():
        return "arm64" if platform.machine() in ("arm64", "aarch64") else "x64"

    def _wanted_build_types(self):
        """Build types to pick, in priority order.
        config paths.llama_build_type: "auto" (default - based on the current install)
        or explicit: plain | vulkan | cuda | cuda-cudart | rocm."""
        explicit = self.cfg.get("paths", {}).get("llama_build_type", "auto")
        if explicit and explicit != "auto":
            return [explicit]
        _, _, bt = self.get_installed_version()
        return [bt or "plain"] + [b for b in ("vulkan", "plain", "cuda", "cuda-cudart", "rocm")
                                  if b != bt]

    def _find_asset(self, assets, tag, bt):
        """Looks up the asset for the current platform and build type. Returns the asset dict or None."""
        system = platform.system().lower()
        arch = self._arch()
        if system == "linux":
            if bt == "plain":
                return assets.get(f"llama-{tag}-bin-ubuntu-{arch}.tar.gz")
            if bt == "cuda-cudart":
                # main cuda build; the cudart/cublas package is attached separately
                prefix = f"llama-{tag}-bin-ubuntu-cuda-"
                cands = sorted(n for n in assets
                               if n.startswith(prefix) and n.endswith(f"-{arch}.tar.gz"))
                return assets.get(cands[0]) if cands else None
            # cuda/rocm/vulkan have a version number in the name (e.g. cuda-12.8) - match by prefix
            prefix = f"llama-{tag}-bin-ubuntu-{bt}-"
            cands = sorted(n for n in assets
                           if n.startswith(prefix) and n.endswith(f"-{arch}.tar.gz"))
            return assets.get(cands[0]) if cands else None
        if system == "darwin":
            return assets.get(f"llama-{tag}-bin-macos-{arch}.tar.gz")
        if system == "windows":
            return assets.get(f"llama-{tag}-bin-win-cpu-{arch}.zip")
        return None

    def _find_cudart_package(self, assets, tag):
        """The cudart/cublas package (attached to the cuda build when the system has no cudart)."""
        arch = self._arch()
        prefix = f"cudart-llama-{tag}-bin-ubuntu-cuda-"
        cands = sorted(n for n in assets
                       if n.startswith(prefix) and n.endswith(f"-{arch}.tar.gz"))
        return assets.get(cands[0]) if cands else None

    def get_latest_release(self):
        """Scans the latest releases and returns the first one that has an asset for us.
        (Skips e.g. releases with incomplete assets.)"""
        priority = self._wanted_build_types()
        req = urllib.request.Request(f"{GITHUB_API}/releases?per_page=20",
                                     headers={"User-Agent": "llama-proxy-updater"})
        with urllib.request.urlopen(req, timeout=20) as r:
            releases = json.load(r)
        for rel in releases:
            if rel.get("draft"):
                continue
            tag = rel["tag_name"]
            assets = {a["name"]: a for a in rel.get("assets", [])}
            for bt in priority:
                a = self._find_asset(assets, tag, bt)
                if a:
                    result = {
                        "tag": tag,
                        "asset_name": a["name"],
                        "url": a["browser_download_url"],
                        "size_mb": round(a["size"] / 1e6, 1),
                        "build_type": bt,
                    }
                    if bt == "cuda-cudart":
                        pkg = self._find_cudart_package(assets, tag)
                        if pkg:
                            result["cudart_name"] = pkg["name"]
                            result["cudart_url"] = pkg["browser_download_url"]
                            result["cudart_size_mb"] = round(pkg["size"] / 1e6, 1)
                    return result
        return None

    # --- state -----------------------------------------------------------------

    @staticmethod
    def _norm_bt(bt):
        """cuda-cudart is a cuda variant - treat them the same when comparing."""
        return "cuda" if bt == "cuda-cudart" else bt

    def _set_state(self, **kw):
        with self._lock:
            self._state.update(kw)

    def get_state(self):
        with self._lock:
            return dict(self._state)

    def check_update(self, force=False):
        """Compares the installed version with GitHub.
        GitHub is queried ONLY on force (force=True) or when the cache is empty
        (i.e. once at proxy startup) - afterwards the result stays in memory."""
        if not force and self._latest_cache["data"] is not None:
            latest = self._latest_cache["data"]
        else:
            latest = self.get_latest_release()
            self._latest_cache["ts"] = time.time()
            self._latest_cache["data"] = latest
        installed, install_dir, bt = self.get_installed_version()
        up_to_date = (latest is not None and installed is not None
                      and installed == latest["tag"]
                      and self._norm_bt(bt) == self._norm_bt(latest["build_type"]))
        return {
            "installed": installed,
            "install_dir": install_dir,
            "build_type": bt,
            "latest": latest["tag"] if latest else None,
            "latest_asset": latest,
            "up_to_date": up_to_date,
        }

    # --- download / install ----------------------------------------------------

    def _download(self, url, dest_path):
        req = urllib.request.Request(url, headers={"User-Agent": "llama-proxy-updater"})
        with urllib.request.urlopen(req, timeout=120) as r:
            total = int(r.headers.get("Content-Length", 0))
            done = 0
            last_pct = -1
            with open(dest_path, "wb") as f:
                while True:
                    chunk = r.read(256 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = done * 100.0 / total
                        if int(pct) != last_pct:
                            last_pct = int(pct)
                            self._set_state(progress=pct,
                                            message=f"Downloading... {pct:.0f}% "
                                                   f"({done // 1024 // 1024}/{total // 1024 // 1024} MB)")

    @staticmethod
    def _extract(archive_path, dest_dir, asset_name):
        if asset_name.endswith((".tar.gz", ".tgz")):
            with tarfile.open(archive_path, "r:gz") as t:
                t.extractall(dest_dir, filter="data")
        elif asset_name.endswith(".zip"):
            with zipfile.ZipFile(archive_path) as z:
                z.extractall(dest_dir)
        else:
            raise RuntimeError(f"Unknown archive format: {asset_name}")

    @staticmethod
    def _find_binary_dir(root):
        """Finds the directory containing the llama-server file (the archive may have an inner folder)."""
        for dirpath, _, files in os.walk(root):
            if "llama-server" in files or "llama-server.exe" in files:
                return dirpath
        raise RuntimeError("llama-server not found in the archive")

    def _verify_binary(self, binary_dir):
        """Runs 'llama-server --version' and checks that the binary works."""
        if platform.system().lower() != "linux":
            return
        exe = os.path.join(binary_dir, "llama-server")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = binary_dir + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        out = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             env=env, timeout=30)
        if out.returncode != 0:
            raise RuntimeError(f"llama-server --version failed: {out.stderr[:500]}")

    def _update_symlink(self, binary_dir):
        """Atomically points 'current' at the new version."""
        home = self._llama_home()
        link_tmp = os.path.join(home, ".current.tmp")
        if os.path.islink(link_tmp) or os.path.exists(link_tmp):
            os.remove(link_tmp)
        os.symlink(os.path.basename(os.path.realpath(binary_dir)), link_tmp)
        os.replace(link_tmp, self._current_link())

    def _cleanup_old_versions(self, keep_current_dir):
        home = self._llama_home()
        try:
            versions = []
            for name in os.listdir(home):
                if re.match(r"llama-b\d+$", name) \
                   and os.path.isdir(os.path.join(home, name)) \
                   and os.path.realpath(os.path.join(home, name)) != os.path.realpath(keep_current_dir):
                    versions.append((os.path.getmtime(os.path.join(home, name)), name))
            versions.sort(reverse=True)
            for _, name in versions[KEEP_VERSIONS:]:
                shutil.rmtree(os.path.join(home, name), ignore_errors=True)
        except OSError:
            pass

    def _do_update(self, force):
        try:
            installed, _, bt = self.get_installed_version()
            self._set_state(status="checking", message="Searching for the latest release on GitHub...")
            latest = self.get_latest_release()
            if latest is None:
                raise RuntimeError("No asset for this platform in the latest releases")
            if not force and installed == latest["tag"] \
               and self._norm_bt(bt) == self._norm_bt(latest["build_type"]):
                self._set_state(status="done", progress=100.0,
                                message=f"Already up to date: {installed}",
                                from_version=installed, to_version=installed)
                return

            home = self._llama_home()
            os.makedirs(home, exist_ok=True)
            target_dir = os.path.join(home, f"llama-{latest['tag']}")

            self._set_state(status="downloading", progress=0.0,
                            message=f"Downloading {latest['asset_name']} ({latest['size_mb']} MB)...",
                            from_version=installed, to_version=latest["tag"])
            tmp_fd, tmp_archive = tempfile.mkstemp(suffix=".dl", dir=home)
            os.close(tmp_fd)
            try:
                self._download(latest["url"], tmp_archive)
            except Exception:
                if os.path.exists(tmp_archive):
                    os.remove(tmp_archive)
                raise

            self._set_state(status="extracting", progress=100.0, message="Extracting...")
            tmp_extract = tempfile.mkdtemp(prefix="extract-", dir=home)
            try:
                self._extract(tmp_archive, tmp_extract, latest["asset_name"])
                binary_dir = self._find_binary_dir(tmp_extract)
                if os.path.realpath(binary_dir) == os.path.realpath(tmp_extract):
                    if os.path.exists(target_dir):
                        shutil.rmtree(target_dir)
                    os.rename(tmp_extract, target_dir)
                else:
                    if os.path.exists(target_dir):
                        shutil.rmtree(target_dir)
                    os.rename(binary_dir, target_dir)
                    shutil.rmtree(tmp_extract, ignore_errors=True)
                if latest.get("cudart_url"):
                    self._set_state(status="downloading", progress=0.0,
                                    message=f"Downloading CUDA runtime {latest['cudart_name']} "
                                           f"({latest['cudart_size_mb']} MB)...")
                    cudart_fd, cudart_archive = tempfile.mkstemp(suffix=".dl", dir=home)
                    os.close(cudart_fd)
                    cudart_extract = tempfile.mkdtemp(prefix="cudart-", dir=home)
                    try:
                        self._download(latest["cudart_url"], cudart_archive)
                        self._set_state(status="extracting", progress=100.0,
                                        message="Extracting CUDA runtime...")
                        self._extract(cudart_archive, cudart_extract, latest["cudart_name"])
                        for dirpath, _, files in os.walk(cudart_extract):
                            for f in files:
                                shutil.copy2(os.path.join(dirpath, f),
                                             os.path.join(target_dir, f))
                    finally:
                        if os.path.exists(cudart_archive):
                            os.remove(cudart_archive)
                        if os.path.exists(cudart_extract):
                            shutil.rmtree(cudart_extract, ignore_errors=True)
                self._verify_binary(target_dir)
                self._update_symlink(target_dir)
                self._cleanup_old_versions(target_dir)
                self._set_state(status="done", progress=100.0,
                                message=f"Installed {latest['tag']} ({latest['build_type']})")
            finally:
                if os.path.exists(tmp_archive):
                    os.remove(tmp_archive)
                if os.path.exists(tmp_extract):
                    shutil.rmtree(tmp_extract, ignore_errors=True)
        except Exception as e:
            self._set_state(status="error", error=str(e), message=str(e))

    def update(self, force=False):
        """Starts the update in the background. Non-blocking - returns the current state.
        Calling again during an ongoing update does not start a second one."""
        with self._lock:
            if self._state["status"] in ("checking", "downloading", "extracting"):
                return dict(self._state)
            self._state.update(status="checking", progress=0.0, error=None,
                               message="Starting update...",
                               from_version=None, to_version=None)
        threading.Thread(target=self._do_update, args=(force,), daemon=True).start()
        return self.get_state()

    def startup_check(self):
        """llama.cpp check at proxy startup: ONE query to GitHub.
        If there is a new version and stdin is a terminal - asks the user whether to fetch it.
        Returns a dict: checked, updated, info/state/skipped/declined/error."""
        try:
            info = self.check_update(force=True)
        except Exception as e:
            return {"checked": False, "updated": False, "error": str(e)}

        if info.get("up_to_date") or not info.get("latest"):
            return {"checked": True, "updated": False, "info": info}

        if not sys.stdin.isatty():
            return {"checked": True, "updated": False,
                    "skipped": "stdin is not a terminal", "info": info}

        print(f"\n[llama.cpp] New version available: {info['latest']} "
              f"(installed: {info['installed'] or '?'})")
        try:
            ans = input("[llama.cpp] Fetch and install now? [y/N] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return {"checked": True, "updated": False, "skipped": "interrupted", "info": info}
        if ans not in ("y", "yes"):
            return {"checked": True, "updated": False, "declined": True, "info": info}

        self.update(force=False)
        while True:
            s = self.get_state()
            sys.stdout.write(f"\r[llama.cpp] {s['status']:>10} {s['progress']:5.1f}%  {s['message'][:90]}")
            sys.stdout.flush()
            if s["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        print()
        return {"checked": True, "updated": s["status"] == "done", "state": s, "info": info}


class LlamaCppRunner(EngineRunner):
    """Runs llama-server for one model at a time and owns its process and port."""

    name = "llama"

    def __init__(self, cfg, base_dir, logger, server_stderr_file):
        self.cfg = cfg or {}
        self.base_dir = base_dir
        self.logger = logger
        self.server_stderr_file = server_stderr_file

        paths = self.cfg.get("paths", {})
        self.server_port = int(self.cfg.get("ports", {}).get("server", 9998))
        self.server_host = self.cfg.get("server", {}).get("host", "127.0.0.1")
        self.model_contexts = self.cfg.get("model_contexts", {}) or {}
        self.default_context = int(self.cfg.get("defaults", {}).get("context", 4096))
        self.ready_timeout = int(self.cfg.get("defaults", {}).get("ready_timeout_s", 300))
        self._server_opts = self.cfg.get("server", {}) or {}
        self._sampling = self.cfg.get("sampling", {}) or {}
        self._spec = self.cfg.get("speculation", {}) or {}
        self._paths = paths

        self.updater = LlamaCppUpdater(self.cfg, base_dir, logger)
        self._process = None
        self._current_model_path = None

    # --- lifecycle -------------------------------------------------------------

    def port(self):
        return self.server_port

    def is_alive(self):
        return self._process is not None and self._process.poll() is None

    def current_target(self):
        return self._current_model_path

    def handles_model(self, model_name):
        # llama.cpp serves any .gguf on disk; the proxy resolves the path.
        return True

    def start(self, target=None):
        model_path = target
        if not model_path:
            self.logger.error("llama-server start needs a model path")
            return False

        # A stale llama-server may keep the port alive after the proxy process was restarted.
        if self._process is None or self._process.poll() is not None:
            if not net.ensure_port_free(self.server_port, self.logger, self.server_host):
                self.logger.error(f"Cannot start llama-server because port {self.server_port} "
                                  f"is still occupied by another process.")
                return False

        # Dynamic path to llama.cpp (an update does not require restarting the proxy)
        llama_server_path, llama_server_dir = self.updater.resolve_server()
        if not llama_server_path:
            self.logger.error("llama-server not found - no bin/llama.cpp/current and no fallback in config.json")
            return False

        context = self.default_context
        for pattern, ctx in self.model_contexts.items():
            if pattern in model_path:
                context = ctx
                break

        spec_type = "ngram-mod,ngram-map-k4v"
        spec_extra = []
        if "MTP" in model_path or "Qwen3.6" in model_path or "Qwen3.8" in model_path:
            spec_type = "draft-mtp,ngram-mod,ngram-map-k4v"
            spec_extra = ["--spec-draft-n-max", str(self._spec["mtp_draft_n_max"]),
                          "--spec-draft-p-min", str(self._spec["mtp_draft_p_min"])]

        cmd = [
            llama_server_path,
            "-m", model_path,
            "-c", str(context),
            "-ctv", self._server_opts["cache_type_v"],
            "-ctk", self._server_opts["cache_type_k"],
            "-fa", str(self._server_opts["flash_attention"]),
            "-ngl", self._server_opts["n_gpu_layers"],
            "-b", str(self._server_opts["batch_size"]),
            "-ub", str(self._server_opts["ubatch_size"]),
            "--cache-reuse", str(self._server_opts["cache_reuse"]),
            "--spec-type", spec_type,
        ]
        if self._server_opts.get("no_warmup"):
            cmd.append("--no-warmup")
        cmd.extend(["-np", str(self._server_opts["n_parallel"])])
        cmd += spec_extra + [
            "--spec-ngram-mod-n-match", str(self._spec["ngram_mod_n_match"]),
            "--spec-ngram-mod-n-min", str(self._spec["ngram_mod_n_min"]),
            "--spec-ngram-mod-n-max", str(self._spec["ngram_mod_n_max"]),
            "--spec-ngram-map-k4v-size-n", str(self._spec["ngram_map_k4v_size_n"]),
            "--spec-ngram-map-k4v-size-m", str(self._spec["ngram_map_k4v_size_m"]),
            "--spec-ngram-map-k4v-min-hits", str(self._spec["ngram_map_k4v_min_hits"]),
        ]
        if self._server_opts.get("jinja"):
            cmd.append("--jinja")
        cmd += [
            "--temp", str(self._sampling["temp"]),
            "--top-k", str(self._sampling["top_k"]),
            "--top-p", str(self._sampling["top_p"]),
            "--min-p", str(self._sampling["min_p"]),
            "--repeat-penalty", str(self._sampling["repeat_penalty"]),
            "--presence-penalty", str(self._sampling["presence_penalty"]),
            "--host", self.server_host,
            "--port", str(self.server_port),
        ]

        if not os.path.exists(llama_server_path):
            self.logger.error(f"llama-server DOES NOT EXIST: {llama_server_path}")
            return False
        if not os.access(llama_server_path, os.X_OK):
            self.logger.error(f"llama-server IS NOT EXECUTABLE: {llama_server_path}")
            self.logger.info("Fix: chmod +x " + llama_server_path)
            return False

        ver, _, bt = self.updater.get_installed_version()
        self.logger.info(f"llama.cpp: {ver or '?'} ({bt}) -> {llama_server_path}")
        self.logger.info(f"Starting llama-server: {os.path.basename(model_path)} [context: {context}]")
        self.logger.info(f"CMD: {' '.join(cmd)}")

        # Set LD_LIBRARY_PATH so it can find the .so libraries
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = llama_server_dir + ":" + env.get("LD_LIBRARY_PATH", "")

        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            stderr_file = open(self.server_stderr_file, "w")
            self._process = subprocess.Popen(
                cmd, preexec_fn=os.setsid, env=env,
                stdout=stderr_file, stderr=subprocess.STDOUT,
            )

            # Check whether the process died right away
            time.sleep(0.5)
            poll_result = self._process.poll()
            if poll_result is None:
                break
            stderr_file.close()
            with open(self.server_stderr_file, "r") as f:
                err_content = f.read()
            if "couldn't bind" in err_content and attempt < max_attempts:
                self.logger.warning(f"llama-server could not bind port {self.server_port} "
                                    f"(attempt {attempt}/{max_attempts}) - waiting for the port to be "
                                    f"fully free and retrying...")
                net.ensure_port_free(self.server_port, self.logger, self.server_host, time_wait_timeout=15)
                continue
            self.logger.error(f"llama-server exited immediately! Return code: {poll_result}")
            self.logger.error(f"STDERR:\n{err_content}")
            self.logger.error(f"Try running it manually: {' '.join(cmd)}")
            self._process = None
            return False

        stderr_file.close()

        self.logger.info(f"Waiting for the server to be ready (timeout: {self.ready_timeout}s)...")
        for i in range(self.ready_timeout):
            try:
                with urllib.request.urlopen(f"http://localhost:{self.server_port}/v1/models", timeout=1) as resp:
                    if resp.getcode() == 200:
                        self.logger.info("Server ready!")
                        self._current_model_path = model_path
                        return True
            except Exception as e:
                if i % 10 == 0:
                    self.logger.debug(f"Waiting... ({i}s)")
            time.sleep(1)
        self.logger.error(f"Server did not start in {self.ready_timeout}s - killing it.")
        self.stop()
        return False

    def stop(self):
        net.terminate_process_group(self._process, self.logger, "llama-server",
                                    stop_timeout=10, kill_timeout=5)
        self._process = None
        self._current_model_path = None

    # --- status ----------------------------------------------------------------

    def status(self):
        return {
            "backend": "llama",
            "current_model": os.path.basename(self._current_model_path) if self._current_model_path else None,
            "server_alive": self.is_alive(),
        }

    # --- updates (delegated to the updater) ------------------------------------

    def check_update(self, force=False):
        data = self.updater.check_update(force=force)
        data["update_state"] = self.updater.get_state()
        return data

    def start_update(self, force=False):
        return self.updater.update(force=force)

    def update_state(self):
        return self.updater.get_state()

    def startup_check(self):
        return self.updater.startup_check()

    # --- helpers the proxy still needs for banner printing --------------------

    def resolve_binary(self):
        return self.updater.resolve_server()

    def installed_version(self):
        return self.updater.get_installed_version()
