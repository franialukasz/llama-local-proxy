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

base_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base_dir, "config.json"), "r") as f:
    CFG = json.load(f)

GITHUB_API = "https://api.github.com/repos/ggml-org/llama.cpp"
KEEP_VERSIONS = 2  # how many old versions to keep on disk


def _llama_home():
    p = CFG.get("paths", {}).get("llama_home", "bin/llama.cpp")
    if not os.path.isabs(p):
        p = os.path.join(base_dir, p)
    return p


def _current_link():
    return os.path.join(_llama_home(), "current")


def resolve_llama_server():
    """Returns (path to llama-server, install dir) or (None, None).
    First the managed 'current' dir, optional fallback from config.json."""
    link = _current_link()
    try:
        if os.path.islink(link):
            d = os.path.realpath(link)
            b = os.path.join(d, "llama-server")
            if os.path.exists(b):
                return b, d
    except OSError:
        pass
    paths = CFG.get("paths", {})
    p, d = paths.get("llama_server_path"), paths.get("llama_server_dir")
    if p and d:
        return p, d
    return None, None


def _detect_build_type(install_dir):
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


def get_installed_version():
    """Returns (version bXXXX or None, install dir or None, build type)."""
    link = _current_link()
    if os.path.islink(link):
        d = os.path.realpath(link)
        m = re.search(r"llama-(b\d+)", os.path.basename(d))
        if m:
            return m.group(1), d, _detect_build_type(d)
    cfg_dir = CFG.get("paths", {}).get("llama_server_dir")
    if cfg_dir:
        real = os.path.realpath(cfg_dir)
        m = re.search(r"llama-(b\d+)", os.path.basename(real))
        return (m.group(1) if m else None), real, _detect_build_type(real)
    return None, None, None


def _arch():
    return "arm64" if platform.machine() in ("arm64", "aarch64") else "x64"


def _wanted_build_types():
    """Build types to pick, in priority order.
    config paths.llama_build_type: "auto" (default - based on the current install)
    or explicit: plain | vulkan | cuda | cuda-cudart | rocm."""
    explicit = CFG.get("paths", {}).get("llama_build_type", "auto")
    if explicit and explicit != "auto":
        return [explicit]
    _, _, bt = get_installed_version()
    return [bt or "plain"] + [b for b in ("vulkan", "plain", "cuda", "cuda-cudart", "rocm")
                              if b != bt]


def _find_asset(assets, tag, bt):
    """Looks up the asset for the current platform and build type. Returns the asset dict or None."""
    system = platform.system().lower()
    arch = _arch()
    if system == "linux":
        if bt == "plain":
            name = f"llama-{tag}-bin-ubuntu-{arch}.tar.gz"
            return assets.get(name)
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
        name = f"llama-{tag}-bin-macos-{arch}.tar.gz"
        return assets.get(name)
    if system == "windows":
        name = f"llama-{tag}-bin-win-cpu-{arch}.zip"
        return assets.get(name)
    return None


def _find_cudart_package(assets, tag):
    """The cudart/cublas package (attached to the cuda build when the system has no cudart)."""
    arch = _arch()
    prefix = f"cudart-llama-{tag}-bin-ubuntu-cuda-"
    cands = sorted(n for n in assets
                   if n.startswith(prefix) and n.endswith(f"-{arch}.tar.gz"))
    return assets.get(cands[0]) if cands else None


def get_latest_release():
    """Scans the latest releases and returns the first one that has an asset for us.
    (Skips e.g. releases with incomplete assets.)"""
    priority = _wanted_build_types()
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
            a = _find_asset(assets, tag, bt)
            if a:
                result = {
                    "tag": tag,
                    "asset_name": a["name"],
                    "url": a["browser_download_url"],
                    "size_mb": round(a["size"] / 1e6, 1),
                    "build_type": bt,
                }
                if bt == "cuda-cudart":
                    pkg = _find_cudart_package(assets, tag)
                    if pkg:
                        result["cudart_name"] = pkg["name"]
                        result["cudart_url"] = pkg["browser_download_url"]
                        result["cudart_size_mb"] = round(pkg["size"] / 1e6, 1)
                return result
    return None


_state = {
    "status": "idle",  # idle | checking | downloading | extracting | done | error
    "progress": 0.0,
    "message": "",
    "error": None,
    "from_version": None,
    "to_version": None,
}
_lock = threading.Lock()
_latest_cache = {"ts": 0.0, "data": None}


def _norm_bt(bt):
    """cuda-cudart is a cuda variant - treat them the same when comparing."""
    return "cuda" if bt == "cuda-cudart" else bt


def _set_state(**kw):
    with _lock:
        _state.update(kw)


def get_state():
    with _lock:
        return dict(_state)


def check_update(force=False):
    """Compares the installed version with GitHub.
    GitHub is queried ONLY on force (force=True) or when the cache is empty
    (i.e. once at proxy startup) - afterwards the result stays in memory."""
    if not force and _latest_cache["data"] is not None:
        latest = _latest_cache["data"]
    else:
        latest = get_latest_release()
        _latest_cache["ts"] = time.time()
        _latest_cache["data"] = latest
    installed, install_dir, bt = get_installed_version()
    up_to_date = (latest is not None and installed is not None
                  and installed == latest["tag"]
                  and _norm_bt(bt) == _norm_bt(latest["build_type"]))
    return {
        "installed": installed,
        "install_dir": install_dir,
        "build_type": bt,
        "latest": latest["tag"] if latest else None,
        "latest_asset": latest,
        "up_to_date": up_to_date,
    }


def _download(url, dest_path):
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
                        _set_state(progress=pct,
                                   message=f"Downloading... {pct:.0f}% "
                                           f"({done // 1024 // 1024}/{total // 1024 // 1024} MB)")


def _extract(archive_path, dest_dir, asset_name):
    if asset_name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as t:
            t.extractall(dest_dir, filter="data")
    elif asset_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as z:
            z.extractall(dest_dir)
    else:
        raise RuntimeError(f"Unknown archive format: {asset_name}")


def _find_binary_dir(root):
    """Finds the directory containing the llama-server file (the archive may have an inner folder)."""
    for dirpath, _, files in os.walk(root):
        if "llama-server" in files or "llama-server.exe" in files:
            return dirpath
    raise RuntimeError("llama-server not found in the archive")


def _verify_binary(binary_dir):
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


def _update_symlink(binary_dir):
    """Atomically points 'current' at the new version."""
    home = _llama_home()
    link_tmp = os.path.join(home, ".current.tmp")
    if os.path.islink(link_tmp) or os.path.exists(link_tmp):
        os.remove(link_tmp)
    os.symlink(os.path.basename(os.path.realpath(binary_dir)), link_tmp)
    os.replace(link_tmp, _current_link())


def _cleanup_old_versions(keep_current_dir):
    home = _llama_home()
    try:
        versions = []
        for name in os.listdir(home):
            m = re.match(r"llama-b\d+$", name)
            if m and os.path.isdir(os.path.join(home, name)) \
               and os.path.realpath(os.path.join(home, name)) != os.path.realpath(keep_current_dir):
                versions.append((os.path.getmtime(os.path.join(home, name)), name))
        versions.sort(reverse=True)
        for _, name in versions[KEEP_VERSIONS - 1:]:
            shutil.rmtree(os.path.join(home, name), ignore_errors=True)
    except OSError:
        pass


def _do_update(force):
    try:
        installed, _, bt = get_installed_version()
        _set_state(status="checking", message="Searching for the latest release on GitHub...")
        latest = get_latest_release()
        if latest is None:
            raise RuntimeError("No asset for this platform in the latest releases")
        if not force and installed == latest["tag"] \
           and _norm_bt(bt) == _norm_bt(latest["build_type"]):
            _set_state(status="done", progress=100.0,
                        message=f"Already up to date: {installed}",
                       from_version=installed, to_version=installed)
            return

        home = _llama_home()
        os.makedirs(home, exist_ok=True)
        target_dir = os.path.join(home, f"llama-{latest['tag']}")

        _set_state(status="downloading", progress=0.0,
                    message=f"Downloading {latest['asset_name']} ({latest['size_mb']} MB)...",
                   from_version=installed, to_version=latest["tag"])
        tmp_fd, tmp_archive = tempfile.mkstemp(suffix=".dl", dir=home)
        os.close(tmp_fd)
        try:
            _download(latest["url"], tmp_archive)
        except Exception:
            if os.path.exists(tmp_archive):
                os.remove(tmp_archive)
            raise

        _set_state(status="extracting", progress=100.0, message="Extracting...")
        tmp_extract = tempfile.mkdtemp(prefix="extract-", dir=home)
        try:
            _extract(tmp_archive, tmp_extract, latest["asset_name"])
            binary_dir = _find_binary_dir(tmp_extract)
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
                _set_state(status="downloading", progress=0.0,
                            message=f"Downloading CUDA runtime {latest['cudart_name']} "
                                    f"({latest['cudart_size_mb']} MB)...")
                cudart_fd, cudart_archive = tempfile.mkstemp(suffix=".dl", dir=home)
                os.close(cudart_fd)
                cudart_extract = tempfile.mkdtemp(prefix="cudart-", dir=home)
                try:
                    _download(latest["cudart_url"], cudart_archive)
                    _set_state(status="extracting", progress=100.0,
                                message="Extracting CUDA runtime...")
                    _extract(cudart_archive, cudart_extract, latest["cudart_name"])
                    for dirpath, _, files in os.walk(cudart_extract):
                        for f in files:
                            shutil.copy2(os.path.join(dirpath, f),
                                         os.path.join(target_dir, f))
                finally:
                    if os.path.exists(cudart_archive):
                        os.remove(cudart_archive)
                    if os.path.exists(cudart_extract):
                        shutil.rmtree(cudart_extract, ignore_errors=True)
            _verify_binary(target_dir)
            _update_symlink(target_dir)
            _cleanup_old_versions(target_dir)
            _set_state(status="done", progress=100.0,
                        message=f"Installed {latest['tag']} ({latest['build_type']})")
        finally:
            if os.path.exists(tmp_archive):
                os.remove(tmp_archive)
            if os.path.exists(tmp_extract):
                shutil.rmtree(tmp_extract, ignore_errors=True)
    except Exception as e:
        _set_state(status="error", error=str(e), message=str(e))


def update(force=False):
    """Starts the update in the background. Non-blocking - returns the current state.
    Calling again during an ongoing update does not start a second one."""
    with _lock:
        if _state["status"] in ("checking", "downloading", "extracting"):
            return dict(_state)
        _state.update(status="checking", progress=0.0, error=None,
                      message="Starting update...",
                      from_version=None, to_version=None)
    threading.Thread(target=_do_update, args=(force,), daemon=True).start()
    return get_state()


def startup_check():
    """llama.cpp check at proxy startup: ONE query to GitHub.
    If there is a new version and stdin is a terminal - asks the user whether to fetch it.
    Returns a dict: checked, updated, info/state/skipped/declined/error."""
    try:
        info = check_update(force=True)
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

    update(force=False)
    while True:
        s = get_state()
        sys.stdout.write(f"\r[llama.cpp] {s['status']:>10} {s['progress']:5.1f}%  {s['message'][:90]}")
        sys.stdout.flush()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    print()
    return {"checked": True, "updated": s["status"] == "done", "state": s, "info": info}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    force = "--force" in sys.argv
    if cmd == "status":
        print(json.dumps(check_update(force=force), indent=2, ensure_ascii=False))
    elif cmd == "update":
        update(force=force)
        while True:
            s = get_state()
            sys.stdout.write(f"\r[{s['status']:>10}] {s['progress']:5.1f}%  {s['message'][:90]}")
            sys.stdout.flush()
            if s["status"] in ("done", "error"):
                break
            time.sleep(0.5)
        print()
        print(json.dumps(get_state(), indent=2, ensure_ascii=False))
        sys.exit(0 if get_state()["status"] == "done" else 1)
    else:
        print("Usage: python llama_updater.py [status|update] [--force]")
        sys.exit(1)
