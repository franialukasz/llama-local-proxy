"""llama-benchy integration for llama-proxy.

Runs llama-benchy as a subprocess to benchmark any model served by the proxy.
Mirrors the structure of llama_updater.py: a background thread, a shared state
dict and a non-blocking start.

llama-benchy is resolved in this order:
  1. benchy.repo_path - a local clone (its .venv, or `uv run` inside it)
  2. the managed install dir (default bin/llama-benchy/.venv) - created
     automatically on first use by installing llama-benchy from PyPI
  3. a llama-benchy executable already on PATH

Note: llama-benchy talks to the proxy (OpenAI-compatible /v1), so the proxy's
FIFO queue serializes its requests. Use concurrency=1 (the default) for the
single-stream numbers; higher concurrency is limited by the proxy queue.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

base_dir = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base_dir, "config.json"), "r") as f:
    CFG = json.load(f)

BENCHY_CFG = CFG.get("benchy", {})
PACKAGE = BENCHY_CFG.get("package", "llama-benchy")
API_KEY = (CFG.get("security", {}).get("api_key") or "").strip() or None

_state = {
    "status": "idle",  # idle | installing | running | done | error
    "model": None,
    "command": None,
    "progress": 0.0,
    "message": "",
    "error": None,
    "install_error": None,
    "result_file": None,
    "log_file": None,
    "started_at": None,
    "finished_at": None,
    "duration_s": None,
}
_lock = threading.Lock()
_process = None


def _set_state(**kw):
    with _lock:
        _state.update(kw)


def get_state():
    with _lock:
        s = dict(_state)
    argv, _ = _resolve()
    s["installed"] = argv[0] if argv else None
    return s


def _uv_path():
    uv = shutil.which("uv")
    if uv:
        return uv
    local = os.path.expanduser("~/.local/bin/uv")
    return local if os.path.exists(local) else None


def _repo_path():
    repo = BENCHY_CFG.get("repo_path")
    if not repo:
        return None
    if not os.path.isabs(repo):
        repo = os.path.join(base_dir, repo)
    return repo


def _managed_dir():
    d = BENCHY_CFG.get("install_dir", "bin/llama-benchy")
    if not os.path.isabs(d):
        d = os.path.join(base_dir, d)
    return d


def _resolve():
    """Returns (argv_prefix, cwd) used to launch llama-benchy, or (None, None).
    Priority: local clone from benchy.repo_path, then the managed install dir,
    then a llama-benchy on PATH."""
    repo = _repo_path()
    if repo and os.path.isdir(repo):
        runner = BENCHY_CFG.get("runner", "auto")
        venv_bin = os.path.join(repo, ".venv", "bin", "llama-benchy")
        venv_py = os.path.join(repo, ".venv", "bin", "python")
        if runner in ("auto", "venv"):
            if os.path.exists(venv_bin):
                return [venv_bin], repo
            if os.path.exists(venv_py):
                return [venv_py, "-m", "llama_benchy"], repo
        if runner in ("auto", "uv"):
            uv = _uv_path()
            if uv:
                return [uv, "run", "llama-benchy"], repo

    mdir = _managed_dir()
    mvenv_bin = os.path.join(mdir, ".venv", "bin", "llama-benchy")
    if os.path.exists(mvenv_bin):
        return [mvenv_bin], mdir

    on_path = shutil.which("llama-benchy")
    if on_path:
        return [on_path], None

    return None, None


def _base_url():
    bu = BENCHY_CFG.get("base_url")
    if bu:
        return bu.rstrip("/")
    return f"http://localhost:{CFG['ports']['proxy']}/v1"


def _results_dir():
    d = BENCHY_CFG.get("results_dir", "bench_results")
    if not os.path.isabs(d):
        d = os.path.join(base_dir, d)
    os.makedirs(d, exist_ok=True)
    return d


def _install(log_file):
    """Installs llama-benchy from PyPI into the managed dir. Returns (ok, error)."""
    mdir = _managed_dir()
    os.makedirs(mdir, exist_ok=True)
    venv_dir = os.path.join(mdir, ".venv")
    uv = _uv_path()
    if uv:
        steps = [
            [uv, "venv", "--allow-existing", venv_dir],
            [uv, "pip", "install", "--python", os.path.join(venv_dir, "bin", "python"), PACKAGE],
        ]
    else:
        py = shutil.which("python3") or sys.executable
        steps = [
            [py, "-m", "venv", venv_dir],
            [os.path.join(venv_dir, "bin", "python"), "-m", "pip", "install", "--upgrade", "pip"],
            [os.path.join(venv_dir, "bin", "python"), "-m", "pip", "install", PACKAGE],
        ]
    with open(log_file, "a") as logf:
        for cmd in steps:
            logf.write(f"$ {' '.join(cmd)}\n")
            logf.flush()
            try:
                p = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                   text=True, timeout=1800)
            except Exception as e:
                return False, f"install step failed: {e}"
            if p.returncode != 0:
                return False, f"install step failed (rc={p.returncode}): {' '.join(cmd)}"
    return True, None


def _do_setup(log_file):
    try:
        open(log_file, "w").close()
        ok, err = _install(log_file)
    except Exception as e:
        ok, err = False, str(e)
    if ok:
        _set_state(status="done", message="llama-benchy installed", install_error=None)
    else:
        _set_state(status="error", error=err, message=err, install_error=err)


def setup():
    """Installs llama-benchy (if needed) in the background. Non-blocking."""
    with _lock:
        if _state["status"] in ("installing", "running"):
            return dict(_state)
    if _resolve()[0]:
        _set_state(status="done", message="llama-benchy already available", install_error=None)
        return get_state()
    with _lock:
        if _state["status"] in ("installing", "running"):
            return dict(_state)
        _state.update(status="installing", progress=0.0, error=None,
                      message="Installing llama-benchy from PyPI...", install_error=None)
    log_file = os.path.join(_results_dir(), "install.log")
    threading.Thread(target=_do_setup, args=(log_file,), daemon=True).start()
    return get_state()


def _expected_tests(depths, pp, tg, concurrency):
    n = len(depths) * len(pp) * len(tg) * len(concurrency)
    return n or None


def _build_command(model, depths, pp, tg, runs, concurrency, tokenizer,
                   exact_tg, no_cache, latency_mode, no_warmup,
                   skip_coherence, book_url, result_format, result_file):
    prefix, cwd = _resolve()
    if not prefix:
        return None, None
    cmd = list(prefix) + [
        "--base-url", _base_url(),
    ]
    if API_KEY:
        cmd += ["--api-key", API_KEY]
    cmd += ["--model", model]
    if depths:
        cmd += ["--depth"] + [str(d) for d in depths]
    if pp:
        cmd += ["--pp"] + [str(p) for p in pp]
    if tg:
        cmd += ["--tg"] + [str(t) for t in tg]
    if runs:
        cmd += ["--runs", str(runs)]
    if concurrency:
        cmd += ["--concurrency"] + [str(c) for c in concurrency]
    if tokenizer:
        cmd += ["--tokenizer", tokenizer]
    if exact_tg:
        cmd += ["--exact-tg"]
    if no_cache:
        cmd += ["--no-cache"]
    if latency_mode:
        cmd += ["--latency-mode", latency_mode]
    if no_warmup:
        cmd += ["--no-warmup"]
    if skip_coherence:
        cmd += ["--skip-coherence"]
    if book_url:
        cmd += ["--book-url", book_url]
    if result_format:
        cmd += ["--format", result_format]
    if result_file:
        cmd += ["--save-result", result_file]
    return cmd, cwd


def _do_bench(args):
    global _process
    model = args["model"]
    cmd, cwd = _build_command(
        model=model,
        depths=args.get("depths"),
        pp=args.get("pp"),
        tg=args.get("tg"),
        runs=args.get("runs"),
        concurrency=args.get("concurrency"),
        tokenizer=args.get("tokenizer"),
        exact_tg=args.get("exact_tg"),
        no_cache=args.get("no_cache"),
        latency_mode=args.get("latency_mode"),
        no_warmup=args.get("no_warmup"),
        skip_coherence=args.get("skip_coherence"),
        book_url=args.get("book_url"),
        result_format=args.get("result_format"),
        result_file=args.get("result_file"),
    )
    if not cmd:
        _set_state(status="error",
                   error="llama-benchy not found - set benchy.repo_path in config.json "
                         "or run POST /proxy/bench-setup to install it")
        return

    cmd_log = " ".join(c if c != API_KEY else "***" for c in cmd)
    _set_state(command=cmd_log, progress=0.0, message="Starting llama-benchy...",
                error=None, started_at=time.strftime("%Y-%m-%d %H:%M:%S"))

    expected = _expected_tests(args.get("depths") or [], args.get("pp") or [],
                               args.get("tg") or [], args.get("concurrency") or [])
    done_tests = 0
    t0 = time.time()
    try:
        with open(args["log_file"], "w") as logf:
            logf.write(f"$ {cmd_log}\n\ncwd: {cwd}\n\n")
            logf.flush()
            # PYTHONUNBUFFERED: llama-benchy is Python - without this its stdout
            # is block-buffered on a pipe and progress lines arrive only at the end
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            _process = subprocess.Popen(
                cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            for line in _process.stdout:
                logf.write(line)
                logf.flush()
                stripped = line.strip()
                if stripped:
                    _set_state(message=stripped[:300])
                if stripped.startswith("Running test:"):
                    done_tests += 1
                    if expected:
                        _set_state(progress=min(99.0, done_tests * 100.0 / expected))
            rc = _process.wait()
        if rc == 0:
            _set_state(status="done", progress=100.0, message="Benchmark finished.",
                       result_file=args.get("result_file"))
        else:
            _set_state(status="error", error=f"llama-benchy exited with code {rc}",
                       message=f"llama-benchy exited with code {rc}")
    except Exception as e:
        _set_state(status="error", error=str(e), message=str(e))
    finally:
        _process = None
        _set_state(finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                   duration_s=round(time.time() - t0, 1))


def _do_start(args):
    # Install first if nothing is available yet
    if not _resolve()[0]:
        if not BENCHY_CFG.get("auto_install", True):
            _set_state(status="error",
                       error="llama-benchy is not installed and benchy.auto_install is false - "
                             "set benchy.repo_path or run POST /proxy/bench-setup")
            return
        _set_state(status="installing", progress=0.0,
                   message="Installing llama-benchy from PyPI...")
        log_file = os.path.join(_results_dir(), "install.log")
        _do_setup(log_file)
        if get_state()["status"] == "error":
            return
        _set_state(message="llama-benchy installed - starting benchmark...")
    _do_bench(args)


def start(model, depths=None, pp=None, tg=None, runs=None, concurrency=None,
          tokenizer=None, exact_tg=False, no_cache=False, latency_mode=None,
          no_warmup=False, skip_coherence=False, book_url=None, result_format=None):
    """Starts a benchmark in the background (installing llama-benchy first if
    needed). Non-blocking - returns the state. Calling again while a job is
    running does not start a second one."""
    with _lock:
        if _state["status"] in ("installing", "running"):
            return dict(_state)

    depths = depths or BENCHY_CFG.get("default_depths", [0])
    pp = pp or BENCHY_CFG.get("default_pp", [2048])
    tg = tg or BENCHY_CFG.get("default_tg", [32])
    runs = runs if runs is not None else BENCHY_CFG.get("default_runs", 3)
    concurrency = concurrency or BENCHY_CFG.get("default_concurrency", [1])
    result_format = result_format or BENCHY_CFG.get("result_format", "json")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe_model = re.sub(r"[^A-Za-z0-9._-]", "_", model)
    result_file = os.path.join(_results_dir(), f"bench_{safe_model}_{stamp}.{result_format}")

    args = {
        "model": model,
        "depths": depths,
        "pp": pp,
        "tg": tg,
        "runs": runs,
        "concurrency": concurrency,
        "tokenizer": tokenizer,
        "exact_tg": exact_tg,
        "no_cache": no_cache,
        "latency_mode": latency_mode,
        "no_warmup": no_warmup,
        "skip_coherence": skip_coherence,
        "book_url": book_url,
        "result_format": result_format,
        "result_file": result_file,
        "log_file": os.path.join(_results_dir(), f"bench_{safe_model}_{stamp}.log"),
    }

    with _lock:
        if _state["status"] in ("installing", "running"):
            return dict(_state)
        _state.update(status="running", model=model, progress=0.0, error=None,
                      message="Starting...", install_error=None, result_file=result_file,
                      log_file=args["log_file"], started_at=None, finished_at=None,
                      duration_s=None, command=None)
    threading.Thread(target=_do_start, args=(args,), daemon=True).start()
    return get_state()


def list_models():
    """All .gguf models on disk (name without the .gguf suffix), sorted."""
    models = {}
    model_dir = CFG["paths"]["model_dir"]
    for root, _, files in os.walk(model_dir):
        for f in files:
            if f.endswith(".gguf") and not f.startswith("mmproj"):
                models[os.path.splitext(f)[0]] = os.path.join(root, f)
    return sorted(models)


def resolve_model(query, names):
    """Exact name, or the single substring match. None when ambiguous/missing."""
    if query in names:
        return query
    matches = [n for n in names if query in n]
    return matches[0] if len(matches) == 1 else None


def stop():
    """Kills a running llama-benchy subprocess (if any)."""
    global _process
    with _lock:
        p = _process
    if p is not None and p.poll() is None:
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


def run_interactive(model=None):
    """Interactive benchmark: list the models, pick one (or use the given
    model), run it with the default parameters and show live progress.
    Returns True on success. The proxy must already be serving."""
    if model is None:
        names = list_models()
        if not names:
            print(f"No .gguf models found in {CFG['paths']['model_dir']}")
            return False
        print("Available models:")
        for i, n in enumerate(names, 1):
            print(f"{i:3}. {n}")
        try:
            choice = input("Select model [1]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if not choice:
            model = names[0]
        elif choice.isdigit() and 1 <= int(choice) <= len(names):
            model = names[int(choice) - 1]
        else:
            model = resolve_model(choice, names)
            if not model:
                print("No unique match - use the number from the list")
                return False

    st = start(model)
    if st["status"] == "error":
        print(f"Error: {st.get('error')}")
        return False

    print(f"Model:  {model}")
    print(f"Params: depths={BENCHY_CFG.get('default_depths')} pp={BENCHY_CFG.get('default_pp')} "
          f"tg={BENCHY_CFG.get('default_tg')} runs={BENCHY_CFG.get('default_runs')} "
          f"concurrency={BENCHY_CFG.get('default_concurrency')}")
    while True:
        s = get_state()
        sys.stdout.write(f"\r[{s['status']:>10}] {s['progress']:5.1f}%  {s['message'][:100]}")
        sys.stdout.flush()
        if s["status"] in ("done", "error"):
            break
        time.sleep(0.5)
    print()
    s = get_state()
    if s["status"] == "done":
        print(f"Done in {s['duration_s']}s")
        print(f"Result: {s['result_file']}")
        print(f"Log:    {s['log_file']}")
        return True
    print(f"Error: {s['error']}")
    return False


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python llama_benchy.py <model> [depths...]")
        sys.exit(1)
    model = sys.argv[1]
    depths = [int(x) for x in sys.argv[2:]] or None
    st = start(model, depths=depths)
    print(json.dumps(st, indent=2, ensure_ascii=False))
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
