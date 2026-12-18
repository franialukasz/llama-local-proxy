# llama-proxy

Local OpenAI-compatible proxy for llama.cpp with dynamic model switching, llama.cpp auto-updates and optional MLflow tracking.

## Features

- OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`) in front of llama-server
- Dynamic model loading/switching between requests (FIFO queue)
- llama.cpp auto-update from GitHub releases (progress + interactive prompt at startup)
- Optional MLflow tracking of every request (prompt, response, tokens, duration)
- Benchmarking via [llama-benchy](https://github.com/eugr/llama-benchy) (auto-installed from PyPI on first use)
- MCP server exposing proxy status and updates as tools

## Quick start (fresh clone)

```bash
git clone <repo> && cd llama-proxy
./setup.sh                # venvs + deps + config.json + global CLI (idempotent)
# edit config.json: model_dir, defaults.model, ports
llama-proxy               # works from any directory
```

`setup.sh` creates `.venv` (mlflow) and `mcp_venv` (MCP server), copies
`example.config.json` to `config.json` (if missing) and installs the global
commands `llama-proxy` / `llama-bench` (symlinks in `~/.local/bin`).

Default ports: proxy `9999`, llama-server `9998`, MCP `9997`.

## Security

**Access mode** (`security.mode` in `config.json`) - chosen at startup:

- `null` (default) - the proxy asks in the terminal:
  `[l]ocal (no auth) / [i]nternet (API key + limits)`.
  Non-interactive start (e.g. systemd) falls back to `local`.
- `local` - no authentication, no limits. For LAN use only.
- `internet` - API key + rate limit + body limit. Required once the machine
  is reachable from outside. If `security.api_key` is empty, a key is
  generated and saved to `config.json` on the first start.

In `internet` mode:

- **API key** (`security.api_key`) - every request must carry
  `Authorization: Bearer <key>` (or `X-API-Key: <key>`), else `401`.
- **Rate limit** (`security.rate_limit_per_minute`) - max requests per minute
  per client IP, `429` above that. `0` = disabled.
- **Body limit** (`security.max_body_mb`) - larger request bodies get `413`.
- **Bindings** - `server.host` should stay `127.0.0.1` (llama-server is only
  reachable by the proxy on this machine); the MCP server is bound to
  `127.0.0.1` as well. Only the proxy port (9999) is meant to be reachable
  from other machines.
- **MLflow** logs every prompt to `mlflow.db` - keep that file private.

Example:

```bash
curl -H "Authorization: Bearer <key>" http://192.168.1.50:9999/v1/models
```

## Useful endpoints

| Endpoint | Description |
|---|---|
| `GET /proxy/status` | active backend, current model, server state, queue |
| `GET /proxy/engine-status?engine=llama\|strata\|xolotl\|rustingstrata&force=1` | installed vs latest for an engine (default: active) |
| `POST /proxy/engine-update?engine=llama\|strata\|xolotl\|rustingstrata&force=1` | update an engine (llama.cpp downloads; the others run their own update command in the background) |
| `GET /proxy/engine-update-status?engine=llama\|strata\|xolotl\|rustingstrata` | progress of the current/last engine update |
| `GET /proxy/llama-status?force=1` | llama.cpp alias of `engine-status?engine=llama` |
| `POST /proxy/llama-update?force=1` | llama.cpp alias of `engine-update?engine=llama` |
| `GET /proxy/bench-models` | models available for benchmarking |
| `POST /proxy/bench?model=<name>` | run a llama-benchy benchmark (auto-installs benchy on first use) |
| `POST /proxy/bench-setup` | pre-install llama-benchy |
| `GET /proxy/bench-status` | progress of the current/last benchmark |
| `GET /proxy/bench-result` | last saved result (JSON) |
| `GET /global/health` | health check |

## Engines (runners)

Local LLM backends are pluggable "runners" behind a single interface, so the proxy
never hard-codes an engine (dependency injection). `runners.build_runners()` reads
`config.json` and returns a registry `{id: EngineRunner}`; `llama` is always present,
and `strata`, `xolotl` and `rustingstrata` only when their config block has `enabled: true`.
`llama` is the multi-model backend (it serves any `.gguf` on disk); the others are
fixed-model backends, each reached by the model name clients send.

**Choosing the backend at startup**: on a terminal the proxy lists the enabled backends
one per line (`1 [l] llama`, `2 [s] strata`, ..., the default marked `<- default`)
and waits 30 s (`defaults.backend_timeout_s`) - answer with the number or the letter.
Enter or no answer starts the default - the backend
named in `defaults.backend` (or top-level `backend`), else `strata` when it is enabled,
else `llama`. Without a TTY (systemd) or with `defaults.backend_prompt: false` there is
no question and the default starts. Between requests, a request naming another backend's
model switches engines automatically.

**Serving one model with two engines** (`model_aliases`): a fixed-model runner can list
extra names it also answers, e.g. `rustingstrata.model_aliases: ["qwen3.8-flash-next"]`
lets clients configured for the Strata model keep working while RustingStrata is active -
no model-name change needed. When a name is claimed by two enabled engines, **the active
one serves it** (no switch); a request naming the other engine's own `model_id`
(`qwen3.8-flash-next-rs`) still selects or switches to it.

- `runners/base.py` - the `EngineRunner` interface (start/stop/is_alive/status plus
  update management) and version helpers.
- `runners/llama_cpp.py` - `LlamaCppRunner` + `LlamaCppUpdater` (GitHub releases,
  the former `llama_updater.py`).
- `runners/strata.py` - `StrataRunner` + `StrataUpdater`. Strata is a git clone whose
  engine is built locally, so the updater **checks** for a newer version and reports it.
  Strata versions the app (git tag, 0.2.x) and the built engine (`engine/BUILD.json`,
  0.1.x) on separate tracks, so the check is two-fold: the installed git tag vs the newest
  GitHub release, and the installed engine vs `MIN_ENGINE` in `setup.py`. When
  `strata.update_prompt` is on and a terminal is attached, it offers to run the whole update
  and only acts after an explicit "yes"; without a terminal it stays a report. The update
  first repairs the venv's build tools (cmake/ninja) when they are broken, then runs the
  repo's update command (git pull + rebuild), so accepting it is one automatic step. It never
  rebuilds on its own. The runner auto-detects the install layout: on the v0.2.16+ layout the
  app (run script, engine config, engine) lives in `<path>/terminal` and the update command
  is `setup.sh --update`; on older clones they are at `<path>` and the command is `./update.sh`.
- `runners/xolotl.py` - `XolotlRunner` + `XolotlUpdater`. Xolotl ([Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl))
  is a frontier-MoE engine grown from Strata: a git clone built locally (cmake + ninja) that serves
  several models behind one OpenAI/Anthropic server. Because it serves different models through
  different commands, the runner is driven by a configurable `xolotl.serve_cmd`: a command list whose
  entries may contain the placeholders `{port}`, `{model}`, `{pack}`, `{config}`, `{path}` and `{model_id}`,
  substituted from the config block, with `engine_args` appended. The updater checks the clone's git tag
  against the newest GitHub release (Xolotl publishes no releases yet, so it reports the manual update
  command) and can run the repo's update script (`update.sh`, else `setup.sh --update`) in the background.
- `runners/rustingstrata.py` - `RustingStrataRunner` + `RustingStrataUpdater`. RustingStrata
  ([RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata)) is a pure-Rust GGUF engine:
  a single binary (no C++/ggml build) that runs MoE models bigger than VRAM on CUDA/Vulkan. The runner starts
  `rustingstrata serve --model <path> --gpu --addr <host>:<port>` for the model in `rustingstrata.model`.
  The binary is found at `rustingstrata.path`, else `~/.local/bin/rustingstrata`, else on `PATH`. The updater
  reads the installed version from `rustingstrata --version`, compares it with the newest GitHub release, and
  can run `rustingstrata update` in the background.
- `runners/net.py` - shared port/process helpers.

Adding a backend means adding a runner module and a config block - the proxy code
does not change. Cross-engine switching (stopping one before starting the other)
lives in the proxy's `BackendManager`.

### Speed levers for the Strata engine

Two channels, and only one of them survives an engine start:

- `strata.engine_args` - the command line the proxy writes into the engine's own
  config file. Strata's server regenerates parts of it (the drafter, the `--spec` /
  `--draft-conf` pair, the pool size) and drops what it did not generate, so a lever
  written here can silently disappear.
- `strata.user_args` - merged **over** the generated arguments at every start
  (`strata_control/user_args.py`). This is where a speed lever belongs.
- Environment switches (`STRATA_*`) are not proxy config: they live in Strata's
  `run-<model>.sh`, which `setup.sh --update` rewrites - re-apply them after an update.

`config.json` is the source of truth: `sync_config()` rewrites the engine config's
`args` before each start and keeps the previous file as `<config>.bak`, so editing the
engine's file directly is undone by the next start.

`tune_live.py` (repo root) measures the levers: a per-request sweep through the
`strata_tune` block of the request body (no restart, for `spec_min_p`, `pcie_frac`,
`prefill_pipe`, `aux_cpus`) and a restart harness - `ab <label>`, `ab-again <label>`,
`ab_compare A B` - for the flags that need one. `bench_results/SPEED_QUEUE_2026-11-24.md`
is the record of what was measured on the dev machine, what was kept and what was
rejected with the numbers. Read it before changing a lever; the noise floor it states is
why a single run of a tool is not a measurement.


## Benchmarking

llama-benchy is installed automatically from PyPI into `bin/llama-benchy/.venv`
on the first benchmark run (or pre-installed with `POST /proxy/bench-setup`).
A local clone can take priority via `benchy.repo_path` in `config.json`.

Two ways to run it:

1. **At proxy startup** - after everything is up, the proxy asks
   `[bench] Run a benchmark now? [y/N]` (TTY only, `benchy.prompt_at_startup`).
   Pick a model and it runs with the default parameters.
2. **Standalone CLI** - `./llama-bench` (interactive), `./llama-bench <model>`
   or `./llama-bench --list`.

```bash
curl -X POST "http://localhost:9999/proxy/bench?model=Qwen3.8-27B-UD-Q4_K_XL.gguf"
curl "http://localhost:9999/proxy/bench-status"
curl "http://localhost:9999/proxy/bench-result"
```

Optional params: `depths, pp, tg, runs, concurrency, tokenizer, format,
book_url, latency_mode, exact_tg, no_cache, no_warmup, skip_coherence`
(lists comma-separated).

Comparing the two MoE engines on the same model: `bench_strata.py <label> <iter>` measures
the Strata serve directly (127.0.0.1:8080), `bench_rustingstrata.py <label> <iter>` measures
the RustingStrata serve directly (127.0.0.1:8081) with the same protocol and CSV format -
start it through the proxy first (a request with `model: "qwen3.8-flash-next-rs"` switches
the backend; the engines cannot hold the model in RAM at once). Then
`bench_compare.py <strata-label> <rustingstrata-label>` reports the medians and the delta.

## Files

- `llama_proxy.py` - main proxy (HTTP, queue, security, backend switching via `BackendManager`)
- `runners/` - pluggable engine runners: `base.py` (interface), `llama_cpp.py`, `strata.py`, `xolotl.py`, `rustingstrata.py`, `net.py`
- `llama_updater.py` - llama.cpp updater CLI (thin wrapper over `runners.llama_cpp`)
- `llama_mcp_server.py` - MCP server
- `llama_benchy.py` - llama-benchy integration (auto-install + benchmark runs)
- `mlflow_tracker.py` - MLflow tracking
- `example.config.json` - configuration template
- `tune_live.py` - Strata speed harness: per-request sweep plus the `ab` / `ab-again` /
  `ab_compare` restart comparison
- `bench_strata.py`, `bench_rustingstrata.py`, `bench_compare.py`, `bench_context_scale.py` -
  the earlier measurement scripts the 2026-11 records cite (`bench_rustingstrata.py` is the
  same protocol aimed at the RustingStrata serve, so its CSVs compare against Strata's)
- `tests/` - `LLAMA_PROXY_NO_VENV=1 .venv/bin/python -m pytest tests/` (no engine is started)
- `bench_results/` - the written records `SPEED_QUEUE_*.md` and `OPTIMIZATION_BACKLOG_*.md`
  are in the repo; the raw JSON and logs beside them are not
