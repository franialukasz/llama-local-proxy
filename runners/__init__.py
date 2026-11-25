"""Engine runners package: the pluggable local LLM backends llama-proxy drives.

The proxy never imports a concrete engine. It calls `build_runners`, which reads
config.json and returns a registry {backend id -> EngineRunner}. Adding a backend
means adding a module here and a config block - the proxy code does not change.

Public API:
    EngineRunner      - the interface every runner implements
    LlamaCppRunner    - llama.cpp (llama-server)
    StrataRunner      - Strata (the MoE runner)
    build_runners     - builds the registry from config.json (dependency injection)
"""

import os

from .base import EngineRunner, is_newer, version_key
from .llama_cpp import LlamaCppRunner, LlamaCppUpdater
from .strata import StrataRunner, StrataUpdater

__all__ = [
    "EngineRunner",
    "LlamaCppRunner",
    "LlamaCppUpdater",
    "StrataRunner",
    "StrataUpdater",
    "build_runners",
    "version_key",
    "is_newer",
]


def _server_stderr_file(cfg, base_dir):
    path = (cfg.get("logs", {}) or {}).get("server_stderr_file", "logs/llama_server_stderr.log")
    if not os.path.isabs(path):
        path = os.path.join(base_dir, path)
    return path


def build_runners(cfg, base_dir, logger, log_dir):
    """Builds the runner registry from config.json.

    llama.cpp is always available. Strata is added only when its config block has
    enabled: true. Construction never starts a process or touches the engine, so a
    missing install is fine until start() is actually called.

    Returns {name: EngineRunner} keyed by backend id ("llama", "strata")."""
    runners = {"llama": LlamaCppRunner(cfg, base_dir, logger, _server_stderr_file(cfg, base_dir))}
    if cfg.get("strata", {}).get("enabled"):
        runners["strata"] = StrataRunner(cfg, base_dir, logger, log_dir)
    return runners
