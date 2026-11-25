"""Engine runner interface and shared version helpers.

An "engine runner" is a local LLM backend the proxy can start, stop and query:
llama.cpp (llama-server) or Strata. The proxy depends only on this interface, so
a backend can be added, replaced or unit-tested without touching the HTTP, queue
or security layers (dependency injection: the proxy is handed a registry of
runners built by runners.build_runners).

Every runner owns its own process and backend port. Cross-engine orchestration
(which backend is active, switching one off before starting the other) stays in
the proxy - a runner only knows how to run its own engine."""

import re
from abc import ABC, abstractmethod


def version_key(value):
    """Numeric key of a version string for ordering: 'v0.2.20' -> (0, 2, 20).

    Returns () when the string carries no number. A tuple compares dotted
    versions correctly (0.2.20 > 0.2.9), which a plain string compare would get
    wrong ('0.2.20' < '0.2.9')."""
    if not value:
        return ()
    m = re.search(r"\d+(?:\.\d+)*", str(value))
    if not m:
        return ()
    return tuple(int(part) for part in m.group(0).split("."))


def is_newer(candidate, current):
    """True when `candidate` is a strictly newer version than `current`.

    The shorter key is zero-padded, so 0.2.4.1 > 0.2.4 and 0.2 > 0.1.9.
    A candidate with no parseable number is never considered newer."""
    cand, cur = version_key(candidate), version_key(current)
    if not cand:
        return False
    if not cur:
        return True
    n = max(len(cand), len(cur))
    cand = cand + (0,) * (n - len(cand))
    cur = cur + (0,) * (n - len(cur))
    return cand > cur


class EngineRunner(ABC):
    """The contract every local LLM engine runner implements.

    Lifecycle (start/stop/is_alive) is what the proxy uses to keep the right
    engine running between requests. Update management (check_update/start_update/
    update_state/startup_check) is optional per engine: an engine that cannot
    self-update returns a "manual" note instead of raising.

    A runner must be safe to construct even when its engine is not installed -
    construction must not start anything or fail; only start() touches the engine."""

    #: Short backend id used in config, endpoints and status ("llama", "strata").
    name = ""

    # --- Lifecycle -------------------------------------------------------------

    @abstractmethod
    def port(self):
        """The backend port the proxy forwards model traffic to."""

    @abstractmethod
    def start(self, target=None):
        """Starts the engine. `target` is engine-specific (llama.cpp: a model
        path; Strata: ignored - it serves one fixed model). Returns True when the
        engine is up and ready, False otherwise."""

    @abstractmethod
    def stop(self):
        """Stops the engine (SIGTERM, then SIGKILL). Idempotent."""

    @abstractmethod
    def is_alive(self):
        """True when the engine process is running right now."""

    @abstractmethod
    def current_target(self):
        """What the engine is serving now (llama.cpp: the model path; Strata: the
        model id), or None when it is not running."""

    @abstractmethod
    def handles_model(self, model_name):
        """True when a request for `model_name` should be routed to this engine."""

    @abstractmethod
    def status(self):
        """Engine-specific fields for GET /proxy/status (backend, current model,
        liveness, plus anything the engine wants to expose)."""

    # --- Update management (optional per engine) -------------------------------

    def check_update(self, force=False):
        """Compares the installed engine with the newest available one. Returns a
        dict; engines without an updater return {'supported': False}."""
        return {"supported": False}

    def start_update(self, force=False):
        """Starts an update in the background (non-blocking) and returns the current
        state. Engines without a self-updater return a 'manual' note."""
        return {"supported": False, "status": "manual",
                "message": f"{self.name}: automatic updates are not supported"}

    def update_state(self):
        """State of the current/last update ('idle', 'checking', ...). Engines
        without a self-updater return a 'manual' note."""
        return {"supported": False, "status": "idle"}

    def startup_check(self):
        """One check at proxy startup: report a newer version (and, where the
        engine supports it, offer to fetch it). Returns a small result dict."""
        return {"checked": False}
