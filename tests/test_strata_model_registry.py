"""Tests for Strata's models registry: build resolution inside the runner, and build
switching through the BackendManager (classify/needs_switch/ensure_server/_route_target).

The StrataRunner instances here are constructed but never started - construction must
not touch the engine (base.py contract). The manager tests use a fake switching runner."""

import logging

import llama_proxy as lp
from runners.strata import StrataRunner
from runners.base import EngineRunner

LOG = logging.getLogger("test_strata_model_registry")


def _runner_cfg(models=None, **extra):
    s = {
        "path": "/nonexistent/strata",
        "model": "default-model",
        "model_id": "default-id",
        "engine_args": ["--pack", "/pack"],
        "context": {"max_context": 32768, "kv": "int8"},
    }
    if models is not None:
        s["models"] = models
    s.update(extra)
    return {"strata": s}


def _make_runner(models=None, **extra):
    return StrataRunner(_runner_cfg(models, **extra), "/base", LOG, "/logs")


# --- runner-side registry ---------------------------------------------------------

def test_no_registry_means_single_model():
    r = _make_runner()
    assert r.model_switching is False
    assert r.model_names() == ["default-id"]
    assert r.current_target() is None  # not alive


def test_registry_parsing_ids_aliases_and_names():
    models = [
        {"id": "qwen4-ista-q4", "model": "qwen4-35b-a3b-gsq-rco-q4_k_s",
         "engine_args": ["--pack", "/p"], "context": {"max_context": 131072}},
        {"id": "qwen4-ud-q5", "model": "qwen4-35b-a3b-ud-q5_k_xl",
         "aliases": ["q5", "qwen4-35b-a3b"]},
        {"no_id": True},  # skipped: no id
        "junk",           # skipped: not a dict
    ]
    r = _make_runner(models=models, model_aliases=["legacy"])
    assert r.model_switching is True
    names = set(r.model_names())
    assert {"qwen4-ista-q4", "qwen4-ud-q5", "q5", "qwen4-35b-a3b", "legacy", "default-id"} <= names
    # handles_model: exact ids, aliases, run-script model names, fragments of the default model_id
    assert r.handles_model("qwen4-ud-q5")
    assert r.handles_model("Q5")
    assert r.handles_model("qwen4-35b-a3b-ud-q5_k_xl")
    assert r.handles_model("default-id-xq")     # fragment of the default model_id
    assert not r.handles_model("default-model-xq")
    assert not r.handles_model("something-else")
    assert not r.handles_model("")


def test_resolve_build():
    models = [
        {"id": "b1", "model": "m-one", "engine_args": ["--pack", "/p1"]},
        {"id": "b2", "model": "m-two", "engine_args": ["--pack", "/p2"], "aliases": ["two"]},
    ]
    r = _make_runner(models=models)
    assert r.resolve_target("b1") == "b1"
    assert r.resolve_target("TWO") == "b2"          # alias, case-insensitive
    assert r.resolve_target("m-two") == "b2"        # run-script model name
    assert r.resolve_target(None) == "default-id"   # default build when nothing is loaded yet
    assert r.resolve_target("nope") is None
    assert r.resolve_target("") == "default-id"


def test_top_level_aliases_survive_registry_override():
    """A registry entry with the same id as the default build replaces it - the
    top-level model_aliases must still resolve to that build."""
    models = [
        {"id": "default-id", "model": "other-model", "engine_args": ["--pack", "/p"]},
        {"id": "b2", "model": "m-two", "engine_args": ["--pack", "/p2"]},
    ]
    r = _make_runner(models=models, model_id="default-id", model_aliases=["legacy", "qwen4"])
    assert r.model_switching is True
    assert r.resolve_target("legacy") == "default-id"
    assert r.resolve_target("qwen4") == "default-id"
    assert r.handles_model("legacy")
    assert "legacy" in r.model_names()


def test_start_with_unknown_build_fails_without_side_effects():
    models = [{"id": "b1", "model": "m-one", "engine_args": ["--pack", "/p1"]}]
    r = _make_runner(models=models)
    assert r.start("nope") is False
    assert r.is_alive() is False
    # the default build id still resolves (start would fail later on the missing script -
    # that path needs a real install, so we only check resolution here)
    assert r.resolve_target(None) == "default-id"


def test_engine_args_full_uses_the_current_build():
    models = [
        {"id": "b1", "model": "m-one", "engine_args": ["--pack", "/p1"],
         "context": {"max_context": 131072, "kv": "int8", "kv_grow": True}},
    ]
    r = _make_runner(models=models)
    # simulate what start() does after resolving the build
    build = r._resolve_build("b1")
    r.engine_args, r.context = list(build["engine_args"]), dict(build["context"])
    args = r.engine_args_full()
    assert args[:2] == ["--pack", "/p1"]
    assert "--max-context" in args and "131072" in args
    assert args[-1] == "--kv-grow"


# --- manager-side switching --------------------------------------------------------

class _FakeSwitchingRunner(EngineRunner):
    """A fixed-model runner that switches between named builds (stands in for Strata
    with a registry). Records start/stop calls; liveness is in-memory."""

    name = "strata"
    fixed_model = True
    model_switching = True

    def __init__(self, builds):
        self.builds = builds            # target name -> canonical build id
        self.model_id = next(iter(builds.values()))
        self.model_aliases = ()
        self.parallel = 1
        self._alive = False
        self._build = None
        self.start_calls = []

    def port(self):
        return 0

    def start(self, target=None):
        self.start_calls.append(target)
        if target is not None and self.resolve_target(target) is None:
            return False
        self._alive = True
        self._build = self.resolve_target(target)
        return True

    def stop(self):
        self._alive = False
        self._build = None

    def is_alive(self):
        return self._alive

    def current_target(self):
        return self._build if self._alive else None

    def resolve_target(self, target):
        if target is None:
            return self.model_id
        return self.builds.get(str(target).lower())

    def handles_model(self, model_name):
        return bool(model_name) and self.resolve_target(str(model_name).lower()) is not None

    def model_names(self):
        return list(self.builds) + [self.model_id]

    def status(self):
        return {"backend": self.name}


class _FakeLlama(EngineRunner):
    name = "llama"
    fixed_model = False

    def __init__(self):
        self._alive = False
        self._target = None
        self.start_calls = []

    def port(self):
        return 0

    def start(self, target=None):
        self.start_calls.append(target)
        self._alive = True
        self._target = target
        return True

    def stop(self):
        self._alive = False
        self._target = None

    def is_alive(self):
        return self._alive

    def current_target(self):
        return self._target

    def handles_model(self, model_name):
        return False

    def status(self):
        return {"backend": self.name}


def _mgr():
    strata = _FakeSwitchingRunner({"qwen4-ista-q4": "qwen4-ista-q4",
                                   "qwen4-ud-q5": "qwen4-ud-q5",
                                   "q5": "qwen4-ud-q5"})
    return lp.BackendManager({"llama": _FakeLlama(), "strata": strata}, LOG), strata


def test_classify_target_resolves_build_names():
    m, _ = _mgr()
    assert m.classify_target(None) == ("llama", None)
    assert m.classify_target("strata") == ("strata", None)      # keep the engine as it is
    assert m.classify_target("qwen4-ud-q5") == ("strata", "qwen4-ud-q5")
    assert m.classify_target("q5") == ("strata", "q5")          # alias stays a target
    assert m.classify_target("/models/x.gguf") == ("llama", "/models/x.gguf")


def test_needs_switch_build_logic():
    m, strata = _mgr()
    m.active = "strata"
    assert m.needs_switch(None) is False                        # keep
    assert m.needs_switch("strata") is False
    assert m.needs_switch("qwen4-ud-q5") is True                # other build
    strata.start("qwen4-ud-q5")
    assert m.needs_switch("qwen4-ud-q5") is False               # already loaded
    assert m.needs_switch("q5") is False                        # alias of the loaded build
    assert m.needs_switch("qwen4-ista-q4") is True
    m.active = "llama"
    assert m.needs_switch("qwen4-ud-q5") is True                # backend switch


def test_ensure_server_switches_build_and_reloads():
    m, strata = _mgr()
    m.active = "strata"
    ok, err = m.ensure_server("qwen4-ista-q4")
    assert ok and err is None
    assert strata.current_target() == "qwen4-ista-q4"
    # a request for another build stops the engine and starts it with the build name
    ok, err = m.ensure_server("q5")
    assert ok and err is None
    assert strata.current_target() == "qwen4-ud-q5"
    assert strata.start_calls == ["qwen4-ista-q4", "q5"]
    # same build again: no reload
    calls = len(strata.start_calls)
    ok, err = m.ensure_server("qwen4-ud-q5")
    assert ok and len(strata.start_calls) == calls


def test_ensure_server_restart_dead_engine_with_default_build():
    m, strata = _mgr()
    m.active = "strata"
    strata.start("qwen4-ud-q5")
    strata.stop()                                               # engine died
    ok, err = m.ensure_server(None)
    assert ok and err is None
    assert strata.start_calls[-1] is None                       # default build
    assert strata.current_target() == "qwen4-ista-q4"


def test_start_with_unresolvable_target_fails():
    # ensure_server only routes names the runner handles, so an unknown name never reaches
    # the switching path; the runner itself must still refuse it cleanly.
    _, strata = _mgr()
    assert strata.start("does-not-exist") is False
    assert strata.is_alive() is False


def test_backend_switch_passes_the_build_name():
    m, strata = _mgr()
    m.active = "llama"
    m.runners["llama"].start("/models/x.gguf")
    ok, err = m.ensure_server("qwen4-ud-q5")
    assert ok and err is None
    assert m.active == "strata"
    assert strata.start_calls == ["qwen4-ud-q5"]


def test_route_target_returns_the_build_name_for_switching_runners(monkeypatch):
    strata = _FakeSwitchingRunner({"qwen4-ista-q4": "qwen4-ista-q4", "q5": "qwen4-ud-q5"})
    runners = {"llama": _FakeLlama(), "strata": strata}
    monkeypatch.setattr(lp, "RUNNERS", runners)
    monkeypatch.setattr(lp, "resolve_model_path", lambda name: None)
    monkeypatch.setattr(lp.BACKENDS, "active", "strata")
    assert lp._route_target("qwen4-ista-q4") == "qwen4-ista-q4"
    assert lp._route_target("Q5") == "q5"                       # requested name, not resolved id
    assert lp._route_target("something-else") is None


def test_route_target_plain_fixed_runner_still_returns_runner_name(monkeypatch):
    class Plain(_FakeLlama):
        name = "xolotl"
        fixed_model = True
        model_id = "x-model"

        def handles_model(self, model_name):
            return bool(model_name) and model_name.lower().startswith("x-")

    runners = {"llama": _FakeLlama(), "xolotl": Plain()}
    monkeypatch.setattr(lp, "RUNNERS", runners)
    monkeypatch.setattr(lp, "resolve_model_path", lambda name: None)
    monkeypatch.setattr(lp.BACKENDS, "active", "llama")
    assert lp._route_target("x-thing") == "xolotl"


def test_model_names_base_includes_id_and_aliases():
    class R(_FakeLlama):
        fixed_model = True
        model_id = "mid"
        model_aliases = ["al1", "al2"]

    assert R().model_names() == ["mid", "al1", "al2"]
