"""Tests for the generalized BackendManager: how a request target maps to a backend, when a
switch is needed, and that switching stops the current engine before starting the next -
now for any number of fixed-model runners (Strata, Xolotl, RustingStrata) beside llama.cpp.

No engine is started: the runners here are in-memory fakes that only track liveness."""

import logging

import llama_proxy as lp
from runners.base import EngineRunner


class _FakeRunner(EngineRunner):
    """A minimal EngineRunner that records what it was started with and whether it is alive."""

    def __init__(self, name, fixed, model_id=None, parallel=1, fail=False, model_aliases=()):
        self.name = name
        self.fixed_model = fixed
        self.model_id = model_id
        self.model_aliases = tuple(model_aliases)
        self.parallel = parallel
        self.fail = fail
        self._alive = False
        self._target = None
        self.start_calls = []

    def port(self):
        return 0

    def start(self, target=None):
        self.start_calls.append(target)
        if self.fail:
            return False
        self._alive = True
        self._target = target if target is not None else self.model_id
        return True

    def stop(self):
        self._alive = False
        self._target = None

    def is_alive(self):
        return self._alive

    def current_target(self):
        return self._target

    def handles_model(self, model_name):
        if not model_name or not self.fixed_model:
            return False
        # Same rule as the real fixed-model runners: exact id, id as a fragment, or alias.
        name = model_name.lower()
        mid = (self.model_id or "").lower()
        return (mid and (name == mid or mid in name)) or name in self.model_aliases

    def status(self):
        return {"backend": self.name}


def _mgr():
    runners = {
        "llama": _FakeRunner("llama", fixed=False),
        "strata": _FakeRunner("strata", fixed=True, model_id="qwen3.8-flash-next", parallel=2),
        "xolotl": _FakeRunner("xolotl", fixed=True, model_id="xol-model"),
        "rustingstrata": _FakeRunner("rustingstrata", fixed=True, model_id="rs-model"),
    }
    return lp.BackendManager(runners, logging.getLogger("test_backend_switching"))


def test_classify_target_maps_names_paths_and_none():
    m = _mgr()
    assert m.classify_target(None) == ("llama", None)
    assert m.classify_target("strata") == ("strata", None)
    assert m.classify_target("xolotl") == ("xolotl", None)
    assert m.classify_target("rustingstrata") == ("rustingstrata", None)
    # A model path is not a runner name: it belongs to the multi-model backend (llama).
    assert m.classify_target("/models/a.gguf") == ("llama", "/models/a.gguf")


def test_needs_switch_from_llama():
    m = _mgr()
    m.active = "llama"
    assert m.needs_switch(None) is False                       # keep llama
    assert m.needs_switch("strata") is True                    # llama -> fixed backend
    assert m.needs_switch("/models/a.gguf") is True            # llama has no model loaded yet
    m.runners["llama"]._target = "/models/a.gguf"
    assert m.needs_switch("/models/a.gguf") is False           # same model already loaded
    assert m.needs_switch("/models/b.gguf") is True            # different model


def test_needs_switch_from_a_fixed_backend():
    m = _mgr()
    m.active = "strata"
    assert m.needs_switch(None) is False                       # keep Strata
    assert m.needs_switch("strata") is False
    assert m.needs_switch("xolotl") is True                    # fixed -> fixed
    assert m.needs_switch("/models/a.gguf") is True            # fixed -> llama


def test_switch_stops_the_current_engine_before_starting_the_next():
    m = _mgr()
    m.active = "strata"
    m.runners["strata"].start()
    ok, err = m.ensure_server("xolotl")
    assert ok and err is None
    assert m.active == "xolotl"
    assert m.runners["strata"].is_alive() is False
    assert m.runners["xolotl"].is_alive() is True
    # A fixed-model runner is started with no target (it serves its own model).
    assert m.runners["xolotl"].start_calls == [None]


def test_llama_to_fixed_and_back_to_a_model():
    m = _mgr()
    m.active = "llama"
    ok, err = m.ensure_server("rustingstrata")
    assert ok and m.active == "rustingstrata"
    assert m.runners["rustingstrata"].is_alive() is True

    ok, err = m.ensure_server("/models/a.gguf")
    assert ok and m.active == "llama"
    assert m.runners["rustingstrata"].is_alive() is False
    assert m.runners["llama"].current_target() == "/models/a.gguf"


def test_failed_start_switches_back_to_the_previous_backend():
    m = _mgr()
    m.runners["xolotl"].fail = True
    m.active = "llama"
    m.runners["llama"].start("/models/a.gguf")
    ok, err = m.ensure_server("xolotl")
    assert ok is False
    assert m.active == "llama"                                 # rolled back
    assert "xolotl" in err
    # llama was restored with the model it was serving.
    assert m.runners["llama"].is_alive() is True
    assert m.runners["llama"].current_target() == "/models/a.gguf"


def test_route_target_prefers_the_exact_model_id(monkeypatch):
    """strata's id is a prefix of rustingstrata's - the exact match must win, whatever
    the registry order, so a request naming one engine reaches that engine."""
    runners = {
        "llama": _FakeRunner("llama", fixed=False),
        "strata": _FakeRunner("strata", fixed=True, model_id="qwen3.8-flash-next"),
        "rustingstrata": _FakeRunner("rustingstrata", fixed=True, model_id="qwen3.8-flash-next-rs"),
    }
    monkeypatch.setattr(lp, "RUNNERS", runners)
    monkeypatch.setattr(lp, "resolve_model_path", lambda name: None)
    assert lp._route_target("qwen3.8-flash-next-rs") == "rustingstrata"
    assert lp._route_target("qwen3.8-flash-next") == "strata"
    # No exact match: the fragment rule still routes (Strata serves "...-xq" variants).
    assert lp._route_target("Qwen3.8-Flash-Next-xq") == "strata"
    assert lp._route_target("something-else.gguf") is None


def _shared_name_runners(monkeypatch):
    """strata and rustingstrata serve the same model; rustingstrata also claims strata's
    name through model_aliases."""
    runners = {
        "llama": _FakeRunner("llama", fixed=False),
        "strata": _FakeRunner("strata", fixed=True, model_id="qwen3.8-flash-next"),
        "rustingstrata": _FakeRunner("rustingstrata", fixed=True, model_id="qwen3.8-flash-next-rs",
                                     model_aliases=["qwen3.8-flash-next"]),
    }
    monkeypatch.setattr(lp, "RUNNERS", runners)
    monkeypatch.setattr(lp, "resolve_model_path", lambda name: None)
    return runners


def test_shared_name_is_served_by_the_active_engine(monkeypatch):
    """A name claimed by two enabled engines does not switch: whichever engine is active
    keeps serving it, so clients configured for the shared model name work on both."""
    _shared_name_runners(monkeypatch)
    monkeypatch.setattr(lp.BACKENDS, "active", "rustingstrata")
    assert lp._route_target("qwen3.8-flash-next") == "rustingstrata"
    monkeypatch.setattr(lp.BACKENDS, "active", "strata")
    assert lp._route_target("qwen3.8-flash-next") == "strata"
    monkeypatch.setattr(lp.BACKENDS, "active", "llama")
    # Nobody serves it yet: the first exact claimer (strata, registry order) starts.
    assert lp._route_target("qwen3.8-flash-next") == "strata"


def test_shared_name_still_switches_to_the_named_engine(monkeypatch):
    """An exact id that only one engine claims wins over the active one - the shared alias
    never locks the other engine out of being selected or switched to."""
    _shared_name_runners(monkeypatch)
    monkeypatch.setattr(lp.BACKENDS, "active", "strata")
    assert lp._route_target("qwen3.8-flash-next-rs") == "rustingstrata"
    monkeypatch.setattr(lp.BACKENDS, "active", "rustingstrata")
    assert lp._route_target("qwen3.8-flash-next-rs") == "rustingstrata"
    # A fragment only strata's id matches switches back to strata.
    assert lp._route_target("qwen3.8-flash-next-iq3_xxs") == "strata"


class _FakeStdin:
    def __init__(self, line):
        self.line = line

    def isatty(self):
        return True

    def readline(self):
        return self.line


def _pick_setup(monkeypatch, answer, select_ready, cfg=None):
    runners = {"llama": None, "strata": None, "rustingstrata": None}
    monkeypatch.setattr(lp, "RUNNERS", runners)
    monkeypatch.setattr(lp, "CFG", cfg if cfg is not None else {"defaults": {}})
    monkeypatch.setattr(lp.sys, "stdin", _FakeStdin(answer))
    monkeypatch.setattr(lp.select, "select",
                        lambda r, w, t, timeout: (r if select_ready else [], [], []))


def test_pick_backend_timeout_starts_the_default(monkeypatch):
    # No answer within the timeout -> strata (it is enabled and nothing else is named).
    _pick_setup(monkeypatch, answer="", select_ready=False)
    assert lp._pick_backend() == "strata"


def test_pick_backend_answer_shortcut(monkeypatch):
    _pick_setup(monkeypatch, answer="r\n", select_ready=True)
    assert lp._pick_backend() == "rustingstrata"
    _pick_setup(monkeypatch, answer="llama\n", select_ready=True)
    assert lp._pick_backend() == "llama"


def test_pick_backend_answer_number(monkeypatch):
    # Numbers are 1-based positions in the prompt: 1=llama, 2=strata, 3=rustingstrata.
    _pick_setup(monkeypatch, answer="3\n", select_ready=True)
    assert lp._pick_backend() == "rustingstrata"
    _pick_setup(monkeypatch, answer="1\n", select_ready=True)
    assert lp._pick_backend() == "llama"
    # Out of range falls back to the default.
    _pick_setup(monkeypatch, answer="9\n", select_ready=True, cfg={"backend": "strata"})
    assert lp._pick_backend() == "strata"


def test_pick_backend_unknown_or_empty_answer_uses_config_default(monkeypatch):
    cfg = {"backend": "strata", "defaults": {}}
    _pick_setup(monkeypatch, answer="zz\n", select_ready=True, cfg=cfg)
    assert lp._pick_backend() == "strata"
    _pick_setup(monkeypatch, answer="\n", select_ready=True, cfg=cfg)
    assert lp._pick_backend() == "strata"


def test_pick_backend_no_tty_skips_the_question(monkeypatch):
    class _NoTTY:
        def isatty(self):
            return False

        def readline(self):
            raise AssertionError("must not be read")

    monkeypatch.setattr(lp, "RUNNERS", {"llama": None, "strata": None})
    monkeypatch.setattr(lp, "CFG", {"defaults": {}})
    monkeypatch.setattr(lp.sys, "stdin", _NoTTY())
    assert lp._pick_backend() == "strata"
