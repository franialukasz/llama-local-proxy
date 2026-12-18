"""Tests for the two new engine runners (Xolotl, RustingStrata): the dependency-injection
registry, the interface contract, model routing, and how each builds its serve command.

No network and no engine process are touched: construction must be side-effect free, and
the update state starts idle without querying GitHub."""

import logging

from runners import build_runners
from runners.base import EngineRunner

logger = logging.getLogger("test_new_runners")


def _cfg(xolotl=True, rustingstrata=True):
    return {
        "paths": {"model_dir": "/nonexistent", "llama_home": "bin/llama.cpp"},
        "ports": {"proxy": 9999, "server": 9998, "mcp": 9997},
        "defaults": {"model": "x.gguf", "context": 4096},
        "xolotl": {
            "enabled": xolotl, "path": "/nonexistent-xolotl",
            "model_id": "qwen3.8-flash-next", "port": 8099,
            "model": "/models/shard1.gguf", "pack": "/packs/qfn45",
            "serve_cmd": ["./scripts/xol-qfn.sh", "--serve-only",
                          "--model", "{model}", "--pack", "{pack}", "--port", "{port}"],
            "engine_args": ["--mtp"],
        },
        "rustingstrata": {
            "enabled": rustingstrata, "path": "/nonexistent-rs",
            "model_id": "qwen4-35b-a3b", "port": 8081,
            "model": "/models/qwen4.gguf", "gpu": True,
            "extra_args": ["--ctx", "196608", "--k", "q8", "--v", "q4"],
            "env": {"STRATA_NVRTC": "/cuda/libnvrtc.so", "STRATA_KV_GROW_MOE": "1"},
        },
    }


def test_registry_adds_new_runners_only_when_enabled():
    assert set(build_runners(_cfg(True, True), ".", logger, "logs")) == {"llama", "xolotl", "rustingstrata"}
    assert set(build_runners(_cfg(True, False), ".", logger, "logs")) == {"llama", "xolotl"}
    assert set(build_runners(_cfg(False, True), ".", logger, "logs")) == {"llama", "rustingstrata"}
    assert set(build_runners(_cfg(False, False), ".", logger, "logs")) == {"llama"}


def test_new_runners_implement_the_interface_and_are_fixed_model():
    runners = build_runners(_cfg(True, True), ".", logger, "logs")
    for name in ("xolotl", "rustingstrata"):
        runner = runners[name]
        assert isinstance(runner, EngineRunner)
        assert runner.fixed_model is True
        for method in ("port", "start", "stop", "is_alive", "current_target",
                       "handles_model", "status", "check_update", "start_update",
                       "update_state", "startup_check"):
            assert callable(getattr(runner, method))
        # Construction must not report a live engine.
        assert runner.is_alive() is False


def test_new_runners_route_only_their_own_model_id():
    runners = build_runners(_cfg(True, True), ".", logger, "logs")
    x = runners["xolotl"]
    assert x.handles_model("qwen3.8-flash-next") is True
    assert x.handles_model("Qwen3.8-Flash-Next-xq") is True          # id is a fragment
    assert x.handles_model("Qwen4-35B-A3B.gguf") is False
    assert x.handles_model(None) is False
    rs = runners["rustingstrata"]
    assert rs.handles_model("qwen4-35b-a3b") is True
    assert rs.handles_model("qwen3.8-flash-next") is False


def test_xolotl_substitutes_placeholders_in_serve_cmd():
    x = build_runners(_cfg(True, False), ".", logger, "logs")["xolotl"]
    cmd = x.build_cmd()
    assert cmd[0] == "./scripts/xol-qfn.sh"
    assert "/models/shard1.gguf" in cmd          # {model}
    assert "/packs/qfn45" in cmd                 # {pack}
    assert "8099" in cmd                         # {port}
    assert cmd[-1] == "--mtp"                    # engine_args appended
    assert not any("{" in a for a in cmd)        # nothing left unsubstituted


def test_xolotl_update_state_starts_idle():
    x = build_runners(_cfg(True, False), ".", logger, "logs")["xolotl"]
    state = x.update_state()
    assert state["supported"] is True and state["status"] == "idle"


def test_rustingstrata_build_cmd():
    rs = build_runners(_cfg(False, True), ".", logger, "logs")["rustingstrata"]
    cmd = rs.build_cmd()
    assert cmd[1] == "serve"
    assert "--model" in cmd and "/models/qwen4.gguf" in cmd
    assert "--gpu" in cmd
    assert "127.0.0.1:8081" in cmd              # --addr host:port
    # extra_args are appended verbatim (ctx / kv parity with the Strata config)
    assert cmd[cmd.index("--ctx") + 1] == "196608"
    assert cmd[cmd.index("--k") + 1] == "q8" and cmd[cmd.index("--v") + 1] == "q4"


def test_rustingstrata_env_from_config():
    rs = build_runners(_cfg(False, True), ".", logger, "logs")["rustingstrata"]
    assert rs.env_extra == {"STRATA_NVRTC": "/cuda/libnvrtc.so", "STRATA_KV_GROW_MOE": "1"}


def test_rustingstrata_model_aliases():
    cfg = _cfg(False, True)
    cfg["rustingstrata"]["model_aliases"] = ["qwen3.8-flash-next"]
    rs = build_runners(cfg, ".", logger, "logs")["rustingstrata"]
    assert rs.model_aliases == ("qwen3.8-flash-next",)
    # The alias is served exactly; the model_id also as a fragment.
    assert rs.handles_model("qwen3.8-flash-next") is True
    assert rs.handles_model("qwen4-35b-a3b") is True
    assert rs.handles_model("qwen4-35b-a3b-quant") is True
    # An alias is not a fragment rule: "...-iq3_xxs" stays Strata's name.
    assert rs.handles_model("qwen3.8-flash-next-iq3_xxs") is False
