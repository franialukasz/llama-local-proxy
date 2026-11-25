"""Tests for the engine runner layer: the interface contract, the dependency-injection
registry, version comparison, and the Strata updater's state machine.

No network and no engine process are touched: construction must be side-effect free,
and the Strata update state starts idle without querying GitHub."""

import json
import logging

from runners import build_runners, is_newer, version_key
from runners.base import EngineRunner

logger = logging.getLogger("test_runners")


def _cfg(strata_enabled=True, update_prompt=None):
    strata = {"enabled": strata_enabled, "path": "/nonexistent-strata", "model": "IQ3_XXS",
              "model_id": "qwen3.8-flash-next", "port": 8080, "parallel": 2}
    if update_prompt is not None:
        strata["update_prompt"] = update_prompt
    return {
        "paths": {"model_dir": "/nonexistent", "llama_home": "bin/llama.cpp"},
        "ports": {"proxy": 9999, "server": 9998, "mcp": 9997},
        "defaults": {"model": "x.gguf", "context": 4096},
        "server": {"host": "127.0.0.1", "batch_size": 1024, "ubatch_size": 1024,
                   "cache_reuse": 256, "cache_type_v": "q8_0", "cache_type_k": "q8_0",
                   "flash_attention": 1, "n_gpu_layers": "all", "no_warmup": True,
                   "n_parallel": 1, "jinja": True},
        "sampling": {"temp": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05,
                     "repeat_penalty": 1.0, "presence_penalty": 0.0},
        "speculation": {"ngram_mod_n_match": 8, "ngram_mod_n_min": 8, "ngram_mod_n_max": 16,
                        "ngram_map_k4v_size_n": 6, "ngram_map_k4v_size_m": 12,
                        "ngram_map_k4v_min_hits": 2, "mtp_draft_n_max": 5, "mtp_draft_p_min": 0.05},
        "logs": {"proxy_file": "logs/proxy_debug.log", "server_stderr_file": "logs/llama_server_stderr.log"},
        "strata": strata,
    }


def test_registry_always_has_llama_and_strata_only_when_enabled():
    runners = build_runners(_cfg(True), ".", logger, "logs")
    assert set(runners) == {"llama", "strata"}
    runners = build_runners(_cfg(False), ".", logger, "logs")
    assert set(runners) == {"llama"}


def test_every_runner_implements_the_interface():
    for runner in build_runners(_cfg(True), ".", logger, "logs").values():
        assert isinstance(runner, EngineRunner)
        for method in ("port", "start", "stop", "is_alive", "current_target",
                       "handles_model", "status", "check_update", "start_update",
                       "update_state", "startup_check"):
            assert callable(getattr(runner, method))
        # Construction must not report a live engine.
        assert runner.is_alive() is False


def test_strata_routes_only_its_own_model_id():
    strata = build_runners(_cfg(True), ".", logger, "logs")["strata"]
    assert strata.handles_model("qwen3.8-flash-next") is True
    assert strata.handles_model("Qwen3.8-Flash-Next") is True          # case-insensitive
    assert strata.handles_model("qwen3.8-flash-next-iq3_xxs") is True  # id is a fragment
    assert strata.handles_model("Qwen3.8-27B.gguf") is False
    assert strata.handles_model(None) is False


def test_strata_update_state_starts_idle_and_honours_update_prompt():
    strata = build_runners(_cfg(True), ".", logger, "logs")["strata"]
    state = strata.update_state()
    # Before any update the state machine is idle (not a rebuild).
    assert state["supported"] is True and state["status"] == "idle"
    # update_prompt defaults to on, and can be turned off via config.
    assert strata.updater.update_prompt is True
    off = build_runners(_cfg(True, update_prompt=False), ".", logger, "logs")["strata"]
    assert off.updater.update_prompt is False


def test_llama_reports_an_updater_and_strata_context_in_status():
    runners = build_runners(_cfg(True), ".", logger, "logs")
    assert runners["llama"].status()["backend"] == "llama"
    s = runners["strata"].status()
    assert s["backend"] == "strata" and s["current_model"] is None  # not started
    assert s["strata_context"] == {} or "max_context" in s["strata_context"]


def test_version_key_orders_dotted_versions_numerically():
    assert version_key("v0.2.20") == (0, 2, 20)
    assert version_key("no numbers") == ()
    # A string compare would get these wrong; the numeric key does not.
    assert is_newer("0.2.20", "0.2.9") is True
    assert is_newer("0.2.9", "0.2.20") is False
    assert is_newer("0.2.4.1", "0.2.4") is True
    assert is_newer("0.1.45", "0.1.45") is False      # equal is not newer
    assert is_newer(None, "0.1.45") is False          # unknown candidate is never newer


def test_min_engine_parsed_from_setup_py(tmp_path):
    import runners.strata as st
    (tmp_path / "terminal").mkdir()
    (tmp_path / "terminal" / "setup.py").write_text("MIN_ENGINE = (0, 1, 46)   # comment\n")
    u = build_runners(_cfg(True), ".", logger, "logs")["strata"].updater
    u.app_dir = st._app_dir(str(tmp_path))
    assert u.min_engine() == "0.1.46"
    # No MIN_ENGINE constant -> None (the engine check is then skipped).
    (tmp_path / "terminal" / "setup.py").write_text("no constant here\n")
    assert u.min_engine() is None


def test_check_update_separates_repo_tag_from_engine_version(tmp_path):
    import runners.strata as st
    # A v0.2.16+ layout: terminal/setup.py (MIN_ENGINE) + terminal/engine/BUILD.json (engine 0.1.45).
    (tmp_path / "terminal" / "engine").mkdir(parents=True)
    (tmp_path / "terminal" / "setup.py").write_text("MIN_ENGINE = (0, 1, 46)\n")
    (tmp_path / "terminal" / "engine" / "BUILD.json").write_text('{"version": "0.1.45"}')
    u = build_runners(_cfg(True), ".", logger, "logs")["strata"].updater
    u.path = str(tmp_path)
    u.app_dir = st._app_dir(str(tmp_path))
    assert u.installed_version()[0] == "0.1.45"
    # Seed the newest release and pretend the clone is already at that tag: no network.
    u._latest_cache["data"] = {"tag": "v0.2.21.1", "name": None, "published": None, "url": None}
    u.installed_release = lambda: "v0.2.21.1"
    info = u.check_update()
    # The repo is at the newest release, but the built engine (0.1.45) is behind MIN_ENGINE (0.1.46).
    assert info["repo_up_to_date"] is True
    assert info["engine_up_to_date"] is False
    assert info["up_to_date"] is False


def test_sync_config_writes_user_args(tmp_path):
    """config.json's "user_args" reach the engine config: they are the only flags that survive
    the Strata server's own normalization of the drafter (strata_control/user_args.py)."""
    cfg_file = tmp_path / "strata-iq3_xxs.json"
    cfg_file.write_text(json.dumps({"args": ["--spec", "4"], "port": 8080}))
    c = _cfg(True)
    c["strata"].update({"config": str(cfg_file), "engine_args": ["--spec", "6"],
                        "user_args": ["--draft-conf", "0.65"]})
    build_runners(c, ".", logger, "logs")["strata"].sync_config()
    written = json.loads(cfg_file.read_text())
    assert written["args"] == ["--spec", "6"]
    assert written["user_args"] == ["--draft-conf", "0.65"]
    # No user_args in config.json: the key is removed, so an old one cannot override the engine.
    c["strata"]["user_args"] = []
    build_runners(c, ".", logger, "logs")["strata"].sync_config()
    assert "user_args" not in json.loads(cfg_file.read_text())
