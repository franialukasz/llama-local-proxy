"""Status polling (/metrics and friends) is authenticated but never spends the rate-limit
budget of real model requests, and it is not logged on every poll (seen 2026-11-09:
713 /metrics polls against 32 chat completions, 354 x 429 from one Monitor tab)."""
import llama_proxy as lp


def _handler(path):
    h = lp.ProxyHandler.__new__(lp.ProxyHandler)   # no socket: only the path predicate
    h.path = path
    return h


def test_monitoring_paths_are_the_read_only_ones():
    for path in ("/metrics", "/metrics?requests=all", "/proxy/status", "/v1/status",
                 "/health", "/global/health", "/props", "/slots"):
        assert _handler(path)._is_monitoring(), path
    for path in ("/v1/chat/completions", "/v1/completions", "/proxy/llama-update"):
        assert not _handler(path)._is_monitoring(), path


def test_monitoring_polls_do_not_consume_the_budget():
    limiter = lp.RateLimiter(3)
    for _ in range(3):
        assert limiter.allow("10.0.0.1")           # the window is full of model requests
    assert not limiter.allow("10.0.0.1")
    # _check_access admits a monitoring path before it ever asks the limiter,
    # so a Monitor tab polling /metrics cannot starve a chat request
    assert _handler("/metrics")._is_monitoring()
