#!/usr/bin/env python3
"""RustingStrata speed bench - the same protocol as bench_strata.py, so bench_compare.py
can compare a rustingstrata label against a strata label directly.

Usage: bench_rustingstrata.py <label> <iteration> [out-dir]
Writes one CSV per iteration: <out-dir>/run-<label>-<iteration>.csv (same columns as
bench_strata.py; the Strata-only /metrics columns stay empty - RustingStrata has no
/metrics, its per-request speeds come from the timings block of the reply).

Talks to the RustingStrata serve directly (default http://127.0.0.1:8081, override with
BENCH_BASE). Start it through the proxy first (a request with model "qwen3.8-flash-next-rs"
switches the backend) - the two engines cannot hold the model in RAM at the same time.
"""
import csv
import datetime
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("BENCH_BASE", "http://127.0.0.1:8081")
MODEL = os.environ.get("BENCH_MODEL", "qwen3.8-flash-next-rs")

# Same corpus as bench_strata.py: natural prose keeps the MoE routing realistic.
CORPUS_FILE = "/home/lukasz/Strata/docs/DETAILS.md"


def post(path, payload, timeout=600):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}
    )
    last = None
    for _ in range(8):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (409, 503):  # busy / model switching
                ra = int(e.headers.get("Retry-After") or 5)
                time.sleep(min(ra, 15))
                continue
            raise
        except Exception as e:
            last = e
            time.sleep(3)
    raise RuntimeError(f"post {path} failed: {last}")


def count_tokens(text):
    """RustingStrata's POST /v1/messages/count_tokens; falls back to /tokenize."""
    try:
        r = post(
            "/v1/messages/count_tokens",
            {"messages": [{"role": "user", "content": text}], "max_tokens": 1},
            timeout=120,
        )
        return int(r["input_tokens"])
    except Exception:
        r = post("/tokenize", {"content": text, "add_special": False}, timeout=120)
        return len(r["tokens"])


def load_corpus():
    with open(CORPUS_FILE, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def make_prompt(target, corpus):
    """Natural corpus slice + unique random header, calibrated to the target rendered
    token count (±0.5%) - identical method to bench_strata.py."""
    rng = random.SystemRandom()
    header = "Unique benchmark seed %012d-%012d. " % (rng.randrange(10**12), rng.randrange(10**12))
    for _attempt in range(4):
        start = rng.randrange(max(1, len(corpus) // 2))
        lo, hi = 100, min(len(corpus) - start, target * 6)
        best = None
        for _ in range(10):
            n_chars = (lo + hi) // 2
            text = header + corpus[start:start + n_chars]
            got = count_tokens(text)
            if best is None or abs(got - target) < abs(best[1] - target):
                best = (text, got)
            if abs(got - target) <= max(4, target * 0.005):
                return best
            if got > target:
                hi = n_chars - 1
            else:
                lo = n_chars + 1
        if best and abs(best[1] - target) <= max(16, target * 0.02):
            return best
    return best


def run_one(label, iteration, kind, target_tokens, max_tokens, out_rows, corpus):
    prompt, ptok = make_prompt(target_tokens, corpus)
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    t0 = time.time()
    resp = post("/v1/chat/completions", payload, timeout=900)
    wall = time.time() - t0
    t = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    out_rows.append({
        "iteration": iteration,
        "kind": kind,
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_tokens": usage.get("prompt_tokens", ptok),
        "reused": usage.get("prompt_tokens_details", {}).get("cached_tokens"),
        "prompt_read": None,
        "prompt_ms": t.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "generated": usage.get("completion_tokens"),
        "decode_ms": t.get("predicted_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n"),
        "draft_n_accepted": t.get("draft_n_accepted"),
        "cache_n": t.get("cache_n"),
        "hit_rate": None,
        "pcie_share": None,
        "file_blobs": None,
        "file_mb": None,
        "finish": None,
        "wall_s": round(wall, 2),
    })


def main():
    label = sys.argv[1]
    iteration = int(sys.argv[2])
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "/home/lukasz/logs"

    corpus = load_corpus()
    # warmup: the first request after idle pays a fixed penalty; it is not measured
    post("/v1/chat/completions", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with the single word: warm."}],
        "temperature": 0, "max_tokens": 4, "stream": False,
    }, timeout=300)

    rows = []
    run_one(label, iteration, "prefill4k", 4096, 1, rows, corpus)
    run_one(label, iteration, "prefill16k", 16384, 1, rows, corpus)
    run_one(label, iteration, "decode512", 200, 512, rows, corpus)

    path = f"{out_dir}/run-{label}-{iteration}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            f"{r['kind']}: prompt={r['prompt_tokens']} reused={r['reused']} "
            f"pp/s={r['prompt_per_second']} gen={r['generated']} dec/s={r['predicted_per_second']} "
            f"wall={r['wall_s']}s"
        )
    print("saved:", path)


if __name__ == "__main__":
    main()
