#!/usr/bin/env python3
"""Strata speed bench (protocol 2026-11-01): prefill 4096 + prefill 16384 + decode 512,
temperature 0, cold unique prompts. Talks to the Strata serve directly (no proxy, no API key).

Usage: bench_strata.py <label> <iteration> [out-dir]
Writes one CSV per iteration: <out-dir>/run-<label>-<iteration>.csv
Every measurement row carries both the serve-side timings (llama.cpp names) and the
engine-side /metrics entry of the same request (prompt_ms, decode_ms, reused, hit_rate, pcie_share).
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

BASE = "http://127.0.0.1:8080"
# STRATA_MODEL=... overrides the served model name (e.g. qwen4-35b-a3b-balanced for the Qwen4 tests).
MODEL = os.environ.get("STRATA_MODEL", "qwen3.8-flash-next-iq3_xxs")

# Natural prose corpus: slices of the Strata docs. Random word soup routes the MoE experts
# unlike real text (hit_rate 0.84 vs 0.94+, draft acceptance 0.69 vs 0.90+) and lands below
# the protocol's alarm lines even with an unchanged engine - so prompts are natural slices
# with a unique random header (cold prefix cache, natural expert routing).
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
            if e.code in (409, 503):  # ModelBusy / GpuBusy / EngineStarting
                ra = int(e.headers.get("Retry-After") or 5)
                time.sleep(min(ra, 15))
                continue
            raise
        except Exception as e:
            last = e
            time.sleep(3)
    raise RuntimeError(f"post {path} failed: {last}")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


def count_tokens(text):
    r = post(
        "/v1/messages/count_tokens",
        {"messages": [{"role": "user", "content": text}], "max_tokens": 1},
        timeout=120,
    )
    return int(r["input_tokens"])


def load_corpus():
    with open(CORPUS_FILE, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def make_prompt(target, corpus):
    """Natural corpus slice + unique random header, calibrated to the target rendered
    token count (±0.5%). The header makes the prefix cache cold; the slice keeps routing
    natural. The slice start is picked once and its length is binary-searched, so density
    swings inside the corpus (tables, code) cannot make the calibration oscillate."""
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


def engine_last_request():
    m = get("/metrics")
    reqs = m.get("requests") or []
    return reqs[0] if reqs else {}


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
    eng = engine_last_request()
    out_rows.append({
        "iteration": iteration,
        "kind": kind,
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_tokens": eng.get("prompt_tokens", ptok),
        "reused": eng.get("reused"),
        "prompt_read": eng.get("prompt_read"),
        "prompt_ms": eng.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "generated": eng.get("output_tokens"),
        "decode_ms": eng.get("decode_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n", eng.get("drafts_offered")),
        "draft_n_accepted": t.get("draft_n_accepted", eng.get("drafts_accepted")),
        "cache_n": t.get("cache_n"),
        "hit_rate": eng.get("hit_rate"),
        "pcie_share": eng.get("pcie_share"),
        "file_blobs": eng.get("file_blobs"),
        "file_mb": eng.get("file_mb"),
        "finish": eng.get("finish"),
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
            f"{r['kind']}: prompt={r['prompt_tokens']} reused={r['reused']} read={r['prompt_read']} "
            f"pp/s={r['prompt_per_second']} gen={r['generated']} dec/s={r['predicted_per_second']} "
            f"drafts={r['draft_n']}/{r['draft_n_accepted']} hit={r['hit_rate']} pcie={r['pcie_share']} wall={r['wall_s']}s"
        )
    print("saved:", path)


if __name__ == "__main__":
    main()
