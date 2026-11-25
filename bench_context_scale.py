#!/usr/bin/env python3
"""Context-scaling probe (2026-11-01): does a long cold prompt evict resident experts?

For each prompt size S in (32K, 64K, 96K, 128K), twice:
  1) cold prefill of ~S tokens (max_tokens 1)  -> hit_rate_S, prompt tok/s, KV growth in the log
  2) immediately a short decode512             -> decode tok/s with the expert cache as left by S
Compare the decode column against the warm baseline (163.9 tok/s, vram1216 runs).
Talks to the Strata serve directly (:8080), temperature 0. One CSV, one row per step.
"""
import csv
import datetime
import glob
import json
import random
import re
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8080"
MODEL = "qwen3.8-flash-next-iq3_xxs"
LOG = "/home/lukasz/Strata/strata-iq3_xxs.log"
SIZES = [32768, 65536, 98304, 131072]
ITERS = 2


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    for _ in range(8):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            time.sleep(3)
    raise RuntimeError(f"post {path} failed")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read().decode())


def corpus():
    parts = []
    for f in sorted(glob.glob("/home/lukasz/Strata/docs/*.md")):
        parts.append(open(f, encoding="utf-8", errors="replace").read())
    return "\n\n".join(parts)


def count_tokens(text):
    r = post("/v1/messages/count_tokens",
             {"messages": [{"role": "user", "content": text}], "max_tokens": 1}, timeout=180)
    return int(r["input_tokens"])


def make_prompt(target, text, rng):
    """Density-estimate calibration (±3%): count a 8k-char probe at the chosen start,
    extrapolate the length, verify once on the full candidate. Cheap for 128K prompts."""
    window = text[: max(1, len(text) - 1)]
    start = rng.randrange(max(1, len(window) - target * 6))
    probe = window[start:start + 8000]
    d = count_tokens(probe) / len(probe)
    n = int(target / d)
    cand = window[start:start + n]
    got = count_tokens(cand)
    if abs(got - target) > target * 0.03:
        n = int(n * target / got)
        cand = window[start:start + n]
        got = count_tokens(cand)
    header = "Unique scaling probe seed %012d-%012d. " % (rng.randrange(10**12), rng.randrange(10**12))
    return header + cand, got


def log_tail_grown():
    with open(LOG, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()[-40:]
    grown = [l.strip() for l in lines if "grown to" in l or "K/V" in l]
    return grown[-3:]


def engine_last():
    reqs = get("/metrics").get("requests") or []
    return reqs[0] if reqs else {}


def run_step(rows, iteration, size, prompt, ptok, max_tokens, kind):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": max_tokens, "stream": False,
    }
    t0 = time.time()
    resp = post("/v1/chat/completions", payload)
    wall = time.time() - t0
    t = resp.get("timings") or {}
    eng = engine_last()
    rows.append({
        "iteration": iteration, "size": size, "kind": kind,
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "prompt_tokens": eng.get("prompt_tokens", ptok),
        "reused": eng.get("reused"), "prompt_read": eng.get("prompt_read"),
        "prompt_ms": eng.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "generated": eng.get("output_tokens"),
        "decode_ms": eng.get("decode_ms"),
        "predicted_per_second": t.get("predicted_per_second"),
        "draft_n": t.get("draft_n", eng.get("drafts_offered")),
        "draft_n_accepted": t.get("draft_n_accepted", eng.get("drafts_accepted")),
        "hit_rate": eng.get("hit_rate"), "pcie_share": eng.get("pcie_share"),
        "wall_s": round(wall, 2),
        "log_kv": " | ".join(log_tail_grown()),
    })


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/home/lukasz/logs/bench-context-scale-2026-11-01.csv"
    text = corpus()
    rng = random.SystemRandom()
    post("/v1/chat/completions", {"model": MODEL,
         "messages": [{"role": "user", "content": "Reply with the single word: warm."}],
         "temperature": 0, "max_tokens": 4, "stream": False}, timeout=300)
    rows = []
    for it in range(1, ITERS + 1):
        for size in SIZES:
            prompt, ptok = make_prompt(size, text, rng)
            run_step(rows, it, size, prompt, ptok, 1, "prefill")
            print(f"iter{it} prefill {size}: ptok={ptok} pp/s={rows[-1]['prompt_per_second']} "
                  f"hit={rows[-1]['hit_rate']} pcie={rows[-1]['pcie_share']} wall={rows[-1]['wall_s']}s")
            short, stok = make_prompt(200, text, rng)
            run_step(rows, it, size, short, stok, 512, "decode512")
            print(f"iter{it} decode512 after {size}: dec/s={rows[-1]['predicted_per_second']} "
                  f"hit={rows[-1]['hit_rate']} drafts={rows[-1]['draft_n_accepted']}/{rows[-1]['draft_n']} "
                  f"wall={rows[-1]['wall_s']}s")
            sys.stdout.flush()
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved:", out)


if __name__ == "__main__":
    main()
