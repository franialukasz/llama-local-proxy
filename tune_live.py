#!/usr/bin/env python3
"""Per-request engine tuning sweep on the live Strata serve (no restart, no config change).

Strata accepts, in the request body's `strata_tune`, the four engine settings tools/calibrate.py
measures through one running engine (serve/server.py `sampling_keys`): pcie_frac, spec_min_p,
prefill_pipe, aux_cpus.  They are the only engine settings that can be tested - and kept - without
restarting the engine, which matters here: the engine is what this measurement runs on.

Method (tools/calibrate.py's, kept on purpose):
* every arm is measured `rounds` times, one round visiting all arms, alternating order, so the
  slow drift of one engine start (the expert tier warming, the OS) lands on every arm equally;
* the decision is the median over the rounds, and the winner must beat the arm the engine runs
  with today in every paired confirmation round and by more than MIN_GAIN in the median;
* numbers come from the engine's own clock (the `timings` block and the `/metrics` entry of the
  same request), never from a stopwatch here;
* prompts are natural corpus slices with a unique random header: cold prefix cache, natural
  expert routing (word soup routes the MoE differently and reads faster than real text);
* `strata_checkpoint: false`: a probe saves no checkpoint, so it cannot evict a parked
  conversation out of the user's RAM cache.

Usage: tune_live.py [stage ...]     stages: spec_min_p pcie_frac aux_cpus prefill_pipe
       (no stage given: all four, in that order)
       tune_live.py ab <label>       measure the running engine start as one number per metric
       tune_live.py ab_compare A B   compare two of those (a lever that needs a restart)
Writes bench_results/tune_live_<utc>.json and prints the table plus the config.json snippet
that the winner needs (a `serve.sampling.strata_tune` block: applied to every request, no restart).
"""
import datetime
import json
import statistics
import sys
import time
import urllib.error

from bench_strata import MODEL, engine_last_request, get, load_corpus, make_prompt, post

BASE_ARMS = {"as running": None}          # what the engine does today: no per-request override
MIN_GAIN = 0.03                          # an arm must beat the current arm by this much (calibrate.py)
ROUNDS = 3
DECODE_PROMPTS = (200, 200, 200)         # three short natural prompts
DECODE_TOKENS = 256
TIER_TOKENS = 512                        # the long answer: what the VRAM expert tier is for
TIER_ROUNDS = 3                          # (calibrate.py measures its --adapt-* step at 512 too)
PREFILL_SIZES = (2048, 8192, 16384)     # 16384 is the size the real agent prompts scale through
PREFILL_PIPES = (1, 1024, 3072, 6144)
IDLE_WAIT_S = 150                        # give up waiting for a free engine after this

ARMS = {
    "spec_min_p": {**BASE_ARMS, **{f"{v:g}": {"spec_min_p": v}
                                   for v in (0.3, 0.5, 0.7, 0.85)}},
    "pcie_frac": {**BASE_ARMS, **{f"{v:g}": {"pcie_frac": v}
                                  for v in (0.2, 0.45, 0.7, 0.95)}},
    "aux_cpus": {**BASE_ARMS, **{str(v): {"aux_cpus": v} for v in (1, 0)}},
}


def send(prompt_tokens, corpus, tune, max_new, one_shot=True):
    """One measured generation; returns the reply timings plus the engine's own /metrics entry."""
    text, ptok = make_prompt(prompt_tokens, corpus)   # ptok is counted, so it is not prompt_tokens
    payload = {"model": MODEL, "messages": [{"role": "user", "content": text}],
               "temperature": 0, "max_tokens": max_new, "stream": False}
    if one_shot:
        payload["strata_checkpoint"] = False
    if tune:
        payload["strata_tune"] = dict(tune)
    t0 = time.time()
    resp = post("/v1/chat/completions", payload, timeout=900)
    wall = time.time() - t0
    t, eng = resp.get("timings") or {}, engine_last_request()
    return {
        "requested": ptok,                                # the size this sample belongs to
        "prompt_tokens": eng.get("prompt_tokens", ptok),
        "prompt_read": eng.get("prompt_read"),
        "prompt_ms": eng.get("prompt_ms"),
        "prompt_per_second": t.get("prompt_per_second"),
        "generated": eng.get("output_tokens"),
        "decode_ms": eng.get("decode_ms"),
        "decode_tok_s": eng.get("decode_tok_s"),
        "drafts_offered": t.get("draft_n", eng.get("drafts_offered")),
        "drafts_accepted": t.get("draft_n_accepted", eng.get("drafts_accepted")),
        "hit_rate": eng.get("hit_rate"),
        "pcie_share": eng.get("pcie_share"),
        "file_mb": eng.get("file_mb"),
        "contended": eng.get("contended"),
        "wall_s": round(wall, 2),
    }


def engine_state():
    live = (get("/metrics") or {}).get("live") or {}
    return live.get("state") or "idle", int(live.get("queued") or 0)


def wait_idle(limit=IDLE_WAIT_S):
    """Start a measurement only on an idle engine: another client's request in flight is noise,
    not a result.  Returns False when the engine stayed busy (the sample is then flagged)."""
    t0 = time.time()
    while time.time() - t0 < limit:
        state, queued = engine_state()
        if state == "idle" and queued == 0:
            return True
        time.sleep(0.6)
    return False


class Sample:
    """One measured request: the rate the stage ranks on, plus the engine's own diagnostics."""

    def __init__(self, row, rate, contended):
        self.rate = rate
        self.contended = contended
        self.row = row


def measure_decode(tune, corpus, tokens=DECODE_TOKENS, prompts=DECODE_PROMPTS):
    """Median decode tok/s over the short prompt set (calibrate.py's Session.rate shape).

    `tokens` is how long the answers are, and it is not a detail: the VRAM expert tier follows a
    conversation over several verify windows, so a 256-token answer ends before the tier it warmed
    pays for itself, while a 512-token answer spends most of its time on that tier.  calibrate.py
    measures the tier's own step at 512 for the same reason, and the published numbers for
    `--adapt-swaps` differ by an order of magnitude between 128-token and 512-token answers."""
    rates, rows = [], []
    for n in prompts:
        wait = wait_idle()
        r = send(n, corpus, tune, tokens)
        gen, ms = r["generated"], r["decode_ms"]
        if gen and ms and gen > 8:
            rates.append(gen / (ms / 1000.0))
        rows.append(r)
        if not wait:
            rows[-1]["contended"] = True
    if not rates:
        return None, rows
    return statistics.median(rates), rows


def measure_prefill(tune, corpus, sizes=PREFILL_SIZES):
    """Prompt read tok/s over fresh prompts of each size (a chunk split shows there, not in decode)."""
    rates, rows = [], []
    for n in sizes:
        wait = wait_idle()
        r = send(n, corpus, tune, 1)
        r["size"] = n                                # the nominal size: what the token count rounds to
        read, ms = r["prompt_read"], r["prompt_ms"]
        if read and ms:
            rates.append(read / (ms / 1000.0))
        rows.append(r)
        if not wait:
            rows[-1]["contended"] = True
    if not rates:
        return None, rows
    return statistics.median(rates), rows


def mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(statistics.mean(values), 4) if values else None


def describe(rows):
    """The engine-side proof that the arm did what its name says (and what it cost)."""
    return {"hit_rate": mean([r["hit_rate"] for r in rows]),
            "pcie_share": mean([r["pcie_share"] for r in rows]),
            "draft_accept": mean([a / o for o, a in zip((r["drafts_offered"] for r in rows),
                                                        (r["drafts_accepted"] for r in rows))
                                 if o]),
            "file_mb": mean([r["file_mb"] for r in rows]),
            "contended": sum(1 for r in rows if r.get("contended"))}


def stage(name, arms, measure, rounds=ROUNDS):
    measure_fn = measure_decode if measure == "decode" else measure_prefill
    corpus = load_corpus()
    scores, samples = {}, {}
    print(f"\n=== {name} ({measure}) ===", flush=True)
    # One discarded pass: an engine start is cold (the expert tier empty, the GEMM libraries warming,
    # the prompt path's page cache missing).  Measured cold, every first arm of a round reads ~10 %
    # slower, and that is what decided the 2026-11-24 sweep: the arm measured first in a round lost.
    warm, _ = measure_fn(arms["as running"], corpus)
    print(f"  warm-up (discarded): {warm:.1f}", flush=True)
    for rnd in range(rounds):
        order = list(arms) if rnd % 2 == 0 else list(arms)[::-1]
        for label in order:
            rate, rows = measure_fn(arms[label], corpus)
            scores.setdefault(label, []).append(rate)
            samples.setdefault(label, []).extend(rows)
        done = "  ".join(f"{label}:{statistics.median([s for s in scores[label] if s]):.1f}"
                         for label in arms if any(scores[label]))
        print(f"  round {rnd + 1}/{rounds}: {done}", flush=True)

    clean = {k: [v for v in vs if v] for k, vs in scores.items()}
    med = {k: statistics.median(clean[k]) for k in clean if k != "as running"}
    base = statistics.median(clean["as running"]) if clean.get("as running") else None
    if not med or base is None:
        print("  no usable samples - the arm sweep is inconclusive", flush=True)
        return None
    best = max(med, key=med.get)

    # The winner against the arm the engine runs with today: both orders back to back in every round,
    # so whichever arm pays the "measured first inside a pair" cost pays it as often as the other.
    confirm = {"as running": [], best: []}
    for _ in range(rounds):
        for order in (["as running", best], [best, "as running"]):
            for label in order:
                rate, _ = measure_fn(arms[label], corpus)
                confirm[label].append(rate)
    gains = [c / b - 1.0 for b, c in zip(confirm["as running"], confirm[best]) if b]
    chosen = best if (len(gains) == 2 * rounds and min(gains) > 0 and
                      statistics.median(gains) > MIN_GAIN) else None

    print(f"  median of {rounds}: " +
          ", ".join(f"{k}: {med[k]:.1f} ({min(scores[k]):.1f}-{max(scores[k]):.1f})"
                    for k in sorted(med, key=lambda k: -med[k])) +
          f" | as running: {base:.1f}", flush=True)
    print(f"  confirmation {best} vs as running: " +
          ", ".join(f"{g * 100:+.1f}%" for g in gains) +
          f" -> {'KEEP ' + best if chosen else 'no repeatable gain'}", flush=True)
    report = {"metric": measure, "base": base,
              "arms": {k: {"median": med[k], "samples": clean[k], "describe": describe(samples[k])}
                       for k in med},
              "confirm": {k: confirm[k] for k in confirm},
              "gain_median": round(statistics.median(gains), 4) if gains else None,
              "chosen": chosen}
    for k in report["arms"]:
        print(f"    {k:<12} {json.dumps(report['arms'][k]['describe'])}", flush=True)
    return report


AB_ROUNDS = 6                     # repeats of one engine start: the first is a warm-up, the rest are averaged
PREFILL_ROUNDS = 5                # reads per prompt size per start: the long read is the noisiest metric
ENGINE_KEYS = ("expert_slots", "vram_free_mib", "pool_workers", "spec", "mtp_max",
               "drafting", "prefill_cap", "prefill_stages", "pcie_frac", "spec_min_p", "kv")


def memory_state():
    """What the machine can give the model's file cache at this moment.  The engine keeps ~46 GiB
    of the model resident, so two engine starts are only comparable when this is close: a start
    measured right after a launch has a warm page cache, and a machine that has been squeezing it
    for two hours does not."""
    vals = {}
    try:
        for line in open("/proc/meminfo"):
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "Cached", "SwapTotal", "SwapFree"):
                vals[key] = int(value.split()[0]) // 1024            # KiB -> MiB
    except OSError:
        return None
    return {"mem_available_mib": vals.get("MemAvailable"),
            "page_cache_mib": vals.get("Cached"),
            "swap_used_mib": (vals.get("SwapTotal") or 0) - (vals.get("SwapFree") or 0)}


def ab(label, again=False):
    """Measure the engine start that is running now as one number per metric (decode and prefill),
    beside what the engine says about itself.  A lever that needs a restart is compared this way:
    the same measurement on the start with it and on the start without it.

    `again=True` adds one more measured pass to the stored measurement of the same start instead of
    overwriting it.  It is not a refinement: the median of one start moved -9 %, -6 %, +5 % and +1 %
    between its first and second pass (l3pf, adaptmid-off, ram-freed), so a verdict on a lever whose
    expected effect is under ~8 % needs several passes, and `ab_compare` then compares the pooled
    samples of one start against the pooled samples of the other."""
    corpus = load_corpus()
    decode, tier, hits, accept, prefill_rows, warms = [], [], [], [], [], []
    # One measured pass per call: `ab` writes the file, `ab-again` calls this again and appends.
    # (It used to run two passes per call, which made a "two pass" start carry 18 decode samples
    # instead of 12 and made `passes` in the stored file lie about what was measured.)
    for _pass in range(1):
        warms += [measure_decode(None, corpus)[0]]
        # The expert tier warms up under the probe requests: the second pass over the same corpus
        # hits more than the first (a start measured cold read its long prompts ~15 % slower).  So
        # every pass starts with a discarded prefill pass and every start is measured with a tier
        # of the same age.
        measure_prefill(None, corpus)
        for _ in range(AB_ROUNDS):
            rate, rows = measure_decode(None, corpus)
            if rate:
                decode.append(rate)
            hits += [r["hit_rate"] for r in rows]
            accept += [a / o for o, a in zip((r["drafts_offered"] for r in rows),
                                             (r["drafts_accepted"] for r in rows)) if o]
        # 512-token answers, and only after the short ones: a long generation is what warms the tier
        # it is then read on, so it must never lift the short-answer number beside it.  This is the
        # metric that sees the VRAM expert tier at work - `--adapt-every / --adapt-swaps /
        # --adapt-decay` (the queue's R7) move nothing else - and calibrate.py measures that same
        # step at 512 tokens.  One discarded round, then TIER_ROUNDS measured ones.
        measure_decode(None, corpus, TIER_TOKENS)
        for _ in range(TIER_ROUNDS):
            rate, _ = measure_decode(None, corpus, TIER_TOKENS)
            if rate:
                tier.append(rate)
        # Per size: the 16 384-token read is what a real agent turn scales through, and a chunk-split
        # lever moves the short and the long read differently.  It is also the noisiest of the
        # numbers, so every start keeps its own samples and the hit rate of those reads: a long read
        # is slower either because the engine reads slower or because more of the prompt's experts
        # were not in VRAM, and only the second one is a property of the lever.
        for _ in range(PREFILL_ROUNDS):
            _, rows = measure_prefill(None, corpus)
            prefill_rows += rows
    prefill, prefill_detail = {}, {}
    for n in PREFILL_SIZES:
        rows = [r for r in prefill_rows if r.get("size") == n and r["prompt_read"] and r["prompt_ms"]]
        rates = sorted(r["prompt_read"] / (r["prompt_ms"] / 1000.0) for r in rows)
        hit_rates = [r["hit_rate"] for r in rows if isinstance(r.get("hit_rate"), (int, float))]
        prefill[str(n)] = round(statistics.median(rates), 1) if rates else None
        prefill_detail[str(n)] = {"samples": [round(v, 1) for v in rates],
                                  "hit_rate": mean(hit_rates),
                                  "contended": sum(1 for r in rows if r.get("contended"))}
    eng = {k: (get("/metrics").get("engine") or {}).get(k) for k in ENGINE_KEYS}
    path = f"bench_results/tune_ab_{label}.json"
    if again:
        out = ab_load(label)
        out["decode"] = (out.get("decode") or []) + decode
        out["decode_long"] = (out.get("decode_long") or []) + tier
        out["passes"] = (out.get("passes") or 1) + 1
        out["warm_up_decode"] = (out.get("warm_up_decode") or []) + [round(w, 1) for w in warms if w]
        out["memory"] = (out.get("memory") or []) + [memory_state()]
        out["hit_rate"] = mean((out.get("hit_samples") or []) + hits)
        out["hit_samples"] = (out.get("hit_samples") or []) + [h for h in hits if isinstance(h, (int, float))]
        out["draft_accept"] = mean((out.get("draft_samples") or []) + accept)
        out["draft_samples"] = (out.get("draft_samples") or []) + accept
        for n in PREFILL_SIZES:
            key, merged = str(n), prefill_detail[str(n)]
            old = (out.get("prefill_detail") or {}).get(key) or {"samples": [], "contended": 0}
            merged["samples"] = sorted((old.get("samples") or []) + merged["samples"])
            merged["contended"] = old.get("contended", 0) + merged["contended"]
            stored = (out.get("prefill_hit_samples") or {}).get(key) or []
            fresh = [r["hit_rate"] for r in prefill_rows if r.get("size") == n
                     and isinstance(r.get("hit_rate"), (int, float))]
            merged["hit_rate"] = mean(stored + fresh)
            out.setdefault("prefill_hit_samples", {})[key] = stored + fresh
            out.setdefault("prefill", {})[key] = round(statistics.median(merged["samples"]), 1) \
                if merged["samples"] else None
            out["prefill_detail"][key] = merged
    else:
        out = {"label": label, "passes": 1,
               "warm_up_decode": [round(w, 1) for w in warms if w],
               "decode": decode, "decode_long": tier,
               "hit_samples": [h for h in hits if isinstance(h, (int, float))],
               "draft_samples": accept,
               "prefill": prefill, "prefill_detail": prefill_detail,
               "prefill_hit_samples": {str(n): [r["hit_rate"] for r in prefill_rows if r.get("size") == n
                                                and isinstance(r.get("hit_rate"), (int, float))]
                                       for n in PREFILL_SIZES},
               "memory": [memory_state()], "engine": eng}
    out["decode_median"] = round(statistics.median(out["decode"]), 1) if out["decode"] else None
    out["decode_min"] = round(min(out["decode"]), 1) if out["decode"] else None
    out["decode_max"] = round(max(out["decode"]), 1) if out["decode"] else None
    out["decode_long_median"] = round(statistics.median(out["decode_long"]), 1) if out.get("decode_long") else None
    out["hit_rate"] = mean(out.get("hit_samples") or [])
    out["draft_accept"] = mean(out.get("draft_samples") or [])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"  {label} (pass {out['passes']}): decode {out['decode_median']} {out['decode']}", flush=True)
    print(f"  512-token answers: {out['decode_long_median']} {out.get('decode_long')}", flush=True)
    print(f"  prefill tok/s: " + ", ".join(
        f"{k}:{v} {prefill_detail[k]['samples']} (hit {prefill_detail[k]['hit_rate']})"
        for k, v in out["prefill"].items()), flush=True)
    print(f"  hit {out['hit_rate']} | drafts {out['draft_accept']}", flush=True)
    print(f"  memory: {json.dumps(out['memory'][-1])}", flush=True)
    print(f"  engine: {json.dumps(eng)}", flush=True)
    print("saved:", path, flush=True)
    return out


def ab_load(label):
    with open(f"bench_results/tune_ab_{label}.json", encoding="utf-8") as f:
        return json.load(f)


def _mem(data):
    """The memory snapshot of a stored start: newer files keep one per pass, older ones a single one."""
    mem = data.get("memory")
    if isinstance(mem, list):
        return mem[-1] if mem else {}
    return mem or {}


def ab_compare(label_a, label_b):
    """B against A: the medians, and the engine's own numbers (a different slot count is not a win)."""
    a, b = ab_load(label_a), ab_load(label_b)
    print(f"  {'metric':<16} {label_a:>14} {label_b:>14} {'change':>9}")
    if a.get("decode_median") and b.get("decode_median"):
        print(f"  {'decode tok/s':<16} {a['decode_median']:>14} {b['decode_median']:>14} "
              f"{(b['decode_median'] / a['decode_median'] - 1) * 100:>+8.1f}%")
    if a.get("decode_long_median") and b.get("decode_long_median"):
        print(f"  {'512-tok tok/s':<16} {a['decode_long_median']:>14} {b['decode_long_median']:>14} "
              f"{(b['decode_long_median'] / a['decode_long_median'] - 1) * 100:>+8.1f}%")
    for size in sorted(set(a.get("prefill") or {}) | set(b.get("prefill") or {}), key=int):
        va, vb = (a.get("prefill") or {}).get(size), (b.get("prefill") or {}).get(size)
        if not (va and vb):
            continue
        da, db = (a.get("prefill_detail") or {}).get(size, {}), (b.get("prefill_detail") or {}).get(size, {})
        span = ""
        if da.get("samples") and db.get("samples"):
            span = (f"  [{min(da['samples']):.0f}-{max(da['samples']):.0f} vs "
                    f"{min(db['samples']):.0f}-{max(db['samples']):.0f}]")
        print(f"  prefill {size:<8} {va:>14} {vb:>14} {(vb / va - 1) * 100:>+8.1f}%{span}")
        if da.get("hit_rate") is not None and db.get("hit_rate") is not None:
            print(f"    hits on those reads: {da['hit_rate']} vs {db['hit_rate']} "
                  f"({(db['hit_rate'] - da['hit_rate']) * 100:+.1f}pp)")
    for key in ("hit_rate", "draft_accept"):
        if a.get(key) is not None and b.get(key) is not None:
            print(f"  {key:<16} {a[key]:>12} {b[key]:>12} {(b[key] - a[key]) * 100:>+8.1f}pp")
    ma, mb = _mem(a), _mem(b)
    if a.get("passes") or b.get("passes"):
        print(f"  samples: {label_a} {len(a.get('decode') or [])} decode over "
              f"{a.get('passes') or 1} pass(es), {label_b} {len(b.get('decode') or [])} over "
              f"{b.get('passes') or 1}", flush=True)
    if ma.get("mem_available_mib") and mb.get("mem_available_mib") \
            and abs(ma["mem_available_mib"] - mb["mem_available_mib"]) > 1024:
        print(f"  NOTE: the machine had {ma['mem_available_mib']} vs {mb['mem_available_mib']} MiB "
              f"available and {ma.get('page_cache_mib')} vs {mb.get('page_cache_mib')} MiB of page "
              f"cache: part of this difference is the RAM the model could keep, not the lever. "
              f"Re-measure the reference start.", flush=True)
    for key in ENGINE_KEYS:
        if a["engine"].get(key) != b["engine"].get(key):
            print(f"  engine {key:<10} {str(a['engine'].get(key)):>12} {str(b['engine'].get(key)):>12}")
    return a, b


def snippet(result):
    """The config.json lines that keep a winner: the proxy writes `serve.sampling` into the engine
    config, and Strata applies `sampling.strata_tune` to every request (http_api.py allow-list:
    pcie_frac, spec_min_p, aux_cpus - prefill_pipe is per-request only, so a prefill winner cannot
    be kept this way)."""
    keep = {k: v for k, v in (result.get("chosen_tune") or {}).items()
            if k in ("pcie_frac", "spec_min_p", "aux_cpus")}
    return {"serve.sampling.strata_tune": keep} if keep else None


def main():
    if sys.argv[1:2] == ["ab"]:
        ab(sys.argv[2] if len(sys.argv) > 2 else "run")
        return
    if sys.argv[1:2] == ["ab-again"]:
        ab(sys.argv[2], again=True)
        return
    if sys.argv[1:2] == ["ab_compare"]:
        ab_compare(sys.argv[2], sys.argv[3])
        return
    stages = sys.argv[1:] or list(ARMS) + ["prefill_pipe"]
    out = {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "engine": (get("/metrics").get("engine") or {}), "rounds": ROUNDS, "results": {}}
    for name in stages:
        if name == "prefill_pipe":
            arms = {**BASE_ARMS, **{f"pipe {v:g}": {"prefill_pipe": v} for v in PREFILL_PIPES}}
            res = stage(name, arms, "prefill")
        else:
            res = stage(name, ARMS[name], "decode")
        if res and res["chosen"]:
            tune = dict(ARMS.get(name, {}).get(res["chosen"], {}) if name in ARMS
                        else {"prefill_pipe": float(res["chosen"].split()[-1])})
            res["chosen_tune"] = tune
            res["keep"] = snippet(res)
        out["results"][name] = res

    merged = {}
    for res in out["results"].values():
        merged.update(res.get("chosen_tune") or {})
    if merged:
        out["apply_to_config.json"] = {"serve": {"sampling": {"strata_tune": merged}}}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = f"bench_results/tune_live_{stamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nsummary:", flush=True)
    for name, res in out["results"].items():
        if not res:
            print(f"  {name}: inconclusive")
            continue
        gain = res.get("gain_median")
        print(f"  {name}: best {res['chosen'] or 'none (no repeatable gain)'}" +
              (f" ({gain * 100:+.1f}%)" if gain else ""))
    if merged:
        print("  keep in config.json:", json.dumps(out["apply_to_config.json"]), flush=True)
    print("saved:", path, flush=True)


if __name__ == "__main__":
    main()
