# Speed queue — Qwen3.8-Flash-Next 125B IQ3_XXS on Strata 0.2.21.1 / engine 0.1.68

Written 2026-11-24, after the DFlash2 switch. Machine: RTX 4090 24 GB (sm_89, PCIe Gen4 x16,
link reads 20,2 GB/s), i9-14900K (8 P + 16 E cores), 62,5 GiB RAM. Goal: **single-user speed**
(chat and agent turns), with the repo rule **quality must not drop**.

Supersedes nothing: `OPTIMIZATION_BACKLOG_2026-11-01.md` stays the record of what was already
measured and rejected. This file records what the DFlash2 configuration changed and what is left.

## How the measurements here are made

`tune_live.py` (repo root), the methodology of Strata's own `tools/calibrate.py`:

* per-request sweep (`strata_tune` in the request body) — **no restart**: `spec_min_p`,
  `pcie_frac`, `aux_cpus`, `prefill_pipe`. Arms interleaved in alternating order, median over
  rounds, then the winner against the arm the engine runs with today in both orders; it must be
  faster in **every** paired round and by more than `MIN_GAIN` (3 %) in the median;
* `ab <label>` — one number per engine start (decode tok/s on 256-token answers, decode tok/s on
  **512-token answers**, prompt read tok/s at 2 K / 8 K / 16 K, expert-cache hit rate, draft
  acceptance) plus what the engine says about itself (slots, free VRAM, workers, drafting, caps).
  A lever that needs the engine's command line is compared with `ab_compare A B`.  The long answer
  is not a second reading of the same thing: the VRAM expert tier follows a conversation over
  several verify windows, so a 256-token answer ends before the tier it warmed pays for itself.
  That is why R3 (`STRATA_ADAPT_MID=0`, short answers) and R7 (the tier's own flags, long answers)
  point in opposite directions and both are right, and why `calibrate.py` measures its `--adapt-*`
  step at 512 tokens;
* every number is the engine's own clock (the reply's `timings` and that request's `/metrics`
  entry), never a stopwatch; **one decode pass and one prefill pass per start are measured and
  discarded**, because the expert tier warms up under the probes (a start measured cold read its
  16 K prompts ~15 % slower than the same start measured warm);
* the noise floor, measured by repeated passes over one engine start and by two starts of the same
  configuration: single samples spread 4–17 %; the median of one start moved **−9 %, −6 %, +1 % and
  +5 %** between its first and second pass (`adaptmid-off` 174,1 → `adaptmid-off2` 164,0; `l3pf`
  157,5 → `ram-freed` 152,4); two starts of an identical configuration differed by 1,5 %. The 16 K
  read moves 15–23 % between two passes on the *same* engine, so a prefill difference is only a
  result when both sides had a warm-up pass. **A verdict now needs several passes per start** — `ab
  <label>` writes the file, `ab-again <label>` appends another measured pass to it (one pass per call
  since 22:40; before that `ab-again` measured two, so `nople` and `tier-lazy` hold 18 decode samples
  from three passes and the files printed `passes: 2`) — and a pair is judged on those pooled samples,
  never on one median (R3: mid OFF beat mid ON in 115 of 144 pairs, +5,5 % on the means);
* probes send `strata_checkpoint: false` (a probe must not evict a parked conversation) and wait
  for an idle engine before each measured request.

`bench_results/tune_live_20261124-201100.json` — the four-arm sweep.
`bench_results/tune_ab_<label>.json` — one file per engine start.

## Closed today — measured, do not reopen

| Knob | Result | Why it is closed |
| --- | --- | --- |
| `spec_min_p` (engine runs 0,00 with DFlash2) | 0,5 → 154,1 vs 144,0 as running, but the paired confirmation gave +3,5 %, +2,5 %, **−0,1 %** | no repeatable gain; the DFlash2 drafter does not use the acceptance floor the MTP did |
| `aux_cpus` (1 / 0 vs auto) | +1,8 % median, confirmation −6,6 % in one round | inside the noise; `--aux-cpus auto` already places the 17 helper threads (log: CPUs 1, 16…31) |
| `prefill_pipe` (1 / 1024 / 3072 / 6144) | +2,2 % median, one round negative | `tools/calibrate.py`: "a layer split only" — one GPU, `prefill_stages: 1`, the flag is inert here |
| `pcie_frac` (engine runs 0,00) | clean monotonic signal: share 0,018 → 167,6 tok/s, 0,055 → 135,3, 0,100 → 106,0, 0,133 → 93,8, while the **hit rate rises** 0,849 → 0,954 | every 1 % of misses streamed over PCIe costs ≈ 5,6 tok/s on this link/CPU pair. Streaming loses to computing the missing experts on the P cores. The engine's own `STRATA_VERIFY_DEVICE_HITS=1 → pcie_frac 0,00` is right for this rig, and `STRATA_VERIFY_DEVICE_HITS=0` is off the queue |
| `--draft-conf` | we run 0,5, which is exactly what Strata picks for our slot count | `strata_control/drafting.py`: `CONF_STEPS = ((12000, 0,35), (7500, 0,5), (3000, 0,7), (0, 0,8))`, we have 8 640 slots |
| `--spec` | we run 6, which is Strata's measured default (`SPEC_WINDOW = 6`); 8 is only for Strix Halo and Blackwell ≥ 48 GB | same file; the engine only ever lowers `--spec` to its per-card cap |
| drafter pack | the selq4 pack is in use (`DRAFTER_MIB`: dflash2 890 → dflash2_selq4 715) | already applied on 2026-11-24 |
| vision tower on/off | ~956 MiB of VRAM (`qwen3vl_merger`, 27 layers, warmed at 1024 image tokens) | **kept on purpose** — the user reads screenshots through this proxy. Turning it into expert slots needs `--vram-elastic`, which is rejected (44 → 33 tok/s and it switches `--kv-grow` off), and an elastic reader without that command only starts in VRAM that is already free |
| `STRATA_MMVQ_IL_ROWS` | was §2.2 of the 2026-11-01 backlog (then "high priority") | `docs/MMVQ_IL_TABLE.md`: the sm_89 table is on by default, no sm_89 card has run `mmvq_il_parity` on this code, and the issue reports **no end-to-end decode change on a 4090 or a 4080**. A micro-bench with a zero end-to-end effect is not worth a restart |
| `STRATA_SCORES_THREAD`, `STRATA_CPU_IQ_ALL_EXACT1` | were §2.9 | `STRATA_SCORES_THREAD` is documented for gfx1100 / gfx12 and in the sm_70 table — not a sm_89 path |

Baseline for this configuration — `tune_ab_dflash2-7w.json`, and the same engine start measured a
second time with the fixed sample grouping: decode median **162,2** and **162,6** tok/s (the two
measurements of one start agree to 0,3 %, while single samples inside a start swing 143–171: the
median of 6 rounds is what a comparison uses, never one sample), prompt read **1 895 / 4 094 /
5 406** tok/s at 2 K / 8 K / 16 K, hit rate 0,83, draft acceptance 0,90.
Engine as it ran: 7 pool workers on logical 2…14 with the host on 0, 8 640 expert slots
(14 387 MiB, 1,665 MiB per slot), `vram_free_mib 1474` (nvidia-smi: 22 682 of 24 564 MiB used, so
the 1 216 MiB reserve really is shared with the ~240 MiB the desktop holds and the 956 MiB image
encoder — lowering `--vram-reserve-mib` is off the queue), DFlash2 `--spec 6 --draft-conf 0,5`
(the server's own pick), `prefill auto:16384`, `kv k8v4`, `pcie_frac 0,00`, `spec_min_p 0,00`.

`config.json` was trimmed at the same time as R1 (`config.json.bak-2026-11-24-pool4`): the flags the
Strata server owns and rewrote on every start are gone (`--spec 4`, `--spec-min-p 0,7`,
`--draft-cap 6`, `--draft-conf 0,5`, `--draft-fallback mtp`, `--batch-mtp`) — the engine's actual
command line did not contain them already, so this changes nothing except that `config.json` no
longer claims them and a future engine version is free to retune them.

R1 (`--pool-workers 4`) and R1b (`--pool-affinity measure`) are measured and settled; `config.json` now
carries `--pool-affinity p-cores` with no worker count, which is the arm this machine picked for
itself (`ab measure-pcores`: 159,8 tok/s, hit 0,842, 8 688 slots).

## What makes one of these cross-start comparisons valid

Four things had to be nailed down before a restart difference could be read as a result:

* **the expert profile is not fixed across starts.** `config.json` names
  `data/expert-profile.bin`, but the server runs the learned-profile feature: every start in the
  current log carries `--expert-profile data/expert-profile-learned.bin --expert-profile-save
  data/expert-profile-learned.bin`, and the file is rewritten at every engine exit (`expert profile
  saved to … (exit)`, last write 21:43). So the profile a start pre-fills its cache from is the one
  the *previous* session's traffic produced. It is stable across restarts as long as nothing is
  generated between them - which is why a measurement run asks for a quiet model - but a start
  measured after a busy evening is not the same machine as one measured after an idle day.
* **the warm-up pass, in both directions.** The tier and the page cache warm under the probes: the
  first pass on a start read 16 K prompts at 4 407 tok/s and the second at 5 351, on the same
  engine, minutes apart. `ab` now discards one decode pass *and* one prefill pass.
* **the memory snapshot** (`mem_available_mib`, `page_cache_mib`, `swap_used_mib`) is stored with
  every start and `ab_compare` warns when two starts differ by more than 1 GiB available. The 46 GiB
  the engine keeps resident makes the page cache a real input to prompt reads.
* **the profile of the reference start must be known.** `dflash2-7w` (162,2) is kept as the
  description of the configuration, but its start is in a rotated log and whether it read the static
  or the learned profile cannot be verified. The measured pairs therefore use **`measure-pcores`**
  (159,8, learned profile, same CPU layout) as the mid-ON reference, giving +9,1 % for R3 rather
  than the +5,5 % that includes the unverifiable start. Both readings are in the same direction.
* **and the two sides of a restart pair must have been preceded by the same kind of traffic.** The R7 pair has this problem and is read accordingly: the reference start (`tier-lazy`) begins from the profile `tools/calibrate.py` wrote at 22:08 - its synthetic prompt set - while the start with the flags begins from the profile *our own measurement probes* produced. The second is the friendlier one, so a win in that order is an upper bound.  If it wins, confirm it by going back: measure with the flags, restart without them, measure again, and read the second pair, where both sides follow the same probes.

**R3 is kept** (`STRATA_ADAPT_MID=0` in `run-iq3_xxs.sh`): decode 160,3 → 169,1 tok/s pooled over
four starts, 115 of 144 paired samples, with the long reads unchanged and the hit rate higher. The
engine now runs with `--adapt-*` at the lazier defaults (every 4 / swaps 96 / decay 0,70) instead of
  **This is not a hypothetical**: R7 measured +4,1 % and +6,1 % in the asymmetric order and +2,5 % and +0,8 % in the equal one, with the memory snapshot matching in the second pair. Half of what looked like a lever was the machine state and the profile the start began from.
(2 / 192 / 0,92). **R5 (`STRATA_L3_PF=1`) is rejected** (157,5 against 164,0, 66 of 72 paired samples the other way) and **R4 (`--no-ple-prefetch`) is neutral** (169,3 against 169,1, 113 of 216 pairs) — both are out of the config. **What the machine runs now** is the kept set: `--pool-affinity p-cores` (7 workers, measured against `all`), `STRATA_ADAPT_MID=0`, `pcie_frac 0,00`, DFlash2 at the server's own `--spec 6 --draft-conf 0,5`, selq4 drafter, vision on, `--vram-reserve-mib 1216`, `--expert-cache-per-layer` (6 534 uniform slots become 8 688), `--prompt-cache-spread`, `kv k8v4 --kv-grow`, `prefill auto:16384`, and since 2026-11-25 the expert tier at `--adapt-every 1 --adapt-swaps 160 --adapt-decay 0,97` (R7) — **170 tok/s decode, 2 000 / 4 143 / 5 380 prompt read at 2 K / 8 K / 16 K**, against 159,8–162,2 before the queue started.

## Queue — one lever per proxy restart, cheapest first

Each step: I edit `config.json` (or `~/Strata/terminal/run-iq3_xxs.sh` for an environment switch),
you restart the proxy tab, I run `tune_live.py ab <label>` (~4 min of the engine, model unavailable
to both of us) and report `ab_compare` against the previous start. A lever stays only if decode is
faster by more than 3 % **and** the hit rate / draft acceptance / slot count did not get worse.

| # | Lever | Where | Why it is worth one restart |
| --- | --- | --- | --- |
| R1 | `--pool-workers 4` (from 7) | `config.json` → `strata.engine_args` | **Measured 2026-11-24: REJECTED, −17,9 % decode.** 133,2 tok/s (127,6–139,0, a narrow spread) against the 162,2 of the 7-worker start, prompt read 1 809 / 3 777 / 4 748 against 1 895 / 4 094 / 5 406 (−4,5 / −7,7 / −12,2 %), even though that start had **48 slots more** (8 688), a **higher** hit rate (0,841 vs 0,829) and **3 GiB more free RAM** (7,8 GiB available against 4,6). The direction is unambiguous: with `pcie_frac 0,00` the CPU pool computes every expert the card misses, and on this machine more P cores is better. The engine's own rule moved with it: `4 pool workers: chunks up to 3584 tokens take the share` (7 workers: 3840) |
| R1b | `--pool-affinity measure`, no `--pool-workers` | `config.json` → `strata.engine_args` | **Measured 2026-11-24: the pool is settled, `p-cores` 7 stays.** The engine timed both layouts on this CPU at start: `all (15 workers) 4,70 ms, p-cores (7 workers) 4,80 ms (medians of 3) -> p-cores` — a tie, nothing like the published 6,7 against 2,2 ms on the i7-13700K, i.e. the E cores neither help nor hurt here. That start decoded 159,8 tok/s against the 162,2 of the explicit 7-worker baseline (−1,5 %, inside the cross-start noise; the same start measured twice gave 162,6 and 162,2). `measure` is a coin flip on this machine (4,70 against 4,80 ms) and costs a second at every start, so the config now pins `p-cores` and no worker count: the engine's own hybrid plan then gives 7 (P cores minus the host's), which is what the log shows |
| ~~R2~~ | `--host-core last` | — | **Closed without measuring: the lever does not exist on this CPU.** The engine's own usage text for `--host-core` ends with "**Not on hybrid CPUs**", and the i9-14900K is one. (The published +8 % case is an i9-14900KF on a two-card layer split, Windows, where the reason is that "Windows sends a GPU's interrupts to one logical processor".) |
| R3 | `STRATA_ADAPT_MID=0` | `run-iq3_xxs.sh` (env) | **Measured 2026-11-24: KEPT, decode +5,5 %.** `STRATA_ADAPT_MID` (`docs/DETAILS.md` 147) sets a busier cache-following curve — `--adapt-every 2 --adapt-swaps 192 --adapt-decay 0,92` — when the VRAM tier holds 15–65 % of the experts; it is on for the CUDA build and our start logged it working (`#4870 mid-coverage expert cache (8688 of 24576 slots, 35,4 %): adaptive defaults every 4 → 2, swaps 96 → 192, decay 0,70 → 0,92`). HIP turns it off because on an RX 7900 XT it was "slower in 10 of 13 cells, worst at 15–25 % coverage"; CUDA has it on because it gained 6–9 % on an RTX A4000 at 30 %. We sit between those, so it was measured: **pooled over four starts (2 with the curve, 2 without, 12 decode samples each), without it won 115 of 144 pairs, 169,1 against 160,3 tok/s on the means** — the medians of the individual runs read 174,1 / 164,0 against 159,8 / 162,2, i.e. the effect is real but of the size that needs pooled samples, not one run. Long reads were **not** lost: the first run without it read 16 K at 4 407 tok/s, the second at **5 351** (4 990–5 378, five samples) against 4 880 with the curve — the difference was the tier warming up under the probes, not the lever, which is why a discarded prefill warm-up pass is now part of the harness. Hit rate rose (0,842 → 0,855 over the decode probes), slot count and free VRAM were identical. Written in `run-iq3_xxs.sh` (`run-iq3_xxs.sh.bak-2026-11-24-adaptmid`), the script the proxy really starts (`runners/strata.py:430-446`) and where the other A/B switches live; `update.sh` overwrites that file, so the comment in it says what to restore. Verified in the live process: `STRATA_ADAPT_MID=0` in `/proc/<pid>/environ`, and the mid-coverage line is gone from the start log |
| R3b | ~~the adaptive tier, guessed values~~ | `config.json` | **Superseded by R7.** The values written here (`--adapt-every 256 --adapt-swaps 160 --adapt-decay 6`) were a guess from the flag names, not measured; `--adapt-decay 6` is not even a decay. The tier is now measured on this PC (R6) and the arm it chose is R7 |
| R4 | `--no-ple-prefetch` | `config.json` → `strata.user_args` | New, and it came from this machine's own weak point. The model carries a 26,8 GiB PLE table (`--ple-gguf` shard2) and the engine issues its sixteen rows per token **in one `PrefetchVirtualMemory` call**; the flag is the A/B arm the engine itself ships: "read the PLE table's sixteen rows one at a time, instead of issuing them in one `PrefetchVirtualMemory` call". On a machine where the model keeps 46,3 GiB resident, the page cache is 5–10 GiB and `MemAvailable` sits at 4,6–7,8 GiB, a wide prefetch either faults against pages that are already gone or evicts the expert arena. It is on the decode path (the PLE rows are read per token) and it cannot change the answer. **Applied and verified live 2026-11-24**: `--no-ple-prefetch` is in the engine's own command line, arriving through `config.json` → `strata.user_args` (the channel the server merges over the arguments it generates), and the same start dropped `STRATA_L3_PF`, so the reference for it is `adaptmid-off2` - the previous start with every other flag identical. Measured 2026-11-24 as `ab nople` + `ab-again nople` (18 decode samples from three measured passes on the start): **no gain, reverted.** 169,3 against 169,1 tok/s on the means, the flag faster in 113 of 216 paired samples (52 %), the 16 K read **5 387 warm against 5 351** — a tie. Draft acceptance moved +1,0 pp and the decode hit rate −7,2 pp against one reference, both inside the pass-to-pass noise. The one real finding is that our PLE reads are already warm: 26,8 GiB of the table is resident and `PrefetchVirtualMemory` costs nothing when the pages are there. The flag is out of `config.json` |
| R5 | `STRATA_L3_PF=1` | `run-iq3_xxs.sh` (env) | **Measured 2026-11-24: REJECTED, decode got slower.** The engine does run it on this machine - the start printed `L3 prefetch on: the next layer's top 4 non-resident experts, 120 MiB of routers in RAM` - and that start decoded **157,5** tok/s against **164,0** on the start before it (same CPU layout, same expert profile, this switch the only difference), while the two starts without it were faster in **66 of the 72** paired samples (169,1 against 156,0 on the means). Its long reads hit *more*, not less (0,935 against 0,921 at 16 K), so the loss is not misses: the prefetching itself costs. The published +5,8 % was measured on a **Ryzen 9 5950X - two CCDs, each with its own 32 MiB L3** (docs/DETAILS.md 1630), where seven workers prefetch seven different experts into caches that do not overlap; an i9-14900K has **one** L3 shared by its 8 P cores, so they evict each other's prefetched rows. The engine's own `l3_pf_auto_default` never turned it on here (neither its `on:` nor its `off:` line appeared in the log before the export), which is the engine agreeing with the measurement. The export is out of the script, with a note saying how to retest it |
| R0 | free desktop RAM (close Firefox and spare VS Code windows) | nothing to configure | **Measured 2026-11-24: no gain, and it is not a lever on this machine.** The desktop went from ~3,0 GiB to 2,1 GiB (Firefox gone, one VS Code window) and `MemAvailable` barely moved — 7 170 against 6 755 MiB, i.e. the engine took the freed pages for itself rather than the machine having more to give. Decode on that start measured 152,4 against 157,5 on its own previous pass (inside the pass-to-pass noise), the prompt reads unchanged at 2 K and 8 K (1 954 / 4 143 against 1 984 / 4 133), and the 16 K read that looked +23 % faster is the warming of a second pass, not the RAM: its hit rate is 0,946 against 0,935. Keeping the desktop small is still worth doing for `MemAvailable`'s alarm line, but it buys no tok/s here — what this rig is short of is CPU cores and VRAM slots, and both are already spent |
| R6 | `tools/calibrate.py` as the closing pass | `cd ~/Strata/terminal && export STRATA_ADAPT_MID=0 && .venv/bin/python tools/calibrate.py strata-iq3_xxs.json` | **Ran 2026-11-24 22:01-22:08, 342 s, 7 engine restarts, proxy stopped.** Four readings, in the order the tool ran them: **`pcie_frac` is flat here** — medians over 3 rounds of 0 / 0,2 / 0,35 / 0,55 / 0,75 / 0,9 / 1,0 were 139,4 / 140,0 / 141,7 / 140,5 / 137,9 / 142,1 / 139,5, a 3 % band with no trend, and its own confirm step (0,0 against 0,9, back to back) came 140,3 against 141,2, +0,6 % — **keep 0,00**, which independently confirms what the per-request sweep found after its warm-up artifact was removed. **The worker count is 7**: 142,2 / 124,3 / 118,8 / 89,7 tok/s for 7 / 5 / 4 / 2 (128-token answers, a restart each), i.e. −12,6 % at 5 and −16,4 % at 4 — the same direction and near the same size as our own `--pool-workers 4` start (−17,9 %), from a different harness and a different prompt set. **`--prefill-pipe` was skipped** (the engine reported `prefill_stages: 1`, one card). **The expert tier is the finding** — see R7. One thing to know before reading anything measured after it: **the run rewrote `data/expert-profile-learned.bin`** (every one of its starts carried `--expert-profile-save`), so the tier today starts from the profile its own synthetic prompts produced, not from real traffic |
| R7 | `--adapt-every 1 --adapt-swaps 160 --adapt-decay 0,97` (what R6's tier step chose) | `config.json` → `strata.user_args` | **Measured twice, 2026-11-24/25. It is a small real gain, much smaller than R6 claimed.** The first pair (`tier-lazy` against `tier-160`) looked big — 256-token decode 165,1 → 171,8 (+4,1 %), 512-token 157,6 → 167,2 (+6,1 %), 80 % and 85 % of the paired samples, hit rates +3,0…4,4 pp — but the two starts were not equal: the reference followed `calibrate.py`'s synthetic prompts and ran with 6 840 MiB of page cache and 3 262 MiB in swap, the new one followed our probes with 8 874 and 2 349. **The equal pair is `tier-lazy2` against `tier-160`** (3 passes each, 18 short and 9 long samples each, both following the same probes, memory within 10 MiB and 5 MiB): **256-token decode 167,6 → 171,8 (+2,5 %, mean +2,9 %)**, faster in 218 of 324 paired samples (67 %); **512-token decode 165,8 → 167,2 (+0,8 %)**, 54 of 81; prompt reads 1 995 → 2 005 at 2 K (+0,5 %) and 4 155 → 4 161 at 8 K (+0,2 %), the 16 K read bimodal on both sides (4 355-4 374 cold against 5 375-5 400 warm) so its +7,3 % is which side landed in the warm mode more often, not a rate; hit rate +1,2 pp, draft acceptance +0,2 pp, slots/workers/VRAM unchanged, **nothing about the answer changes** (the tier chooses which experts sit in VRAM, not which ones routing picks).  **Verdict: +2,5 % is real in sign and below this queue's 3 % keep line** — kept or dropped is a judgement call, recorded below; the claim that needs no restart to re-test is R6's +15 %, which is now known to be about half machine state and profile provenance. **Kept 2026-11-25** (the user's call on the numbers above): a +2,5 % that appeared in both pairs, with hit rate up, prompt reads and memory unchanged, and nothing about the answer changed, was taken over the 3 % line. It lives in `config.json` → `strata.user_args`. Delete that block to drop it; **167,6 tok/s (`tier-lazy2`, 18 samples) is the number it has to beat** |  Re-measured after it was put back in place (`ab tier-160-kept`, 2026-11-25): first-pass median 167,5 with prompt reads 1 978 / 4 152 / 5 394 and hit 0,856, against the first pass of the measured start (`tier-160` pass 1: 166,3, hit 0,859) - the same configuration landing in the same band. A single pass is not a measurement of a 2,5 % effect (the floor is ~8 %); it is a check that nothing else moved |

## Zero-restart work that is not optional: this machine is out of RAM

Ordering note: the desktop is **not** closed while the restart queue runs. Closing it changes the conditions
between two starts, and a comparison with two different sets of conditions is not a result. It is
measured as its own lever (R0) after the queue, against the last kept configuration. If
`MemAvailable` falls under 3 GiB during the queue the measurement is abandoned and R0 comes first.

Measured 2026-11-24 with the engine running:

```
Mem: 62 Gi total, 57 Gi used, 4,1 Gi free, 5,4 Gi buff/cache, 4,6 Gi available
Swap: 19 Gi (zram0 16 Gi with 2,3 Gi in use),  vm.swappiness = 180
engine strata --serve: 46,3 GiB resident, 0 GiB swapped      (the model is the machine)
desktop: firefox 615 MiB, code-insiders x5 ≈ 1,9 GiB, opencode 312 MiB, openclaw 279 MiB
```

`available 4,6 GiB` is **at the alarm line** the 2026-11-01 backlog set (4 GiB). The model is
70,6 GiB on disk (43,8 + 26,8 GiB GGUF shards) and the engine keeps 46,3 GiB of it resident; the
expert reads that miss the VRAM tier go through the file cache, and the agent sessions show
`file_mb` of 6–58 MB per sample. So:

* freeing the desktop was **measured (R0) and buys nothing measurable here**: closing Firefox and
  the spare VS Code windows moved `MemAvailable` by a few hundred MiB because the engine absorbed
  the released pages. It is worth doing for the alarm line, not for speed;
* nothing during a measurement run — a single request from either of us invalidates the round;
* `vm.swappiness=180` with zram is aggressive for a 46 GiB resident process: worth one experiment
  (a drop to 100, then 60) **after** R1-R4, once `MemAvailable` is not being spent by a restart.

## Alarm thresholds (a lever is rolled back when one is crossed)

* decode median drops, or the expert-cache hit rate drops below 80 %;
* `vram_free_mib` under 512, or `nvidia-smi` free under 300 MiB (a full card pages to RAM:
  "decode falls to a few tok/s, then a window never finishes");
* `MemAvailable` under 4 GiB, or the engine starts to report swapped pages;
* slot count differs by more than ~2 % between starts (`expert_slots` auto-sizing was
  8 664 / 8 713 / 8 851 / 8 640 across starts) — then a cross-restart comparison is not a result
  and the arm is re-measured on both starts.
