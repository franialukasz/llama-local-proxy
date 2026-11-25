# Backlog optymalizacji — lokalny LLM 125B MoE (Strata 0.1.45 / RTX 4090)

Zapisane 2026-11-01, do wdrożenia później. Dotyczy: Qwen3.8-Flash-Next 125B MoE IQ3_XXS,
RTX 4090 24 GB, i9-14900K (8P+16E), 64 GB RAM, PCIe Gen4 x16 (19,9 GB/s).

Zasada: **jakość nie może spaść**. Flagi oznaczone ✅ to bitwise-safe wg dokumentacji Strata
(„the text identical", „only the speed differs").

---

## 1. Stan aktualny (już włączone i zmierzone)

| Ustawienie | Zmierzony efekt |
|---|---|
| `--vram-reserve-mib 1216` | dekod **+8,6 %** |
| `STRATA_ADAPT_OVERLAP=1` | prefill16k **+10,4 %**, dekod +3,3 % |
| `STRATA_EXPDEC=1` + `STRATA_QSA_ROWS=1` | dekod **+4,5 %** (ścieżka częściowa, patrz §3) |
| `--kv-grow`, `--pool-affinity p-cores`, `--prompt-cache-spread`, `--expert-profile` | włączone, bez osobnego pomiaru |
| `--mtp` + `draft_vocab.bin` | **już aktywne** — draft head nad 106 299 tokenami (subset słownika) |

Baseline → stan obecny: prefill4k +0,6 %, prefill16k +6,6 %, **dekod +17,2 %**.

---

## 2. Kandydaci — ranked

### 2.1 Update silnika 0.1.45 → 0.1.55 (upstream 0.2.9, 2026-10-31)
- **Zysk:** prefill **+2,6–5,7 %** (kernel GDN na tensorach, Linux+NVIDIA), naprawy tool-calli #4702/#4703/#4663, drafter DFlash2.
- **Ryzyko jakości:** brak — te same wagi i kwant.
- **Jak:** `cd ~/Strata && ./update.sh`
- ⚠️ **`update.sh` nadpisze `run-iq3_xxs.sh`** — trzeba przywrócić trzy linie:
  `STRATA_ADAPT_OVERLAP=1`, `STRATA_EXPDEC=1`, `STRATA_QSA_ROWS=1`.
- **Priorytet: najwyższy.** To największy pozostały pojedynczy zysk.

### 2.2 Kalibracja `STRATA_MMVQ_IL_ROWS` dla sm_89 ✅
- **Co:** per-row-count table dla interleaved small-batch dense matvec. Docs: „every choice gives the same bits as the plain kernels… only the speed differs".
- **Dlaczego warto:** sm_89 (Ada/4090) **nie ma zmierzonej tabeli** — pożycza `kIlRowsShared` z RTX 3060 + RTX 5070, a komórka jest niezerowa tylko jeśli *słabsza* karta zyskuje ≥3 %. Czyli nasza karta jest domyślnie niedostrojona.
- **Jak:** `cmake --build build --target mmvq_il_parity` → `build/mmvq_il_parity --bench --emit-table` → ustawić zwrócony string w `STRATA_MMVQ_IL_ROWS` i zrobić A/B (bez przebudowy).
- **Priorytet: wysoki** (lokalny pomiar, zero ryzyka jakościowego).

### 2.3 Dokończenie EXPDEC przez sub-knobs ✅
- **Problem:** `expdec: CUDA0 down type 20 / type 42 (n_embd 2560, n_ff 640) not covered: the default kernel runs` — kernel „down" nie obsługuje naszych typów, więc tylko gate/up działa.
- **Co spróbować:** `STRATA_EXPDEC_R=2` (default 1), `STRATA_EXPDEC_MINBLK` (default 800), `STRATA_EXPDEC_MINB` (default 4).
- **Nie ruszać:** `STRATA_EXPDEC_DOWN=1` — docs: **~10 % wolniej**. `STRATA_OLD_IQ_MMVQ=1` wyłącza expdec.
- **Priorytet: średni** (tanie A/B, bitwise).

### 2.4 `--mtp-q4 proj` lub `--mtp-q4 all` — zwolnienie VRAM draftu
- **Co:** „opt-in: the draft layer's projections and/or draft head as 4-bit copies". Warstwa draftu to dziś **828 MiB VRAM** (eksperci 675 + dense 111).
- **Dlaczego warto:** zwolnione ~300–400 MiB idzie do cache'u ekspertów (auto-sizing), a draft wpływa tylko na prędkość, nie na treść odpowiedzi.
- **Ryzyko:** niższa akceptacja draftów → mniejszy zysk lub regresja. **Wymaga pomiaru A/B** (patrz `bench_compare.py`).
- **Priorytet: średni-wysoki** (najlepszy stosunek zysku do ryzyka spośród nieprzetestowanych).

### 2.5 `--expert-cache-per-layer`
- **Co:** „give each layer its OWN slots instead of letting the first position take all of them. The default policy fills in arrival order from one shared counter, so 256 slots went to ~26 layers of position 0".
- **Dlaczego warto:** może podnieść hit_rate cache'u ekspertów (dziś 81–93 %).
- **Ryzyko:** zmienia przydział cache'u → **dotyczy zablokowanego obszaru `expert-cache`**, wymaga świadomej decyzji.
- **Priorytet: średni.**

### 2.6 `--mtp-max-t 4` — wymuszenie okna ≤4 dla QSA_ROWS
- **Co:** „cap the MTP's windows at M tokens (0 = `--spec`; longer ones come from suffixes)". `STRATA_QSA_ROWS` działa tylko dla ≤4 queries, a suffix-draft rozciąga okno do 8 → fallback.
- **Kontra:** traci zysk suffix-draftu (okna 6–8 tam, gdzie powtórki są prawdopodobne).
- **Ryzyko:** terytorium `spec`/`mtp` — **zablokowane, wymaga zgody**.
- **Priorytet: niski-średni** (do testu, nie do wdrożenia „na ślepo").

### 2.7 `strata_prefix` (pin checkpointu) — dla wspólnych dokumentów
- **Zysk (docs, Tesla P100):** TTFT **48,6 s → 0,35–0,53 s** dla 64k dokumentu; 149 s → 0,55 s po branchu 100k.
- **Koszt:** checkpoint RAM +804 MiB rezydentnie (6 checkpointów, ~118 MiB każdy).
- **Jak:** `{"messages": 1}` / `{"message": 0, "chars": N}` / `{"tokens": N}` w żądaniu (engine `pin=N`).
- **Uwaga:** prefix cache już daje 84 % reuse, więc zysk dotyczy scenariusza „wiele pytań o ten sam duży dokument".
- **Priorytet: średni, jeśli zespół używa długich wspólnych kontekstów.**

### 2.8 Higiena RAM (ochrona lookupu PLE)
- **Fakt:** shard2 (27 GB, lookup PLE) jest mapowany z SSD; żyje w page cache. RAM available ~7,1 GiB przy progu alarmu 4 GiB.
- **Co:** zamknąć zbędne procesy (~1,4 GB VS Code Insiders, openclaw-gateway 0,3 GB), pilnować buff/cache.
- **Zysk:** brak bezpośredniego — **ochrona przed regresją** (ewikcja → odczyty z SSD).
- **Priorytet: utrzymać stale.**

### 2.9 Niewykorzystane, niski priorytet
- `STRATA_KV_PREFETCH=1` — prefill −4–5 % przy 32–64k, **ale** czasy z prototypu v0.1.38+fork, brak claims o bitwise-parity, zero zysku w dekodie, doc: „Keep draft".
- `--prompt-cache-tail` — dodatkowy checkpoint przy końcu promptu; **brak zmierzonego efektu**, doc: „it is not a universal speed increase". Wymaga dodatniego `--prompt-cache` i `--prompt-cache-every`.
- `STRATA_SCORES_THREAD` (#1825) — prompt path's thread-per-head block scorer, „bitwise the warp kernel's scores"; `=1` włącza niezależnie od progu. Do wypróbowania w prefillu.
- `STRATA_CPU_IQ_ALL_EXACT1=1` (#1415/#1544) — ścieżka CPU IQ. Do testu, bitwise.

### 2.10 Batch slots (`parallel: 2` + `--batch-mtp`) — WDROŻONE 2026-11-09, do pomierzenia

Cel: agenci w tle obsługiwane równolegle zamiast w kolejce one-at-a-time.

**Co już zmienione (oczekuje na restart proxy przez użytkownika):**
- `config.json`: `"parallel": 2` w bloku `strata` + `--batch-mtp` w `engine_args` (backup `config.json.bak-2026-11-09-batch`).
- `llama_proxy.py`: `FIFOTurn` ma pojemność `parallel` (domyślnie 1 jak dawniej); request wymagający przełączenia modelu/backendu dostaje **barrier** — czeka aż wszystkie działające requesty się skończą, po przełączeniu oddaje nadmiarowe permit (`downgrade()`). Testy: `tests/test_fifo_turn.py`.
- Przy starcie proxy zapisze `"parallel": 2` w `strata-iq3_xxs.json`; serwer Straty zamieni to na `--batch 2` (`serve/server.py:2679`).

**Co zmierzyć po restarcie (kolejność):**
1. Log silnika: `INFO batch_slots=N` — silnik nie odmawia, ale „runs what fits in VRAM"; jeśli `batch_slots=1`, eksperyment skończony przed startem.
2. `GET /v1/status` → `concurrency.serving` (dziś: 1).
3. Pojedynczy request: `bench_strata.py batch-single {1..6}` + `bench_compare.py expdec batch-single` — oczekiwana regresja **−3–11 %** (dane QWEN36: 3060 8K −3,5 %, A4000 32K −10,6 %, P100 32K −7 %).
4. Dwa równoległe requesty (dwa terminale, różne prompty): agregat tok/s kontra suma dwóch sekwencyjnych — oczekiwane **0,98–1,15×**.
5. Patrol: hit rate cache'u ekspertów (baseline 88–92 %; spadek < 80 % = drugi session zjadł sloty), `vram_free`, linie „K/V grown", brak „parallel: a request has waited".

**Ryzyka:** drugi session (GDN + QSA K/V + indexer + PLE, ~0,7–2 GiB przy 192k) jest carvingowany z roomu ekspertów — dziś vram_free 943 MiB / nvidia-smi 790 MiB. `--batch-mtp` dokłada ~50 MiB + 35–110 slotów cache'u na draftera. Docs BATCHING: batch „reads more distinct experts from RAM" na kartach, gdzie eksperci nie mieszczą się w VRAM — czyli dokładnie nasza sytuacja.

**Rollback:** `"parallel": 1` (lub usunąć) + wyjąć `--batch-mtp` z `engine_args` w `config.json`, restart proxy. `llama_proxy.py.bak-2026-11-09-batch` to pełna kopia przed zmianą.

**Kontekst decyzji:** agregat +0–15 % kontra −3–11 % latency pojedynczego requestu; agenci są wrażliwi na latency (czekają na każdy tool call). Eksperyment ma odpowiedzieć na pytanie, czy +15 % agregatu jest warte −10 % na każdym kroku agenta.

---

## 3. Odrzucone — nie wracać bez nowego powodu

| Lever | Powód odrzucenia |
|---|---|
| `--kv-resident 32768` | regresja zmierzona 18.10 |
| redukcja kontekstu 196608 → 132k | brak benefitu; kv-grow pożycza tylko 742/8 664 slotów i oddaje po requestie |
| `strata_tune{aux_cpus:1, spec_min_p:0.7}` w opencode.jsonc | no-op w pomiarach (131,6 / 145,5 / 138,6 tok/s w szumie) |
| `--prefill-head-alias` | prefill +125 %, ale **VRAM do 0 MiB podczas dekodu** (konflikt z `--vram-reserve-mib 1216`, vram_free ~790 MiB), wymaga `--short-read 0`, **nie testowany na Linuksie** |
| `STRATA_DISJOINT_ADAPT=1` | wymaga drugiej GPU + helper-share (#854) |
| `STRATA_DMA_BATCH=1` | wymaga `--pcie-mode dma`; docs: „not a demonstrated increase in model tokens per second… does not justify changing the default" |
| `--vram-elastic` | **spowalnia** (44→33 tok/s przy oddaniu 4,3 GiB) i **wyłącza `--kv-grow`** |
| `STRATA_SM70_TABLE` / `STRATA_SM75_PERF` / tabele gfx1103 | inna architektura (Volta/Turing/AMD) |
| `STRATA_ROUTE_TAIL_SKIP` | **zmienia output** (setup.py: „changes the output") — sprzeczne z warunkiem „bez utraty jakości" |
| `--draft-vocab` jako nowy lever | **już aktywne** — draft head nad 106 299 tokenami (`draft_vocab.bin` 425 KB w `mtp/rt`) |
| llama.cpp `llama-bench` do porównania | brak GGUF na dysku; build Vulkan bez CUDA; 125B nie mieści się w 24 GB; `llama-bench` mierzy bez prefix-cache i MTP |

---

## 4. Watch-outs (patrol, nie optymalizacja)

- **vram_free 790 MiB** (nvidia-smi) / 943 MiB (silnik) przy rezerwie 1216. Docs ostrzeżenie: przepełniona karta „can page GPU memory to system RAM (**decode falls to a few tok/s**, then a window never finishes, #2065)". Pierwszy ruch przy problemach: obniżyć `--vram-reserve-mib` do ~1152, albo `Prefer No Sysmem Fallback` dla silnika.
- **RAM available ~7,1 GiB** przy progu 4 GiB.
- **Auto-sizing slotów różni się między startami:** 8 664 / 8 713 / 8 851 — porównania wyników między restartami trzeba traktować ostrożnie.
- **Silnik jest niedeterministyczny między requestami** (ten sam prompt, temp 0, seed 42: 3 identyczne z 4 wyników; rozbieżność po ~510 znakach rozumowania). Testy „bitwise" na end-to-end chat **nie są miarodajne** — dowody wymagają targetów `qsa_rows_bench` / `mmvq_il_parity`.
- **Confound rozgrzewania cache'u ekspertów:** w tym samym stanie dekod rósł z iteracją (iter 1–6: 176,4 → iter 7–14: 186,1, +5,5 %). Pomiary A/B robić parami i z taką samą liczbą iteracji.

---

## 5. Procedura bezpiecznego wdrożenia

1. Backup pliku: `cp plik plik.bak-<data>-<zmiana>`.
2. Jeden lever na raz, minimalny diff.
3. Zmienne środowiskowe `STRATA_*` czytane **przy starcie** → restart silnika (restart wykonuje człowiek; agent działa na tym silniku).
4. Pomiar: `bench_strata.py <label> {1..6}` → `bench_compare.py <stan-bazy> <stan-nowy>`.
5. Kryterium: delta > połowa szerszego spreadu próbek ⇒ „real"; inaczej no-op → wycofać.
6. Progi alarmowe: vram_free < 500 MiB, RAM available < 4 GiB, dekod 512 < 140 tok/s, prefill 16k < 3 500 tok/s, odmowa „exceeds the context".
7. Zapis wyniku: `~/logs/run-<label>-N.csv` + `~/logs/model-compare-<label>-<data>.json`.

---

## 6. Pliki

- Skrypt startowy: `~/Strata/run-iq3_xxs.sh` (backupy: `.bak-2026-11-01`, `.bak-2026-11-01-expdec`)
- Konfiguracja silnika: `~/Strata/strata-iq3_xxs.json` (backupy: `.bak`, `.bak-20261018`, `.bak-2026-11-01`)
- Konfiguracja proxy: `~/VSCWorksapces/llama-proxy/config.json`
- Harnesy: `bench_strata.py`, `bench_compare.py`, `bench_context_scale.py`, `probes/param_probe.py`
- Raport: `bench_results/TECH_TALK_2026-11-01.md`
