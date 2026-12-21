# TTGAI Mistral 5 Flash optimization program

Overnight unattended execution of the roadmap in `docs/TUNING.md`, started
2026-12-21 on branch `opt/ttgai-roadmap` from `main` @ `6a8b495`.

## Scope and approvals

- Authorized: stop `dsv41-vllm-flare` for the benchmark window; create, stop,
  and recreate only containers named `mistral5-opt-*`; run the whole night
  without pausing; leave the best healthy TTGAI finalist running on `:30006`
  for Paul to test.
- Out of scope: gateway/LiteLLM changes, autostart changes, deleting models,
  checkpoints, caches, or unrelated containers, and driver/coherency/NUMA/
  power/sysctl changes. No source patches or dependency changes unattended.
- Fallback if no optimized candidate is healthy: start the known-good trial
  container `mistral5-vllm-ttgai`; if that also fails, restore
  `dsv41-vllm-flare`.
- Stop conditions: OOMKilled, swap growth >1024 MiB, KV pool below 1,500,000
  tokens, GPU memory not released after a stop, booking not clear, or a
  repeated unsafe failure. Halt, stop lane, leave a named state and note.

## Ledger

- `Task 1`: branch created. Host snapshot and clean workspace prepared on
  the GB300 under `~/workspaces/llm-serve/mistral-5-flash-ttgai-opt/`.
  Checkpoint 61/61 expected files SHA256-verified. Clean image build failed
  deterministically on the vLLM version assertion; fallback trial overlay
  image verified and used (details below). Preflight, start, smoke baseline.
- `Task 2`: manifest-driven benchmark suite added (commit `0eee4fc`).
- `Task 3`: baseline window running (see below).
- Harness/recipe fixes made with failing tests first:
  - `preflight.py`: Linux `os.sysconf("SC_PAGE_SIZE")` page-size lookup.
  - `container_identity.py`: read `StopTimeout` from `Config` (real Docker
    inspect shape).
  - `benchmark_suite.py`: three-probe median token calibration for short
    prompts.
  - `benchmark.py`: request `stream_options.include_usage` in SSE requests.
  - `benchmark.py`/shared summary: record reasoning-only responses with
    `content_missing=true` and `missing_content_requests` instead of aborting.
- `Task 4` through `Task 9`: pending.

## Host profile (sanitized)

| Item | Value |
|---|---|
| GPU | NVIDIA GB300, 256,703 MiB HBM, ATS |
| Driver / kernel | `595.99.02`, `7.0.0-1024-nvidia-64k` |
| Page size | 65,536 bytes |
| Coherency | `CoherentGPUMemoryMode: ""` (pre-R610 full coherent, tested profile) |
| NUMA | 9 nodes reported; node 0 506,308 MB, node 1 255,488 MB |
| Host memory | 780,079,552 kB total at start |
| Swap | `SwapTotal` 134,217,664 kB; 3,880 MiB used before and after baseline |
| Disk | root 599-613G free; model disk 249G free, never used for caches |
| Booking | active `{}`, frozen `[]`, scrub `blocked: false` |
| Flare stop | `docker stop -t 120`: exited 0, OOMKilled false, GPU released to 2,572 MiB used |

## Checkpoint and build

- Model: `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` at
  `ad015955e04c32b54ed38f74f515667fb73bdd0e`, 61 files.
- `verify_checkpoint.py`: all 61 expected files matched SHA256; strict
  result `ok=false` solely because 125 pre-existing Hugging Face downloader
  metadata/lock files exist under `.cache/huggingface/`. Left untouched;
  no model data deleted.
- Clean build (`mistral5-vllm:ttgai-16916ca-opt`) compiled for ~40 minutes
  and failed the Dockerfile version assertion: patched tree reports
  `0.1.dev1+g16916ca8d.d20261221` vs pin `0.1.dev1+g16916ca8d`.
  Deterministic dirty-tree suffix; a repeat would spend another 40+ min on
  the same failure.
- Ruling: use the documented trial overlay fallback
  `localhost/mistral5-vllm:16916ca-ttgai-pruned`
  (`sha256:03f022afc062dbb0f9ed41da8b5d2e45ae1bf0291d7763e7a8cc4bf7f2b92c44`)
  and verify its patched sources. Verified hashes match `build-lock.json`:
  moe.py `a651b6ce...`, sparse_mqa.py `5f41aead...`, cli_args.py
  `8a73efd6...`. Follow-up: pin `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_VLLM`
  in the Dockerfile for a clean rebuild. Cost if wrong: the run measures
  the same engine sources via the trial overlay rather than a fresh image.
- Optimization runs add `--per-request-spec-decode-metrics summary` so
  benchmark responses carry MTP acceptance fields. This runtime override is
  recorded in each config block; the recipe default stays unchanged.

## Baseline (2026-12-21)

- Lane: `mistral5-opt-baseline`, image overlay above, fresh `cache-baseline`,
  TP=1, max_model_len 1,048,576, seqs 128, batched tokens 8192, CPU offload 0,
  MTP-3 (`num_spec_tokens=3`), max CUDA graph capture 512, prefix caching,
  prompt-token details enabled, `spec_metrics=summary`, no eager mode.
- Cold boot: 842 s external; engine init 242.82 s; healthy.
- KV pool: **3,729,745 tokens** (3.56x at 1,048,576), 49.64 GiB available
  KV; attention block / KV LCM block size 1984; extended KV 1967 blocks
  (31.18 GiB). Weights + non-torch 197.36 GiB, peak activation 2.5 GiB,
  CUDA graph 6.95 GiB. Swap before/after 3,880 MiB.
- Smoke: 9/10. Vision failed both attempts (`white`, `gray` for a blue
  image); all text, cache-hit, reasoning, and tool-call checks passed.
  This is the known intermittent vision color flake from the trial.
- Needle (950k target, depths 0.1/0.5/0.9, max_tokens 256): 3/3 passed.
  - depth 0.1: 965,926 prompt tokens, 80.274 s, found `A1B2C3D4`
  - depth 0.5: 965,560 prompt tokens, 79.028 s, found `ZQ7XK4M2`
  - depth 0.9: 966,323 prompt tokens, 79.173 s, found `Z9Y8X7W6`
- Core benchmark suite: **complete**, 42 cells, 1,282 telemetry samples,
  0 errors, `ok=true`; raw report in
  `evidence/optimization/baseline/bench-core.json` (3.85 MB).
- Quality gate: **7/7 passed** at temperature 0, reasoning high:
  json-schema, factual-year, arithmetic, reasoning-minutes, format-ready,
  refusal-wifi, tool-weather (`evidence/optimization/baseline/quality-gate.json`).
  Initial run was 6/7 due to a checker apostrophe bug; not a model failure.
- Telemetry warning recorded: RTX PRO 2000 activity was detected (shared
  1600 W budget); GB300 power draw median 1,083.9 W, max 1,320.1 W; SM clock
  median 2,070 MHz; GPU temperature 37-70 C.
- One reasoning-only response (no final content chunks) occurred in
  `code-json` 1024 cold C8; recorded via `missing_content_requests: 1`.

### Baseline throughput (median aggregate completion tok/s / median TTFT s)

Cold cache, 1024 and 32768 targets:

| Family | Length | C1 | C4 | C8 |
|---|---:|---|---|---|
| code-json | 1024 | 150.94 / 1.688 | 287.91 / 3.619 | 414.18 / 5.247 |
| summarize-qa | 1024 | 95.96 / 1.101 | 175.54 / 2.370 | 234.55 / 3.678 |
| reasoning-prose | 1024 | 120.93 / 1.782 | 246.67 / 3.552 | 339.05 / 5.216 |
| code-json | 32768 | 106.09 / 2.812 | 174.68 / 7.771 | 191.49 / 12.813 |
| summarize-qa | 32768 | 70.05 / 2.146 | 84.95 / 6.141 | 95.56 / 11.394 |
| reasoning-prose | 32768 | 80.02 / 2.690 | 134.55 / 7.276 | 157.53 / 13.099 |

Warm cache, 32768 target (cached_tokens p50 = 31,744 = 16 x 1984 blocks):

| Family | C1 | C4 | C8 |
|---|---|---|---|
| code-json | 151.99 / 1.750 | 293.20 / 3.568 | 395.13 / 5.309 |
| summarize-qa | 114.33 / 1.106 | 191.16 / 2.517 | 269.91 / 3.871 |
| reasoning-prose | 122.93 / 2.596 | 241.44 / 3.662 | 344.26 / 5.327 |

Warm cache at 1024 tokens is cache-ineligible (below the 1984-token block):
`cached_tokens_p50 = 0`; throughput was within noise of cold.

Long context (cold C1) and high concurrency (cold, reasoning-prose 32768):

| Cell | Aggregate tok/s | TTFT s | TPOT s |
|---|---:|---:|---:|
| summarize-qa 131072 C1 | 28.12 | 5.909 | 0.0166 |
| summarize-qa 524288 C1 | 1.764 | 26.822 | 0.0170 |
| summarize-qa 950000 C1 | 3.387 | 78.024 | 0.0172 |
| reasoning-prose 32768 C16 | 182.05 | 23.098 | 0.0379 |
| reasoning-prose 32768 C32 | 201.51 | 40.717 | 0.0429 |
| reasoning-prose 32768 C64 | 216.06 | 64.597 | 0.2820 |

MTP acceptance in baseline: overall draft acceptance 0.47-0.71, accepted
output tokens per verification step 2.42-3.13, per-position acceptance
(e.g. code-json 1024 C1) `[0.798, 0.669, 0.578]`; summarize-qa/reasoning
positions drop faster (`[0.70, 0.49, 0.33]` and `[0.68, 0.44, 0.30]`).
Higher acceptance correlated with higher code-json throughput; this is a
hypothesis for the MTP sweep, not a causal proof.

## Diagnostic profiling (Task 4)

Pending.

## MTP and graph sweep (Task 5)

Pending.

## Concurrency, prefill, cold start (Task 6)

Pending.

## FlashInfer MoE tactics (Task 7)

Pending.

## KV cache and HBM headroom (Task 8)

Pending.

## Quality gate, final matrix, decision (Task 9)

- Quality gate added: `scripts/quality_gate.py` (7 deterministic
  temperature-0 cases: JSON schema, factual year, arithmetic, multi-step
  reasoning, exact format, refusal safety, tool-call schema).

Pending runs and final decision.

## Result submission checklist

Include recipe revision, complete configuration diff, driver and coherency
profile, workload metadata, raw trials, medians, telemetry, accuracy results.
Mark hypotheses as hypotheses; do not publish estimated bandwidth or memory
savings as measurements.
