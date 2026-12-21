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
- `Task 4`: profiling and patch audit complete; torch-profiler summary in
  `evidence/optimization/profiling/`, raw traces host-side.
- `Task 5`: MTP depths 0-4 and graph/seqs sweep complete; MTP-2
  (128 seqs, capture 512) selected. Evidence in
  `evidence/optimization/sweeps/{mtp,graph}/`.
- `Task 6`: prefill 8192 selected; cold-start warm 326 s vs fresh 811 s;
  finalist is MTP-2, 128 seqs, capture 512, 8192 batched tokens. Final
  validation is starting (lane stays running).
- `Task 7` / `Task 8`: source audits complete; no shape-specific tactic
  control and no compatible smaller KV dtype (both recorded as no-go).
- `Task 9`: quality gate, final needle, smoke, and full matrix complete;
  finalist `mistral5-opt-final` is healthy on `:30006` and left running.
  Gateway and autostart unchanged; cutover recommendation below.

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

MTP acceptance in baseline: overall draft acceptance 0.41-0.71 (the 0.41
low is summarize-qa 524288 C1), accepted output tokens per verification step
2.24-3.13, per-position acceptance
(e.g. code-json 1024 C1) `[0.798, 0.669, 0.578]`; summarize-qa/reasoning
positions drop faster (`[0.70, 0.49, 0.33]` and `[0.68, 0.44, 0.30]`).
Higher acceptance correlated with higher code-json throughput; this is a
hypothesis for the MTP sweep, not a causal proof.

## Diagnostic profiling (Task 4)

- Patch audit: `0001-pruned-mxfp4-experts.patch` touches only `moe.py`
  (reads and validates `mxfp4_pruned_experts` per block, picks the pruned
  `intermediate_size`) and `sparse_mqa.py` (`register_backend` explicit class
  path). `0002-enable-prompt-tokens-details.patch` only flips the CLI default
  to `True`. Hashes match `build-lock.json`; no other engine changes.
- Host/engine metadata: driver 595.99.02, pre-R610 full coherent, 64 KiB
  pages, ATS GB300; MTP attention backend is `MISTRAL_SPARSE_MQA`; boot log
  records it "cannot update draft decode metadata in place; falling back to
  rebuilding attention metadata eagerly". Power-sloshing state was not
  available via a validated host method; telemetry only reports the shared
  1600 W budget warning.
- Profiling method ruling: host Nsight Systems 2025.6.3 has no attach
  option for the containerized process and the serving image lacks `nsys`;
  rather than change host/image tooling or privileges, used vLLM's built-in
  torch profiler via `--profiler-config` and `/start_profile`/`/stop_profile`.
  Cost if wrong: traces have torch-profiler kernel timings and names rather
  than Nsight Systems system trace scopes. Raw traces (16 MB, 9 MB, 18 MB)
  stay on the GB300; only the summary is published
  (`evidence/optimization/profiling/`).
- Warm-cache profiling lane boot: 325 s; engine init 147.53 s; KV unchanged
  at 3,729,745 tokens. Captures: C1 1k tokens (3 requests), C1 32k
  (2 requests), C8 1k (2 rounds x 8 requests).

| Kernel category share | C1 1k | C1 32k | C8 1k |
|---|---:|---:|---:|
| Dense GEMM | 38.1% | 40.4% | 28.1% |
| MoE | 32.9% | 28.9% | 49.5% |
| Norm/activation/elementwise | 15.9% | 16.6% | 12.7% |
| GDP/delta/conv | 8.5% | 5.4% | 6.4% |
| Attention | 1.9% | 7.6% | 1.7% |
| Other | 2.5% | 1.2% | 1.5% |
| Sampling | 0.2% | 0.0% | 0.1% |

- Top GPU kernels: FlashInfer CuTe-DSL Blackwell MoE grouped-GEMM (up to
  ~49% at C8), FlashInfer dense block-scaled SM100 GEMM, `nvjet_sm103`,
  `fused_recurrent_gated_delta_rule_fwd_kernel`, `_fused_wide_read_rms_norm`.
  At 32k prefill, `sparse_mqa` attention and DeepGEMM MQA logits appear
  (7.6% attention total) and `cudnn_kernel_cutlass_frost_gdn_*` prefill
  kernels appear.
- Hypotheses (not proven): MoE plus dense GEMM comprise 61-78% of summed
  kernel time, so MTP depth, capture size, and any MoE tactic choice need
  end-to-end wall-clock measurement; attention is small at 1k decode but
  matters for long prefill. Kernel names do not separate MTP draft from
  verification steps; annotations are only `execute_context_*`/`generation_*`.

## MTP and graph sweep (Task 5)

All configs: warm `cache-baseline`, smoke, `screen` profile (reasoning-prose
cold 1024/32768 at C1/C4/C8 plus warm 32768 C1, max_tokens 128, 2 reps + 1
warm-up), 1 Hz telemetry. `screen` used `max_tokens=128`, which often
exhausted during reasoning (`missing_content_requests` = 2 at C1 and 16 at
C8); screen therefore ranks decode throughput, while core/full at 400
measure complete answers (baseline core had one missing of 813 requests).

| MTP depth | Boot s | KV tokens | Smoke | C1 1k | C4 1k | C8 1k | C1 32k | Warm 32k C1 | Draft acc | Per-position (1k C1) | Out/step |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 301 | 5,481,107 | 10/10 | 76.4 | 160.8 | 218.1 | 48.2 | 80.7 | n/a | n/a | n/a |
| 1 | 321 | 4,030,069 | 10/10 | 92.4 | 178.2 | 239.7 | 53.9 | 92.4 | 0.689 | [0.689] | 1.689 |
| **2** | **326** | **3,826,285** | **10/10** | **101.1** | **178.3** | **240.4** | **57.2** | **108.2** | **0.637** | **[0.752, 0.522]** | **2.274** |
| 3 | 326 | 3,729,745 | 10/10 | 96.4 | 176.6 | 239.0 | 53.8 | 98.1 | 0.465 | [0.698, 0.415, 0.283] | 2.396 |
| 4 | 331 | 3,704,968 | 10/10 | 92.2 | 174.8 | 235.8 | 55.9 | 93.0 | 0.381 | [0.673, 0.416, 0.287, 0.149] | 2.525 |

MTP-2 won: depth 1 gains throughput over 0; depth 3/4 gain accepted
output per step (2.40/2.52) and slightly more KV usage but lose C1 and warm
throughput. All depths kept KV >= 3.7M (above 2.5M target) and passed smoke.

Graph/seqs sweep on MTP-2 (`(max_num_seqs, max_cudagraph_capture_size)`):

| Seqs / capture | Boot s | KV tokens | Smoke | C1 1k | C4 1k | C8 1k | C1 32k | Warm 32k C1 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **128 / 512** | 326 | 3,826,285 | 10/10 | **101.1** | 178.3 | 240.4 | 57.2 | 108.2 |
| 64 / 256 | 311 | 4,098,138 | 10/10 | 97.2 | 182.5 | 237.3 | 56.5 | 99.2 |
| 32 / 128 | 301 | 4,183,207 | 10/10 | 98.2 | 178.0 | 241.1 | 56.1 | 108.4 |
| 128 / 256 | 316 | 3,944,643 | 9/10 (vision flake) | 99.7 | 181.6 | 239.9 | 55.5 | 107.6 |

Smaller captures increase KV headroom by up to 357k tokens (+9.3%) but do
not improve wall-clock throughput consistently. Capture configuration
changes the boot-log KV token count meaning and is recorded per config.
MTP-2 with 128 seqs / capture 512 remains the finalist going into Task 6.

**MTP-dependent block size and evidence correction:** the engine attention
block size (and KV LCM block size) is not fixed at 1984; it varied with MTP
depth in boot logs: MTP-0/2 1920, MTP-1 1856, MTP-3 1984, MTP-4 2048;
all graph/prefill/final MTP-2 configs reported 1920. Warm cache p50 values
confirm the block size (32,640 = 17 x 1920; 31,552 = 17 x 1856; 31,744 =
16 x 1984; 30,720 = 15 x 2048; 948,480 = 494 x 1920). The suite originally
stamped the manifest default 1984 into reports; it now accepts
`--block-size-tokens` from the boot log. Affected evidence files carry
`post_run_correction` metadata with corrected block size and recomputed
config hash; cache-eligibility booleans were unchanged because 1024 is below
every observed block size and 32,768+ is above every observed block size.

## Concurrency, prefill, cold start (Task 6)

Prefill/batched-token sweep on MTP-2 128/512 using a `prefill` suite
(screen cells plus summarize-qa cold C1 at 131k/524k/950k):

| Batched tokens | Boot s | KV tokens | Smoke | 32k C1 TTFT/tok/s | 32k C4 | 32k C8 | 131k TTFT | 524k TTFT | 950k TTFT |
|---:|---:|---:|---|---|---|---|---:|---:|---:|
| 4096 | 296 | 4,199,852 | 10/10 | 1.747 s / 50.1 | 5.087 s / 61.2 | 9.046 s / 64.4 | 6.432 s | 28.932 s | 80.327 s |
| **8192** | **321** | **3,826,285** | **10/10** | **1.433 s / 58.7** | **4.138 s / 77.5** | **7.052 s / 84.7** | **5.507 s** | **26.877 s** | **76.560 s** |
| 16384 | 326 | 3,032,918 | 10/10 | 1.470 s / 54.9 | 4.781 s / 77.5 | 7.538 s / 85.0 | 5.121 s | 27.047 s | 77.076 s |

Long-context aggregate tok/s is noisy because variable reasoning length
changes completion tokens across runs; TTFT is the direct prefill metric.
8192 wins overall; 16384 loses 793k KV tokens (still above 2.5M target) for
no consistent TTFT gain. Chunked prefill cannot be disabled for 1M-token
prompts with 8192 batched tokens (a single prompt exceeds the budget).
`enable_prompt_tokens_details` stayed enabled; smoke's cache-hit checks
pass for all configs.

Cold-start test (identical finalist config, no OS cache drop):

| Boot cache | External boot s | Engine init s | KV tokens | Swap used |
|---|---:|---:|---:|---:|
| Persistent warm cache | 326 | 144.99 | 3,826,285 | 3,880 MiB |
| Fresh empty cache dir | 811 | 235.64 | 3,826,285 | 3,880 MiB |

Finalist: MTP-2, 128 seqs, capture 512, batched tokens 8192, CPU offload 0,
1M context, prefix caching, prompt-token details enabled, runtime
`--per-request-spec-decode-metrics summary`. Evidence:
`evidence/optimization/cold-start.json` and
`evidence/optimization/sweeps/prefill/`.

## FlashInfer MoE tactics (Task 7)

- Audit result: `cute_dsl_moe.py` selects tactics from
  `cute_dsl_moe_configs/E=512,top_k=10,H=1536,N={N},device_name=NVIDIA_GB300,dtype=w4a8.json`.
  Checked-in files cover only N=1792 for H=1536 (plus other model shapes);
  the remaining pruned widths (1920-7168) run the default tactic. The only
  alternative is the global `kernel_config.enable_flashinfer_autotune`
  switch, not a shape-specific tactic control.
- Ruling: no supported shape-specific tactic knob exists; no source or
  dependency change was made unattended. Recorded negative result; a
  global-autotune trial or adding a checked-in tactic table is a follow-up
  requiring approval and a rebuild.

## KV cache and HBM headroom (Task 8)

- `MistralSparseMQABackend.supported_kv_cache_dtypes` is limited to
  `auto`, `bfloat16`, and `fp8_ds_mla`. Baseline uses `fp8_ds_mla` (the
  compact 528-byte row format); `auto`/`bfloat16` would use more memory, not
  less. No other KV dtype is compatible with this hybrid GDN/MLA backend;
  no unverified flags, CPU offload, or system settings were changed.
- Baseline measured 3,729,745 KV tokens (3.56x at 1,048,576), 49.64 GiB
  available KV, 197.36 GiB weights/non-torch, 2.5 GiB peak activation,
  6.95 GiB CUDA graph on a 256,703 MiB card. The attention block is
  MTP-dependent (1984 at baseline MTP-3; 1920 at MTP-2). MTP-2 measured 3,826,285 tokens;
  graph configurations measured 3.94-4.18M tokens with lower concurrency/
  capture. No compatible KV change exists to test; recorded as measured no-go.

## Quality gate, final matrix, decision (Task 9)

- Quality gate (`scripts/quality_gate.py`, 7 deterministic temperature-0
  cases at reasoning high): baseline 7/7; finalist 7/7 with **zero
  regressions** against baseline. First baseline attempt was 6/7 due to the
  checker's ASCII-apostrophe bug, fixed and rerun.
- Finalist lane `mistral5-opt-final` on `:30006`: 326 s warm boot, engine
  init 146.12 s, KV 3,826,285 tokens, attention block size 1920, swap
  unchanged 3,880 MiB. Smoke
  10/10, quality gate 7/7 no regressions, needle 3/3 at 950k target
  (`A1B2C3D4`, `ZQ7XK4M2`, `Z9Y8X7W6`; 967,379 / 967,158 / 967,023 tokens;
  80.394 / 79.465 / 79.426 s; all within 0.05 depth tolerance). Lane left
  running and healthy with the finalist config.
- Full matrix (`evidence/optimization/final/bench-full.json`, 11.4 MB,
  corrected config hash `4e697359...`): 84 concurrency cells covering three
  families x five lengths x cold/warm, 1,932 measured + 966 warm-up requests,
  3,164 telemetry samples (0 errors, RTX activity warning present). Cache
  eligibility uses the actual 1920-token block size; evidence carries
  `post_run_correction` from the original 1984 default. 13 measured
  responses were reasoning-only (recorded as `content_missing`).
  Peak full-matrix aggregate: code-json 1024 cold C64 **849.6 tok/s**;
  reasoning-prose 1024 cold C64 659.5 tok/s; summarize-qa 950k cold C1 TTFT
  **76.56 s**; summarize-qa 950k warm C1 cached p50 948,480 tokens, TTFT
  2.14 s, 83.0 tok/s. GB300 telemetry: power 212-1310 W (median 749 W),
  SM clock median 2070 MHz, memory clock 3996 MHz, temperature 39-69 C.
- Baseline vs finalist comparison on the 40 common cells: median aggregate
  throughput ratio 0.99 (range 0.14-1.18; the 0.14 outlier is a long
  completion-token-length artefact at 950k), median TTFT ratio 0.985. Warm
  32768 cells improved up to +18% (summarize-qa C4, reasoning-prose C4);
  cold code-json 1024 was slightly slower (ratio 0.89-0.96). MTP-2 is a
  modest, defensible finalist (screen C1 +4.9% vs MTP-3, +97k KV tokens),
  but gains overlap run-to-run variance. No broad speedup breakthrough was
  found; remaining headroom is global FlashInfer autotune/rebuild and
  independent quality evaluation.

### Cutover recommendation

Gateway/LiteLLM and autostart remain **unchanged**; DeepSeek/Flare stays the
production path and is stopped-but-intact rollback. The finalist lane is
available for direct testing on port 30006 (model `mistral-5-flash`) with
`MTP-2, max_num_seqs=128, max_cudagraph_capture_size=512,
max_num_batched_tokens=8192, cpu_offload_gb=0, per-request spec metrics
summary`. Cutover requires a separate approval because throughput is roughly
flat versus the MTP-3 baseline and the model remains experimental/slower at
concurrency than Flare. If approved, update LiteLLM `mistral-5-flash` /
`gb300-auto` routing, autostart mapping, and `llm-gateway.md` in one change;
do not point marketplace listings at it before licence review.

## Result submission checklist

Include recipe revision, complete configuration diff, driver and coherency
profile, workload metadata, raw trials, medians, telemetry, accuracy results.
Mark hypotheses as hypotheses; do not publish estimated bandwidth or memory
savings as measurements.
