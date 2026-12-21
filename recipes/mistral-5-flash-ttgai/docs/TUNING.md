# Optimization roadmap

The TTGAI baseline runs 100 percent on the GPU: MXFP4 routed experts, MXFP8 dense linears, no CPU offload, `fp8_ds_mla` KV cache, prefix caching, GPU utilization 1.0, 8192 batched tokens, 128 sequences, MTP-3, prompt-token details, and breakable CUDA graphs with capture sizes up to 512. Treat every item below as an experiment, not a proven win. NVIDIA's DGX Station guide recommends profiling before optimization and reproducible microbenchmarks.

## 1. Reproducible benchmark harness

- Use fixed prompt and sampling manifests with input lengths 1k, 32k, 128k, 512k, and 950k, output lengths, and concurrency C1, C4, C8, C16, C32, and C64.
- Record warm-up runs, repeated trials, medians, raw JSON, TTFT, and steady-state decode ITL/TPOT separately.
- Report cache-cold and cache-warm automatic prefix caching runs. Put a unique nonce at the start of cold prompts. Remember that prompts shorter than the 1984-token attention block never hit the prefix cache. Block size is MTP-dependent (1984-token at trial MTP-3; 1920 at MTP-2 finalist); the suite accepts the actual boot-log block with `--block-size-tokens`.
- Cover code/JSON, summarization/Q&A, and reasoning/prose prompts at fixed sampling settings.
- Record MTP per-draft acceptance, per-position acceptance, and accepted output tokens per verification step.
- Run needle tests at approximately 10%, 50%, and 90% context depth with non-repeating filler.
- Record 1 Hz clocks, power, temperatures, throttle reasons, power-sloshing state, and RTX activity.
- Gate any production adoption on independent generative quality checks; the publisher's teacher-forced PPL/KL numbers are not a substitute.

## 2. Diagnostic profiling and patch hygiene

- Capture Nsight Systems or equivalent traces at C1 and C8. Separate MoE, attention/trunk work, prefill, decode, and MTP draft versus verification.
- Audit the publisher's patch (`0001-pruned-mxfp4-experts.patch`): it only reads `mxfp4_pruned_experts` widths in `moe.py` and passes the explicit backend path to `register_backend` in `sparse_mqa.py`. Re-audit any update to the checkpoint or patch.
- Keep the prompt-token-details patch separate; do not conflate it with the pruned-width change.
- Record ATS/CDMM mode, driver, kernel, page size, NUMA topology, and the attention backend used for MTP verification at long context.
- Do not change sysctl, driver, NUMA, clock, or power settings without explicit approval.

## 3. MTP and graph-capture sweep

Test MTP depths 0, 1, 2, 3, and 4 across C1, C4, and C8. Compare wall-clock throughput, memory, accuracy, and acceptance rather than acceptance alone. Tune `max_num_seqs` and `max_cudagraph_capture_size` together: capture sizes up to 512 cover high-concurrency decode with MTP-4, but graph memory and CUDA graph memory (6.95 GiB in the trial) reduce KV headroom. Record any change to the capture configuration because it changes the KV-token meaning of the boot log.

## 4. KV-cache and HBM headroom

The baseline reports `fp8_ds_mla` and 3.57x KV concurrency at 1048576 context on a 256,703 MiB card. The publisher measured on a 275,040 MiB card, so do not assume its KV or concurrency figures transfer. Any alternative KV dtype must be checked for model and fork compatibility, accuracy, multi-depth needle behavior, and actual memory and throughput changes. Publish measured values rather than estimated savings. Do not re-enable CPU offload or add unverified memory flags without approval.

## 5. FlashInfer MoE tactic tuning

The trial log shows FlashInfer CuTe-DSL W4A8 default tactics for the pruned and unpruned shapes, and one shape with a stored tactic table. Verify each distinct shape (`E=512`, `top_k=10`, `H=1536`, `N` from 1792 to 7168) from sanitized logs before proposing a shape-specific tactic. A tactic that improves one width need not improve another.

## 6. Cold start, concurrency, and prefill

- Separate JIT and compilation cache effects from OS page-cache effects in cold-start tests. The trial cold boot took about 14 minutes; warm boots are not recorded in this checkout. Never drop system caches automatically.
- Tune `max_num_seqs`, `max_num_batched_tokens`, and chunked prefill using the same workload manifest.
- Revisit the `enable_prompt_tokens_details` path only with smoke coverage for both streaming and non-streaming usage details.
- Keep any further quantization or expert pruning gated on independent accuracy evaluation.

## Execution status (2026-12-21)

Overnight unattended execution results, evidence, limitations, and the
finalist configuration are recorded in `OPTIMIZATION.md`. Summary:

1. Benchmark harness: manifest-driven `scripts/benchmark_suite.py` with
   `workloads/suite.json` (`screen`, `core`, `full`), three-probe token
   calibration, cold/warm cache assertions, telemetry, and MTP metrics.
2. Profiling: torch-profiler traces at C1 1k, C1 32k, C8 1k; MoE and dense
   GEMM dominate kernel GPU time (61-78%), attention rises to 7.6% at 32k.
3. MTP/graph sweep: MTP-2 with 128 seqs and capture 512 selected; depth 0
   through 4 all booted healthy with KV >= 3.7M tokens. MTP also changes the
   attention block size (1856-2048 tokens; 1920 at the MTP-2 finalist), so
   cache eligibility uses the per-run boot-log block size.
4. KV cache/HBM: no compatible smaller KV dtype for MISTRAL_SPARSE_MQA;
   recorded as measured no-go, with no memory-flag or offload changes.
5. FlashInfer tactics: no shape-specific tactic control found (only global
   autotune or checked-in tables; only N=1792 has a table); no source or
   dependency change made.
6. Prefill/cold start: 8192 batched tokens beat 4096 and 16384; warm boot
   326 s vs fresh cache 811 s, same KV pool and unchanged swap.

## Result submission requirements

Include the recipe revision, complete configuration diff, driver and coherency profile, workload metadata, raw trials, medians, telemetry, and accuracy results. Mark hypotheses as hypotheses. Do not publish estimated bandwidth or memory savings as measurements.
