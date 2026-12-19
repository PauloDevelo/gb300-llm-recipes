# Optimization roadmap

The baseline already uses `fp8_ds_mla`, prefix caching, GPU utilization 1.0, 16384 batched tokens, breakable CUDA graphs, and 36 GiB expert offload. Treat every item below as an experiment, not a proven win. NVIDIA's DGX Station guide recommends profiling before optimization and reproducible microbenchmarks.

## 1. Reproducible benchmark harness

- Use fixed prompt and sampling manifests with input lengths 1k, 32k, 128k, 512k, and 950k, output lengths, and concurrency C1, C4, and C8.
- Record warm-up runs, repeated trials, medians, raw JSON, TTFT, and steady-state decode ITL/TPOT separately.
- Report cache-cold and cache-warm automatic prefix caching runs. Put a unique nonce at the start of cold prompts.
- Cover code/JSON, summarization/Q&A, and reasoning/prose prompts at fixed sampling settings.
- Record MTP per-draft acceptance, per-position acceptance, and accepted output tokens per verification step.
- Run needle tests at approximately 10%, 50%, and 90% context depth with non-repeating filler.
- Record 1 Hz clocks, power, temperatures, throttle reasons, power-sloshing state, and RTX activity.

## 2. Diagnostic profiling and patch hygiene

- Capture Nsight Systems or equivalent traces at C1 and C8. Separate HBM-resident MoE, UVA-offloaded MoE, attention/trunk work, prefill, decode, and MTP draft versus verification.
- Audit the UVA patch for intended layer names and tensors. The baseline includes scale tensors deliberately. Excluding them is a new experiment, not a preservation requirement.
- Verify that MTP draft layers are not unintentionally offloaded.
- Record ATS/CDMM mode, driver, kernel, page size, NUMA topology, and the attention backend used for MTP verification at long context.
- Do not change sysctl, driver, NUMA, clock, or power settings without explicit approval.

## 3. Joint MTP and offload sweep

Test MTP depths 0, 1, 2, 3, and 4 across C1, C4, and C8. Couple each depth with measured `--cpu-offload-gb` changes. Compare wall-clock throughput, memory, accuracy, and acceptance rather than acceptance alone. Speculative execution can increase the set of experts read from host memory.

## 4. KV-cache experiments

The baseline already reports `fp8_ds_mla`. Do not present a generic FP8 conversion as a new optimization. Any alternative KV dtype must be checked for model and fork compatibility, accuracy, multi-depth needle behavior, and actual memory and throughput changes. Publish measured values rather than estimated savings.

## 5. FlashInfer MoE tactic tuning

Reverify the reported `E=512`, `top_k=10`, `H=1536`, `N=7168` shape and the absence of a tuned tactic table from sanitized logs. Measure HBM-resident and UVA-offloaded layers separately. A tactic that improves HBM GEMMs need not improve host-memory-bound layers.

## 6. HBM overhead trimming

Tune CUDA graph capture sizes, `max_num_seqs`, and `max_num_batched_tokens`. Reclaimed HBM becomes KV capacity unless `--cpu-offload-gb` is explicitly reduced. Claim reduced host traffic only when that reduction and the resulting traffic are measured. Check graph padding and long-prefill regressions.

## 7. Placement, cold start, concurrency, and prefill

- Collect router histograms before choosing layers for offload or hot/cold expert placement.
- Treat `cudaMemAdvise` and selective `w13`/`w2` placement as hypotheses until page alignment, backend support, and asynchronous overlap are verified.
- Separate JIT and compilation cache effects from OS page-cache effects in cold-start tests. Never drop system caches automatically.
- Tune concurrency, chunked prefill, and checkpoint prefetch using the same workload manifest.
- Keep trunk and `lm_head` quantization last and gate adoption on accuracy evaluation.

## Result submission requirements

Include the recipe revision, complete configuration diff, driver and coherency profile, workload metadata, raw trials, medians, telemetry, and accuracy results. Mark hypotheses as hypotheses. Do not publish estimated bandwidth or memory savings as measurements.
