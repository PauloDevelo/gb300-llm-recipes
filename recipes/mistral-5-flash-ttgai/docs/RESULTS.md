# TTGAI pruned Mistral 5 Flash trial results

## Scope and reproducibility

- Model: `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` at `ad015955e04c32b54ed38f74f515667fb73bdd0e`, a third-party derivative of `mistralai/NemoChonk-Flash-422B-A24B-Preview`.
- Engine: `mistral/Mistral5-NemoChonk-Preview` at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, with the publisher's pruned-width/backend-registration patch and the prompt-token-details patch.
- Reference configuration: one B300 reporting 256,703 MiB HBM, driver 595.99.02, 64 KiB pages, pre-R610 full-coherent mode (`CoherentGPUMemoryMode` unset).
- Measured on 2026-12-20. This is **experimental** and below the base model card's 2xB300 required hardware. It is not official Mistral support or a performance guarantee.
- The trial host used a fast overlay image built from the cached-token-details image instead of a full rebuild from this Dockerfile. The three patched source file hashes in `../build-lock.json` were verified in that image. No local image digest is recorded as a portable build pin.

The upstream publisher reports quality figures only for teacher-forced full-vocabulary PPL, KL, and top-1 agreement against its own teacher capture. Those quality claims and the publisher's throughput numbers are **author-reported and not independently reproduced** by this recipe. Its measurements used a 275,040 MiB B300, 18 GiB larger than the trial host's 256,703 MiB card.

The throughput file is a **single trial** per cell with **no warm-up**, no repeated medians, and no clock or power telemetry. It is **not a reproducible baseline**. Use `scripts/benchmark.py` for new comparisons.

## Engine configuration

| Item | Recorded value |
|---|---|
| Explicit launch | TP=1, 1048576 context, 128 sequences, 8192 batched tokens, 0 GiB CPU offload, MTP-3, max CUDA graph capture 512, prompt-token details enabled, no eager mode |
| KV cache | `fp8_ds_mla` |
| Attention block size | 1984 tokens (hybrid GDN constraint); KV LCM block size 1984 |
| Prefix caching | Enabled |
| Chunked prefill | Enabled with 8192 batched tokens |
| GPU memory utilization | 1.0 (engine reported; flag not passed) |
| Compilation | `compilation mode NONE` |
| CUDA graphs | `FULL_AND_PIECEWISE` with breakable capture enabled |
| CUDA graph captures | Token sizes 1 to 512 (61 sizes); decode request sizes 1 to 128 (49 sizes) |
| Encoder cache | 8192 image-embedding tokens (0.09 GiB from KV cache) |

The engine reports `fp8_ds_mla`, prefix caching, and the graph sizes in this configuration. `launch.defaults` contains explicit arguments. `launch.engine_defaults` contains values reported by the pinned engine. Do not invent flags merely to restate those defaults.

## Memory and functional validation

| Measurement | Result | Evidence |
|---|---:|---|
| GPU KV cache | 3,739,225 tokens, 3.57x at 1048576 context | `../evidence/boot-metrics.json`, source line 466 |
| Available KV memory | 49.65 GiB | Same record, source line 293 |
| Expert CPU offload | 0 | Explicit launch argument |
| Weights and non-torch memory | 197.35 GiB | Same record, source line 463 |
| Peak activation | 2.5 GiB | Same record, source line 463 |
| CUDA graph memory | 6.95 GiB | Same record, source line 463 |
| Engine init (profile, KV cache, warmup) | 240.39 s | Same record, source line 468 |
| Smoke | 10/10 passed | `../evidence/smoke-final.json` |
| Needle | 949970 prompt tokens, `ZQ7XK4M2`, 79.3 s cold and 1.1 s warm-prefix | `../evidence/needle-cutoff.json`, `../evidence/needle-final.json` |

The cited boot-log lines are published in `../evidence/boot-excerpt.txt`. The boot started at 07:23:58 UTC and `/health` returned 200 at 07:38:33 UTC on cold JIT caches. Host swap use did not increase during the trial (3881 MiB before and after load).

**Pruned widths accepted:** the FlashInfer CuTe-DSL W4A8 tactic log shows the narrowed expert widths at startup (for example N=2560, 5248, 6144, 1920, 5760, 1792, 4224, 2304, 3712, 3328, 3072, 6656, 6272, 7040) alongside the unpruned N=7168 shape; the MoE coverage log lists 36 trunk routed-expert layers and one MTP routed-expert layer. Exact lines are cited in `../evidence/boot-metrics.json`.

**Needle detail:** the first attempt used the script default 64-token cap, was cut off during reasoning (content empty, 64 completion tokens), and is published as `needle-cutoff.json` rather than hidden. The second attempt raised the cap to 256 and returned `ZQ7XK4M2` with 29 completion tokens. That second run reused the exact first prompt, so its 1.1 s elapsed time is a warm-prefix-cache prefill, not a cold prefill. The first attempt's 79.3 s covers the cold 949970-token prefill plus the truncated completion. The trial covers one depth only; use `scripts/needle.py` for multi-depth validation.

**Cache-hit details:** a repeated 3946-token prompt first reported `created_cache_tokens: 1984` and then `cached_tokens: 1984` on both non-streaming and streaming responses. A 1102-token repeat reported zero cached tokens because the hybrid GDN attention block is 1984 tokens; sub-block prompts cannot reuse KV blocks. After the trial workload, engine counters reported `vllm:prefix_cache_queries_total` 1,935,229 and `vllm:prefix_cache_hits_total` 956,288. The MTP counters reported 29,520 accepted of 66,051 draft tokens (44.7%).

The smoke suite covers health, models, non-streaming chat, streaming chat, twice-repeated-prompt cache details (streaming and non-streaming), reasoning high, reasoning max, tool calling, and vision. One earlier low-effort vision run answered "white" instead of "blue"; a retry and four manual colour checks (blue, red, green) were correct, and the recipe smoke script allows one vision retry before failing.

## Historical throughput trial

Workload metadata: 46 prompt tokens, 400 output tokens requested, temperature 0.7, top_p 1.0, low reasoning effort, and concurrency 1, 4, 8, 16, 32, or 64. The script hash, prompt, sampling record, and cache state are in `../evidence/benchmark-workload.json`. Prefix cache hits were zero in every cell because the 46-token prompt is below the 1984-token block size. Each cell is one trial, not a median.

| Concurrency | Aggregate tok/s | Per-user p50 tok/s | Evidence |
|---:|---:|---:|---|
| 1 | 119.9 | 120.19 | `../evidence/bench-run1.json` |
| 4 | 306.7 | 80.31 | Same record |
| 8 | 421.1 | 54.59 | Same record |
| 16 | 596.0 | 40.65 | Same record |
| 32 | 935.0 | 34.95 | Same record |
| 64 | 1,187.9 | 26.69 | Same record |

All 125 requests in the probe succeeded with zero errors, and `cached_tokens` was zero. The sibling Preview recipe's exploratory single-trial runs reported 50.8 to 82.3 tok/s at C1, 176.3 to 189.8 aggregate at C4, and 250.0 to 259.3 aggregate at C8 on the same prompt and sampling settings. Those are different days and configurations, so treat the comparison as directional only.

## Claim verification

| Claim | Source | Verdict |
|---|---|---|
| Sixty-one checkpoint files match the pinned revision | Pinned Hugging Face tree, publisher manifest, and local SHA256 verification | Verified with zero discrepancies (59 upstream entries plus two repository metadata files) |
| Model matches TTGAI derivative with 16 pruned layers and MTP untouched | `params.json` (`mxfp4_pruned_experts`, format `ml5_mxfp4_pruned_v1`, 16 blocks) and boot tactic log | Verified structurally; weight quality not independently evaluated here |
| KV pool and memory values | Trial boot log SHA256 `7686d4572802...`, cited lines | Verified |
| Smoke 10/10 | `smoke-final.json` | Verified |
| Needle result | `needle-final.json` and `needle-cutoff.json` | Verified for one depth and a warm cache; cold prefill timing is approximate |
| Throughput values | `bench-run1.json` and workload metadata | Values verified, methodology exploratory |
| MTP acceptance 44.7% | Trial `/metrics` snapshot recorded in the lane ledger, not in a published raw export | Reported, not independently verifiable from this checkout |
| Publisher quality claims (PPL/KL/top-1) | Publisher model card only | Author-reported, not reproduced |
| Official single-B300 support | Base model card requires 2xB300 | Contradicted. This recipe is experimental only |

**Optimization follow-up (2026-12-21):** an overnight program ran the
`TUNING.md` roadmap and is recorded in [`OPTIMIZATION.md`](OPTIMIZATION.md)
with sanitized evidence under `../evidence/optimization/`. Baseline core
measurements at MTP-3 confirmed 3,729,745 KV tokens and the 1984-token
attention block; the MTP-2 finalist (128 seqs, capture 512, 8192 batched
tokens) measured 3,826,285 KV tokens, a 1920-token attention block,
smoke 10/10, quality gate 7/7 with no baseline regressions, needle 3/3 at
950k target, and an 84-cell full matrix with 3,164 telemetry samples.
Throughput versus baseline was roughly flat overall (median common-cell
throughput ratio 0.99, TTFT 0.985) with warm 32k gains up to +18%; no broad
speedup was found. No gateway, autostart, or host-setting change was made;
Flare remains stopped and intact as rollback and the finalist lane is
running for direct testing.

No section claims that every configuration is healthy. Public evidence files are hashed in `recipe.yaml`. Raw logs are not published, and private values are redacted.
