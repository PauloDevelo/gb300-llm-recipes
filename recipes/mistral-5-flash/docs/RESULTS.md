# Mistral 5 Flash baseline results

## Scope and reproducibility

- Model: `mistralai/NemoChonk-Flash-422B-A24B-Preview` at `418b84aa0a1f4c912fe220f544f515a44b259389`.
- Engine: `mistral/Mistral5-NemoChonk-Preview` at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
- Reference configuration: one B300, driver 595.99.02, 64 KiB pages, pre-R610 full-coherent mode, Grace LPDDR5X over NVLink-C2C.
- Measured on 2026-12-18. This is **experimental** and below the model card's 2xB300 required hardware. It is not official support or a performance guarantee.

The historical throughput files contain **single trial** cells with **no warm-up**, no repeated medians, and no clock or power telemetry. They are **not a reproducible baseline**. Use `scripts/benchmark.py` for new comparisons.

`../build-lock.json` records verified direct artifact hashes and critical Python versions. Cached evidence does not cover every direct apt package version, and transitive Python wheel hashes are not fully locked. The Dockerfile checks the available pins and records apt versions during the build. This is not a bit-for-bit reproducible build claim. The reference local image ID is host evidence, not a portable upstream digest.

## Engine configuration

| Item | Recorded value |
|---|---|
| Explicit launch | TP=1, 1048576 context, 8 sequences, 36 GiB expert offload, MTP-3, no eager mode |
| KV cache | `fp8_ds_mla` |
| Prefix caching | Enabled |
| Chunked prefill | Enabled with 16384 batched tokens |
| GPU memory utilization | 1.0 |
| Compilation | `compilation mode NONE` |
| CUDA graphs | `FULL_AND_PIECEWISE` with breakable capture enabled |
| Decode capture requests | 1, 2, 3, 4, 5, 6, 8 |
| Maximum capture tokens | 8192 |

The engine reports `fp8_ds_mla` and prefix caching in this configuration. `launch.defaults` contains explicit arguments. `launch.engine_defaults` contains values reported by the pinned engine. Do not invent flags merely to restate those defaults.

## Memory and functional validation

| Measurement | Result | Evidence |
|---|---:|---|
| GPU KV cache | 2,722,884 tokens, 2.60x at 1048576 context | `../evidence/boot-final-metrics.json`, source line 323 |
| Available KV memory | 37.73 GiB | Same record, source line 208 |
| Expert CPU offload | 36.09 GiB | Same record, source lines 61-63 |
| Weights and non-torch memory | 207.46 GiB | Same record, source line 320 |
| Peak activation | 4.31 GiB | Same record, source line 320 |
| CUDA graph memory | 6.68 GiB | Same record, source line 320 |
| Smoke | 8/8 passed | `../evidence/smoke-final.json` |
| Historical needle | 949970 prompt tokens, `ZQ7XK4M2`, 99.0 s | `../evidence/needle-final.json` |

The cited boot-log lines are published in `../evidence/boot-final-excerpt.txt`. The historical needle evidence covers one middle-of-context case. New validation must use `scripts/needle.py` for multiple depths and unique non-repeating prompts.

The offload record includes a rounding note. Six displayed 5.58 GiB allocations plus 2.62 GiB sum to 36.10 GiB, while the engine reports 36.09 GiB in total. The values are rounded independently.

## Historical throughput evidence

Recovered workload metadata: 46 prompt tokens, 400 requested output tokens, temperature 0.7, top_p 1.0, low reasoning effort, and concurrency 1, 4, or 8. The original script hash and sampling record are in `../evidence/benchmark-workload.json`. Prefix caching was enabled, but cache state was not recorded. Each value is a single trial, not a median.

| Configuration | C1 tok/s | C4 aggregate tok/s | C8 aggregate tok/s | Evidence |
|---|---:|---:|---:|---|
| Eager, 32 GiB | 8.5 | 32.6 | 64.6 | `../evidence/bench-eager-32gib.json` |
| MTP-3, 24 GiB, below floor | 57.6 | 198.5 | 270.8 | `../evidence/bench-mtp-24gib-below-floor.json` |
| Final run 1 | 50.8 | 189.8 | 250.0 | `../evidence/bench-final-run1.json` |
| Final run 2 | 82.3 | 176.3 | 259.3 | `../evidence/bench-final-run2.json` |

The 24 GiB configuration produced only 1,389,884 KV tokens and fails the 1.5M rollback floor. Its throughput is not an accepted configuration. The accepted 36 GiB configuration exceeds the 2.5M target.

The lane ledger reports 2988 of 6651 draft tokens accepted, approximately 44.9%. The raw counter export is not included, so that figure is reported rather than independently verified here.

## Claim verification

| Claim | Source | Verdict |
|---|---|---|
| Nineteen checkpoint files match the tested revision | Pinned Hugging Face tree and reported size/SHA256 evidence | Verified with zero discrepancies |
| KV pool and memory values | Final boot log SHA256 `2f0bfbb0fbfa...`, cited lines | Verified |
| Smoke 8/8 | `smoke-final.json` | Verified |
| Historical needle result | `needle-final.json` | Verified for one depth only |
| Historical throughput values | Four benchmark JSON files and the original workload script | Values verified, methodology exploratory |
| MTP acceptance 44.9% | Lane ledger only | Unverifiable in this checkout |
| Warm and cold boot times | Lane ledger only | Unverifiable in this checkout |
| Official single-B300 support | Model card requires 2xB300 | Contradicted. This recipe is experimental only |

No section claims that every configuration is healthy. The below-floor row is explicitly rejected. Public evidence files are hashed in `recipe.yaml`. Raw logs are not published, and private values are redacted.
