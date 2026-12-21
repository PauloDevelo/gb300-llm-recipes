# Troubleshooting

## Width or shape mismatch at load

The TTGAI checkpoint stores per-layer pruned MoE widths in `params.json` under `mxfp4_pruned_experts` (format `ml5_mxfp4_pruned_v1`, 16 blocks). The pinned Mistral fork needs `patches/0001-pruned-mxfp4-experts.patch` applied to `moe.py` and `sparse_mqa.py`. Verify the patched source hashes in `build-lock.json` during the image build. Without the patch, the loader either ignores the pruned widths or allocates the wrong expert tensor sizes.

Do not apply the sibling Preview recipe's UVA offload patch (`0001-uva-offload-packed-experts.patch`) or `--cpu-offload-params experts`. This checkpoint runs with `--cpu-offload-gb 0`; the packed-expert UVA offload path belongs to the Preview recipe's 36 GiB offload configuration.

## Cached tokens are always zero

The hybrid GDN layers set an MTP-dependent attention block size: 1984 tokens at the trial MTP-3 config (`Setting attention block size to 1984 tokens` in the boot log), 1920 at the MTP-2 finalist, and 1856-2048 across MTP depths 0-4. Prefix-cache hits are counted in whole blocks of the actual size, so prompts shorter than one block report `prompt_tokens_details.cached_tokens: 0` even when prefix caching is enabled. A repeated prompt of roughly 3900 tokens reports `created_cache_tokens: 1984` on the first call and `cached_tokens: 1984` on the second at MTP-3. Confirm both streaming and non-streaming responses with `scripts/smoke.py`, and pass the boot-log block size to `benchmark_suite.py` with `--block-size-tokens`.

If `prompt_tokens_details` is missing entirely, verify `--enable-prompt-tokens-details` is in the container arguments and that `patches/0002-enable-prompt-tokens-details.patch` was applied to `cli_args.py`. Streaming requests need `stream_options: {"include_usage": true}` to receive usage in the final SSE chunk.

## Below-floor KV pool or boot failure on smaller HBM

The publisher reports 5.79M KV tokens at 262K context (22.08x) on a 275,040 MiB B300-class card. The trial host has 256,703 MiB HBM and reached 3,739,225 tokens at 1M context (3.57x, 49.65 GiB available KV). A host with less usable HBM may fall below the 2,500,000 target or the 1,500,000 rollback floor. Use a bounded fallback ladder: lower `max_num_seqs` with a matching `max_cudagraph_capture_size`, then consider `--max-model-len 262144` if the service contract allows it. Do not add unverified memory flags, re-enable CPU offload, or launch an automated relaunch loop. If GPU memory is not released after a failed boot, halt for operator investigation; a reboot needs explicit approval.

## OOM, host memory, and swap

Check `MemAvailable`, OOMKilled, and swap growth during loading. Stop on OOM or unexpected swap growth. Encrypted swap can turn an overshoot into page-out thrashing before an OOM kill. In full-coherent pre-R610 mode, HBM is counted in host `MemTotal`, so a high `MemAvailable` does not by itself prove GPU headroom; read the engine's `Available KV cache memory` and `GPU KV cache size` lines. The trial's zero CPU offload configuration did not increase swap use.

After a crash, poll for GPU memory recovery before any relaunch. A wedged GPU can require a host reboot. Ask before rebooting and never enter an automated relaunch loop. `OOMKilled` in `docker inspect` must be checked along with the exit code.

## Coherency or driver mismatch

The tested baseline is driver 595.99.02 with `CoherentGPUMemoryMode` unset and 64 KiB pages. CDMM on R610 or later is unvalidated in this recipe. Stop on unknown combinations. Do not change driver, coherency, or NUMA settings automatically. Memory totals and allocation behavior differ by mode.

## Wrong GPU selected

A secondary RTX PRO GPU can be present. Select the GB300 by GPU UUID and verified ATS capability, never by assuming index 0. Pass the selected UUID explicitly to the container and keep it out of published evidence.

## Image ID mismatch after build

`scripts/build.sh` passes `--provenance=false` so Docker records an image ID that matches the container image digest used by `scripts/container_identity.py`. If a build produces an attestation manifest list instead, identity verification fails closed. Do not bypass the identity check; rebuild with the recipe script or update the approved digest deliberately.

## Patch or line-ending failures

Both patch files and patched upstream files are LF-only. Preserve LF when creating or editing them. CRLF conversion changes patch and file SHA256 hashes. Use `scripts/build.sh` so both patch hashes and all three patched file hashes are checked before the image is accepted.

## Benchmark contamination and variance

Repeated identical prompts can reuse prefix-cached KV blocks. Use a unique nonce at the start of cold prompts and a fixed prompt for warm runs. Remember that prompts under one MTP-dependent attention block never hit the block-granular prefix cache (1920 tokens at MTP-2; 1984 at MTP-3); report `cached_tokens` to prove the state. Single-trial values can also vary with clocks, thermals, and RTX activity on the shared 1600 W power budget.

Short prompt token counts vary slightly with tokenizer content; the suite calibrates with a three-probe median within 5% instead of rejecting on a single probe. Streaming benchmark requests must set `stream_options.include_usage=true` or vLLM omits `usage`. With `reasoning_effort=low` and a small `max_tokens`, a response can spend the whole budget reasoning and return no content chunks; the harness records `content_missing=true` and `missing_content_requests` rather than crashing. `--per-request-spec-decode-metrics summary` requires speculative decoding enabled; use `SPEC_METRICS=none` when testing MTP depth 0.

## Interrupted downloads

Run the dry-run again and confirm the planned count is 61 before retrying. If a download was killed or failed mid-run, inspect the HF cache for orphaned downloader locks. Confirm that no download is active before asking to remove stale locks. Do not delete cache directories or locks automatically.

## Conservative preflight thresholds

The default 320 GiB available-memory and 220 GiB free-disk thresholds are conservative starting points for this recipe, not measured minimums. Override them with `--min-available-gib` and `--min-free-disk-gib` when you have evidence for the target host.

## Licence and support

The base model card lists 2xB300 required hardware. Single-B300 serving is experimental. Review the Mistral 5 Ecosystem Open-Weight License, including its Model-as-a-Service and revenue clauses, before third-party serving. The TTGAI checkpoint is a third-party derivative; verify its files and review its patch before every rebuild.
