# Troubleshooting

## Small KV pool after the first boot

The unpatched boot reported 0.82 GiB available KV versus 7.92 GiB required and an estimated maximum model length of 88,320. Packed MXFP4 experts are on `meta` when the generic UVA offloader wraps them. Apply `patches/0001-uva-offload-packed-experts.patch` during the image build and verify the patched file hash before starting.

## Below-floor KV pool

The 24 GiB offload plus MTP-3 configuration produced 1,389,884 KV tokens. This is below the 1,500,000 rollback floor. Do not accept it because of higher throughput. Increase offload, reduce MTP or other memory overhead, and rerun boot acceptance.

## Very low eager throughput

The eager trial produced 8.5 tok/s at C1. Do not use eager mode for the baseline. The accepted configuration uses the pinned engine's breakable CUDA graphs and reports compilation mode NONE.

## OOM, host memory, and swap

Use the recipe-native MXFP4 checkpoint rather than an NVFP4-layout conversion. Watch `MemAvailable`, OOMKilled, and swap growth during loading. Stop on OOM or unexpected swap growth. Encrypted swap can turn an overshoot into thrashing before an OOM kill.

After a crash, poll for GPU memory recovery before any relaunch. A wedged GPU can require a host reboot. Ask before rebooting and never enter an automated relaunch loop.

## Coherency or driver mismatch

The tested baseline is driver 595.99.02 with `CoherentGPUMemoryMode` unset and 64 KiB pages. CDMM on R610 or later is unvalidated in this recipe. Stop on unknown combinations. Do not change driver, coherency, or NUMA settings automatically. Memory totals and allocation behavior differ by mode.

## Wrong GPU selected

A secondary RTX PRO GPU can be present. Select the GB300 by GPU UUID and verified ATS capability, never by assuming index 0. Pass the selected UUID explicitly to the container and keep it out of published evidence.

## Patch or line-ending failures

The pinned upstream file is LF-only. Preserve LF when creating or applying the patch. Zero-context and manually trimmed variants were rejected after apply and hash tests. Use the standard patch and verify the resulting SHA256 `3db3489b78314e05b6ad0a1a72a3a82875dd44b4f43d8dd4d40e81e45ab14783`. CRLF conversion can change the file hash and break application.

## Benchmark contamination and variance

Repeated identical prompts can reuse prefix-cached KV blocks. Use a unique nonce at the start of cold prompts and a fixed prompt for warm runs. Report both. Historical single-trial values can also vary with clocks, thermals, and RTX activity on the shared 1600 W power budget.

## Rollback and memory release

Use a graceful bounded stop. `scripts/rollback.sh` waits for the configured free-memory threshold, 250000 MiB by default. If memory is not recovered, halt for operator investigation. The script never starts another lane automatically.

## Interrupted downloads

Run the dry-run again and confirm the planned count before retrying. If a download was killed or failed mid-run, inspect the HF cache for orphaned downloader locks. Confirm that no download is active before asking to remove stale locks. Do not delete cache directories or locks automatically.

## Conservative preflight thresholds

The default 320 GiB available-memory and 450 GiB free-disk thresholds are conservative starting points, not measured minimums. Override them with `--min-available-gib` and `--min-free-disk-gib` when you have evidence for the target host.

## Licence and support

The model card lists 2xB300 required hardware. Single-B300 serving is experimental. Review the Mistral 5 Ecosystem Open-Weight License, including its Model-as-a-Service and revenue clauses, before third-party serving.
