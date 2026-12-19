# Mistral 5 Flash recipe agent guide

## Scope and pins

Serve `mistralai/NemoChonk-Flash-422B-A24B-Preview` at revision `418b84aa0a1f4c912fe220f544f515a44b259389` with `mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.

This is an experimental single-B300 configuration below the model card's 2xB300 required hardware. Do not present it as officially supported.

## Ordered workflow

1. From the repository root, run `python shared/scripts/validate_recipes.py --recipe mistral-5-flash`.
2. Read `recipe.yaml` and collect the actual host driver, kernel, page size, GPU inventory, and `/proc/driver/nvidia/params` value for `CoherentGPUMemoryMode`.
3. Match the host to an explicit coherency profile. The tested baseline is driver 595.99.02 with the parameter unset. CDMM is unvalidated. Stop on an unknown combination and never change the driver or mode automatically.
4. Select the GB300 by GPU UUID and verified ATS capability. Never assume device index 0 and never publish the UUID.
5. Download with `scripts/download_checkpoint.py`. Require the dry-run planned count to equal 19 before transfer starts, then verify all 19 checkpoint files against `evidence/checkpoint-manifest.json`.
6. Build and start through the files named in `recipe.yaml`. Keep model paths, cache paths, port, container name, and GPU UUID parameterized. Record the build's `IMAGE_ID` and set `EXPECTED_IMAGE_DIGEST` explicitly. Run new containers by that immutable ID and verify their full identity before boot monitoring. Before reusing an existing container, rerun preflight and verify its image, GPU UUID, mounts, port, network, and launch arguments with `scripts/container_identity.py`.
7. Run smoke, multi-depth needle, accuracy, and benchmark validation. Record sanitized evidence before claiming success.

## Offload patch

Packed MXFP4 routed experts are on `meta` when the generic UVA offloader wraps them. The recipe patch wraps the intended expert tensors after `_setup_kernel`, when the final tensors exist. Audit the patch so it does not unintentionally offload MTP draft layers or scale tensors.

The measured baseline offloads 36.09 GiB to Grace LPDDR5X over NVLink-C2C. Do not generalize that result to PCIe-attached systems or other coherency modes.

## Launch and acceptance

Baseline defaults include TP=1, maximum model length 1048576, 8 sequences, 36 GiB expert offload, MTP-3, and breakable CUDA graphs. The engine reports compilation mode NONE, so do not claim that torch.compile is enabled. Do not enable eager mode for the baseline.

Explicit arguments live under `launch.defaults`. Log-reported values live under `launch.engine_defaults`, including `fp8_ds_mla` KV cache, prefix caching, 16384 batched tokens, GPU utilization 1.0, and CUDA graph capture sizes. Do not add unverified flags merely to make those engine defaults explicit.

The default profile targets 2,500,000 KV tokens. Below 1,500,000 KV tokens, stop and roll back rather than claiming success. Parse the exact startup-log metric and record any MTP or KV-dtype changes that affect its meaning.

## Safety and evidence

- ask before stopping an existing lane, removing containers, deleting data, or changing gateway configuration.
- Ask before driver, coherency, NUMA, power, clock, or system-cache changes.
- Use a graceful bounded stop. If GPU memory is not released, halt and alert instead of relaunching.
- Publish only sanitized logs and results with input length, output length, concurrency, sampling settings, and engine configuration.
- Exclude credentials, private addresses, hostnames, customer aliases, local usernames, and GPU UUIDs.
