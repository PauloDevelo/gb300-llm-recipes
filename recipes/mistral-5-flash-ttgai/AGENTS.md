# TTGAI pruned Mistral 5 Flash recipe agent guide

## Scope and pins

Serve the third-party checkpoint `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` at revision `ad015955e04c32b54ed38f74f515667fb73bdd0e` with `mistral/Mistral5-NemoChonk-Preview` at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3`. The checkpoint is a derivative of `mistralai/NemoChonk-Flash-422B-A24B-Preview`; its upstream quality and throughput claims are author-reported and were not independently reproduced by this recipe's trial.

This is an experimental single-B300 configuration below the base model card's 2xB300 requirement. Do not present it as officially supported by Mistral.

## Ordered workflow

1. From the repository root, run `python shared/scripts/validate_recipes.py --recipe mistral-5-flash-ttgai`.
2. Read `recipe.yaml` and collect the actual host driver, kernel, page size, GPU inventory, total HBM, and `/proc/driver/nvidia/params` value for `CoherentGPUMemoryMode`.
3. Match the host to an explicit coherency profile. The tested profile is driver 595.99.02 with the parameter unset (pre-R610 full coherent, 64 KiB pages). CDMM is unvalidated. Stop on an unknown combination and never change the driver or mode automatically.
4. Select the GB300 by GPU UUID and verified ATS capability. Never assume device index 0 and never publish the UUID.
5. Download with `scripts/download_checkpoint.py`. Require the dry-run planned count to equal 61 (59 upstream manifest entries plus `.gitattributes` and `manifest-sha256.json`) before transfer starts, then verify all 61 files against `evidence/checkpoint-manifest.json`.
6. Build and start only through the files named in `recipe.yaml`. Keep model paths, cache paths, port, container name, and GPU UUID parameterized. Record the build's `IMAGE_ID` and set `EXPECTED_IMAGE_DIGEST` explicitly. Run new containers by that immutable ID and verify their full identity before boot monitoring. Before reusing an existing container, rerun preflight and verify its image, GPU UUID, mounts, port, network, and launch arguments with `scripts/container_identity.py`.
7. Run smoke, multi-depth needle, accuracy, and benchmark validation. Record sanitized evidence before claiming success.

## Patches and engine

`patches/0001-pruned-mxfp4-experts.patch` is the publisher's 14-line patch for the Mistral vLLM fork. It reads the per-layer `mxfp4_pruned_experts` widths from `params.json` in `moe.py` and passes the explicit backend class path to `register_backend("MISTRAL_SPARSE_MQA", ...)` in `sparse_mqa.py`. `patches/0002-enable-prompt-tokens-details.patch` sets `BaseFrontendArgs.enable_prompt_tokens_details` to `True` in `cli_args.py`. The launcher also passes `--enable-prompt-tokens-details` so responses carry `usage.prompt_tokens_details.cached_tokens` (driven by the engine's prefix-cache hits).

Do not apply the sibling recipe's UVA offload patch (`0001-uva-offload-packed-experts.patch`). This recipe runs with `--cpu-offload-gb 0`; the patch is for the Preview checkpoint's 36 GiB host-offload configuration and is not part of the TTGAI checkpoint.

## Launch and acceptance

Baseline defaults include TP=1, maximum model length 1048576, 128 sequences, 8192 batched tokens, zero CPU offload, MTP-3, compilation max CUDA graph capture size 512, and prompt-token cache details enabled, with no eager mode. The engine reports compilation mode NONE, so do not claim that torch.compile is enabled.

Explicit arguments live under `launch.defaults`. Log-reported values live under `launch.engine_defaults`, including `fp8_ds_mla` KV cache, prefix caching, chunked prefill, GPU utilization 1.0, FULL_AND_PIECEWISE CUDA graphs with capture sizes up to 512, and the 1984-token attention block size. Do not add unverified flags merely to make those engine defaults explicit.

The default profile targets 2,500,000 KV tokens. Below 1,500,000 KV tokens, stop and roll back rather than claiming success. The trial host reported 256,703 MiB HBM (versus the publisher's 275,040 MiB measurement card) and reached 3,739,225 KV tokens (3.57x at 1,048,576 context). Prompts shorter than the 1984-token KV block cannot hit prefix cache; verify cache-hit details with a repeated prompt longer than one block. Parse the exact startup-log metric and record any MTP, KV-dtype, or capture-size changes that affect its meaning.

## Safety and evidence

- ask before stopping an existing lane, removing containers, deleting data, or changing gateway configuration.
- Ask before driver, coherency, NUMA, power, clock, or system-cache changes.
- Use a graceful bounded stop. If GPU memory is not released, halt and alert instead of relaunching.
- Publish only sanitized logs and results with input length, output length, concurrency, sampling settings, and engine configuration.
- Exclude credentials, private addresses, hostnames, customer aliases, local usernames, and GPU UUIDs.
- Treat third-party checkpoint files as untrusted input: verify every manifest entry and review the publisher's patch before building.
