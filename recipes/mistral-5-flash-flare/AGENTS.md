# Mistral 5 Flash Flare recipe agent guide

## Scope and pins

This recipe documents two Flare cores derived from the unmodified
`mistralai/NemoChonk-Flash-422B-A24B-Preview` weights at revision
`418b84aa0a1f4c912fe220f544f515a44b259389`.

The published signed baseline is
`local-inference-lab/NemoChonk-Flash-422B-A24B-Preview` at revision
`041c8f11be97f3af4bd101c12e0ed23779aa766f` (the `gb300` revision), core ID
`74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d`,
publisher `local-inference-lab`, signing-key fingerprint
`937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1`. It fails
long-context validation after a prompt snapshot with NVRM Xid 31. The recipe
manifest `evidence/core-manifest.json` and `scripts/download_checkpoint.py`
target this published 66-file package for reproducing the baseline failure.

The validated serving path uses a locally rebuilt, development-signed patched
core. It was rebuilt from the same unmodified base checkpoint with upstream
recipe commit `278bf9468d834b2e1e40c4534d56559966231bf1`
(`local-inference-lab/hyperflare-blackwell-recipes`) plus the public
runtime-only PR #540 diff. Core ID:
`d525620a0e1431da32127a5234654ffce2279a620d763d7a57545e59f0d9d3d9`.
Publisher namespace `local-development`, fingerprint
`41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad`. The local
core package has 62 files and is not hosted on Hugging Face. Its identity is
pinned in `evidence/patched-core.json`. It is not an official signed release,
the upstream PR #540 patch bundle is unmerged, and the producer-side
index-initialization root cause remains open.

The runtime is NVIDIA Flare at `NVIDIA/hyperflare-inference` commit
`22853e7540442a10958619f8ce3394e18d464ea2` (post-v0.7.8), built from source
with Rust `1.94.1`. The runtime image base is
`ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5`.
That Flare commit includes the `MappedHost` graph-copy fix required by the
core's 5.91 GiB mapped-host vision weights.

The cores target one GB300 with 1,048,576-token context, MTP-7 speculation,
Pixtral vision, Mistral tool calling, and up to 64 concurrent requests. The
base model card still lists 2xB300 hardware; treat single-GB300 figures as
recipe measurements and do not describe them as official Mistral or Local
Inference Lab support. The recipe passes `--memory-limit=-2G` by default. On a
clean host the patched core measures 28.13 GiB cache budget, 47,972 KV pages
(3,070,208 tokens), and 352 shared snapshot slots. An earlier boot with about
3.7 GiB of GPU memory retained by host processes measured 24.44 GiB, 40,773
pages, and 299 slots.

## Ordered workflow

1. From the repository root, run
   `python shared/scripts/validate_recipes.py --recipe mistral-5-flash-flare`.
2. Read `recipe.yaml`, `README.md`, and this file. Record the host driver,
   kernel, page size, GPU inventory, total HBM, and `CoherentGPUMemoryMode`.
3. Match the host to an explicit coherency profile. Stop on an unknown
   driver/mode combination and never change the driver or coherency mode.
4. Select the GB300 by UUID and verified ATS capability. Never assume device
   index 0 and never publish the UUID.
5. Choose the core explicitly. Only the locally rebuilt development-signed
   patched core is validated for serving. The published
   `local-inference-lab` core is a reproduction baseline and fails long-context
   checks. For the published baseline, plan with
   `scripts/download_checkpoint.py --plan-only`, require 66 files matching
   `evidence/core-manifest.json`, then download and verify with
   `scripts/verify_checkpoint.py`. For the patched core, rebuild it using
   upstream recipe commit `278bf9468d834b2e1e40c4534d56559966231bf1` plus the
   public PR #540 runtime-only diff, then verify the imported core against
   `scripts/verify_checkpoint.py --manifest evidence/patched-core.json`. Never
   use or commit a production private signing key.
6. Prepare a dedicated trust directory for the selected core. It contains only
   the public publisher profile as `publisher.json` and the trust store as
   `trust.toml` matching the chosen publisher namespace and fingerprint. Pass
   `FLARE_PUBLISHER` and `FLARE_PUBLISHER_FP` to `scripts/start.sh`. The
   defaults match the published `local-inference-lab` baseline; the patched
   core requires `FLARE_PUBLISHER=local-development` and
   `FLARE_PUBLISHER_FP=41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad`.
   Never commit trust files or private keys.
7. Build the runtime with `scripts/build.sh`, record `IMAGE_ID`, and set
   `EXPECTED_IMAGE_DIGEST` explicitly. New containers run by that immutable
   image ID and mount the core cache read-only at `/cores`.
8. Start the lane only through `scripts/start.sh`, run smoke, multi-depth
   needle, quality gate, and benchmark checks, and publish sanitized evidence
   only after passes. The patched core passed smoke, needle, quality,
   reproduction, and the cold/warm concurrency benchmark checks. The
   long-context benchmark suite has not been repeated on the patched core yet.

## Core layout and mounts

- `FLARE_CORE_CACHE` is the host directory mounted read-only at `/cores`.
- `FLARE_CORE_REL` is the exact relative path to `model.safetensors` under the
  cache. Do not use first-match or recursive discovery because several Flare
  cores share the cache root.
- `FLARE_TRUST_DIR` contains `publisher.json` and `trust.toml` and is mounted
  at `/trust`. For the patched core it must contain the public
  `local-development` publisher profile and trust store, not the private
  signing key.
- The runtime image is built from the pinned Flare source commit. Its
  entrypoint is `/usr/bin/flare` from that build, not `/usr/local/bin/flare`,
  the PPA package, or `flare` on the host PATH.
- The runtime is a new image. Do not overwrite or retag the DeepSeek Flare
  image or its container.

## Validation and evidence

- Required checks: smoke, multi-depth needle, deterministic quality gate, and
  the benchmark report. The patched core evidence currently covers smoke,
  needle, quality gate, long-context reproduction, and the cold/warm
  concurrency benchmark. The long-context benchmark suite remains outstanding.
  Record actual measurements rather than copying the publisher README.
- Cache-token reporting uses `usage.prompt_tokens_details.cached_tokens` and
  `created_cache_tokens`. Prefix-cache behavior is page-based. Prompt lengths
  below one page may report zero cached tokens.
- `scripts/start.sh` defaults to `--memory-limit=-2G`. On the recorded host,
  omitting the reserve or using `-1G` fails at Allocate cache with
  `cuMemCreate` `CUDA_ERROR_OUT_OF_MEMORY`. Do not remove or lower the reserve
  without re-measuring boot and KV capacity.
- Do not claim engine metrics that Flare does not publish. Use its `/metrics`
  names and distinguish them from vLLM metrics. Use LiteLLM metrics for
  request-level token, cache, and latency accounting.
- Publish only sanitized JSON evidence with input/output lengths, concurrency,
  sampling settings, and core/runtime pins. Raw logs and caches stay out of
  git.

## Safety rules

- Ask before stopping an existing lane, removing containers, deleting data, or
  changing gateway configuration.
- Ask before changing drivers, coherency, NUMA, power caps, clocks, or system
  caches.
- Use a graceful bounded stop. If GPU memory is not released, stop and report
  instead of relaunching in a loop.
- Never publish credentials, private addresses, hostnames, customer aliases,
  local usernames, GPU UUIDs, private signing keys, or trust-store files.
- Keep model weights, runtime caches, checkpoints, and raw traces out of git.
- Review the Mistral 5 Ecosystem Open-Weight License before third-party serving.
