# Mistral 5 Flash on NVIDIA Flare (GB300)

**Status: experimental.** This recipe serves the unmodified
`mistralai/NemoChonk-Flash-422B-A24B-Preview` weights on one DGX Station GB300
for 1,048,576-token context. The published signed `gb300` core failed
long-context validation after a prompt snapshot. The validated serving path
uses a locally rebuilt, development-signed community-patched core. It is not an official
signed release. The results here are measurements from one host, not official
Mistral or Local Inference Lab support.

## Model, cores, and runtime

- Base model: `mistralai/NemoChonk-Flash-422B-A24B-Preview` at
  `418b84aa0a1f4c912fe220f544f515a44b259389`.
- Published signed core (failed baseline):
  `local-inference-lab/NemoChonk-Flash-422B-A24B-Preview` at revision
  `041c8f11be97f3af4bd101c12e0ed23779aa766f` (the `gb300` revision). Core ID:
  `74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d`.
  Publisher: `local-inference-lab` (Local Inference Lab, Inc.), signing-key
  fingerprint `937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1`.
  This package reproduces the long-context failure and is not the validated
  serving path.
- Locally rebuilt patched core (validated serving path): rebuilt from the
  unmodified base checkpoint with upstream recipe commit
  `278bf9468d834b2e1e40c4534d56559966231bf1`
  (`local-inference-lab/hyperflare-blackwell-recipes`) plus the public
  runtime-only PR #540 diff. Core ID:
  `d525620a0e1431da32127a5234654ffce2279a620d763d7a57545e59f0d9d3d9`.
  Publisher namespace: `local-development`, signing-key fingerprint
  `41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad`. The
  local core package has 62 files (221 GiB), is not hosted on Hugging Face, and
  must be rebuilt and signed locally. Its identity record is
  `evidence/patched-core.json`. The upstream PR #540 patch bundle remains
  unmerged and the producer-side index-initialization root cause remains open.
- Runtime: `NVIDIA/hyperflare-inference` commit
  `22853e7540442a10958619f8ce3394e18d464ea2` (post-v0.7.8), built from
  source with Rust `1.94.1`. This commit includes the upstream `MappedHost`
  graph-copy fix required by the core's 5.91 GiB mapped-host vision weights.
  The earlier `flare-inference 0.7.6-1` package fails at `Prepare execution`
  with `cuGraphAddMemcpyNode` `CUDA_ERROR_INVALID_VALUE`.
- Runtime image: built from
  `ubuntu:24.04@sha256:2198e4c65076e9cb0b3d695219df667c0e3b0072da64ca3c2648aca17dcecaf5`.
  Recorded image ID:
  `sha256:be9b4aad8220927574624da5e8a564ac4105cffcae31b349e914999fa4393a0f`.
- Launch reserve and measured capacity: `--memory-limit=-2G`. On a clean host
  the patched core measures a 28.13 GiB cache budget, 47,972 KV pages
  (3,070,208 tokens), and 352 shared snapshot slots. An earlier boot before a
  host reboot measured 24.44 GiB, 40,773 pages (2,609,472 tokens), and 299
  slots because about 3.7 GiB of GPU memory was retained by host processes.
  The publisher's clean-host claim is 3,352,256 tokens (52,379 pages, 384
  slots).
- Model licence: [Mistral 5 Ecosystem Open-Weight License](LICENSE-model.md).
  Review the Model-as-a-Service and revenue clauses before third-party serving.

The cores keep the full original Mistral 5 Flash weights in Flare's prepared
runtime format. This is not the TTGAI-pruned derivative used by the sibling
recipe. Weights and core caches are not included in this repository.

## Validate and install

Run these commands from the repository root. Replace placeholder variables with
host-specific paths and the selected GPU UUID; do not commit them.

```bash
python -m pip install -r requirements-dev.txt
python shared/scripts/validate_recipes.py --recipe mistral-5-flash-flare

export CORE_CACHE='/path/to/flare-cores'
export OFFICIAL_CORE_REL='models/NemoChonk-Flash-422B-A24B-Preview/gb300-tp1-202612220757/model.safetensors'
export PATCHED_CORE_REL='models/mistralai/NemoChonk-Flash-422B-A24B-Preview/gb300-tp1-202612230626/model.safetensors'
export TRANSPORT_CACHE='/path/to/flare-transport-cache'
export FLARE_TRUST_DIR='/path/to/flare-trust'
export FLARE_GPU_DEV='<selected-gpu-uuid>'
export FLARE_PUBLISHER='local-development'
export FLARE_PUBLISHER_FP='41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad'
```

1. Preflight the host and select the GB300 explicitly. Use the `CORE_REL` that
   matches the core you intend to serve (`PATCHED_CORE_REL` for the validated
   path, or `OFFICIAL_CORE_REL` for the published baseline):

   ```bash
   python recipes/mistral-5-flash-flare/scripts/preflight.py \
     --core-cache "$CORE_CACHE" --core-rel "$PATCHED_CORE_REL" \
     --gpu-uuid "$FLARE_GPU_DEV"
   ```

2. Reproducing the published baseline is optional and fails long-context
   validation. The manifest `evidence/core-manifest.json` and the
   `download_checkpoint.py` defaults describe the published 66-file
   `local-inference-lab` package. Its planned file count and hashes must match
   before transfer and `verify_checkpoint.py` validates its core ID and
   publisher fingerprint:

   ```bash
   python recipes/mistral-5-flash-flare/scripts/download_checkpoint.py --plan-only
   python recipes/mistral-5-flash-flare/scripts/download_checkpoint.py \
     --image-digest "$EXPECTED_IMAGE_DIGEST" \
     --core-cache "$CORE_CACHE" \
     --transport-cache "$TRANSPORT_CACHE" \
     --trust-dir "$FLARE_TRUST_DIR"
   python recipes/mistral-5-flash-flare/scripts/verify_checkpoint.py \
     --image-digest "$EXPECTED_IMAGE_DIGEST" \
     --core-cache "$CORE_CACHE" --core-rel "$OFFICIAL_CORE_REL" \
     --trust-dir "$FLARE_TRUST_DIR" \
     --manifest recipes/mistral-5-flash-flare/evidence/core-manifest.json
   ```

3. For the validated patched core, rebuild it locally from the original base
   checkpoint using upstream recipe commit
   `278bf9468d834b2e1e40c4534d56559966231bf1` plus the public PR #540
   runtime-only diff, then sign it with a local development key and place the
   exported core under `CORE_CACHE`. Do not use or commit a production private
   signing key. Prepare a dedicated trust directory containing only the public
   `local-development` publisher profile as `publisher.json` and its trust
   store as `trust.toml`. Verify the imported core against the patched identity
   record:

   ```bash
   python recipes/mistral-5-flash-flare/scripts/verify_checkpoint.py \
     --image-digest "$EXPECTED_IMAGE_DIGEST" \
     --core-cache "$CORE_CACHE" --core-rel "$PATCHED_CORE_REL" \
     --trust-dir "$FLARE_TRUST_DIR" \
     --manifest recipes/mistral-5-flash-flare/evidence/patched-core.json
   ```

4. Build the pinned ARM64 runtime image from the pinned Flare source commit
   and record the approved image ID:

   ```bash
   recipes/mistral-5-flash-flare/scripts/build.sh
   export EXPECTED_IMAGE_DIGEST='<IMAGE_ID from build>'
   ```

5. Start the lane. The container runs by the immutable image ID, mounts the
   core cache read-only at `/cores`, and passes `--memory-limit=-2G` by
   default (`MEMORY_LIMIT` overrides it). `FLARE_PUBLISHER` and
   `FLARE_PUBLISHER_FP` must match the publisher of the core being served. The
   defaults in `start.sh` are the published `local-inference-lab` values; the
   patched core requires the `local-development` values above.

   ```bash
   EXPECTED_IMAGE_DIGEST="$EXPECTED_IMAGE_DIGEST" \
   FLARE_CORE_CACHE="$CORE_CACHE" \
   FLARE_CORE_REL="$PATCHED_CORE_REL" \
   FLARE_TRUST_DIR="$FLARE_TRUST_DIR" \
   FLARE_GPU_DEV="$FLARE_GPU_DEV" \
   FLARE_PUBLISHER="$FLARE_PUBLISHER" \
   FLARE_PUBLISHER_FP="$FLARE_PUBLISHER_FP" \
   recipes/mistral-5-flash-flare/scripts/start.sh
   ```

   Keep `CORE_REL` exact. Several Flare cores can share one cache root, so do
   not substitute recursive or first-match discovery.

6. Run the validation clients against the lane:

   ```bash
   python recipes/mistral-5-flash-flare/scripts/smoke.py --out evidence/smoke.json
   python recipes/mistral-5-flash-flare/scripts/needle.py --out evidence/needle.json
   python recipes/mistral-5-flash-flare/scripts/quality_gate.py --out evidence/quality-gate.json
   python recipes/mistral-5-flash-flare/scripts/benchmark.py --cache-mode both --telemetry --out evidence/benchmark.json
   python recipes/mistral-5-flash-flare/scripts/benchmark_suite.py --profile core --telemetry --out evidence/bench-suite.json
   ```

   The benchmark harness uses the 64-token Flare page size in
   `workloads/suite.json`. The patched core passed smoke, needle, quality, and
   reproduction checks. The cold/warm `benchmark.py` run is recorded in
   `evidence/benchmark.json` and `docs/RESULTS.md`; the long-context
   `benchmark_suite.py --profile core` run has not been repeated yet. Tool
   calling, reasoning, and vision are exercised directly through the
   OpenAI-compatible endpoint.

7. Stop or roll back without automatic relaunch:

   ```bash
   recipes/mistral-5-flash-flare/scripts/stop.sh
   FLARE_GPU_DEV="$FLARE_GPU_DEV" recipes/mistral-5-flash-flare/scripts/rollback.sh
   ```

## Results and limitations

The measured single-GB300 results, sanitized evidence files, and limitations
are in [`docs/RESULTS.md`](docs/RESULTS.md). The cores expose Flare `flare_*`
metrics, not vLLM metrics. Use LiteLLM for request-level token and cache
accounting. Requests shorter than one 64-token page cannot report prefix-cache
hits.
