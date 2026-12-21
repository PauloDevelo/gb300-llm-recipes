# TTGAI pruned Mistral 5 Flash recipe

**Status: experimental.** This recipe serves the third-party pruned checkpoint `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` on one B300, below the base model card's 2xB300 required hardware. It is a derivative of `mistralai/NemoChonk-Flash-422B-A24B-Preview`, not an official Mistral release. Results from the reference host are not guaranteed elsewhere.

## Model and licence

- Model revision: `ad015955e04c32b54ed38f74f515667fb73bdd0e`.
- Engine: `mistral/Mistral5-NemoChonk-Preview` at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
- Model licence: [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300/blob/ad015955e04c32b54ed38f74f515667fb73bdd0e/LICENSE.md). The licence text is included at `LICENSE-model.md`.

Review the licence before third-party serving. Its Model-as-a-Service and revenue clauses can require a separate agreement. Weights are not included in this repository.

The checkpoint prunes dead neurons on 16 early MoE layers (`L05` to `L40`), quantizes 409 dense linears to MXFP8, and keeps every routed expert: 20 late MoE layers (`L42` to `L86`) and all MTP routed experts stay at width 7168. Treat the publisher's quality claims (teacher-forced PPL/KL/top-1 agreement) as author-reported until independently reproduced.

## Validate and install

Install Docker and the `hf` CLI, then run these commands from the repository root. Replace the placeholder paths and GPU UUID with values selected for your host.

```bash
python -m pip install -r requirements-dev.txt
python shared/scripts/validate_recipes.py --recipe mistral-5-flash-ttgai

export MODEL='/path/to/checkpoint'
export CACHE_DIR='/path/to/cache'
export MISTRAL5_GPU_DEV='<selected-gpu-uuid>'
mkdir -p "$MODEL" "$CACHE_DIR"
```

1. Preflight the host:

   ```bash
   python recipes/mistral-5-flash-ttgai/scripts/preflight.py --checkpoint-root "$MODEL"
   ```

2. Check the planned download without transferring data. The planned count must be 61:

   ```bash
   python recipes/mistral-5-flash-ttgai/scripts/download_checkpoint.py --local-dir "$MODEL" --dry-run
   ```

3. Download and verify the checkpoint:

   ```bash
   python recipes/mistral-5-flash-ttgai/scripts/download_checkpoint.py --local-dir "$MODEL"
   ```

4. Build the pinned engine image and approve its reported identity:

   ```bash
   recipes/mistral-5-flash-ttgai/scripts/build.sh
   export EXPECTED_IMAGE_DIGEST='<IMAGE_ID-from-build-output>'
   ```

   The build applies two patches: the TTGAI pruned-width and backend-registration patch, and the prompt-token-details patch. It verifies each patch, the three patched source files, the uv installer and binary, and critical Python versions. It records direct apt package versions in the build log. `--provenance=false` keeps the image ID equal to the config digest used by container identity checks.

5. Start the lane and enforce image identity and boot acceptance:

   ```bash
   recipes/mistral-5-flash-ttgai/scripts/start.sh
   ```

   `EXPECTED_IMAGE_DIGEST` must be the exact `sha256:` image ID approved for the lane. New containers run by that immutable ID and are inspected before boot monitoring. Existing containers must pass host preflight and full identity checks for image, GPU UUID, mounts, port, network, and launch arguments before `docker start`.

6. Run functional and performance validation:

   ```bash
   python recipes/mistral-5-flash-ttgai/scripts/smoke.py
   python recipes/mistral-5-flash-ttgai/scripts/needle.py
   python recipes/mistral-5-flash-ttgai/scripts/benchmark.py --cache-mode both --telemetry --out /path/to/benchmark.json
   python recipes/mistral-5-flash-ttgai/scripts/benchmark_suite.py --profile core --telemetry --out /path/to/suite.json
   python recipes/mistral-5-flash-ttgai/scripts/quality_gate.py --out /path/to/quality-gate.json
   ```

   `benchmark_suite.py` uses the fixed manifest `workloads/suite.json`
   (`screen`, `core`, and `full` profiles), per-family calibrated prompts,
   cold/warm prefix-cache assertions around the MTP-dependent attention block
   passed with `--block-size-tokens` from the boot log (1984 tokens at trial
   MTP-3, 1920 at the MTP-2 finalist), MTP per-position acceptance fields, and
   streaming usage and 1 Hz telemetry checks. `quality_gate.py`
   runs fixed temperature-zero checks and can compare against a saved
   baseline report with `--baseline`.

The baseline uses maximum model length 1048576, 128 sequences, 8192 batched tokens, no CPU offload, MTP-3, compilation max CUDA graph capture size 512, and `--enable-prompt-tokens-details`. The default acceptance target is 2.5M KV tokens with a 1.5M rollback floor. Ask before stopping an existing lane or using `scripts/rollback.sh`.

**Cache-hit details:** OpenAI responses carry `usage.prompt_tokens_details.cached_tokens` and `created_cache_tokens`. The hybrid GDN layers set an MTP-dependent attention block size (1920 tokens at the MTP-2 finalist; 1984 at trial MTP-3; 1856-2048 across MTP depths 0-4), so prompts shorter than one block cannot hit the prefix cache and report `cached_tokens: 0`. Smoke checks use a ~3900-token repeated prompt to exercise both streaming and non-streaming cache hits.

## Results and tuning

See `docs/RESULTS.md` for the trial measurements and evidence limitations, `docs/OPTIMIZATION.md` for the overnight optimization program, finalist configuration, measured sweeps, and remaining limitations, `docs/TUNING.md` for the reviewed optimization roadmap, `docs/TROUBLESHOOTING.md` for known failure modes, and `docs/MONITORING.md` for metrics and evidence collection.
