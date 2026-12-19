# Mistral 5 Flash Preview recipe

**Status: experimental.** This recipe serves `mistralai/NemoChonk-Flash-422B-A24B-Preview` on one B300, below the model card's 2xB300 required hardware. Results from the reference host are not guaranteed elsewhere.

## Model and licence

- Model revision: `418b84aa0a1f4c912fe220f544f515a44b259389`.
- Engine: `mistral/Mistral5-NemoChonk-Preview` at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`.
- Model licence: [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/418b84aa0a1f4c912fe220f544f515a44b259389/LICENSE.md).

Review the licence before third-party serving. Its Model-as-a-Service and revenue clauses can require a separate agreement. Weights are not included in this repository.

## Validate and install

Install Docker and the `hf` CLI, then run these commands from the repository root. Replace the placeholder paths and GPU UUID with values selected for your host.

```bash
python -m pip install -r requirements-dev.txt
python shared/scripts/validate_recipes.py --recipe mistral-5-flash

export MODEL='/path/to/checkpoint'
export CACHE_DIR='/path/to/cache'
export MISTRAL5_GPU_DEV='<selected-gpu-uuid>'
mkdir -p "$MODEL" "$CACHE_DIR"
```

1. Preflight the host:

   ```bash
   python recipes/mistral-5-flash/scripts/preflight.py --checkpoint-root "$MODEL"
   ```

2. Check the planned download without transferring data. The planned count must be 19:

   ```bash
   python recipes/mistral-5-flash/scripts/download_checkpoint.py --local-dir "$MODEL" --dry-run
   ```

3. Download and verify the checkpoint:

   ```bash
   python recipes/mistral-5-flash/scripts/download_checkpoint.py --local-dir "$MODEL"
   ```

4. Build the pinned engine image and approve its reported identity:

   ```bash
   recipes/mistral-5-flash/scripts/build.sh
   export EXPECTED_IMAGE_DIGEST='<IMAGE_ID-from-build-output>'
   ```

   The build verifies the patch, patched source, uv installer and binary, and critical Python versions. It records direct apt package versions in the build log.

5. Start the lane and enforce image identity and boot acceptance:

   ```bash
   recipes/mistral-5-flash/scripts/start.sh
   ```

   `EXPECTED_IMAGE_DIGEST` must be the exact `sha256:` image ID approved for the lane. New containers run by that immutable ID and are inspected before boot monitoring. Existing containers must pass host preflight and full identity checks for image, GPU UUID, mounts, port, network, and launch arguments before `docker start`. The historical `engine.local_image_digest` is reference-host evidence, not a portable build pin.

6. Run functional and performance validation:

   ```bash
   python recipes/mistral-5-flash/scripts/smoke.py
   python recipes/mistral-5-flash/scripts/needle.py
   python recipes/mistral-5-flash/scripts/benchmark.py --cache-mode both --telemetry --out /path/to/benchmark.json
   ```

The baseline uses maximum model length 1048576, 8 sequences, 36 GiB expert CPU offload, MTP-3, and CUDA graphs. The default acceptance target is 2.5M KV tokens with a 1.5M rollback floor. Ask before stopping an existing lane or using `scripts/rollback.sh`.

## Results and tuning

See `docs/RESULTS.md` for reported measurements and evidence limitations, `docs/TUNING.md` for the reviewed optimization roadmap, and `docs/TROUBLESHOOTING.md` for known failure modes.
