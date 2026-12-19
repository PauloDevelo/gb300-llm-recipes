# Recipe format

Every recipe is an immediate `recipes/<directory>/recipe.yaml` file validated by `recipe.schema.json` using JSON Schema Draft 2020-12. Discovery fails on missing, misnamed, ambiguous, or symlinked recipe directories and manifests. A broken directory cannot be ignored while CI remains green.

## Required identity and pins

- `schema_version`: currently `1`.
- `id`: a unique lowercase ID using letters, digits, and hyphens. Directory names and IDs may differ.
- `status`: `experimental`, `validated`, or `deprecated`.
- `model`: model ID, full 40-character revision, licence identifier, and a positive declared file count.
- `engine`: engine type, source repository, full commit, image name, and portable `base_image_digest`.
- `hardware`: platform and explicit, uniquely identified `coherency_profiles`.
- `launch`: explicit `defaults`, log-reported `engine_defaults`, and required flags. Start scripts reproduce the explicit defaults. Engine defaults are evidence from the pinned engine, not a reason to invent unverified flags.
- `files`: recipe-local implementation and evidence paths. Build, preflight, start, stop, rollback, checkpoint download and verification, smoke, needle, benchmark, and boot monitoring paths are required. Recipe-specific helpers such as `container_identity` and `offload_patch` are optional.
- `validation`: KV thresholds and required tests.

Revisions and commits must be full pins. Do not use a moving branch as the tested revision. `base_image_digest` is a portable upstream pin. `local_image_digest` is optional reference-host evidence and is not a promise that another build will produce the same image ID. Start scripts must require an explicit expected image ID, run new containers by that immutable ID, and verify the complete container identity before starting or monitoring it.

## Coherency profiles

`coherency_profiles` records the driver, `CoherentGPUMemoryMode` parameter value, and validation status for each supported configuration. IDs must be unique. Interpret the parameter together with the driver branch. The same unset value can have different memory-accounting behavior on different driver generations.

The current schema knows `pre-r610-full-coherent` and `cdmm`. The former requires an exact pre-610 driver and an unset parameter. The latter requires the `driver` parameter and a driver floor of 610 or newer. Add a new profile deliberately, with evidence, rather than weakening validation. Unknown combinations stop preflight for operator review.

## Shared and recipe-local code

Shared code implements recipe discovery, schema validation, checkpoint hashing, strict JSON handling, HTTP helpers, benchmarking utilities, telemetry validation, and sanitization. Recipe-local code owns engine Dockerfile contents, patches, launch flags, device selection, cache mounts, container identity, startup-log parsing, and model-specific validation.

Do not move engine-specific behavior into `shared/` merely to reduce repetition.

## Paths and evidence

All `files` and `evidence` paths must be relative paths inside the recipe. Absolute paths, Windows drive paths, backslashes, and `..` traversal are rejected. Resolved containment, file existence, and evidence hashes are validated relative to each recipe, not the caller's working directory.

Checkpoint destinations are checked for symlink components and unexpected existing content before dry-run and transfer. Manifest counts must be positive and agree with the entries and the recipe's declared model file count.

Evidence must be sanitized and tied to the recipe revision. JSON parsing and serialization reject NaN and infinity. Performance claims need input length, output length, concurrency, sampling parameters, and the relevant engine configuration. Never publish credentials, private addresses, hostnames, customer aliases, local usernames, or GPU UUIDs.
