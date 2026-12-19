# Add a recipe

1. Create `recipes/<directory>/` with a unique recipe ID. Do not reuse or rename an existing ID. Directory names and IDs may differ.
2. Add exactly one `recipe.yaml` using `docs/RECIPE_FORMAT.md`. Pin the model and engine revisions, declare the positive model file count, and provide the image name and portable base-image digest.
3. Add recipe-local `AGENTS.md`, implementation files, and tests. Keep engine-specific logic out of `shared/`.
4. Declare explicit hardware and uniquely identified coherency profiles. Mark untested profiles `unvalidated`.
5. Add the required build, preflight, lifecycle, checkpoint, smoke, needle, benchmark, and monitoring files. Add a checkpoint manifest and sanitized evidence. Record fixture provenance and workload metadata.
6. Add tests for metadata, safety behavior, container identity, and recipe-specific validation.
7. Run `python shared/scripts/validate_recipes.py`, `python -m unittest discover -s shared/tests -v`, and `python shared/scripts/run_recipe_tests.py`.
8. Review the complete diff for credentials, private paths, weights, caches, symlinks, non-finite JSON, and unsupported claims before publication.

Automatic discovery fails on missing, misnamed, ambiguous, or symlinked recipe directories and manifests. Validation checks recipe-local file containment, file existence, and evidence hashes. CI runs every discovered `tests/` directory and fails when a recipe has no tests. A second recipe must not require edits to the first recipe or duplicate its engine implementation in shared code.
