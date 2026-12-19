# Agent guide for GB300 inference recipes

## Select a recipe explicitly

Require an explicit recipe ID from the user. Never guess a recipe, select a default, or treat the newest directory as the intended model. Read `docs/RECIPE_FORMAT.md` before changing the contract or shared code.

## Ordered workflow

1. Run `python shared/scripts/validate_recipes.py --recipe <recipe-id>` from the repository root.
2. Read the selected recipe's actual `recipes/<directory>/recipe.yaml` and recipe-local `AGENTS.md`. Directory names and explicit recipe IDs may differ.
3. Run the recipe preflight. Stop on unsupported hardware, an unknown driver and coherency combination, insufficient resources, or unsafe existing state.
4. Download the pinned checkpoint with the recipe downloader. Require the dry-run planned file count to match the manifest before transfer starts.
5. Verify the checkpoint against the recipe's pinned manifest.
6. Build and start only through the files named by that recipe. Require and verify the explicit image identity specified by the recipe.
7. Run the required smoke, long-context, accuracy, and benchmark checks.
8. Record sanitized evidence and report success only when every required check passes.

## Safety rules

- ask before stopping an existing lane, deleting data, removing containers, or changing gateway configuration.
- Ask before changing drivers, coherency modes, NUMA settings, power caps, clocks, or system caches.
- Select GPUs by GPU UUID and verified capabilities, never by an assumed device index.
- Do not print credentials, tokens, private IP addresses, hostnames, customer aliases, local usernames, or GPU UUIDs into logs or evidence.
- Keep model weights, runtime caches, raw logs, and local environment files out of git.
- If validation fails or GPU memory is not released, stop and report the evidence. Do not enter an automated relaunch loop.

## Repository changes

Keep generic functionality in `shared/`. Keep engine-specific Dockerfiles, patches, launch logic, and model validation inside the selected recipe. Add or update tests before implementation and run both shared and recipe test suites.
