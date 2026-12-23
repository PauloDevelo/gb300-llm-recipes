# gb300-llm-recipes

Agent-executable inference recipes for NVIDIA DGX Station GB300 systems. The repository provides a versioned recipe contract, shared validation utilities, and recipe-local engine implementations.

The recipes are:

- [`recipes/mistral-5-flash/`](recipes/mistral-5-flash/) for `mistralai/NemoChonk-Flash-422B-A24B-Preview` with 36 GiB expert CPU offload.
- [`recipes/mistral-5-flash-flare/`](recipes/mistral-5-flash-flare/) for the unmodified NemoChonk Flash weights using NVIDIA Flare at commit `22853e754044` (post-v0.7.8) on one GB300, with the validated path serving a locally rebuilt development-signed patched core after the published signed core failed long-context validation.
- [`recipes/mistral-5-flash-ttgai/`](recipes/mistral-5-flash-ttgai/) for the third-party pruned `TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300` derivative, running fully on one B300 with no CPU offload and prompt-token cache details enabled.

## Warning

All three Mistral recipes are **experimental** on one B300. The base model card lists 2xB300 as required hardware. The single-B300 results are measurements from one host, not official support or guaranteed performance. The Flare recipe serves the unmodified base weights through either the published signed core, which fails long-context validation, or a locally rebuilt development-signed community-patched core that is not an official signed release. The TTGAI checkpoint is a publisher-modified derivative with author-reported quality claims.

## Validate a recipe

Install the development dependencies, then run:

```bash
python -m pip install -r requirements-dev.txt
python shared/scripts/validate_recipes.py --recipe mistral-5-flash
```

Omit `--recipe` to validate every discovered recipe. Recipe IDs are explicit and unique.

## Ask an agent to install a recipe

Give the agent this repository and an explicit request such as:

> Install the `mistral-5-flash` recipe on this DGX Station GB300. Follow its preflight and validation requirements, ask before changing any existing lane, and show the sanitized evidence.

The agent must read `AGENTS.md`, `docs/RECIPE_FORMAT.md`, and the selected recipe's own instructions. It must not claim success without the required evidence.

## Add another recipe

See `docs/ADDING_A_RECIPE.md`. Engine-specific files stay inside `recipes/<recipe-id>/`. Only genuinely generic helpers belong in `shared/`.

## Licence and model terms

Original code and documentation are provided under Apache License 2.0. See `LICENSE` and `NOTICE` for upstream and fixture notices. Model weights are not included. The Mistral model licence is included at `recipes/mistral-5-flash/LICENSE-model.md` and linked from the recipe. Review its Model-as-a-Service and revenue clauses before third-party serving.
