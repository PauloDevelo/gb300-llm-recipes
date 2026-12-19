# gb300-llm-recipes

Agent-executable inference recipes for NVIDIA DGX Station GB300 systems. The repository provides a versioned recipe contract, shared validation utilities, and recipe-local engine implementations.

The first recipe is [`recipes/mistral-5-flash/`](recipes/mistral-5-flash/) for `mistralai/NemoChonk-Flash-422B-A24B-Preview`.

## Warning

The Mistral recipe is **experimental** on one B300. The model card lists 2xB300 as required hardware. The single-B300 results are measurements from one host, not official support or guaranteed performance.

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
