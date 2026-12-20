# Recipes

Each immediate subdirectory with a `recipe.yaml` is discovered automatically. Recipe IDs must be unique across directories.

Agents and users must select a recipe by its explicit ID. Directory order is not a default or recommendation.

Current recipes:

- `mistral-5-flash`: experimental single-B300 Mistral 5 Flash Preview recipe.
- `mistral-5-flash-ttgai`: experimental single-B300 TTGAI pruned MXFP4+MXFP8 Mistral 5 Flash derivative recipe with prompt-token cache details.

See `docs/RECIPE_FORMAT.md` for the contract and `docs/ADDING_A_RECIPE.md` for the contribution checklist.
