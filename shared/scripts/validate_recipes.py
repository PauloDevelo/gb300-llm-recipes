#!/usr/bin/env python3
"""Validate one or all repository recipes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import (
    RecipeError,
    discover_recipes,
    validate_repository_recipe,
)
from shared.python.schema import SchemaError, load_schema, validate_recipe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--recipe", help="validate only this explicit recipe ID")
    args = parser.parse_args(argv)

    try:
        recipes = discover_recipes(args.root)
        if args.recipe is not None:
            recipes = [recipe for recipe in recipes if recipe.id == args.recipe]
            if not recipes:
                raise RecipeError(f"recipe {args.recipe!r} not found")
        if not recipes:
            raise RecipeError("no recipes found")
        schema = load_schema(args.root / "recipe.schema.json")
    except (RecipeError, SchemaError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2

    failed = False
    for recipe in recipes:
        errors = validate_recipe(recipe.data, schema)
        errors.extend(validate_repository_recipe(recipe))
        if errors:
            failed = True
            for error in errors:
                print(f"ERROR {recipe.id}: {error}", file=sys.stderr)
        else:
            print(f"OK {recipe.id}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
