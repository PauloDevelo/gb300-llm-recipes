"""Recipe loading, discovery, and repository-content validation."""

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from shared.python.checkpoint import sha256_file


class RecipeError(ValueError):
    """Raised when a recipe cannot be loaded or discovered safely."""


@dataclass(frozen=True)
class Recipe:
    """A loaded recipe and its source location."""

    id: str
    path: Path
    data: dict[str, Any]


def load_recipe(path: Path) -> Recipe:
    """Load one recipe.yaml without constructing arbitrary Python objects."""

    path = Path(path)
    try:
        with path.open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise RecipeError(f"cannot load recipe {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise RecipeError(f"recipe {path} must contain a YAML mapping")
    recipe_id = data.get("id")
    if not isinstance(recipe_id, str) or not recipe_id:
        raise RecipeError(f"recipe {path} requires a non-empty string id")
    return Recipe(id=recipe_id, path=path, data=data)


def discover_recipes(root: Path) -> list[Recipe]:
    """Discover every immediate recipe directory or fail closed."""

    recipes_root = Path(root) / "recipes"
    if not recipes_root.exists():
        return []
    if recipes_root.is_symlink() or not recipes_root.is_dir():
        raise RecipeError("recipes root must be a real directory, not a symlink")

    by_id: dict[str, Recipe] = {}
    for directory in sorted(recipes_root.iterdir(), key=lambda path: path.name):
        if directory.is_symlink():
            raise RecipeError(f"recipe directory {directory.name} must not be a symlink")
        if not directory.is_dir():
            continue
        manifests = [
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.stem.lower() == "recipe"
            and path.suffix.lower() in (".yaml", ".yml")
        ]
        if len(manifests) != 1 or manifests[0].name != "recipe.yaml":
            raise RecipeError(
                f"recipe directory {directory.name} requires exactly one recipe.yaml"
            )
        path = manifests[0]
        if path.is_symlink():
            raise RecipeError(f"recipe manifest {directory.name} must not be a symlink")
        recipe = load_recipe(path)
        previous = by_id.get(recipe.id)
        if previous is not None:
            raise RecipeError(
                f"duplicate recipe id {recipe.id!r} in {previous.path} and {path}"
            )
        by_id[recipe.id] = recipe
    return sorted(by_id.values(), key=lambda recipe: recipe.id)


def _contained_recipe_file(recipe: Recipe, value: Any) -> Path | None:
    if not isinstance(value, str) or not value or "\\" in value:
        return None
    relative = PurePosixPath(value)
    if (
        relative.is_absolute()
        or re.match(r"^[A-Za-z]:", value)
        or ".." in relative.parts
    ):
        return None
    recipe_dir = recipe.path.parent.resolve()
    try:
        resolved = recipe_dir.joinpath(*relative.parts).resolve(strict=True)
        resolved.relative_to(recipe_dir)
    except (OSError, RuntimeError, ValueError):
        return None
    return resolved if resolved.is_file() else None


def validate_repository_recipe(recipe: Recipe) -> list[str]:
    """Validate recipe-local files and evidence without exposing host paths."""

    errors: list[str] = []
    files = recipe.data.get("files")
    if isinstance(files, dict):
        for name, value in files.items():
            if _contained_recipe_file(recipe, value) is None:
                errors.append(
                    f"files.{name} must reference an existing file inside the recipe"
                )

    evidence = recipe.data.get("evidence")
    if isinstance(evidence, list):
        for index, item in enumerate(evidence):
            if not isinstance(item, dict):
                continue
            path = _contained_recipe_file(recipe, item.get("path"))
            if path is None:
                errors.append(
                    f"evidence.{index}.path must reference an existing file inside the recipe"
                )
                continue
            expected = item.get("sha256")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                continue
            try:
                actual = sha256_file(path)
            except OSError:
                errors.append(f"evidence.{index}.sha256 could not be verified")
                continue
            if actual != expected:
                errors.append(
                    f"evidence.{index}.sha256 does not match the file content"
                )
    return sorted(errors)
