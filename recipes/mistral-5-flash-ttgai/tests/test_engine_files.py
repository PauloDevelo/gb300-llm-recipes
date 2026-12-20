import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
PATCH_PRUNED = RECIPE / "patches" / "0001-pruned-mxfp4-experts.patch"
PATCH_CACHE = RECIPE / "patches" / "0002-enable-prompt-tokens-details.patch"
BUILD_LOCK = RECIPE / "build-lock.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe


class EngineFileTests(unittest.TestCase):
    def test_dockerfile_pins_build_and_applies_both_patches(self):
        path = RECIPE / "Dockerfile"
        self.assertTrue(path.is_file(), "Dockerfile is missing")
        content = path.read_text(encoding="utf-8")
        ignore = RECIPE / ".dockerignore"
        self.assertTrue(ignore.is_file(), ".dockerignore is missing")
        ignore_content = ignore.read_text(encoding="utf-8")
        self.assertIn("**", ignore_content)
        self.assertIn("!patches/**", ignore_content)
        for marker in (
            "ARG BASE_IMAGE=nvidia/cuda@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63",
            "FROM ${BASE_IMAGE}",
            "ARG ENGINE_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3",
            "ARG UV_VERSION=0.14.0",
            "https://astral.sh/uv/${UV_VERSION}/install.sh",
            'git checkout "${ENGINE_COMMIT}"',
            "COPY patches/0001-pruned-mxfp4-experts.patch /tmp/0001-pruned-mxfp4-experts.patch",
            "COPY patches/0002-enable-prompt-tokens-details.patch /tmp/0002-enable-prompt-tokens-details.patch",
            "patch -d /opt/nemochonk -p1 < /tmp/0001-pruned-mxfp4-experts.patch",
            "patch -d /opt/nemochonk -p1 < /tmp/0002-enable-prompt-tokens-details.patch",
            "ARG PATCHED_MOE_SHA256=a651b6ce55c8b1c33a9447646c213e5d83c1b9a65606b50ba44ccd8e10a8ac52",
            "ARG PATCHED_SPARSE_MQA_SHA256=5f41aeadddebbe572b7c06706ad6a7d6a27c5ff3214d558010fd60afe5ccd7b3",
            "ARG PATCHED_CLI_ARGS_SHA256=8a73efd6a218272f4d10d353ba831059e3c728311e4fec530106eed90371c653",
            "libdw-dev libelf-dev zlib1g-dev libssl-dev",
            'TORCH_CUDA_ARCH_LIST="10.0;10.3"',
        ):
            self.assertIn(marker, content)
        self.assertNotIn("uva-offload", content)
        self.assertNotIn("mxfp4_routed_experts", content)

    def test_build_lock_covers_verified_artifacts_and_states_limitations(self):
        self.assertTrue(BUILD_LOCK.is_file(), "build lock is missing")
        lock = json.loads(BUILD_LOCK.read_text(encoding="utf-8"))
        engine = lock["engine"]
        self.assertEqual(engine["commit"], "16916ca8d880553d3fa46e40715654c1b6d2f2c3")
        patches = {item["path"]: item for item in engine["patches"]}
        self.assertEqual(
            patches["patches/0001-pruned-mxfp4-experts.patch"]["sha256"],
            hashlib.sha256(PATCH_PRUNED.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            patches["patches/0002-enable-prompt-tokens-details.patch"]["sha256"],
            hashlib.sha256(PATCH_CACHE.read_bytes()).hexdigest(),
        )
        sources = {
            item["path"]: item["sha256"]
            for patch in engine["patches"]
            for item in patch["patched_sources"]
        }
        self.assertEqual(
            sources,
            {
                "vllm/models/mistral/mistral_large5/nvidia/moe.py": "a651b6ce55c8b1c33a9447646c213e5d83c1b9a65606b50ba44ccd8e10a8ac52",
                "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py": "5f41aeadddebbe572b7c06706ad6a7d6a27c5ff3214d558010fd60afe5ccd7b3",
                "vllm/entrypoints/common/cli_args.py": "8a73efd6a218272f4d10d353ba831059e3c728311e4fec530106eed90371c653",
            },
        )
        self.assertEqual(
            lock["uv"]["installer_sha256"],
            "1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3",
        )
        self.assertRegex(lock["uv"]["binary_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(
            lock["python"],
            {
                "torch": "2.14.0+cu132",
                "cuda": "13.2",
                "vllm": "0.1.dev1+g16916ca8d",
            },
        )
        self.assertEqual(lock["apt"]["status"], "incomplete")
        self.assertIn("libdw-dev", lock["apt"]["unverified_packages"])
        self.assertIn("transitive Python", lock["scope"])

        content = (RECIPE / "Dockerfile").read_text(encoding="utf-8")
        for marker in (
            "ARG UV_INSTALLER_SHA256=",
            "ARG UV_BINARY_SHA256=",
            "ARG PATCH_PRUNED_SHA256=",
            "ARG PATCH_CACHE_SHA256=",
            "ARG PATCHED_MOE_SHA256=",
            "ARG PATCHED_SPARSE_MQA_SHA256=",
            "ARG PATCHED_CLI_ARGS_SHA256=",
            "ARG EXPECTED_TORCH_VERSION=",
            "ARG EXPECTED_CUDA_VERSION=",
            "ARG EXPECTED_VLLM_VERSION=",
            "sha256sum -c -",
            "git rev-parse HEAD",
            "dpkg-query -W",
        ):
            self.assertIn(marker, content)

    def test_pruned_patch_targets_expected_files_and_preserves_logic(self):
        self.assertTrue(PATCH_PRUNED.is_file(), "pruned-width patch is missing")
        raw = PATCH_PRUNED.read_bytes()
        self.assertNotIn(b"\r", raw)
        patch = raw.decode("utf-8")
        self.assertIn("vllm/models/mistral/mistral_large5/nvidia/moe.py", patch)
        self.assertIn("vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py", patch)
        self.assertIn("mxfp4_pruned_experts", patch)
        self.assertIn("ml5_mxfp4_pruned_v1", patch)
        self.assertIn("moe_intermediate_size", patch)
        self.assertIn("register_backend(", patch)
        self.assertIn("MistralSparseMQABackend.__qualname__", patch)
        self.assertNotIn("mxfp4_routed_experts.py", patch)

    def test_prompt_token_details_patch_sets_default_true(self):
        self.assertTrue(PATCH_CACHE.is_file(), "prompt-token-details patch is missing")
        raw = PATCH_CACHE.read_bytes()
        self.assertNotIn(b"\r", raw)
        patch = raw.decode("utf-8")
        self.assertIn("enable_prompt_tokens_details", patch)
        self.assertIn("+    enable_prompt_tokens_details: bool = True", patch)
        self.assertIn("vllm/entrypoints/common/cli_args.py", patch)

    def test_patches_have_no_private_values(self):
        for path in (PATCH_PRUNED, PATCH_CACHE):
            patch = path.read_text(encoding="utf-8")
            for marker in ("/home/", "/mnt/", "10.0.", "GPU-", "pa" + "ul"):
                self.assertNotIn(marker, patch)

    def test_recipe_points_to_build_lock_and_patches(self):
        data = load_recipe(RECIPE / "recipe.yaml").data
        self.assertEqual(data["files"].get("build_lock"), "build-lock.json")
        self.assertNotIn("offload_patch", data["files"])
        self.assertTrue((RECIPE / "patches" / "0001-pruned-mxfp4-experts.patch").is_file())
        self.assertTrue((RECIPE / "patches" / "0002-enable-prompt-tokens-details.patch").is_file())


if __name__ == "__main__":
    unittest.main()
