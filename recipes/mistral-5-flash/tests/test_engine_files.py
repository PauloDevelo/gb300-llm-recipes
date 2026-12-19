import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash"
PATCH = RECIPE / "patches" / "0001-uva-offload-packed-experts.patch"
BUILD_LOCK = RECIPE / "build-lock.json"
UPSTREAM = RECIPE / "tests" / "fixtures" / "mxfp4_routed_experts.16916ca.py"
RELATIVE_TARGET = Path(
    "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py"
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe


class EngineFileTests(unittest.TestCase):
    def test_dockerfile_pins_build_and_applies_patch(self):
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
            "COPY patches/0001-uva-offload-packed-experts.patch /tmp/uva-offload.patch",
            "patch -d /opt/nemochonk -p1 < /tmp/uva-offload.patch",
            "libdw-dev libelf-dev zlib1g-dev libssl-dev",
            'TORCH_CUDA_ARCH_LIST="10.0;10.3"',
        ):
            self.assertIn(marker, content)

    def test_build_lock_covers_verified_artifacts_and_states_limitations(self):
        self.assertTrue(BUILD_LOCK.is_file(), "build lock is missing")
        lock = json.loads(BUILD_LOCK.read_text(encoding="utf-8"))
        self.assertEqual(
            lock["engine"]["commit"],
            "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
        )
        self.assertEqual(
            lock["engine"]["patch_sha256"],
            hashlib.sha256(PATCH.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            lock["engine"]["patched_source_sha256"],
            "3db3489b78314e05b6ad0a1a72a3a82875dd44b4f43d8dd4d40e81e45ab14783",
        )
        self.assertEqual(
            lock["engine"]["upstream_fixture_sha256"],
            hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),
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
            "ARG PATCH_SHA256=",
            "ARG PATCHED_SOURCE_SHA256=",
            "ARG EXPECTED_TORCH_VERSION=",
            "ARG EXPECTED_CUDA_VERSION=",
            "ARG EXPECTED_VLLM_VERSION=",
            "sha256sum -c -",
            "git rev-parse HEAD",
            "dpkg-query -W",
        ):
            self.assertIn(marker, content)

    def test_patch_applies_to_pinned_upstream_and_matches_tested_hash(self):
        self.assertTrue(PATCH.is_file(), "UVA patch is missing")
        self.assertTrue(UPSTREAM.is_file(), "pinned upstream fixture is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / RELATIVE_TARGET
            target.parent.mkdir(parents=True)
            shutil.copy(UPSTREAM, target)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "-C", str(root), "apply", "--check", str(PATCH)],
                check=True,
            )
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "-C", str(root), "apply", str(PATCH)],
                check=True,
            )
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(
                digest,
                "3db3489b78314e05b6ad0a1a72a3a82875dd44b4f43d8dd4d40e81e45ab14783",
            )

    def test_patch_preserves_notice_and_has_no_private_values(self):
        self.assertTrue(PATCH.is_file(), "UVA patch is missing")
        self.assertTrue(UPSTREAM.is_file(), "pinned upstream fixture is missing")
        patch = PATCH.read_text(encoding="utf-8")
        upstream = UPSTREAM.read_text(encoding="utf-8")
        self.assertIn("# SPDX-License-Identifier: Apache-2.0", upstream)
        self.assertIn(
            "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project",
            upstream,
        )
        self.assertIn("self._maybe_uva_offload(layer)", patch)
        self.assertIn('offloader.wrap_modules((layer,), prefix="experts")', patch)
        self.assertIn("@@ -338,6 +338,34 @@", patch)
        self.assertEqual(
            upstream.splitlines()[339].strip(),
            "self.moe_kernel.fused_experts.process_weights_after_loading(layer)",
        )
        self.assertLess(
            patch.index("self.moe_kernel.fused_experts.process_weights_after_loading(layer)"),
            patch.index("self._maybe_uva_offload(layer)"),
        )
        for marker in ("/home/", "/mnt/", "10.0.", "GPU-", "pa" + "ul"):
            self.assertNotIn(marker, patch)

    def test_recipe_points_to_build_lock(self):
        data = load_recipe(RECIPE / "recipe.yaml").data
        self.assertEqual(data["files"].get("build_lock"), "build-lock.json")

    def test_recipe_points_to_minimal_patch(self):
        data = load_recipe(RECIPE / "recipe.yaml").data
        self.assertEqual(
            data["files"]["offload_patch"],
            "patches/0001-uva-offload-packed-experts.patch",
        )


if __name__ == "__main__":
    unittest.main()
