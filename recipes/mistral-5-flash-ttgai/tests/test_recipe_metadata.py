import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe
from shared.python.schema import load_schema, validate_recipe

RECIPE_PATH = ROOT / "recipes" / "mistral-5-flash-ttgai" / "recipe.yaml"


class TtgaiRecipeMetadataTests(unittest.TestCase):
    def recipe(self):
        self.assertTrue(RECIPE_PATH.is_file(), "TTGAI recipe metadata is missing")
        return load_recipe(RECIPE_PATH).data

    def test_recipe_is_schema_valid(self):
        data = self.recipe()
        schema = load_schema(ROOT / "recipe.schema.json")
        self.assertEqual(validate_recipe(data, schema), [])

    def test_model_and_engine_are_pinned(self):
        data = self.recipe()
        self.assertEqual(data["id"], "mistral-5-flash-ttgai")
        self.assertEqual(data["status"], "experimental")
        self.assertEqual(
            data["model"],
            {
                "id": "TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300",
                "revision": "ad015955e04c32b54ed38f74f515667fb73bdd0e",
                "license": "mistral-5-ecosystem-open-weight-license",
                "files": 61,
            },
        )
        self.assertEqual(data["engine"]["repository"], "mistral/Mistral5-NemoChonk-Preview")
        self.assertEqual(
            data["engine"]["commit"],
            "16916ca8d880553d3fa46e40715654c1b6d2f2c3",
        )
        self.assertEqual(
            data["engine"]["base_image_digest"],
            "sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63",
        )
        self.assertEqual(data["engine"]["image"], "mistral5-vllm:ttgai-16916ca")

    def test_baseline_launch_and_coherency_are_explicit(self):
        data = self.recipe()
        defaults = data["launch"]["defaults"]
        self.assertEqual(defaults["tensor_parallel_size"], 1)
        self.assertEqual(defaults["max_model_len"], 1048576)
        self.assertEqual(defaults["max_num_seqs"], 128)
        self.assertEqual(defaults["max_num_batched_tokens"], 8192)
        self.assertEqual(defaults["cpu_offload_gb"], 0)
        self.assertEqual(
            defaults["speculative_config"],
            {"method": "mtp", "num_speculative_tokens": 3},
        )
        self.assertEqual(
            defaults["compilation_config"],
            {"max_cudagraph_capture_size": 512},
        )
        self.assertTrue(defaults["enable_prompt_tokens_details"])
        self.assertFalse(defaults["enforce_eager"])
        self.assertNotIn("cpu_offload_params", defaults)

        profiles = {
            profile["id"]: profile
            for profile in data["hardware"]["coherency_profiles"]
        }
        self.assertEqual(profiles["pre-r610-full-coherent"]["status"], "tested")
        self.assertEqual(profiles["pre-r610-full-coherent"]["driver"], "595.99.02")
        self.assertEqual(profiles["pre-r610-full-coherent"]["parameter"], "")
        self.assertEqual(profiles["cdmm"]["status"], "unvalidated")
        self.assertEqual(profiles["cdmm"]["parameter"], "driver")

    def test_recipe_declares_checkpoint_downloader_and_verifier(self):
        data = self.recipe()
        self.assertEqual(
            data["files"].get("download_checkpoint"),
            "scripts/download_checkpoint.py",
        )
        self.assertEqual(
            data["files"].get("verify_checkpoint"),
            "scripts/verify_checkpoint.py",
        )
        self.assertNotIn("offload_patch", data["files"])

    def test_engine_reported_defaults_are_recorded(self):
        data = self.recipe()
        defaults = data["launch"]["engine_defaults"]
        self.assertEqual(defaults["gpu_memory_utilization"], 1.0)
        self.assertEqual(defaults["kv_cache_dtype"], "fp8_ds_mla")
        self.assertEqual(
            defaults["quantization"],
            "mistral_modelopt_mxfp8_mxfp4_mxfp8_routed_experts",
        )
        self.assertTrue(defaults["enable_prefix_caching"])
        self.assertTrue(defaults["enable_chunked_prefill"])
        self.assertEqual(defaults["compilation_mode"], "NONE")
        self.assertEqual(defaults["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertTrue(defaults["use_breakable_cudagraph"])
        self.assertEqual(defaults["max_cudagraph_capture_size"], 512)
        self.assertEqual(defaults["attention_block_size_tokens"], 1984)
        self.assertEqual(defaults["kv_lcm_block_size"], 1984)
        self.assertEqual(len(defaults["cudagraph_capture_sizes"]), 61)
        self.assertEqual(defaults["cudagraph_capture_sizes"][:8], [1, 2, 3, 4, 5, 6, 8, 10])
        self.assertEqual(defaults["cudagraph_capture_sizes"][-1], 512)
        self.assertEqual(len(defaults["prefill_cudagraph_capture_token_sizes"]), 51)
        self.assertEqual(defaults["decode_cudagraph_capture_request_sizes"][-1], 128)
        self.assertEqual(len(defaults["decode_cudagraph_capture_request_sizes"]), 49)
        self.assertEqual(defaults["max_prefill_cudagraph_capture_tokens"], 512)
        self.assertEqual(defaults["max_decode_cudagraph_capture_requests"], 128)
        self.assertIsNone(defaults["max_decode_cudagraph_capture_tokens"])

    def test_file_references_exist(self):
        data = self.recipe()
        recipe_dir = RECIPE_PATH.parent
        for key in (
            "dockerfile",
            "build",
            "build_lock",
            "preflight",
            "start",
            "stop",
            "rollback",
            "verify_checkpoint",
            "download_checkpoint",
            "smoke",
            "needle",
            "benchmark",
            "monitor",
            "container_identity",
        ):
            self.assertTrue((recipe_dir / data["files"][key]).is_file(), key)

    def test_validation_thresholds_are_preserved(self):
        data = self.recipe()
        self.assertEqual(
            data["validation"]["kv_tokens"],
            {"target": 2500000, "rollback_below": 1500000},
        )
        self.assertEqual(
            data["validation"]["required_tests"],
            ["smoke", "needle", "benchmark"],
        )


if __name__ == "__main__":
    unittest.main()
