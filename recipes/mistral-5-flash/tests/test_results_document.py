import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shared.python.recipes import load_recipe


class ResultsDocumentTests(unittest.TestCase):
    def evidence(self, name: str):
        path = RECIPE / "evidence" / name
        self.assertTrue(path.is_file(), f"evidence/{name} is missing")
        return json.loads(path.read_text(encoding="utf-8"))

    def document(self, name: str) -> str:
        path = RECIPE / "docs" / name
        self.assertTrue(path.is_file(), f"docs/{name} is missing")
        return path.read_text(encoding="utf-8")

    def test_boot_metrics_match_final_log_evidence(self):
        data = self.evidence("boot-final-metrics.json")
        self.assertEqual(
            data["source"]["sha256"],
            "2f0bfbb0fbfa1391d4768bd9fbd1d30d959bf7d1fe597da63a90d9bb930ef7ea",
        )
        self.assertEqual(data["engine"]["kv_cache_dtype"], "fp8_ds_mla")
        self.assertEqual(data["engine"]["max_num_batched_tokens"], 16384)
        self.assertTrue(data["engine"]["enable_prefix_caching"])
        self.assertEqual(data["engine"]["compilation_mode"], "NONE")
        self.assertEqual(data["engine"]["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertTrue(data["engine"]["use_breakable_cudagraph"])
        memory = data["memory"]
        self.assertEqual(memory["available_kv_gib"], 37.73)
        self.assertEqual(memory["gpu_kv_cache_tokens"], 2722884)
        self.assertEqual(memory["weights_non_torch_gib"], 207.46)
        self.assertEqual(memory["peak_activation_gib"], 4.31)
        self.assertEqual(memory["cudagraph_gib"], 6.68)
        self.assertEqual(memory["cpu_offloaded_gib"], 36.09)
        self.assertEqual(memory["max_concurrency_at_1048576"], 2.60)
        self.assertEqual(data["source_lines"]["kv_tokens"], 323)

    def test_boot_excerpt_supports_structured_metrics(self):
        path = RECIPE / "evidence" / "boot-final-excerpt.txt"
        self.assertTrue(path.is_file(), "boot excerpt is missing")
        lines = {
            int(match.group(1)): match.group(2)
            for match in re.finditer(r"^L(\d+): (.*)$", path.read_text(encoding="utf-8"), re.MULTILINE)
        }
        metrics = self.evidence("boot-final-metrics.json")
        for line_number in metrics["source_lines"].values():
            self.assertIn(line_number, lines)
        self.assertIn("max_num_batched_tokens=16384", lines[16])
        self.assertIn("kv_cache_dtype=fp8_ds_mla", lines[25])
        self.assertIn("enable_prefix_caching=True", lines[25])
        self.assertIn("CompilationMode.NONE", lines[25])
        self.assertIn("CUDAGraphMode.FULL_AND_PIECEWISE", lines[25])
        self.assertIn("Available KV cache memory: 37.73 GiB", lines[208])
        self.assertIn("207.46 GiB", lines[320])
        self.assertIn("4.31 GiB", lines[320])
        self.assertIn("6.68 GiB", lines[320])
        self.assertIn("GPU KV cache size: 2,722,884 tokens", lines[323])
        self.assertIn("2.60x", lines[323])
        self.assertIn("36.09", lines[61])
        self.assertIn("36.09", lines[62])

    def test_smoke_and_needle_summaries_match_evidence(self):
        smoke = self.evidence("smoke-final.json")
        self.assertEqual(smoke["passed"], 8)
        self.assertEqual(smoke["total"], 8)
        self.assertTrue(all(item["ok"] for item in smoke["results"]))
        needle = self.evidence("needle-final.json")
        self.assertTrue(needle["ok"])
        self.assertEqual(needle["elapsed_s"], 99.0)
        self.assertEqual(needle["prompt_tokens_usage"], 949970)
        self.assertEqual(needle["content"], "ZQ7XK4M2")

    def test_benchmark_rows_match_json_evidence(self):
        expected = {
            "bench-eager-32gib.json": ("Eager, 32 GiB", (8.5, 32.6, 64.6)),
            "bench-mtp-24gib-below-floor.json": (
                "MTP-3, 24 GiB, below floor",
                (57.6, 198.5, 270.8),
            ),
            "bench-final-run1.json": ("Final run 1", (50.8, 189.8, 250.0)),
            "bench-final-run2.json": ("Final run 2", (82.3, 176.3, 259.3)),
        }
        document = self.document("RESULTS.md")
        for filename, (label, rates) in expected.items():
            data = self.evidence(filename)
            cells = {cell["conc"]: cell for cell in data["cells"]}
            self.assertEqual(
                tuple(cells[conc]["aggregate_tok_per_s"] for conc in (1, 4, 8)),
                rates,
            )
            row = f"| {label} | {rates[0]} | {rates[1]} | {rates[2]} |"
            self.assertIn(row, document)

    def test_benchmark_workload_metadata_is_recorded(self):
        data = self.evidence("benchmark-workload.json")
        self.assertEqual(
            data["source"]["sha256"],
            "1c843023695980c04ef9c2b3617005d2f4547d1482d023af74009ff16a46192e",
        )
        self.assertEqual(data["prompt_tokens_reported"], 46)
        self.assertEqual(data["max_tokens"], 400)
        self.assertEqual(data["temperature"], 0.7)
        self.assertEqual(data["top_p"], 1.0)
        self.assertEqual(data["reasoning_effort"], "low")
        self.assertEqual(data["concurrency"], [1, 4, 8])
        self.assertEqual(data["trial_design"]["repetitions_per_cell"], 1)
        self.assertFalse(data["trial_design"]["median"])
        self.assertEqual(data["trial_design"]["prefix_cache_state"], "not recorded")
        self.assertEqual(
            hashlib.sha256(data["prompt"].encode("utf-8")).hexdigest(),
            data["prompt_sha256"],
        )

    def test_results_contains_limitations_and_correct_defaults(self):
        document = self.document("RESULTS.md")
        for marker in (
            "single trial",
            "no warm-up",
            "not a reproducible baseline",
            "fp8_ds_mla",
            "compilation mode NONE",
            "2xB300",
            "experimental",
            "prefix caching",
        ):
            self.assertIn(marker, document)
        self.assertNotIn("Grace DDR5", document)
        self.assertNotIn("torch.compile is enabled", document)

    def test_recipe_evidence_hashes_match(self):
        recipe = load_recipe(RECIPE / "recipe.yaml").data
        entries = recipe.get("evidence", [])
        self.assertGreaterEqual(len(entries), 8)
        for entry in entries:
            path = RECIPE / entry["path"]
            self.assertTrue(path.is_file(), entry["path"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"], entry["path"])
            self.assertTrue(entry["description"])

    def test_recipe_evidence_hashes_match_committed_blobs(self):
        recipe = load_recipe(RECIPE / "recipe.yaml").data
        for entry in recipe.get("evidence", []):
            with self.subTest(path=entry["path"]):
                blob = subprocess.check_output(
                    [
                        "git",
                        "show",
                        f"HEAD:recipes/mistral-5-flash/{entry['path']}",
                    ],
                    cwd=ROOT,
                )
                self.assertEqual(
                    hashlib.sha256(blob).hexdigest(),
                    entry["sha256"],
                    entry["path"],
                )

    def test_tuning_troubleshooting_and_monitoring_cover_reviewed_guidance(self):
        tuning = self.document("TUNING.md")
        for marker in (
            "profiling",
            "MTP depths 0, 1, 2, 3, and 4",
            "fp8_ds_mla",
            "FlashInfer",
            "router histograms",
            "JIT",
        ):
            self.assertIn(marker, tuning)
        troubleshooting = self.document("TROUBLESHOOTING.md")
        for marker in (
            "meta",
            "0.82 GiB",
            "7.92 GiB",
            "88,320",
            "1,389,884",
            "OOMKilled",
            "swap",
            "CRLF",
            "CDMM",
        ):
            self.assertIn(marker, troubleshooting)
        monitoring = self.document("MONITORING.md")
        for marker in (
            "vllm:kv_cache_usage_perc",
            "vllm:num_requests_running",
            "RTX",
            "1600 W",
        ):
            self.assertIn(marker, monitoring)

    def test_documents_and_evidence_exclude_private_values(self):
        paths = (
            list((RECIPE / "docs").glob("*.md"))
            + list((RECIPE / "evidence").glob("*.json"))
            + list((RECIPE / "evidence").glob("*.txt"))
        )
        self.assertTrue(paths)
        for path in paths:
            content = path.read_text(encoding="utf-8")
            for marker in (
                "Nana" + "imo",
                "snp" + "dnd",
                "gb300-" + "station",
                "/home/" + "paul",
                "/mnt/" + "gb300",
                "4C:" + "BB:47",
                "GPU-" + "d1a4725b",
                "10.0." + "2.3",
            ):
                self.assertNotIn(marker, content, f"{path.name}: {marker}")


if __name__ == "__main__":
    unittest.main()
