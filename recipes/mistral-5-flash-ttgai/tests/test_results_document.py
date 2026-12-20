import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RECIPE = ROOT / "recipes" / "mistral-5-flash-ttgai"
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
        data = self.evidence("boot-metrics.json")
        self.assertEqual(
            data["source"]["sha256"],
            "7686d4572802e31ed3314511fc42487f074b50227f46f62c61cb38c666b3f3f8",
        )
        engine = data["engine"]
        self.assertEqual(engine["kv_cache_dtype"], "fp8_ds_mla")
        self.assertEqual(engine["max_num_seqs"], 128)
        self.assertEqual(engine["max_num_batched_tokens"], 8192)
        self.assertTrue(engine["enable_prefix_caching"])
        self.assertEqual(engine["compilation_mode"], "NONE")
        self.assertEqual(engine["cudagraph_mode"], "FULL_AND_PIECEWISE")
        self.assertTrue(engine["use_breakable_cudagraph"])
        self.assertEqual(engine["attention_block_size_tokens"], 1984)
        self.assertEqual(engine["kv_lcm_block_size"], 1984)
        self.assertEqual(engine["max_cudagraph_capture_size"], 512)
        self.assertEqual(len(engine["cudagraph_capture_sizes"]), 61)
        self.assertEqual(len(engine["prefill_cudagraph_capture_token_sizes"]), 51)
        self.assertEqual(len(engine["decode_cudagraph_capture_request_sizes"]), 49)
        memory = data["memory"]
        self.assertEqual(memory["available_kv_gib"], 49.65)
        self.assertEqual(memory["gpu_kv_cache_tokens"], 3739225)
        self.assertEqual(memory["max_concurrency_at_1048576"], 3.57)
        self.assertEqual(memory["weights_non_torch_gib"], 197.35)
        self.assertEqual(memory["peak_activation_gib"], 2.5)
        self.assertEqual(memory["cudagraph_gib"], 6.95)
        self.assertEqual(memory["cpu_offloaded_gib"], 0)
        self.assertEqual(memory["init_engine_seconds"], 240.39)
        self.assertEqual(data["source_lines"]["kv_tokens"], 466)
        self.assertEqual(data["source_lines"]["available_kv"], 293)

    def test_boot_excerpt_supports_structured_metrics(self):
        path = RECIPE / "evidence" / "boot-excerpt.txt"
        self.assertTrue(path.is_file(), "boot excerpt is missing")
        lines = {
            int(match.group(1)): match.group(2)
            for match in re.finditer(r"^L(\d+): (.*)$", path.read_text(encoding="utf-8"), re.MULTILINE)
        }
        metrics = self.evidence("boot-metrics.json")
        for line_number in metrics["source_lines"].values():
            if isinstance(line_number, list):
                for item in line_number:
                    self.assertIn(item, lines)
            else:
                self.assertIn(line_number, lines)
        self.assertIn("max_num_batched_tokens=8192", lines[16])
        self.assertIn("max_num_seqs': 128", lines[8])
        self.assertIn("kv_cache_dtype=fp8_ds_mla", lines[26])
        self.assertIn("enable_prefix_caching=True", lines[26])
        self.assertIn("CompilationMode.NONE", lines[26])
        self.assertIn("CUDAGraphMode.FULL_AND_PIECEWISE", lines[26])
        self.assertIn("Setting attention block size to 1984 tokens", lines[285])
        self.assertIn("Available KV cache memory: 49.65 GiB", lines[293])
        self.assertIn("197.35 GiB", lines[463])
        self.assertIn("2.5 GiB", lines[463])
        self.assertIn("6.95 GiB", lines[463])
        self.assertIn("GPU KV cache size: 3,739,225 tokens", lines[466])
        self.assertIn("3.57x", lines[466])
        self.assertIn("N=2560", lines[40])
        self.assertIn("N=7168", lines[156])
        self.assertIn("MISTRAL_SPARSE_MQA", lines[12])

    def test_smoke_and_needle_summaries_match_evidence(self):
        smoke = self.evidence("smoke-final.json")
        self.assertEqual(smoke["passed"], 10)
        self.assertEqual(smoke["total"], 10)
        self.assertTrue(all(item["ok"] for item in smoke["results"]))
        names = {item["name"] for item in smoke["results"]}
        self.assertIn("cache-hit-nonstream", names)
        self.assertIn("cache-hit-stream", names)
        cache = next(item for item in smoke["results"] if item["name"] == "cache-hit-nonstream")
        self.assertEqual(cache["detail"]["cached_second"], 1984)
        self.assertEqual(cache["detail"]["prompt_tokens"], 3946)
        cache_stream = next(item for item in smoke["results"] if item["name"] == "cache-hit-stream")
        self.assertEqual(cache_stream["detail"]["cached"], 1984)

        needle = self.evidence("needle-final.json")
        self.assertTrue(needle["ok"])
        self.assertEqual(needle["elapsed_s"], 1.1)
        self.assertEqual(needle["prompt_tokens_usage"], 949970)
        self.assertEqual(needle["content"], "ZQ7XK4M2")
        cutoff = self.evidence("needle-cutoff.json")
        self.assertFalse(cutoff["ok"])
        self.assertEqual(cutoff["elapsed_s"], 79.3)
        self.assertEqual(cutoff["completion_tokens"], 64)
        self.assertEqual(cutoff["content"], "")
        self.assertIn("cut off", cutoff["note"])

    def test_benchmark_rows_match_json_evidence(self):
        data = self.evidence("bench-run1.json")
        cells = {cell["conc"]: cell for cell in data["cells"]}
        expected = {
            1: (119.9, 120.19),
            4: (306.7, 80.31),
            8: (421.1, 54.59),
            16: (596.0, 40.65),
            32: (935.0, 34.95),
            64: (1187.9, 26.69),
        }
        document = self.document("RESULTS.md")
        self.assertEqual(set(cells), set(expected))
        for conc, (aggregate, per_user) in expected.items():
            cell = cells[conc]
            self.assertEqual(cell["aggregate_tok_per_s"], aggregate)
            self.assertEqual(cell["per_user_tok_per_s"]["p50"], per_user)
            self.assertEqual(cell["succeeded"], conc)
            self.assertEqual(cell["errors"], 0)
            self.assertEqual(cell["cached_tokens_p50"], 0)
            row = f"| {conc} | {aggregate:,.1f} | {per_user:.2f} |"
            self.assertIn(row, document)

    def test_benchmark_workload_metadata_is_recorded(self):
        data = self.evidence("benchmark-workload.json")
        self.assertEqual(
            data["source"]["sha256"],
            "ff96a340884224c915851ca2c5270fdd998ab74665ac7389edccf3c220082af6",
        )
        self.assertEqual(data["prompt_tokens_reported"], 46)
        self.assertEqual(data["max_tokens"], 400)
        self.assertEqual(data["temperature"], 0.7)
        self.assertEqual(data["top_p"], 1.0)
        self.assertEqual(data["reasoning_effort"], "low")
        self.assertEqual(data["concurrency"], [1, 4, 8, 16, 32, 64])
        self.assertEqual(data["trial_design"]["repetitions_per_cell"], 1)
        self.assertFalse(data["trial_design"]["median"])
        self.assertIn("no cache hits", data["trial_design"]["prefix_cache_state"])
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
            "1984",
            "3,739,225",
            "49.65",
            "author-reported",
            "not independently reproduced",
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

    def test_recipe_evidence_hashes_match_committed_blobs_when_tracked(self):
        recipe = load_recipe(RECIPE / "recipe.yaml").data
        for entry in recipe.get("evidence", []):
            relative = f"recipes/mistral-5-flash-ttgai/{entry['path']}"
            tracked = subprocess.run(
                ["git", "ls-files", "--error-unmatch", relative],
                cwd=ROOT,
                capture_output=True,
                check=False,
            )
            if tracked.returncode != 0:
                continue
            with self.subTest(path=entry["path"]):
                blob = subprocess.check_output(
                    ["git", "show", f"HEAD:{relative}"],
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
            "1984-token",
            "JIT",
        ):
            self.assertIn(marker, tuning)
        troubleshooting = self.document("TROUBLESHOOTING.md")
        for marker in (
            "mxfp4_pruned_experts",
            "1984",
            "cached_tokens",
            "OOMKilled",
            "swap",
            "CRLF",
            "CDMM",
            "1,500,000",
            "2,500,000",
            "256,703",
            "49.65",
        ):
            self.assertIn(marker, troubleshooting)
        monitoring = self.document("MONITORING.md")
        for marker in (
            "vllm:kv_cache_usage_perc",
            "vllm:num_requests_running",
            "vllm:prefix_cache_hits_total",
            "RTX",
            "1600 W",
            "1984-token",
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
