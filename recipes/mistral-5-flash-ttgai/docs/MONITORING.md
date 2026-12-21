# Monitoring and evidence collection

## Metrics endpoint

The recipe serves an OpenAI-compatible lane on port 30006 by default. A local Prometheus scrape can target `http://127.0.0.1:30006/metrics`. Useful series include:

- `vllm:kv_cache_usage_perc` for KV pool utilization.
- `vllm:num_requests_running` for active requests.
- `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total` for prefix-cache behavior.
- `vllm:prompt_tokens_cached_total` for cached prompt tokens.
- `vllm:spec_decode_num_accepted_tokens_total` and `vllm:spec_decode_num_draft_tokens_total` for MTP acceptance.

Use the model name `mistral-5-flash` when filtering series. Cache-hit details are also visible per response in `usage.prompt_tokens_details.cached_tokens` and `created_cache_tokens`. Do not reuse private job names, host labels, or dashboard identifiers from another installation.

## Boot acceptance

Run `scripts/boot_monitor.py` with the container name, port, and initial swap reading. It checks container state, OOMKilled, swap growth, health, and the exact `GPU KV cache size` log metric. The default target is 2.5M tokens and the rollback floor is 1.5M. The attention block size is MTP-dependent (1984-token block at trial MTP-3; 1920 at MTP-2 finalist) and is reported with the KV LCM block size and `GPU KV cache size` log metric. Record them together with the KV metric.

## Benchmark telemetry

Add `--telemetry --out <report.json>` to `scripts/benchmark.py` or `scripts/benchmark_suite.py`. The recorder samples at 1 Hz by default and records GPU clocks, memory, utilization, power draw and limit, temperatures, and throttle reasons for every visible GPU. It does not collect GPU UUIDs. Empty inventories, duplicate indices, missing fields, and non-finite metrics fail the benchmark; the optional `temperature.memory` sensor is recorded as `null` when a GPU reports `N/A` (for example the RTX PRO 2000).

The DGX Station has a shared 1600 W system budget. Dynamic power sloshing can prioritize an installed RTX card. Review RTX utilization and power before comparing trials, and record any warning emitted by the harness. The current harness does not collect power-sloshing mode or cap state. Record those values manually with a validated host-specific method before making power-state comparisons. Do not infer them from utilization alone.

## Dashboards

Generic dashboard panels can show KV utilization, running requests, cache-hit counters, and benchmark throughput from raw JSON. Do not publish internal dashboard JSON, hostnames, private addresses, or customer aliases.

## Evidence hygiene

Write reports outside the source tree or to an ignored evidence directory. Sanitize them with `shared/scripts/sanitize_evidence.py` before sharing. Review both the working tree and git history for credentials, private addresses, local usernames, GPU UUIDs, and customer identifiers.
