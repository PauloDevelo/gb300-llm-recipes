# Monitoring and evidence collection

## Metrics endpoint

The recipe serves an OpenAI-compatible lane on port 30006 by default. A local Prometheus scrape can target `http://127.0.0.1:30006/metrics`. Useful series include:

- `vllm:kv_cache_usage_perc` for KV pool utilization.
- `vllm:num_requests_running` for active requests.

Use the model name `mistral-5-flash` when filtering series. Do not reuse private job names, host labels, or dashboard identifiers from another installation.

## Boot acceptance

Run `scripts/boot_monitor.py` with the container name, port, and initial swap reading. It checks container state, OOMKilled, swap growth, health, and the exact `GPU KV cache size` log metric. The default target is 2.5M tokens and the rollback floor is 1.5M.

## Benchmark telemetry

Add `--telemetry --out <report.json>` to `scripts/benchmark.py`. The recorder samples at 1 Hz by default and records GPU clocks, memory, utilization, power draw and limit, temperatures, and throttle reasons for every visible GPU. It does not collect GPU UUIDs. Empty inventories, duplicate indices, missing fields, and non-finite metrics fail the benchmark.

The DGX Station has a shared 1600 W system budget. Dynamic power sloshing can prioritize an installed RTX card. Review RTX utilization and power before comparing trials, and record any warning emitted by the harness. The current harness does not collect power-sloshing mode or cap state. Record those values manually with a validated host-specific method before making power-state comparisons. Do not infer them from utilization alone.

## Dashboards

Generic dashboard panels can show KV utilization, running requests, and benchmark throughput from raw JSON. Do not publish internal dashboard JSON, hostnames, private addresses, or customer aliases.

## Evidence hygiene

Write reports outside the source tree or to an ignored evidence directory. Sanitize them with `shared/scripts/sanitize_evidence.py` before sharing. Review both the working tree and git history for credentials, private addresses, local usernames, GPU UUIDs, and customer identifiers.
