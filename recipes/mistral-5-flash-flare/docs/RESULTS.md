# Mistral 5 Flash Flare validation status

**Status: experimental recipe. The published official signed core failed long-context validation. The validated serving path uses a locally rebuilt, development-signed community-patched core. It is not an official signed release.**

## Published-core validation (2026-12-22) - failed

Validation built the runtime from `NVIDIA/hyperflare-inference`
commit `22853e7540442a10958619f8ce3394e18d464ea2` (Rust 1.94.1) and booted
the signed `gb300` core `local-inference-lab/NemoChonk-Flash-422B-A24B-Preview`
at revision `041c8f11be97f3af4bd101c12e0ed23779aa766f` (core ID
`74dd2c84e2dff3ff606d01b00ecce76d6c35513d23b38e2430a1b063bf58c59d`,
publisher `local-inference-lab`, fingerprint
`937c0143f6856d3ee8ad164f62e3d804bd825d7a8750d0accb9a5849f703a8c1`) with
`--verify-weights` and `--memory-limit=-2G`:

- Runtime image ID:
  `sha256:be9b4aad8220927574624da5e8a564ac4105cffcae31b349e914999fa4393a0f`
- Startup: 80 graphs, 1,182 kernels, 24.44 GiB cache budget, 40,773 KV pages,
  2,609,472 tokens, 299 shared snapshot slots, 78.6 s.
- Smoke: 10/10 passed after accepting Flare's `message.reasoning_content`
  field (health, models, chat, streaming, prefix-cache hits, reasoning
  high/max, tool calling, vision).
- Multi-depth 950K needle: failed with HTTP 500 and NVRM Xid 31
  (`cuEventQuery failed (700, CUDA_ERROR_ILLEGAL_ADDRESS)`).

### Failure isolation

A single first long request succeeds (950K prompt in ~40 s). After any prior
request that publishes a prompt snapshot (even a ~4K-token prompt), the next
long request faults at ~8.2 s during a non-terminal `prefill8192` chunk around
token 262,144/page 4,096. A 21-token first request does not trigger it.
`POST /v1/cache/reset` evicts all checkpoints, pages, and snapshots but does
not prevent the next long request from faulting. The fault reproduces with
`--kv-cache-limit 2500000`, with max concurrency 16/32/64, and with the
upstream PR #1254 branch-head runtime (`c568272`). Fault addresses fall in an
unmapped virtual-address gap after the fixed weight allocations.

## Community SM103 patch evaluation (2026-12-23) - validated

The community report on PR #540 identified a missing upper bounds check in
`hyperflare_recipes/components/sm103_indexer_prefill.py` and proposed
hardenings for the window gather/merge kernels plus a small tail-chunk dispatch
change.

- Evaluated upstream recipe commit
  `278bf9468d834b2e1e40c4534d56559966231bf1` with the posted runtime-only diff
  and local behavioral regression tests. The upstream full patch bundle and
  producer-side initialization fix remain unavailable and unmerged.
- Unpatched red tests failed at `torch.cuda.synchronize()` with
  `CUDA_ERROR_INVALID_ADDRESS_SPACE` and NVRM Xid 13 invalid address space on
  the selected GPU. Patched gather/merge tests passed, the tail scratch test
  passed, and the existing indexer suite passed (8/8).
- Rebuilt a development-signed test core from the original unmodified
  `mistralai/NemoChonk-Flash-422B-A24B-Preview` checkpoint at revision
  `418b84aa0a1f4c912fe220f544f515a44b259389` with the same runtime image and
  recipe parameters. Core ID:
  `d525620a0e1431da32127a5234654ffce2279a620d763d7a57545e59f0d9d3d9`.
  Publisher namespace `local-development`, fingerprint
  `41623fae1559b1fbfc05fa9f28f6894f23a83dcf90cb91e292ef5e647a0badad`,
  identity record `evidence/patched-core.json`. This is not an official signed
  release and is not hosted on Hugging Face.
- Boot with `--verify-weights --memory-limit=-2G --mtp-draft-tokens 7
  --max-concurrency 64`: 3 signatures verified, 220.2 GiB stored data
  verified, 220.2 GiB weights loaded, 1,179 kernels, 80 graphs.

### Validation on the reduced cache before reboot

The host retained about 17 GiB of residual GPU memory after export, so the
first serving boot had an 11.58 GiB budget, 1,052,672 KV tokens, and 121
snapshot slots. Evidence captured in that state:

- Smoke 10/10 in 2 s (health, models, chat, streaming, prefix-cache hits,
  reasoning high/max, tool calling, vision). See `evidence/smoke.json`.
- Sequential repro passed: 25,883-token snapshot prompt followed by a
  305,367-token prompt in 10.08 s.
- Concurrent repro passed: 3 x 305K-token prompts completed with exact codes
  in 28.7-29.6 s each after cache reset.
- 950K multi-depth needle passed at depths 0.1/0.5/0.9 (969,174 / 968,317 /
  967,989 tokens in 43.2 / 58.0 / 79.6 s with `max_tokens=256`). See
  `evidence/needle.json`.
- Quality gate passed 7/7. See `evidence/quality.json`.
- No new NVRM Xid or CUDA fault was recorded during the patched run.

### Full-capacity validation after host reboot

The host was rebooted to clear the residual allocation. GPU memory returned to
a 1 MiB baseline before the lane started. The production lane then started
with 220.2 GiB stored data verified, 220.2 GiB weights loaded, 1,179 kernels,
80 graphs, a 28.13 GiB cache budget, 47,972 KV pages, 3,070,208 KV tokens, 352
shared snapshot slots, and 58.3 s startup.

- Full-cache 4-way repro passed in 36 s:
  - Warm snapshot prompt: 25,871 tokens in 0.82 s.
  - Sequential 305,069-token prompt after snapshot: exact reply in 10.036 s.
  - Cache reset returned HTTP 200.
  - Four concurrent 300K-token prompts returned exact codes in 37.11 s,
    39.016 s, 39.701 s, and 39.437 s at 300,230 / 305,448 / 304,616 / 305,721
    tokens. See `evidence/repro-concurrency4.json`.
- No NVRM Xid was recorded during the full-cache run.
- The production lane restarted automatically after reboot, stayed healthy on
  port 30006, and reports `flare_*` metrics only. The previous lane remains
  preserved as a stopped rollback container.

## Current limitations

- The upstream PR #540 patch bundle is unmerged and the producer-side
  index-initialization root cause remains open.
- The validated core is development-signed, not an official published signed
  release. It must be rebuilt locally and is not distributed on Hugging Face.
- The benchmark suite and performance matrix have not been rerun on the
  patched core yet. Do not cite throughput claims beyond the recorded
  validation timings.
- Evidence files `smoke.json`, `needle.json`, and `quality.json` were captured
  on the reduced-cache boot before reboot. `repro-concurrency4.json` was
  captured after reboot at full cache capacity.
