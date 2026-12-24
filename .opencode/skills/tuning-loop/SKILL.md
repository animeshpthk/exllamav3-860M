---
name: tuning-loop
description: Orchestrates RDNA3.5 (gfx1152) tuning of exllamav3 via the DeepSeek orchestrator + Hy4.1 flash scout pattern. Use when profiling, benchmarking, planning or implementing a performance change on this fork, or when resuming after compaction.
---

# exllamav3 gfx1152 tuning loop

This fork is a personal benchmark-first branch of `turboderp-org/exllamav3`
(`gfx1152-tuning`) targeting Qwen4-35B-A3B EXL3-KFC on an AMD Radeon 860M
(gfx1152, 8 CU / 4 WGP, 22.35 GiB GTT, ROCm 10.2). Durable facts and current
state live in `doc/gfx1152-profile.md`, `doc/mixed-k-moe.md`,
`doc/env_vars.md` and `.opencode/HANDOFF.md`; commit history is the archive.

## Read first

`AGENTS.md`, `.opencode/HANDOFF.md`, `doc/gfx1152-profile.md`,
`doc/mixed-k-moe.md`, `doc/optimize.md` (if relevant), `doc/env_vars.md`, and
`git log --oneline -20`. After compaction read these files instead of trusting
recalled numbers. For prior art and ideas read the llama.cpp fork reports at
`/var/home/fine/gitclones/llama-cpp-860M` (`bench/HANDOFF.md`,
`bench/results/*`, `bench/docs/*`, `patches/manifest.tsv`).

## Roles

| role | model | reads | writes | does |
|---|---|---|---|---|
| orchestrator (primary) | DeepSeek V4.1 Flash | everything | repo files, `.opencode/HANDOFF.md`, docs | collects reports, orchestrates, implements fixes, builds, runs gates/A-B, commits |
| `hy4-scout` (subagent, fresh context) | Hy4.1 flash | fork docs, source, traces | only `/tmp/opencode/**` | info gathering, source audit, profiling, benchmark matrices, roofline analysis, concrete fix proposals |

Rules for the interaction:

- The orchestrator delegates read-only work (profiling, benchmarks, doc mining,
  fix discovery) to fresh `hy4-scout` subagents. Give each exact paths, commands,
  timeouts and deliverable paths under `/tmp/opencode`; forbid edits/commits.
- The orchestrator does **not** duplicate the subagent's work while it runs.
  When a scout returns, validate its claims against artifacts and only then
  implement/verify/commit.
- Only the orchestrator edits tracked files and builds. Keep one GPU owner at a
  time; never run a benchmark or trace while another GPU job, build or CPU-heavy
  job is running. TabbyAPI on :5000 must be idle. Leave no processes running.
- Use a **fresh** scout for each major phase (e.g. benchmark, then fresh fix
  discovery); do not let one context balloon until compaction.

## Per-iteration loop

1. **Gather / profile** — delegate to `hy4-scout`: read latest llama.cpp fork
   reports and source, attribute kernels and host time, check roofline deficit,
   test only existing env knobs that need no code change.
2. **Plan** — turn evidence into one concrete mechanism with expected gain,
   files/functions, risks, falsifier and measurement matrix. Prefer staged
   probes; do not bundle unrelated changes. Scratch plans go to
   `/tmp/opencode/plan-<name>.md` (shared findings belong in doc/ or HANDOFF).
3. **Implement** — orchestrator only. Minimal, generic change consistent with
   surrounding code; env-gate anything experimental with the off path equal to
   the old behavior; preserve bit-level behavior unless the numeric gate
   accounts for it. Keep the worktree free of scratch files.
4. **Build** — inside distrobox steambox:
   `ROCM_HOME=/opt/rocm PATH=/opt/rocm/bin:$PATH MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1152 /var/home/fine/AI-slop/exllamav3/venv/bin/python setup.py build_ext --inplace`
   (full build ~10–15 min; incremental after C++ edits is faster). Log to
   `build/` and verify exit status and that the `.so` timestamp changed.
   `setup.py` patches ROCm ninja depfiles since `1293c14f`; if rebuilding an
   older tree or suspecting stale header dependents, delete the affected `.o`
   files (e.g. `exl3_moe_inst_*.o`) or do a clean build — a stale kernel ABI
   caused a hang once.
5. **Verify correctness** (must precede/join the commit with the change):
   - Greedy digest: `tools/gen_digest.py` byte-identical to the reference path.
   - Logits KLD on saved logits: there is **no fp16 reference**; the gate is
     fork build vs dense/reference at the same model/config (no fp16). For
     prefill changes compare cache-less full-sequence logits (e.g. 192 positions,
     mean/median KLD, confident top-1 agreement); for decode kernels use
     teacher-forced prefill+decode logits (same prefix and forced suffix, e.g.
     24 decode steps) so both arms see identical tokens; unconstrained decode
     comparisons can diverge on near-ties. Report mean/median/max KLD and
     confident top-1; be honest if no upstream-build reference was available.
   - Note whether an update changes arithmetic order; do not compare against an
     fp16 reference.
6. **Measure** — interleaved same-build A/B when possible (use an existing env
   knob, e.g. `EXL3_MIXED_K_FUSED=0` for dense mixed-K A/B). Single-run
   harness has ±5% clock noise (sclk ramps 720→3000 MHz; pairs under ~8% are
   noise). Headline shape: PP2048 and TG128 at depth 0; also depth 16K (and
   64K when relevant) using `tools/profile_igpu.py MODEL_DIR 2048 128 DEPTH`.
   Record config/env/arms, raw seconds/T/s, pair order and clock caveat. For
   tracing use `ROCPROFILER_REGISTER_ENABLED=1 rocprofv3 --kernel-trace -f csv -o <prefix> -- ...`.
7. **Commit** — one commit per significant step on `gfx1152-tuning`; message
   includes measured before/after, config, correctness evidence and the reason.
   Do not mix unrelated changes. Commit only after the change works; use
   `git commit --no-gpg-sign` when the SSH signing prompt blocks unattended work.
   **Never push**; no PRs without explicit user approval. Do not touch the user's
   clean `dev` checkout. Update `doc/gfx1152-profile.md` / `doc/mixed-k-moe.md`
   with durable measurements, and `.opencode/HANDOFF.md` with live state.

## Roofline & current known bottleneck notes

Measured practical roofs on gfx1152 (llama.cpp fork PMU/op data, applies to
both engines): DRAM pure read **101.4 GB/s** net (mixed 93.7, write 93.0);
practical compute ~**5.8 TF** (IQ4_XS MMQ n=512; FP16 WMMA ~4.34 TF). At n=1
quantized matvecs hit ~88–102 GB/s; n=8 IQ4_XS is only ~1.19 TF (tile-size
limit), n=512 reaches 5.77 TF.

Current exllamav3 model state (see `.opencode/HANDOFF.md` for exact commits and
numbers): prefill is ~parity/slightly ahead of llama.cpp at d0 and ahead at
depth; plain decode is ~14 T/s vs llama.cpp ~23.7 T/s (~60%), and exl3 is
3.50 bpw vs IQ4_XS ~4.25, so per-byte efficiency is ~2× behind. Decode trace:
~1034 launches/token, 92.8% GPU busy, host gap 5.7 ms/tok (7.2%). Active weight
traffic ~2.74 GB/tok → ~37.5 GB/s effective at trace clock (~56 at boost).
Ranked deficits from the last scout report (`/tmp/opencode/hy_profile_report.md`):
1. **Mixed MoE decode kernels** (`exl3_moe_dec_dot_mixed<2,*,4>`): 14.85 ms/tok,
   426 MB/tok at ~29 GB/s (~43 boost, 43% roof) — `exl3_tiles_u_splitk()` gives
   U=1 for bits≥4 at T=2; deeper k-tile pipelining / split-K retuning could save
   ~5–9 ms/tok (8–13% decode).
2. **Prefill MoE occupancy & tiling** (31.8% of prefill, ~1.83 vs 5.8 TF,
   only 8 blocks total, VGPR 128), fix `MOE_SMS_PER_EXPERT` vs DevCtx
   `num_sms=4`, cut VGPR ≤64, add wide tiles for K=2–4 and 64-row for K=5.0
   (`moe_gemm_rows_pipe` case 10 currently 16-row): ~10–15% prefill.
3. **HC decode** (17.8%, 685 MB/tok, 13.05 ms/tok, ~78% roof at boost): deeper
   unroll (currently `GR_DECODE_UNROLL=5`, 64-thread dots), 128-thread dots,
   32 B loads; ~2–4% decode.
4. **lm_head K=8** (12.3%, 509 MB/tok, 9.03 ms/tok): low `U` in
   `exl3_tiles_u_single`; ~1–3% decode.
5. **Per-layer `.cpu()` / D2H syncs in MoE tier planning** (1.89 s per 2048-tok
   chunk) and QSA union dedup `torch.sort` (~0.5 s/chunk at depth), GDN stash
   copy; removing them while preserving 64-row wide tiles (device-side tier
   planning / async pinned D2H) could help prefill (bounded).
6. **Speculative MTP/draft** (already ~23.5 T/s with draft in TabbyAPI logs vs
   ~13.9 target-only); separate from plain-decode parity.

## Dead ends / do not repeat

- mixed-K option A (per-group launches, `EXL3_MIXED_K=1`): slower prefill and 2×
  slower decode; option B in-kernel per-expert K is committed and default.
- `EXL3_GEMV_MR_M1=0` (−34.9% decode), `EXL3_GEMV_LDS=1` (−20/−12%),
  `EXL3_ROCM_GEMV_TILES=0` (−20%), `EXL3_MOE_SHARED_STREAM=0` (−15.5%),
  `EXL3_MOE_FUSED_ROWS>512` / losing wide MoE tiles (PP2048 regressed), KV 8-bit
  at 16K, `EXL3_GRAPHS=1` (no effect on ROCm), `EXL3_ROCM_MOE_INT8=1` and
  `EXL3_RDNA_OCC_MAX=2` noise-level knobs (defaults stay).
- llama.cpp fork measured dead ends on gfx1152: side-stream small-weight L2
  prefetch (−9.1% decode, 8 CU/1 MiB L2), PLE per-row `madvise` skipping
  (−3.4%), dense Q4_0 row-innermost grid, GDN prologue fusion, enlarging ubatch;
  FA kv_rows/sparse-KV-tile work is not a decode lever here (attention is only
  ~0.36 ms/tok; QSA union/chunked FLA already present).
- Watch the known load-time crashes: `EXL3_ROCM_MOE_PIPE=0`,
  `EXL3_ROCM_MOE_BPS=1`, `EXL3_ROCM_HALF_MOE_PIPE=0` crash on gfx1152 because
  `DevCtx::num_sms=4` while `MOE_SMS_PER_EXPERT=8`; fix that before using those
  knobs.

## Compaction / handoff

`compaction` is configured in `.opencode/opencode.json` (auto, keep 15000
tokens). Before context fills and after every milestone, update
`.opencode/HANDOFF.md` with: current branch/HEAD, commits, exact measurements
with config, active subagent jobs/artifacts, next steps, dead ends. A fresh
context must be able to resume from `AGENTS.md` + `.opencode/HANDOFF.md` +
`doc/gfx1152-profile.md` alone. Do not store secrets or scratch in tracked files.
