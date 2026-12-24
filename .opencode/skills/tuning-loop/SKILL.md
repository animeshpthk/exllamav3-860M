---
name: tuning-loop
description: Orchestrates RDNA3.5 (gfx1152) tuning of exllamav3 via a thin DeepSeek dispatcher plus fresh Hy4.1 flash scout, implementer, verifier and integrator subagents. Use when profiling, benchmarking, planning or implementing a performance change on this fork, or when resuming after compaction.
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
| `exl3-orchestrator` (primary, thin dispatcher) | DeepSeek V4.1 Flash | `AGENTS.md`, `HANDOFF.md`, `SKILL.md`, concise subagent finals; targeted doc sections only | none (shell limited to `git status`, `git log`, `git diff --stat`) | dispatches fresh subagents with self-contained prompts, keeps context minimal, decides the next phase |
| `hy4-scout` (subagent, fresh context) | Hy4.1 flash | fork docs, source, traces, logs | only `/tmp/opencode/**` | read-only info gathering, profiling, benchmark matrices, roofline analysis, concrete fix plans (`scout-<topic>.md`) |
| `hy4-implementer` (subagent, fresh context) | Hy4.1 flash | approved plan, `AGENTS.md`, `HANDOFF.md`, relevant docs and source | repo code (one approved plan) + `/tmp/opencode/**` | env/compile-gated implementation, steambox build, correctness gates only (`impl-<topic>.md`) |
| `hy4-verifier` (subagent, fresh context) | Hy4.1 flash | plan, implementer report, `HANDOFF.md`, docs, source diff | only `/tmp/opencode/**` (+ temporary saved untracked `.so` swap, restored on every exit) | independent A/B benchmarks, traces, digest/KLD re-check, ACCEPT/REJECT/NEEDS-WORK verdict (`verify-<topic>.md`) |
| `hy4-integrator` (subagent, fresh context) | Hy4.1 flash | scout/implementer/verifier reports, `AGENTS.md`, `HANDOFF.md`, docs | `doc/**`, `.opencode/**`, git commit | durable docs + HANDOFF update, one coherent commit with measured evidence (`integrate-<topic>.md`) |

Rules for the interaction:

- The orchestrator is a **thin dispatcher**: never reads source trees, traces,
  logs or full reports, never edits files, builds, runs GPU jobs or commits.
  Launch each subagent with a self-contained prompt (paths, commands, env,
  deliverable path, concise final <=30 lines) and read only its concise final
  plus the artifact path; no duplicate work in the main context.
- Use a **fresh** Hy4.1 flash subagent for each phase (scout -> implementer ->
  verifier -> integrator); do not let one context balloon until compaction.
- A reject/needs-work verdict goes to a fresh implementer (or a fresh scout for
  a new plan), never to ad-hoc debugging in the orchestrator. An ambiguous or
  contradictory report gets a fresh targeted scout/verifier.
- One GPU owner at a time; TabbyAPI on :5000 must be idle; never run a
  benchmark, trace or build while another GPU/CPU-heavy job is running. Leave
  no processes running. Never push or open PRs; never touch the clean `dev`
  checkout; scratch only under `/tmp/opencode/`.

## Per-iteration loop

1. **Gather / profile / plan** -> `hy4-scout`: read latest llama.cpp fork reports
   and source, attribute kernels and host time, check roofline deficit, test
   only existing env knobs that need no code change. Turn evidence into one
   concrete mechanism with expected gain, files/functions, risks, falsifier
   and measurement matrix; prefer staged probes, do not bundle unrelated
   changes. Deliverable `/tmp/opencode/scout-<topic>.md`; the orchestrator
   reads only the concise verdict and plan path.
2. **Implement** -> `hy4-implementer` with the approved plan path, required
   quality gates and saved baseline artifact paths. Snapshot `git status
   --short`, `git rev-parse HEAD` and current `.so` sha256; stop if unexpected
   tracked changes exist. Save the baseline
   `exllamav3_ext.cpython-312-x86_64-linux-gnu.so` under
   `/tmp/opencode/<topic>_baseline.so` and record its sha256. Apply a minimal,
   generic change consistent with surrounding code; env/compile-gate anything
   experimental with the off path equal to the old behavior; preserve bit-level
   behavior unless the numeric gate accounts for it; document any `-D...` off
   switch. No scratch files in the repo, no docs/HANDOFF edits, no commits.
3. **Build** -> `hy4-implementer`, inside distrobox steambox:
   `distrobox enter steambox -- bash -lc 'cd /var/home/fine/AI-slop/exllamav3/exllamav3 && set -o pipefail && ROCM_HOME=/opt/rocm PATH=/opt/rocm/bin:$PATH MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1152 /var/home/fine/AI-slop/exllamav3/venv/bin/python setup.py build_ext --inplace 2>&1 | tee build/<log>; rc=${PIPESTATUS[0]}; echo BUILD_EXIT=$rc; exit $rc'`
   (full build ~10–15 min; incremental after C++ edits is faster). Verify exit
   0 and that the `.so` timestamp/sha256 changed. `setup.py` patches ROCm ninja
   depfiles since `1293c14f`; if rebuilding an older tree or suspecting stale
   header dependents, delete the affected `.o` files (e.g.
   `exl3_moe_inst_*.o`) or do a clean build — a stale kernel ABI caused a hang
   once. Deliverable `/tmp/opencode/impl-<topic>.md`.
4. **Correctness gates** -> `hy4-implementer` (mandatory; no performance
   timing), with an independent check by `hy4-verifier`:
   - Greedy digest: `tools/gen_digest.py MODEL 24` byte-identical new vs
     baseline.
   - Logits KLD on saved logits: there is **no fp16 reference**; the gate is
     fork build vs baseline/dense path at the same model/config (no fp16). For
     prefill changes compare cache-less full-sequence logits (e.g. 192
     positions); for decode kernels use teacher-forced prefill+decode logits
     (same prefix and forced suffix, e.g. 24 decode steps) so both arms see
     identical tokens — unconstrained decode comparisons can diverge on
     near-ties. Report mean/median/max KLD, max abs diff, top-1 and confident
     top-1 agreement; note arithmetic-order changes; be honest if no
     upstream-build reference was available.
   - Run with `env -u PYTHONPATH` and the venv python, one GPU job at a time,
     TabbyAPI idle; if baseline/new `.so` were swapped for the test, restore
     the new build and verify sha256 before exit.
5. **Measure / verify** -> `hy4-verifier`: interleaved, order-reversed A/B pairs
   on the affected path with the same build and config (existing env knob or
   saved baseline/new `.so` swap, recording/verifying sha256 and restoring the
   new `.so` on every exit path); at least 2–3 pairs where clock noise matters.
   Use warm steady decode harnesses so cold-start does not masquerade as depth
   gain. Single-run harness has ±5% clock noise (sclk ramps 720→3000 MHz;
   pairs under ~8% are noise); sample sclk/mclk and record config/env, raw
   seconds/T/s, pair order and caveats. Headline shape: PP2048/TG128 at d0 and
   d16K (64K only when relevant/affordable) via `tools/profile_igpu.py
   MODEL_DIR 2048 128 DEPTH`. For tracing use `ROCPROFILER_REGISTER_ENABLED=1
   rocprofv3 --kernel-trace -f csv -o <prefix> -- ...`. Return ACCEPT, REJECT
   or NEEDS-WORK with evidence in `/tmp/opencode/verify-<topic>.md`; on
   rejection launch a fresh implementer/scout.
6. **Integrate / commit** -> `hy4-integrator` (only on ACCEPT): update
   `doc/gfx1152-profile.md` and `doc/mixed-k-moe.md` as relevant with durable
   design, config/knobs, build hashes, digest/KLD and interleaved A/B numbers,
   plus `.opencode/HANDOFF.md` with live state and the compaction block. Make
   one coherent commit per significant step on `gfx1152-tuning`; message
   includes measured before/after, config, correctness evidence and reason; no
   unrelated files, no binaries/models/logs. Use `git commit --no-gpg-sign`
   when SSH signing blocks unattended work. **Never push**; no PRs without
   explicit user approval. Deliverable `/tmp/opencode/integrate-<topic>.md`.

## Roofline & current known bottleneck notes

Measured practical roofs on gfx1152 (llama.cpp fork PMU/op data, applies to
both engines): DRAM pure read **101.4 GB/s** net (mixed 93.7, write 93.0);
practical compute ~**5.8 TF** (IQ4_XS MMQ n=512; FP16 WMMA ~4.34 TF). At n=1
quantized matvecs hit ~88–102 GB/s; n=8 IQ4_XS is only ~1.19 TF (tile-size
limit), n=512 reaches 5.77 TF.

Current exllamav3 model state: **`.opencode/HANDOFF.md` is the source of
truth** for exact commits, configs and numbers (also `doc/gfx1152-profile.md`).
Summary as of the `EXL3_GEMV_U_BOOST` commit: valid import-isolated
upstream-vs-fixes benchmark gave d0 PP 344.7 → 483.8 T/s (+40.4%) and TG128
11.60 → 16.60 T/s (+43.1%), d16K PP 312.7 → 406.3 and TG 11.90 → 19.15 T/s;
Fix 1 passed bit-exact quality gates (digest identical, prefill/decode KLD 0)
and warm steady A/B +2.3% mean decode (+2.9% clock-normalized), prefill within
noise. Steady decode is depth-invariant (~52.6 ms/tok; the earlier d0 "gain"
was cold-start amortization); active weights ~2627 MB/tok, ~53 GB/s effective
BW (53% read roof) vs llama.cpp ~76 GB/s; plain decode is ~14–17 T/s vs
llama.cpp ~23.7 T/s at IQ4_XS ~4.25 bpw. Decode trace: ~1034 launches/token,
92.8% GPU busy, host gap 5.7 ms/tok (7.2%). Ranked deficits from the scout
reports (`/tmp/opencode/hy_profile_report.md`, `/tmp/opencode/roofline_fix_plan.md`):
1. **Mixed MoE decode kernels** (`exl3_moe_dec_dot_mixed<2,*,4>`): 14.85 ms/tok,
   426 MB/tok at ~29 GB/s (~43 boost, 43% roof) — `exl3_tiles_u_splitk()` gives
   U=1 for bits≥4 at T=2; deeper k-tile pipelining / split-K retuning could save
   ~5–9 ms/tok (8–13% decode).
2. **Prefill MoE tiling** (31.8% of prefill, `exl3_moe_kernel` ~2.67 TF ≈ 62% of
   the 4.34 TF FP16 WMMA roof; grid 8 blocks is the 2-block/WGP hardware limit,
   so the old VGPR/occupancy estimate was wrong): add 32/48-row wide tiles for
   K=2–4 and 64-row for K=5.0 (`moe_gemm_rows_pipe` case 10 currently 16-row),
   plus the `num_sms=4` vs `MOE_SMS_PER_EXPERT=8` group-width crash fix:
   ~10–15% prefill.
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
