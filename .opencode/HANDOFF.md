# HANDOFF — exllamav3 gfx1152 tuning fork

Updated: 2026-12-24 (S1, S2 and S3b ACCEPTED and committed; S3a REJECTED — opt-in only. Next: public-repo release prep and publish `exllamav3-860M` per explicit user request).

## Compaction block (read this first after a fresh context)

**Orchestration / roles (thin dispatcher):** `exl3-orchestrator` is a
DeepSeek V4.1 Flash thin dispatcher only — no source/traces/logs/full-report
reads, no edits, no builds, no GPU jobs, no commits; shell limited to `git
status`, `git log`, `git diff --stat`. Each iteration launches fresh **Hy4.1
flash** subagents in order `hy4-scout` -> `hy4-implementer` -> `hy4-verifier`
-> `hy4-integrator`. Each writes its full report to
`/tmp/opencode/{scout,impl,verify,integrate}-<topic>.md` and returns <=30 lines;
the orchestrator reads only concise finals + artifact paths. Role permissions,
deliverables and workflow rules live in `AGENTS.md`,
`.opencode/skills/tuning-loop/SKILL.md` and `.opencode/agents/*.md` — consult
them instead of duplicating work in the orchestrator context.

Repo: `/var/home/fine/AI-slop/exllamav3/exllamav3`, branch `gfx1152-tuning`,
HEAD = this S3b commit (actionable OOM errors + final-failure cleanup; prior HEAD
`6ece5161` S2 compiler warning cleanup, `5e0d66f4` S1 safe MoE group-width/
concurrency clamp, before that `f73c8eb1` docs-only); tree clean. Fix 2a
(`EXL3_MOE_DEC_REL_FENCE`) was rejected and fully reverted. Installed `.so`
sha256 `6e4599657754d13903453ba0e13fbeeecb998ef57e77a86cb36c086db18703f5`
(S2 build, `/tmp/opencode/exllamav3_ext.s2.so` / `s2_new.so`; **unchanged by
Python-only S3b**, also saved as `/tmp/opencode/s3b_baseline.so`); S1 baseline `.so`
`e47f0a72cd53d1400038e7e1e4cb72f531b37bdb1ed5c25161b61c40a7fe32e0`
(`/tmp/opencode/s2_baseline.so`, `/tmp/opencode/exllamav3_ext.s1.so`); pre-S1 /
Fix 1 baseline `.so` `c3e54cc226a5cc11fd7fc46e99655a60bd8370b38f57aa8343719b2ac61a7297`
(`/tmp/opencode/s1_baseline.so`).
Model: `/var/home/fine/AI-slop/exllamav3/models/Qwen4-35B-A3B-EXL3-KFC-3.50bpw`.
Hardware: AMD Radeon 860M, gfx1152, 8 CU / 4 WGP, 22.35 GiB GTT, ROCm 10.2
(torch 2.13.0+rocm10.0.0 in `/var/home/fine/AI-slop/exllamav3/venv`).
Active jobs: none. No GPU jobs running; one GPU owner at a time, TabbyAPI idle.
**User pivot (2026-12-24):** speed tuning paused; focus on **stability,
warnings, bugs, memory efficiency, and graceful behavior under extreme OOM**.
Audit `/tmp/opencode/scout-stability-memory-audit.md`, **S1** (MoE clamp),
**S2** (warning cleanup, 24 → 0 incremental warnings) and **S3b** (actionable
OOM errors, ACCEPT) are complete; **S3a** (`EXL3_EXPANDABLE_SEGMENTS=1` default)
was **REJECTED** — keep default `0` on gfx1152, opt-in only.
**Next (explicit user request): public-repo release prep and publish** — prepare
the fork for public GitHub repo `exllamav3-860M` (README/license/attribution/
.gitignore, secret + private-path + large-binary audit, branch/push plan). The
user gave **explicit approval to push for the release phase**; push happens only
in that release phase, not during tuning integration.
Speed plan `/tmp/opencode/roofline_fix_plan.md` (Fix 3+) and deferred speed items
from the stability audit are **deferred**, not active.

Recent commits:
- HEAD (S3b): actionable OOM errors + final-failure cleanup (9 Python files,
  320+/17−, `.so` unchanged `6e459965…`); ACCEPT, bit-exact digest/KLD 0,
  clean 0/45-module rollback and in-process retry OK. S3a (expandable segments
  default-on) was tested and REJECTED (no commit; d0 PP −8.73%, hard HSA fault
  risk near full GTT).
- `6ece5161` (S2): warning-clean incremental build (`(void)` casts on 4 deliberate HIP
  error-consumption/OOM-cleanup sites + `-Wno-macro-redefined` in `hip_cflags()`)
  + docs; ACCEPT, plan-site 24 → 0 warnings, bit-exact, diagnostic-only.
- `5e0d66f4` (S1): safe MoE group-width/concurrency clamp (`EXL3_MOE_SAFE_GROUP`,
  `EXL3_ROCM_MOE_DEC_GROUP`) + docs; ACCEPT, bit-exact, default-neutral.
- `f73c8eb1` docs: record Fix 2a rejection/revert and stability/OOM focus pivot.
- `4cb1283b` handoff: record roles config commit `7c205bcb` for compaction.
- `7c205bcb` config: thin DeepSeek dispatcher + fresh Hy4.1 scout/implementer/verifier/integrator roles (relative edit grant fix); roles workflow ready.
- `9db7015f` rocm: Fix 1 `EXL3_GEMV_U_BOOST` — deeper GEMV k-tile pipeline,
  +2–3% steady decode (sclk-normalized +2.88% mean), bit-exact digest/KLD 0,
  trace notes below.
- `90808a5f` handoff: record valid import-isolated upstream-vs-fixes benchmark.
- `e23c2692` handoff: stopped fix scout launched on invalid benchmark.
- `a2b7309c` handoff: mark upstream benchmark invalid (editable install shadowed
  `sys.path.append`).
- `1293c14f` setup: patch ROCm ninja depfiles for header dependency tracking.
  Header edits now rebuild dependents; on a tree built before this, delete
  affected `.o` files or clean-build (stale `exl3_moe_inst_*.o` caused a hang).
- `8a2894a6` moe: per-expert K inside fused and decode kernels (mixed-K
  option B). Default on for mixed-K mul1 layers; `EXL3_MIXED_K_FUSED=0` restores
  dense path for A/B.
- `748c809f` doc: knob sweep (MOE_INT8, OCC_MAX, KV q8) and decode launch scope.
- `d0275074` rocm: tuned gfx1152 WMMA GEMM table (neutral end-to-end; routing
  `6d80dea2` was the +21% prefill win).
- `8ad2d7f1`/`3a30c045`/`5ec092df` mixed-K option A prototype (negative result,
  design note only; default off via `EXL3_MIXED_K`).

Built main `.so` sha256 `6e459965…` (S2); S1 baseline `e47f0a72…` saved at
`/tmp/opencode/s2_baseline.so` and `/tmp/opencode/exllamav3_ext.s1.so`; pre-S1 /
Fix 1 baseline `c3e54cc2…` saved at `/tmp/opencode/s1_baseline.so` and
`/tmp/opencode/exllamav3_ext.uboost1.so`; original pre-Fix-1 baseline
`/tmp/opencode/exllamav3_ext.pre_uboost.so` sha `1bd65132…` (see `.so` notes
at end for same-code A/B swapping).

Key reports/plans: `/tmp/opencode/scout-stability-memory-audit.md` (ranked
S1/S2/S3a/S3b stability/memory/OOM plan; S1/S2/S3b done, S3a rejected),
`/tmp/opencode/verify-s3a-expandable-segments.md` (REJECT),
`/tmp/opencode/impl-s3b-oom-errors.md`,
`/tmp/opencode/verify-s3b-oom-errors.md` (ACCEPT),
`/tmp/opencode/integrate-s3b-oom-errors.md`,
`/tmp/opencode/impl-s2-warnings.md`,
`/tmp/opencode/verify-s2-warnings.md` (ACCEPT),
`/tmp/opencode/integrate-s2-warnings.md`,
`/tmp/opencode/impl-s1-moe-group-width.md`,
`/tmp/opencode/verify-s1-moe-group-width.md` (ACCEPT),
`/tmp/opencode/integrate-s1-moe-group-width.md`,
`/tmp/opencode/roofline_fix_plan.md` (ranked speed fixes, DEFERRED),
`/tmp/opencode/upstream_vs_fixes_bench_valid.md` (valid upstream comparison;
`/tmp/opencode/upstream_vs_fixes_bench.md` is INVALID, do not cite),
`/tmp/opencode/hy_profile_report.md` (decode/prefill traces),
`/tmp/opencode/impl-agent-roles-docs.md` (5-role docs implementation),
`/tmp/opencode/scout-fix2-moe-down.md`,
`/tmp/opencode/impl-fix2a-moe-down-fence.md`,
`/tmp/opencode/verify-fix2a-moe-down-fence.md`,
`/tmp/opencode/impl-revert-fix2a.md` (Fix 2a rejected/reverted),
`/tmp/opencode/integrate-fix2a-negative.md`.

Quality gate used in this fork: **no fp16 reference exists**; compare fork build
vs dense/reference path at same config on saved logits KLD + byte-identical
greedy digest. For decode kernels use teacher-forced prefill+decode logits
(same prefix and forced suffix) because unconstrained decode can diverge on
near-ties. Report mean/median/max KLD and confident top-1.

## Current measured state

- Dense vs mixed-K option B (same build, interleaved, BPW 3.50):
  * PP2048 @ d0: dense 389.9/391.8 T/s → mixed 412.4/419.4 T/s (+6.4%).
  * TG128: dense 9.9/9.3 T/s → mixed 13.9/13.8 T/s (+44%).
  * 16K depth spot (PP512 TG64): dense 207.3 T/s / 9.3 T/s → mixed 214.4 / 14.3 T/s.
  * Earlier WMMA-routing build at PP2048 @ d16K (PP2048): 376.4/352.9 T/s
    vs llama.cpp fork 307.9 ± 5.0 (WMMA routing was +20% prefill).
- vs llama.cpp fork (same Qwen4 class, IQ4_XS ~4.25bpw, q8_0 KV, 5 reps):
  * llama.cpp: PP2048 d0 405.8 ± 2.6 T/s, d16K 307.9 ± 5.0; TG128 d0 23.74 ± 0.84,
    d16K 23.21 ± 0.05 (plain decode, no draft).
  * exllamav3 currently ~parity/slightly ahead at prefill d0, ahead at depth;
    plain decode ~14 T/s vs 23.7 (~60%) even though exl3 is lower bpw — genuine
    per-byte efficiency gap ~2×.
- Correctness evidence for option B (vs dense, same model/config):
  greedy 24-token digest identical; cache-less 192-pos prefill logits mean KLD
  0.00142/median 0.00018, top-1 100% confident; teacher-forced 24-step decode
  logits mean KLD 0.00326/median 0.00025, top-1 100%.
- Clean upstream (`fd83de62`, merge-base before our first commit) vs ours
  (code `1293c14f`, docs HEAD `e23c2692`), corrected import-isolated benchmark;
  report `/tmp/opencode/upstream_vs_fixes_bench_valid.md` (old
  `/tmp/opencode/upstream_vs_fixes_bench.md` is INVALID and must not be cited):
  * all 10 runs verified `IMPORT_CHECK` paths + distinct `.so` sha256
    (`d5a0b55b…` upstream, `1bd65132…` ours), `env -u PYTHONPATH`,
    `sys.path.insert(0, expected_root)`; upstream = `/tmp/opencode/exllav3_upstream`.
  * d0: PP 344.7 → 483.8 T/s (+40.4%), TG128 11.60 → 16.60 T/s (+43.1%)
    [means of U,O,O,U].
  * d16384: PP 312.7 → 406.3 T/s (+29.9%), TG 11.90 → 19.15 T/s (+60.9%)
    [means of U,O,O,U].
  * d65536: PP 294.1 → 378.4 T/s (+28.7%), TG 11.90 → 18.70 T/s (+57.1%)
    [one U,O pair; ~18–19 min warm prefix/run, peak GTT 19.99/22.35 GiB].
  * paired tail-20s sclk ~2.90–2.96 GHz, no bias favoring ours; mclk ~1000 MHz.
    All rc=0; upstream loads mixed-K via dense per-expert fallback. Upstream
    reproduces documented pre-fix baseline (~345/11.7 T/s d0), validating the
    arm. This restores the earlier WMMA-routing + option-B story end-to-end.
- Roofline / fix plan from fresh scout: `/tmp/opencode/roofline_fix_plan.md`.
  Key corrections: steady decode is depth-invariant (52.56 vs 52.75 ms/tok) and
  d0 depth gain was cold-start amortization (8-token warm lifts 13→19.6 T/s);
  active weights ~2627 MB/tok (HC 682, lm_head 509, other dense 1007, experts
  429) ≈ llama.cpp 2.659 GB; active BW ~53 GB/s (53% read roof) vs llama ~76;
  prefill `exl3_moe_kernel` ~2.67 TF (~62% of 4.34 TF FP16 WMMA roof), grid
  8 blocks = hardware 2-block/WGP limit, so prior occupancy estimate was wrong.
- **Fix 1 implemented (this commit)**: `EXL3_GEMV_U_BOOST` (default 1,
  compile-time `-DEXL3_GEMV_U_BOOST=0` restores old table) in
  `exllamav3_ext/rocm/quant/exl3_gemv_tiles_rdna.cuh` raises `U` pipeline depth:
  splitk T=2 bits≤3/≥4 2/1→3/2, T=1 ≤3/4-6/7-8 →4/3/2; single bits≤6/7-8 →
  4/2 (bits4 2→4). Built in steambox (27 TUs, exit 0; `.so` sha256 `c3e54cc2…`,
  build log `build/build_uboost.log`).
  * Quality vs baseline `.so` (`1bd65132…`): greedy 24-token digest identical;
    cache-less 192-pos prefill logits max abs diff 0 / KLD 0; teacher-forced
    24-step decode logits max abs diff 0 / KLD 0; top-1 100%.
  * Same-code `.so` swap A/B, warm steady harness
    `/tmp/opencode/bench_uboost_steady.py` PP2048/TG128 d0, 4 interleaved pairs:
    base/boost raw pairs +5.16%, +2.36%, +1.84%, −0.15% (mean +2.30%, median
    +2.10%); sclk-normalized mean +2.88%, median +2.54%; ~2.99 GHz pairs 20.11
    @2995→20.48@2990 (+1.84%) and 20.22@2997→20.19@2988 (−0.15%). Prefill
    unchanged within noise. Trace (`/tmp/opencode/uboost_trace_*`): dense
    GEMV single/splitk and lm_head improve ~20–44% with no spills; mixed MoE
    gate/up flat and VGPR 64→88, down −4%. Net +2–3% decode, less than scout's
    +7–13% estimate.
- **Fix 2a (`EXL3_MOE_DEC_REL_FENCE`) — REJECTED, REVERTED** (details in
  `doc/gfx1152-profile.md`): agent-scope release atomics on the two arrival
  counters of `exl3_gemv_fused_epilogue`, keeping last-arrival acquire fence;
  new `.so` `2499f6da…` vs baseline `c3e54cc2…`. Bit-exact gates (greedy digest
  `0f74b523…`, teacher-forced decode KLD 0, 192-pos prefill KLD 0), no hangs.
  4 interleaved warm steady PP2048/TG128 d0 pairs at sclk 2990–3000 MHz: raw TG
  −2.60/−3.05/+1.32/−5.10% (mean −2.36%, median −2.83%), clock-normalized mean
  −2.51% (0/4 ≥ +2%); PP moved −1.36% mean (±3–5% system noise caveat). Two
  order-reversed `profile_igpu 32 64` traces: down/control normalized +1.5% /
  −2.9% (~0% mean), controls swinging −15.7%/+2.7%; grid `(8192,8)`, VGPR 88,
  scratch 0 invariant. Both falsifier legs unmet; source reverted to HEAD
  `4cb1283b`, rebuilt `BUILD_EXIT=0` (`build/build_revert_fix2a.log`), installed
  `.so` back to `c3e54cc2…`, digest sanity `0f74b523…`.
- **S1 implemented, verified ACCEPT, committed** (details in
  `doc/gfx1152-profile.md` and `doc/env_vars.md`): `EXL3_MOE_SAFE_GROUP` default `1`
  (`=0` restores old path), checked `strtol` + `[1,32]` clamp on
  `EXL3_ROCM_MOE_GROUP`, `MAX(1, ...)` concurrency floor, `effective_width =
  min(width, max(1, slots))`, `l_group_size * l_num_groups <= slots` deadlock
  invariant, once-per-process diagnostics; new `EXL3_ROCM_MOE_DEC_GROUP` owns
  decode grouping (legacy `GROUP="0"/"1"` honored; width `>= 2` now prefill only).
  Fixes `num_sms=4` vs `MOE_SMS_PER_EXPERT=8` → `max_conc=0`/no co-resident group.
  Build `build/build_s1.log`, `BUILD_EXIT=0`, 14 pre-existing cosmetic warnings
  (clean build had 24; S2 pending). `.so` `c3e54cc2…` → `e47f0a72…`.
  * Quality: default `grid(8,1,1)` unchanged; greedy 24-token digest byte-identical
    `0f74b523…` (2 interleaved pairs); 192-pos prefill + teacher-forced 24-step
    decode logits KLD mean/median/max `0`, max abs diff `0`, top-1 `100%`.
  * Stability: `MOE_BPS=1`, `MOE_PIPE=0`, `HALF_MOE_PIPE=0`, `GROUP=9999/0/4/1`,
    `DEC_GROUP=0/1` all load + 32-token prefill cleanly with clamp fallbacks and
    identical digest; `SAFE_GROUP=0` negative controls reproduce exact old errors.
  * Default-path A/B sanity (3 reversed `bench_uboost_steady.py 2048 128` pairs,
    sclk ~2886–2912, mclk 1000): ΔTG +0.65% raw / +0.70% clock-norm, ΔPP −0.08%
    → neutral within ±5% noise; no speed claim. CUDA branch and per-knob KLD unmeasured.
- **S2 implemented, verified ACCEPT, committed** (details in
  `doc/gfx1152-profile.md`): 5 files, 9+/5−, diagnostic-only — `(void)` casts on
  `cudaGetLastError()` in `util.cuh:105` (`gpu_assert`) and `cudaFree(p)` OOM cleanup
  in `exl3_{gemv_rdna.cu:562,gemv_multirow_rdna.cu:170,mgemv_rdna.cu:164}`, plus
  `-Wno-macro-redefined` in `hip_cflags()` (`exllamav3/util/cuda_flags.py:113`,
  hipcc TUs only; `-Wmacro-redefined` restores; GCC `.cpp` and nvcc paths untouched;
  no new env vars). Plan-site incremental 3-TU build 24 → 0 warnings (12 `nodiscard
  hipError_t` + 12 `pyconfig.h` `_POSIX_C_SOURCE`/`_XOPEN_SOURCE`); 159-TU dependent
  recompile `/tmp/opencode/s2_full_recompile_after.log` 125 residual warnings all
  pre-existing/upstream/external (76 other-TU nodiscard, 42 `hipblaslt_e5m3.h`,
  6 GCC `.cpp` macro collisions, 1 `-Wunused-result`), 0 at S2 sites, 0
  `-Wmacro-redefined`. Build `build/build_s2.log` zero warnings, `BUILD_EXIT=0`.
  `.so` `e47f0a72…` → `6e459965…` (host `.text` identical, 7,998,579 B).
  * Quality: 2+2 interleaved greedy digest byte-identical `0f74b523…`; cache-less
    192-pos prefill + teacher-forced 24-step decode logits KLD mean/median/max `0`,
    max abs diff `0`, top-1 100% (186/186, 23/23). No perf benchmark (warning-only;
    none expected).
  * Known limitation: full clean post-edit build not rerun (pre-edit was 802
    warnings); residual upstream/full-clean noise out of S2 scope, no blanket `-w`.
- **S3a (`EXL3_EXPANDABLE_SEGMENTS=1` as gfx1152 default) — REJECTED (no commit;
  keep default `0`, opt-in only)** (`/tmp/opencode/verify-s3a-expandable-segments.md`):
   * Memory: SEQ=2304 frag 0.84 GiB/180 seg → 0.00 GiB/0 seg, torch reserved
     17.07 → 16.29 GiB; SEQ=230400 reserved 21.57 → 21.33 GiB; load +3.81–4.96 s.
     With +384 MiB GTT hold `=0` OOMs at `model_ls.py:603`, `=1` loads 22.14/22.35 GiB.
   * Decisive perf: d0 PP2048/TG128, 6 interleaved order-reversed pairs (sclk
     2836–2916, mclk 1000; ±5% clock caveat): PP mean −8.73% / median −8.18%
     (clock-norm −8.67% / −8.15%), 6/6 negative (−5.7% to −15.1%); TG +0.75% mean
     neutral. d16K spot PP −2.0%/−3.9%, TG −2.1%/−1.5% (noise).
   * Failure mode: +512 MiB GTT hold `=1` hits `HSA_STATUS_ERROR_MEMORY_FAULT` /
     SIGABRT 2/2 where `=0` fails cleanly 2/2. Digest `0f74b523…` identical 2+2;
     default-off and `PYTORCH_*_ALLOC_CONF` precedence confirmed.
- **S3b implemented, verified ACCEPT, committed** (details in
  `doc/gfx1152-profile.md`): 9 Python files, 320+/17−, error-path only, **no `.so`
  change** (`6e459965…`; `py_compile` OK; no new env vars). Adds `oom_context` /
  `oom_error` / `format_device_headroom` in `exllamav3/util/memory.py`,
  `alloc_cache_layer` in `cache/cache.py` and 4 call sites in
  `modules/{attn,mla_attn,dsv4}.py`, `_autosplit_oom_message` + terminal
  module/pinned/attached cleanup + `abort_deferred_load` in `model/model_ls.py`,
  `_alloc_fused_scratch` in `modules/block_sparse_mlp.py`, and wrapped OOM paths
  in `modules/qsa_indexer.py` / `modules/ple.py`.
   * Messages: failing component, requested bytes, device total/free/allocated/
     reserved/reusable/budget/transient/margin, cache layer bits/tokens/B-per-token,
     approximate max feasible `max_seq_len` + shortfall, and hints (lower
     `max_seq_len`, q8 KV `EXL3_CACHE_BITS=8` / `CacheLayer_quant` /
     `cache_mode 8,8`, lower batch/scratch, `EXL3_EXPANDABLE_SEGMENTS=1` **only**
     as opt-in with S3a caveats, close other GPU users). Type/cause preserved;
     non-OOM errors unchanged.
   * OOM paths: baseline left 44/45 (or 35/45) modules resident with bare error
     and broke retry; S3b leaves **0/45** (259 MiB torch_alloc), chains
     `from OutOfMemoryError`, `RETRY_OK` 2/2 at +384 MiB, also OK +448/+512 MiB
     and SEQ=462848, no HSA fault at default `=0`; q8 and opt-in expandable-segments
     +384 MiB long-context loads still succeed. Mock/real scratch OOM tests pass.
   * Quality: digest `0f74b523…` byte-identical 3/3; cache-less 192-pos prefill
     and teacher-forced 24-step decode KLD mean/median/max **0**, max abs diff **0**,
     top-1/confident 100% (186/186, 23/23). No perf benchmark / speed claim.
   * Caveats: max-seq-len estimate approximate (excludes fragmentation); reported
     `free` is post-`free_mem()`; redundant pinned-child `unload()`; HIP hard faults
     near full GTT uncatchable in Python; real (non-mock) OOM in `qsa_indexer`,
     `ple`, `_load_single`, pinned attention, multi-device unmeasured.
- Hy4.1 flash profiling report: `/tmp/opencode/hy_profile_report.md`.
  Decode trace (`/tmp/opencode/dec2-trace_kernel_trace.csv`): ~1034 launches/tok,
  92.8% GPU busy, 5.7 ms/tok host gap (7.2%), only 54 kernel names, top 10 =
  79.8% time. Active traffic ~2.74 GB/tok → ~37.5 GB/s at ~2 GHz trace clock
  (~56 at boost) vs 101.4 GB/s pure-read roof.
  * `exl3_moe_dec_dot_mixed<2,false,4>` gate/up: 9.09 ms/tok (12.4%), 284 MB/tok,
    ~31/47 GB/s (31%/46% roof) — biggest bandwidth deficit.
  * `exl3_moe_dec_dot_mixed<2,true,4>` down: 5.75 ms/tok (7.9%), 142 MB/tok,
    ~25/37 GB/s (25%/36% roof).
  * HC `gr_dots_decode` + `gr_finalize_decode`: 13.05 ms/tok (17.8%), 685 MB/tok,
    ~52.5/79 GB/s (~78% roof at boost); 79 calls/tok each; hc_count=4,
    hc_lowrank=256.
  * lm_head `exl3_gemv_dot_kernel<8>`: 9.03 ms/tok (12.3%), 509 MB/tok,
    ~56/85 GB/s (~84% roof at boost); K=8 U=1 in `exl3_tiles_u_single`.
  * other MR dot GEMVs: 15.31 ms/tok (20.9%), 1.12 GB/tok, ~67–73/100 GB/s
    (near roof at boost).
  * non-MoE MR had_in+dot total 36.95 ms/tok (50.5%), ~44/66 GB/s.
  * routing + act/merge 3.2 ms/tok (4.3%); attention ~0.36 ms/tok (0.5%).
  Prefill trace (`/tmp/opencode/pre2-trace_kernel_trace.csv`, profiled shares):
  `exl3_moe_kernel` 31.8% (1.83 TF vs ~5.8 TF practical roof; only 8 blocks
  total, 512 threads × 128 VGPR = 1 block/CU), HC prefill Triton 16.0%,
  `exl3_wmma` 14.1%, Hadamard/int8 13.8%, torch glue ~18.8%, GDN FLA 6.8%,
  rocBLAS SGEMM 3.2%.
- Host/PLE: `PLELayer.forward` only 0.44–0.57 ms/tok and ~2 KB/tok useful traffic
  (exllamav3 PLE much lighter than llama.cpp's 20 GiB Q8 PLE). cProfile shows
  CPU blocked on GPU drain: `expert_count.cpu().numpy()` 1.89 s per 2048-tok
  chunk (40 D2H syncs), QSA union dedup `torch.sort` ~0.5 s/chunk at depth,
  GDN recurrent stash `copy_`. Removing by forcing `EXL3_MOE_FUSED_ROWS=2048` +
  `REC_INT=32768` regressed PP2048 to 425 vs 469–487 T/s because wide 64-row MoE
  tiles are lost.
- Knob sweep results (`ab_results.txt`, `/tmp/opencode`):
  helps/needed defaults: `EXL3_GEMV_MR_M1=0` **−34.9% decode**, `EXL3_GEMV_LDS=1`
  −20/−12%, `EXL3_ROCM_GEMV_TILES=0` −20%, `EXL3_MOE_SHARED_STREAM=0` −15.5%,
  `EXL3_ROCM_FLA_TUNE=0` −19.5% TG (1 rep). Neutral: `EXL3_GEMV_TILES_T=1`,
  `EXL3_HC_FOLD=0`, `EXL3_ROCM_MR_WEIGHTED=0`, `EXL3_ROCM_HALF_GEMV=0`,
  `EXL3_NGRAM_CACHE_MB=256`, `EXL3_MOE_SHARED_COOP=0`, `EXL3_GEMV_MAX_M=4`.
  **Former crash-on-load knobs (FIXED by S1)**: `EXL3_ROCM_MOE_PIPE=0`,
  `EXL3_ROCM_MOE_BPS=1`, `EXL3_ROCM_HALF_MOE_PIPE=0` — gfx1152 reports
  `DevCtx::num_sms=4` while `MOE_SMS_PER_EXPERT=8`; now load with safe clamp
  fallbacks under `EXL3_MOE_SAFE_GROUP=1` (diagnostic knobs, per-knob KLD
  unmeasured; `EXL3_MOE_SAFE_GROUP=0` restores old errors).

## Active job / next steps

- **Completed**: valid upstream-vs-fixes benchmark
  (`/tmp/opencode/upstream_vs_fixes_bench_valid.md`; invalid predecessor
  `/tmp/opencode/upstream_vs_fixes_bench.md` marked do-not-cite).
- **Completed**: corrected roofline / fix plan `/tmp/opencode/roofline_fix_plan.md`.
- **Completed**: Fix 1 U-pipeline boost — implemented, built, bit-exact quality
  gates passed, interleaved A/B measured (+2–3% steady decode, not scout's
  +7–13% estimate; see current state above).
- **Completed**: 5-role agent config/docs alignment (`7c205bcb`: AGENTS.md,
  SKILL.md, `.opencode/agents/*.md`, this HANDOFF) — no code/build/GPU changes;
  roles workflow ready; main `.so` remains Fix 1 `9db7015f` / `c3e54cc2…`.
- **Completed**: Fix 2a release/acquire epilogue experiment — bit-exact but
  REJECTED by independent verifier (no paired TG gain, no down-kernel trace
  reduction); reverted to HEAD `4cb1283b`, rebuilt `.so` `c3e54cc2…`, digest
  sanity `0f74b523…`. Active jobs: none. No GPU jobs running.
- **Completed**: stability / warnings / memory / OOM audit
  (`/tmp/opencode/scout-stability-memory-audit.md`), followed by **S1** safe MoE
  group-width/concurrency clamp (`5e0d66f4`) and **S2** compiler warning cleanup
  (`6ece5161`, 24 → 0 plan-site warnings), and **S3b** (HEAD, actionable OOM
  errors, 9 Python files); all implemented, ACCEPT verified and committed. **S3a**
  (`EXL3_EXPANDABLE_SEGMENTS=1` default) was measured and **REJECTED** (opt-in
  only). Active jobs: none. No GPU jobs running.
- **Next step (explicit user request): public-repo release prep and publish** —
  prepare fork for public GitHub repo `exllamav3-860M`: README/license/attribution
  check, `.gitignore`, secret + private-path + large-binary/history audit, branch
  and push plan. User gave **explicit approval to push for the release phase**;
  push happens only in that release phase (not in tuning integration, no PR).
- **Speed tuning paused**: `/tmp/opencode/roofline_fix_plan.md` (Fix 3 nontemporal
  loads, Fix 4 prefill wide tiles, Fix 6 async MoE tier planning, `lm_head`/U-single
  sweep) and audit-deferred speed items are **deferred** until further notice.

Ranked levers (original hy-profile estimates; superseded by the corrected
roofline/fix-plan numbers in the compaction and measured state above — e.g.
Fix 1 U-boost delivered +2–3%, not +7–13%, and prefill MoE wide tiles
~1.5–3.5%, not 10–15%):
1. **Mixed MoE decode kernels** (14.85 ms/tok, 426 MB/tok at ~29 GB/s = ~43% roof
   at boost): `exl3_tiles_u_splitk()` gives U=1 for bits≥4 at T=2 (2–3 dwords/
   lane in flight) on small 256/512-block grids; deeper k-tile software
   pipelining / split-K retuning; expected ~5–9 ms/tok = 8–13% decode.
2. **Prefill MoE occupancy & tiling** (31.8% prefill, 1.83 vs 5.8 TF roof): fix
   `MOE_SMS_PER_EXPERT`/`num_sms=4` handling, cut VGPR ≤64 for 2 blocks/WGP,
   add 32/48-row wide tiles for K=2–4 and 64-row for K=5.0 (5.99% of matrices
   are K=5.0 currently stuck at 16-row in `moe_gemm_rows_pipe`); ~10–15% prefill.
3. **HC decode load pipelining** (13.05 ms/tok, 17.8%, ~79% roof at boost):
   `GR_DECODE_UNROLL=5` with 64-thread dot blocks; deeper unroll / 128-thread
   dots / 32 B loads; ~2–4% decode.
4. **lm_head K=8** `exl3_tiles_u_single` U=1 (9.03 ms/tok, 509 MB): 1–3% decode.
5. **Async/device-side MoE tier planning** to remove per-layer `.cpu()` and
   stash D2H syncs while preserving wide tiles: bounded 5–15% prefill.
6. **Speculative MTP/draft** (TabbyAPI with draft ~23.5 T/s vs 13.9 target-only;
   exllamav3 has online confidence calibrator) — biggest system-level win but
   separate from plain-decode parity.

Dead ends already measured (do not repeat):
- Fix 2a `EXL3_MOE_DEC_REL_FENCE` (agent-scope release atomics on MoE down
  epilogue arrival counters; bit-exact, no wall-time gain; reverted).
- mixed-K option A grouped launches; `EXL3_MIXED_K=1`; `EXL3_GEMV_MR_M1=0`;
  LDS/direct GEMV cores; `EXL3_MOE_SHARED_STREAM=0`; `EXL3_MOE_FUSED_ROWS>512`
  or losing 64-row wide MoE tiles; KV 8-bit at 16K; `EXL3_GRAPHS=1`;
  `EXL3_ROCM_MOE_INT8=1`/`EXL3_RDNA_OCC_MAX=2` noise defaults.
- **S3a `EXL3_EXPANDABLE_SEGMENTS=1` as gfx1152 default** (REJECT: −8.73% mean
  d0 PP2048 across 6/6 interleaved pairs, +4–5 s load, hard
  `HSA_STATUS_ERROR_MEMORY_FAULT`/SIGABRT 2/2 at +512 MiB GTT; keep default `0`,
  opt-in only with caveats; `/tmp/opencode/verify-s3a-expandable-segments.md`).
- Stability-audit dead ends (see `/tmp/opencode/scout-stability-memory-audit.md` §7):
  `EXL3_SPARSE_KV_SYSMEM=1` on this UMA host (blocked by `EXL3_HOST_MEM_RESERVE_MB`),
  `EXL3_ROCM_MOE_GROUP=4` as group-width workaround (overloaded decode grouping,
  now split by S1), `EXL3_ROCM_MOE_BPS=999` (silently ignored, only `forced == 1`),
  blanket `-w` or editing hipify-generated `.hip`/`*_hip.cuh` for warnings (S2
  instead used scoped `-Wno-macro-redefined` in `hip_cflags()` plus four `(void)`
  casts; `-Wmacro-redefined` restores diagnostics).
- llama.cpp fork dead ends on gfx1152: side-stream small-weight L2 prefetch
  (−9.1% decode), PLE per-row madvise skipping (−3.4%), dense Q4_0 row-innermost
  grid, GDN prologue fusion, larger ubatch; FA kv_rows/sparse-KV-tile work not
  a decode lever here (attention 0.36 ms/tok; QSA union/chunked FLA already
  present).

Useful llama.cpp fork docs for ideas: `/var/home/fine/gitclones/llama-cpp-860M`
`bench/results/{DECODE-BUDGET-2026-12-14,PP2048-0-16K-PROFILE-2026-12-15,FUSION-INVENTORY-2026-12-13,GDN-GAP-2026-12-13,MEMORY-BW-SOURCES-2026-12-13,PMU-DRAM-PROFILE-2026-12-20,INFO-SWEEP-2026-12-20,PROFILING-GAPS-2026-12-20,HOST-STAGE-PROFILE-2026-12-20,PLE-ADVISE-iter32-2026-12-20,DECODE-WEIGHT-PREFETCH-iter33-2026-12-20,Q4_0-MMQ-UBATCH-2026-12-20}.md`,
`bench/docs/{ROOFLINE,PROFILING,METHOD,HARDWARE-gfx1152}.md`,
`patches/manifest.tsv`, `CHECKLIST.md`, `bench/HANDOFF.md`.

## Build / bench quick reference

- Build inside distrobox:
  `distrobox enter steambox -- bash -lc 'cd /var/home/fine/AI-slop/exllamav3/exllamav3 && ROCM_HOME=/opt/rocm PATH=/opt/rocm/bin:$PATH MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1152 /var/home/fine/AI-slop/exllamav3/venv/bin/python setup.py build_ext --inplace'`
- Profile harness: `/var/home/fine/AI-slop/exllamav3/venv/bin/python tools/profile_igpu.py MODEL_DIR 2048 128 DEPTH`
  (`DEPTH` 0 / 16384 / 65536; `EXL3_CACHE_BITS=8` optional q8 KV).
- Digest: `tools/gen_digest.py [MODEL_DIR] [tokens]`.
- Trace: `ROCPROFILER_REGISTER_ENABLED=1 /var/home/fine/AI-slop/exllamav3/venv/bin/rocprofv3 --kernel-trace -f csv -o <prefix> -- /var/home/fine/AI-slop/exllamav3/venv/bin/python -u tools/profile_igpu.py MODEL_DIR 32 64`
  (trace CSV rows are timestamp-sorted; grid fields are workitems).
- GPU clock ramps 720→3000 MHz; single-pair deltas under ~8% are noise. TabbyAPI
  on :5000 must be idle; no builds/CPU-heavy work during a measurement; one GPU
  owner at a time. Saved `.so` backups in `/tmp/opencode`: `s2_baseline.so` /
  `exllamav3_ext.s1.so` (S1 `e47f0a72…`), `exllamav3_ext.s2.so` / `s2_new.so`
  (installed S2 `6e459965…`, unchanged by Python-only S3b; also `s3b_baseline.so`),
  `exllamav3_ext.pre_uboost.so`
  (baseline before Fix 1, sha `1bd65132…`), `s1_baseline.so` /
  `exllamav3_ext.uboost1.so` / `fix2a_baseline.so` (pre-S1 / Fix 1 baseline,
  sha `c3e54cc2…`),
  `exllamav3_ext.fix2a.so` (rejected Fix 2a build, sha `2499f6da…`, do not
  install), `exllamav3_ext.tuned.so` (pre-option-B dense/WMMA),
  `exllamav3_ext.mixedk1.so`, `exllamav3_ext.mixedk2.so`. Fix-1 A/B swapped
  these two `.so`s (Python API unchanged); old pre-mixed-k signatures lack
  newer Python kwargs, so prefer same-build env knob A/B (`EXL3_MIXED_K_FUSED=0`).
