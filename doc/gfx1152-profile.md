# gfx1152 (Radeon 860M / Krackan) profile notes

Device: AMD Radeon 860M, gfx1152, 8 CU, GTT shared with host.
Model: Qwen4-35B-A3B EXL3-KFC 3.50bpw (256 experts, 8 active, GDN + QSA hybrid),
no draft model.
Tool: `tools/profile_igpu.py` (PP 2048, TG 128/TG 1).

## Baseline (single run, exploratory; clock variance is +-2-3 %)

| shape | rate |
|---|---:|
| PP 2048 prefill | 292.9 T/s |
| TG 128 decode | 11.0 T/s (no draft model) |

## Kernel trace

`rocprofv3 --kernel-trace -f csv` needs `ROCPROFILER_REGISTER_ENABLED=1`:
`exllamav3/__init__.py` defaults it to 0 (to keep the HSA event thread from
spinning), which also disables kernel dispatch records. Without it the trace
is empty.

Inference-only window (from the first attention kernel onward), 170,624
dispatches, 14.58 s kernel time over a 28.26 s span:

| share | kernel | note |
|---:|---|---|
| 21.8 % | `Cijk_Ailk_Bljk_HSS_BH_MT64x32x8...` | hipBLAS, 390 calls |
| 8.8 % | `_gr_dots_split_h_kernel` | custom |
| 8.6 % | `_qsa_union_attn_kernel` | QSA attention |
| 5.1 % | `Cijk_Ailk_Bljk_HHS_BH_MT128x128x16...` | hipBLAS f16 |
| 4.9 % | `_gr_gate_4stream_kernel` | custom |
| ~8.5 % | `igemm_had_rdna_kernel<...>` | INT8 prefill, all variants |
| ~10 % | `exl3_gemm_kernel<...>` | EXL3 quantized GEMM, all variants |
| ~8.5 % | torch `gather`/`index_copy`/`add`/elementwise | dense per-expert MoE path |
| 1.3 % | `Cijk_Ailk_Bljk_HSS_...MT128x32x16` | hipBLAS |
| ~1.5 % | GDN (`recompute_w_u_fwd`, `chunk_gated_delta_rule...`) | |
| 1.4 % | `_paged_attn_prefill_kernel` | |
| 1.9 % | `had_r_128_quant_int8_smem_rdna_wmma_kernel<true>` | |

## Observations

1. **hipBLAS GEMMs were ~27 % of inference kernel time** in this early trace,
   mostly the `MT64x32x8` HSS kernel. **Superseded:** `rocm/wmma_gemm.cuh:37-38`
   now maps `__gfx1152__` and a tuned gfx1152 table routes most `hgemm` calls to
   the WMMA kernels (1039/1157 in the routing A/B below), leaving only n = 1
   fp32-output GEMV shapes on hipBLAS.
2. **Dense per-expert MoE artifacts**: ~8.5 % in torch-native
   gather/index_copy/add/elementwise kernels. The model's experts have six
   different bitrates (2.0-5.0), so `uniform_k` is false and the fused MoE
   paths are never built (block_sparse_mlp.py `load_local`).
3. **rocBLAS SGEMM issue (ROCm/rocm-libraries #17726)**: the `SB_MT32x32x8`
   kernels appear, 5 TN calls for 103 ms (~0.7 % of the window) plus one
   negligible NN call. Real but not a main contributor in this model.
4. **Launch-bound**: 170k dispatches, ~48 % of the span is gaps. `EXL3_GRAPHS`
   defaults to 0 on ROCm.

## gfx1152 WMMA table routing (commit 6d80dea2)

`hgemm` calls in the PP 2048 / TG 128 workload: 1039 routed to the WMMA
kernel, 118 left on hipBLAS (mostly n = 1 fp32-output GEMV shapes, e.g.
m = 1792 n = 1 k = 2048).

Interleaved A/B, 2 pairs, same binary pair (old = pre-patch .so, new = patched):

| arm | prefill T/s | decode T/s |
|---|---:|---:|
| old | 339.9 | 11.5 |
| new | 436.8 | 12.0 |
| old | 351.1 | 11.9 |
| new | 398.9 | 11.7 |

Prefill +21 % mean (+28.5 % / +13.6 % per pair), decode within noise.
Single-run clock variance is +-5 %, so these are exploratory, not a gate.

## vs llama.cpp fork (igpu-20261217 table, Qwen4-35B-A3B UD-IQ4_XS)

| metric (d0) | exl3 pre-patch | exl3 post-patch (median of 10, range) | llama.cpp fork HIP |
|---|---:|---:|---:|
| prefill pp2048 | ~345 T/s | 416 (363-434) | 405.8 +- 2.6 |
| decode tg128 | ~11.7 T/s | ~12.0 | 23.74 +- 0.84 |

Not apples-to-apples: IQ4_XS (~4.25 bpw) vs EXL3 3.5 bpw; llama.cpp rows use
q8_0 KV, TuneD gpu-first, 27G guard and 5 reps with 95% CI, while the exl3
numbers are FP16 KV, single runs, no TuneD profile. Decode has no draft model
in the exl3 arm (server logs with a draft model show 23.5 T/s). Both measured
near depth 0; exl3 at depth is not measured yet.

## Prefill at 16K depth

PP 2048 measured after a 16K-token warm prefix (tools/profile_igpu.py depth arg),
interleaved A/B:

| arm | run 1 | run 2 |
|---|---:|---:|
| old | 311.9 | 294.2 |
| new | 376.4 | 352.9 |

+20.3 % mean for the WMMA routing, same as at depth 0. Against the llama.cpp
fork's 16K row (307.9 +- 5.0 T/s, q8_0 KV) the new build is ~18 % ahead with
FP16 KV. Two runs per arm, no TuneD profile: exploratory.

## Decode profile (PP 32, TG 64, kernel trace)

From the first exl3 GEMV to the end of the trace: 456,428 dispatches for 64
generated tokens, i.e. ~7,100 kernel launches per token, with the GPU busy
only ~29 % of the window (8.94 s of kernel time).

| bucket | share of kernel time |
|---|---:|
| exl3 custom kernels | 85.4 % |
| torch native | 12.8 % |
| hipBLAS | 1.7 % |

Top kernels: `_gr_dots_split_h_kernel` 7.6 %, `_gr_gate_4stream_kernel` 4.7 %,
`igemm_had_rdna_kernel<64,2,4,false,true>` 4.3 %, `exl3_gemv_dot_kernel<8,false,2,4>`
4.2 %, `exl3_wmma_gemm_kernel_ks1<half,...>` 4.0 %,
`exl3_wmma_gemm_kernel<float,...>` 4.0 %, `gr_finalize_decode_kernel` 3.1 %,
`gr_dots_decode_kernel` 2.9 %, then 25k-call torch elementwise/index_copy
glue.

Decode is launch-bound, not FLOP-bound: the fix direction is fewer launches
(EXL3_GRAPHS, fused MoE, fewer torch glue ops), not faster single kernels.

`EXL3_GRAPHS=1` A/B on the same workload: decode 12.4/11.7 T/s with graphs vs
12.3/11.9 without, prefill unchanged. Confirms the documented ROCm default
(HIP graph replay is not faster per node): leave graphs off, and reduce
launches structurally instead (fused MoE, fewer torch glue ops).

## Per-shape WMMA table tuning

tools/tune_wmma.py swept the 24 traced shapes across the 21 configs: every
shape beat hipBLAS (mean x4.01 in the microbench) and got an entry in a new
gfx1152 table, selected by arch name (gfx1151 keeps its 532-entry table; both
share the same kernel bodies).

End-to-end A/B, previous routing build vs tuned-table build, interleaved:

| arm | run 1 | run 2 |
|---|---:|---:|
| previous table (gfx1151 configs) | 430.5 | 435.6 |
| gfx1152 tuned table | 453.4 | 414.1 |

Neutral within the +-5% clock noise: the routing patch was the win, per-shape
config retuning adds nothing measurable on this workload. The table is kept
because it is the gfx1152-specific data and is not a regression.

## Knob sweep and launch scoping

Interleaved pairs unless noted; all within the +-5% clock noise band.

| knob | arm A | arm B | verdict |
|---|---|---|---|
| `EXL3_ROCM_MOE_INT8=1` (default 0 on gfx11) | 403.8/445.5 T/s | 447.9/428.5 T/s | +3% mean prefill, decode flat: noise, keep default |
| `EXL3_RDNA_OCC_MAX=2` (default 1) | 426.6/433.6 T/s | 455.6/438.7 T/s | +4% mean prefill, decode flat, no deadlock on these shapes; default stays 1 (deadlock guard) |
| KV cache 8-bit (default FP16), 16K depth | 225.5/246.9 T/s prefill, 10.9/10.7 decode | 203.5/257.5 prefill, 10.0/10.6 decode | no win: dequant offsets the bandwidth saving |

Launch scoping for decode (PP 32 TG 64 trace, ~7158 launches/token):

| family | per token |
|---|---:|
| `exl3_gemv*` | 2571 |
| torch glue (`at::native`) | 2277 |
| `__amd_rocclr_copyBuffer` (HIP copies) | 1154 |
| `gr_*` routing | 170 |
| `exl3_gemm*` | 65 |
| hadamard | 42 |
| `igemm_had*` | 38 |

The two dominant sources are per-expert GEMVs and glue/copies from the dense
MoE path, i.e. the mixed-K problem again in launch form: a per-expert-K fused
kernel (option B) is the only change that removes both at once.

## Mixed-K option B: in-kernel per-expert K

Implemented per-expert K inside the fused `exl3_moe` kernel and the ROCm fused
decode GEMV kernels (`exl3_moe_dec_dot_mixed`, grouped variant), with Python
wiring through `MultiLinear.K2`/`K_dec` and `BC_BlockSparseMLP`.  Default on for
mixed-K mul1 layers (`EXL3_MIXED_K_FUSED=0` restores the dense path for A/B).
Details and correctness in `doc/mixed-k-moe.md`.

Correctness vs dense (same model/config, no upstream/fp16 reference here):
greedy 24-token digest identical; cache-less prefill logits KLD mean 0.00142
(median 0.00018, p90 0.00224); teacher-forced decode logits KLD mean 0.00326
(median 0.00025), top-1 100% at 23 confident steps.

Same-build A/B, interleaved (dense = `EXL3_MIXED_K_FUSED=0`):

| arm | PP 2048 @ d0 | TG 128 |
|---|---:|---:|
| dense | 389.9 / 391.8 T/s | 9.9 / 9.3 T/s |
| mixed-K option B | 412.4 / 419.4 T/s | 13.9 / 13.8 T/s |

+6.4% prefill, +44% decode.  16K-depth single-pair spot check (PP512 TG64
@ d16384): prefill 207.3 -> 214.4 T/s (+3.4%), decode 9.3 -> 14.3 T/s (+54%).
Dense absolute rates drifted lower this session; compare paired deltas only.

## Clean upstream comparison, corrected roofline and U-pipeline decode fix (2026-12-24)

### Clean upstream vs our fixes, import-isolated

After an initial run was invalidated (the venv editable-install `.pth` shadowed
`sys.path.append`, so both arms had loaded our build), the corrected benchmark
used `sys.path.insert(0, expected_root)` plus assertions on
`exllamav3.__file__` and `exllamav3_ext.__file__`; all 10 runs verified distinct
paths and `.so` sha256s (`d5a0b55b…` upstream vs `1bd65132…` ours), `env -u
PYTHONPATH`, interleaved order `U,O,O,U` at d0/d16K and `U,O` at d64K.

| depth | PP2048 upstream → ours | PP Δ | TG128 upstream → ours | TG Δ |
|---:|---|---:|---|---:|
| 0 | 344.7 → 483.8 T/s | +40.4% | 11.60 → 16.60 T/s | +43.1% |
| 16384 | 312.7 → 406.3 T/s | +29.9% | 11.90 → 19.15 T/s | +60.9% |
| 65536 | 294.1 → 378.4 T/s | +28.7% | 11.90 → 18.70 T/s | +57.1% |

Paired tail-20s sclk ~2.90–2.96 GHz with no bias toward ours; upstream
reproduced the prior pre-fix baseline (~345/11.7 T/s at d0), reported in a
local validation report (not included in this repo).

### Depth-warmup and roofline corrections

- Depth gain in `profile_igpu.py` is cold-start amortization, not algorithmic
  depth scaling: steady decode is 52.56 ms/tok at d0 vs 52.75 ms/tok at d16K
  (~19.0 T/s, ±0.4%); an 8-token warm decode in the same process lifts d0
  TG128 from ~13 T/s to 19.64 T/s. Recent llama.cpp rows are steady-state; the
  true steady-state decode gap was ~18–20%, not 30%.
- Exact active weight traffic is ~2627 MB/tok (HC 682, `lm_head` 509, other
  dense 1007, routed experts 429), essentially equal to llama.cpp's PMU
  2.659 GB. At boost, active bandwidth is ~53 GB/s (~53% of the 101.4 GB/s read
  roof) vs llama.cpp ~76 GB/s.
- Prefill `exl3_moe_kernel` is ~2.67 TF at boost (~62% of the 4.34 TF FP16 WMMA
  roof), with grid 8 blocks = 2 blocks/WGP × 4 WGPs, already the hardware
  2-block/WGP limit. The earlier 10–15% "occupancy" prefill estimate was not
  supported; realistic MoE prefill gain is ~1.5–3.5% from wide tiles.
- Ranked deficits: dense non-HC/non-lm_head GEMVs ~16.3 ms/tok / 1007 MB (61%
  roof), mixed MoE gate/up+down ~10.2 ms/tok / 429 MB (42% roof), HC ~8.8 ms /
  682 MB (76%), `lm_head` ~6.0 ms / 509 MB (83%). Scout plan: local roofline fix plan (not included in this repo).

### Fix 1: deeper GEMV k-tile pipeline (`EXL3_GEMV_U_BOOST`)

`exllamav3/exllamav3_ext/rocm/quant/exl3_gemv_tiles_rdna.cuh` raises the compile-time
`U` table in `exl3_tiles_u_splitk` / `exl3_tiles_u_single` (default
`EXL3_GEMV_U_BOOST=1`; `-DEXL3_GEMV_U_BOOST=0` restores the old table):

| path | old U | boosted U |
|---|---|---|
| split-K, T=2, bits ≤3 / ≥4 | 2 / 1 | 3 / 2 |
| split-K, T=1, bits ≤3 / 4–6 / 7–8 | 4 / 2 / 1 | 4 / 3 / 2 |
| single-warp, bits ≤6 / 7–8 | 4 (bits 4: 2) / 1 | 4 / 2 |

`U` only controls how many k-tiles' loads are issued before decoding;
`exl3_tiles_step` still decodes and accumulates in k order, so results are
bit-identical. Verified vs baseline build (`1bd65132…`, before this change):
greedy 24-token digest identical; cache-less 192-position prefill logits KLD
mean/median/max 0, max abs diff 0; teacher-forced 24-step decode logits KLD 0,
max abs diff 0; top-1 100%. Build in a ROCm container rebuilt 27 TUs, exit 0, new `.so`
sha256 `c3e54cc2…` (local build log not included in this repo).

Interleaved same-code `.so` swap A/B with a warm steady decode harness
(local warm steady decode harness, not included in this repo; PP2048/TG128 d0,
16-token warm decode,
in-process sclk sampling):

| pair | order | base TG128 @ sclk | boost TG128 @ sclk | raw Δ | sclk-normalized Δ |
|---:|---|---:|---:|---:|---:|
| 1 | base, boost | 17.43 @ 2298 MHz | 18.33 @ 2274 MHz | +5.16% | +6.27% |
| 2 | boost, base | 17.40 @ 2298 MHz | 17.81 @ 2282 MHz | +2.36% | +3.07% |
| 3 | base, boost | 20.11 @ 2995 MHz | 20.48 @ 2990 MHz | +1.84% | +2.01% |
| 4 | base, boost | 20.22 @ 2997 MHz | 20.19 @ 2988 MHz | −0.15% | +0.15% |

Mean raw +2.30% (median +2.10%), mean sclk-normalized +2.88% (median +2.54%);
at matched ~2.99 GHz the gain is small (+1.84% / −0.15%, mean +0.85%).
Prefill unchanged within noise (only decode GEMV paths use these tables).
The scout's +7–13% estimate was optimistic: kernel traces show dense GEMV
single/splitk and `lm_head` improve ~20–44% (e.g. `exl3_gemv_dot_kernel<8>`
mean 7.34 → 5.64 ms, VGPR 32→40; `exl3_gemv_mr_dot_single<5>` 130.8 → 73.6 µs,
VGPR 40→64; no scratch spills), while mixed MoE gate/up is flat (165.0 →
165.1 µs) and its VGPR rises 64→88, down improves ~4%. Net decode gain is a
modest +2–3%. Kept default on: bit-exact, no regression, small positive win.

### Fix 2a (rejected, reverted): release/acquire arrival in MoE down fused epilogue

Target: `exllamav3/exllamav3_ext/rocm/quant/exl3_gemv_kernel_rdna.cuh`,
`exl3_gemv_fused_epilogue` (called by `exl3_moe_dec_dot_mixed<2,true,4>` on the
decode down path, plus other non-gated callers). Compile-time gate
`#ifndef EXL3_MOE_DEC_REL_FENCE / #define EXL3_MOE_DEC_REL_FENCE 1` (default on;
`-DEXL3_MOE_DEC_REL_FENCE=0` restores the previous code). Steps 2 (`seg_counter`)
and 4 (`red_counter`) replaced wave-uniform `__threadfence()` + `atomicAdd` with
`__hip_atomic_fetch_add(..., __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT)` on
`lane == 0`; steps 3/5 kept `__threadfence()` acquire on the last-arriving warp,
counter resets and `exl3_gemv_had_out_128_{f,h}` verbatim. Ordering only, no
arithmetic or reduction-order change; no Python/host API change.

gfx1152 ISA findings from standalone `amdclang++ --offload-arch=gfx1152` probes:
`__threadfence()` is **agent-scope seq_cst** (not system-scope), lowering to
`s_waitcnt lgkmcnt(0); s_waitcnt_vscnt null,0x0; buffer_gl1_inv; buffer_gl0_inv`;
the release atomic lowers to the same waitcnts plus
`global_atomic_add_u32 ... glc` without `buffer_gl*_inv`. At HEAD the epilogue
executed 1296 fences/launch = 51,840 agent-scope seq_cst fences/tok, 88.9% on the
two arrival sites. The acquire invalidation must stay on last-arriving warps
(bypassing it is an L0/L1 coherence hazard on gfx1152); `__ldcg` on vector Cb
loads is a dead end (4 scalar 32-bit atomic loads per lane).

Build: local build log (not included in this repo), `BUILD_EXIT=0`, 3 dependent TUs rebuilt; new `.so`
sha256 `2499f6da2627204460c1e827e1e1cd99586b9ceec04d0c095f11d604f397446a`
(local rejected-fix `.so`) vs baseline Fix 1 `.so`
`c3e54cc226a5cc11fd7fc46e99655a60bd8370b38f57aa8343719b2ac61a7297`
(local baseline `.so`). Correctness was **bit-exact** in both
implementer and independent verifier runs: greedy 24-token digest identical
(`0f74b52300a6151f112ee90b71483895153071e889b04222a93fdf2d98af01fa`),
teacher-forced 24-step decode logits KLD mean/median/max 0 and max abs diff 0
(top-1 100%, 23/23 confident), cache-less 192-position prefill logits KLD 0
(top-1 100%, 186/186), no hangs across 8 verifier runs.

Interleaved order-reversed same-code `.so` swap A/B, warm steady decode
(local warm steady decode harness, not included in this repo; PP2048/TG128 d0,
16-token warm decode,
sclk 2990–3000 MHz, mclk 1000 MHz; ±5% single-run clock/thermal noise caveat,
sclk ramps 720→3000 MHz; PP2048 is unaffected by this decode-only change):

| pair | order | base TG128 @ sclk | new TG128 @ sclk | raw Δ | clock-norm Δ @2990 MHz | PP Δ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | base, new | 19.97 @ 2996 | 19.45 @ 2997 | −2.60% | −2.64% | −2.13% |
| 2 | new, base | 19.97 @ 2991 | 19.36 @ 2996 | −3.05% | −3.22% | +1.59% |
| 3 | new, base | 19.76 @ 2990 | 20.02 @ 3000 | +1.32% | +0.98% | −0.04% |
| 4 | base, new | 19.60 @ 2992 | 18.60 @ 2994 | −5.10% | −5.17% | −4.86% |

Raw TG Δ mean **−2.36%** / median **−2.83%** (unpaired 19.825 → 19.358 T/s);
clock-normalized mean **−2.51%** / median **−2.93%**; 0/4 pairs ≥ +2%. PP also
moved −1.36% mean, so the TG shift is system/thermal noise, not a proven
regression — but definitively no ≥2% gain.

Clock-normalized trace check (2 order-reversed pairs, `profile_igpu 32 64`,
`ROCPROFILER_REGISTER_ENABLED=1 rocprofv3 --kernel-trace`): target
`exl3_moe_dec_dot_mixed<2, true, 4>` grid `(8192,8,1)` workitems, VGPR 88,
scratch 0, LDS 0 (all invariant) showed no reduction; down/`gr_finalize_decode_kernel`
control median ratio moved +1.5% (pair 1, base→new) and −2.9% (pair 2,
new→base), ≈0% mean. Untouched control kernels swung widely (gate/up
`exl3_moe_dec_dot_mixed<2,false,4>` −15.7% / +2.7% on means), confirming
clock/thermal dominance. No VGPR or scratch regressions in other
`exl3_gemv_fused_epilogue` callers.

**Verdict: REJECT** on both legs of the scout falsifier (no ≥2% paired steady TG
gain AND no ≥5% clock-normalized down-kernel reduction). The ISA-level removal of
`buffer_gl*_inv` on 88.9% of arrivals yields no measurable wall time here (the
waitcnt drain likely already overlaps the epilogue tail). Change fully reverted to
HEAD `4cb1283b`, rebuilt in a ROCm container (local build log not included in this repo,
`BUILD_EXIT=0`), installed `.so` back to baseline `c3e54cc2…` byte-identical to
local baseline `.so`, and greedy digest `0f74b523…` reproduced.
Local scout, implementer and verifier reports are not included in this repo.

## Stability Fix S1: safe MoE group width / co-residency clamp (2026-12-24)

Local stability/memory audit (§2.1, §5 Fix S1, §8 Q2) and independent
implementer / verifier reports (**ACCEPT**; reports not included in this repo).
Files:
`exllamav3/exllamav3_ext/quant/exl3_moe.cu`,
`exllamav3/exllamav3_ext/rocm/quant/exl3_gemv_multirow_rdna.cu`.

**Cause:** gfx1152 reports `DevCtx::num_sms = 4` while `MOE_SMS_PER_EXPERT = 8`.
`exl3_moe_max_concurrency() = MIN(num_sms * bps / moe_group_width(), 64)` returned `0`
with `EXL3_ROCM_MOE_BPS=1` or `EXL3_ROCM_MOE_PIPE=0` (zero-byte `FusedBuffers`, clean
`RuntimeError: exl3_moe: temp buffers hold no expert group`); with
`EXL3_ROCM_HALF_MOE_PIPE=0`, `max_conc = 1` but `slots = 4 < width = 8`
(`no co-resident expert group fits the device`). `EXL3_ROCM_MOE_GROUP` had no upper
bound (`=9999` → `C = 0`) and also overloaded the decode grouping boolean at
`exl3_gemv_multirow_rdna.cu:1646`. Because `group_barrier` spins until all blocks in a
group arrive, a naive width reduction to `1` without bounding the grid by `slots` would
deadlock the GPU.

**Mechanism (default-on `EXL3_MOE_SAFE_GROUP=1`; `=0` restores old behavior):**
checked `strtol` + `[1, MOE_MAX_SMS_PER_EXPERT=32]` clamp on `moe_group_width()`;
`MAX(1, ...)` concurrency floor on ROCm and CUDA; ROCm `launch_rocm()` computes
`effective_width = MIN(width, MAX(1, slots))`,
`l_num_groups <= MIN(concurrency, MOE_MAX_GROUPS, MAX(1, slots / effective_width))`
(also `<= n_act`), `l_group_size = MAX(1, MIN(slots / l_num_groups, 32))`, plus
`TORCH_CHECK(l_group_size * l_num_groups <= slots)` deadlock invariant in both branches.
Diagnostics are once-per-process per message site (silent on default path). Decode grouping
moved to new `EXL3_ROCM_MOE_DEC_GROUP` (`-1` auto / `0` off / `1` on); legacy exact
`EXL3_ROCM_MOE_GROUP="0"/"1"` decode mapping retained, width `>= 2` now affects prefill
only. See `doc/env_vars.md`.

**Build / hashes:** ROCm container incremental build (local build log not
included in this repo), `BUILD_EXIT = 0`,
14 pre-existing cosmetic warnings (12 `nodiscard hipError_t`, 2 `_POSIX_C_SOURCE` /
`_XOPEN_SOURCE` redefinition; clean-build count was 24 in the audit — S2 warning cleanup
below reduces the 24-warning plan-site set to 0). Baseline `.so` `c3e54cc2…` (local baseline `.so`) → new
installed `.so` `e47f0a72cd53d1400038e7e1e4cb72f531b37bdb1ed5c25161b61c40a7fe32e0`
(local new `.so`).

**Correctness / stability:** default `grid(8,1,1)` unchanged; 2 interleaved digest pairs
byte-identical (`0f74b523…`); cache-less 192-pos prefill and teacher-forced 24-step decode
logits KLD mean/median/max `0`, max abs diff `0`, top-1 `100%`. Previously failing
`MOE_BPS=1`, `MOE_PIPE=0`, `HALF_MOE_PIPE=0`, `GROUP=9999/0/4/1`, `DEC_GROUP=0/1` all
return `rc=0`, `LOADED`/`PREFILL_OK`, 32-token prefill and 24-token digest `0f74b523…`
with clamp fallbacks; negative controls `EXL3_MOE_SAFE_GROUP=0` + those knobs reproduce
the exact old errors. Batched decode parity identical (`DEC_PROBE 97f9bc04…`).

**Default-path A/B (regression sanity only, no speed claim):** 3 order-reversed
`bench_uboost_steady.py 2048 128` pairs, same-code `.so` swap, sclk ~2886–2912 MHz,
mclk 1000 MHz: ΔTG +0.65% raw / +0.70% clock-normalized, ΔPP −0.08% — neutral within
the ±5% clock/thermal noise band (sclk ramps 720→3000 MHz).

**Caveats / follow-ups:** CUDA `#else` branch and per-knob logits KLD for newly
unblocked diagnostic geometries unmeasured; legacy `EXL3_ROCM_MOE_GROUP=1` now also sets
prefill width 1 (`max_conc=8`, `grid(1,1,8)`) with unmeasured prefill throughput. Audit
follow-ups **S3a** (`EXL3_EXPANDABLE_SEGMENTS=1` gfx1152 default — **REJECTED**,
see below; opt-in only) and **S3b** (graceful OOM messages / final-failure cleanup —
**ACCEPTED**, see below) are resolved. Speed work from the local roofline
fix plan (not included in this repo) is deferred.

## Stability Fix S2: compiler warning cleanup (2026-12-24)

Local stability/memory audit (§3, §5 Fix S2) and independent implementer /
verifier reports (**ACCEPT**; reports not included in this repo). Diff: 5
files, 9+/5−, diagnostic-only (no arithmetic, kernel, launch, env-knob or
error-handling logic change; host `.text` size identical at 7,998,579 B).

**Mechanism / flag scope:**
- `(void)` casts on 4 deliberate HIP error-consumption / OOM-cleanup calls:
  `cudaGetLastError()` in `gpu_assert()` (`exllamav3_ext/util.cuh:105`, sticky-error
  consumption before `TORCH_CHECK`, matching the existing cast in `exl3_gemv_rdna.cu:555`)
  and `cudaFree(p)` after failed `cudaMemset` in `exl3_gemv_graph_param_block()`
  (`rocm/quant/exl3_gemv_rdna.cu:562`), `exl3_gemv_mr_param_block_slot()`
  (`exl3_gemv_multirow_rdna.cu:170`), `exl3_mgemv_param_block()`
  (`exl3_mgemv_rdna.cu:164`).
- `-Wno-macro-redefined` added to `hip_cflags()` in `exllamav3/util/cuda_flags.py:113`,
  reaching `cuda_cflags(..., hip=True)` → ROCm `extra_cuda_cflags` (hipcc TUs only);
  GCC `.cpp` `extra_cflags` and the nvcc/CUDA path untouched, no blanket `-w`, no
  generated `*_hip.cuh`/`.hip` files edited. Pass `-Wmacro-redefined` to restore those
  diagnostics (and remove the four `(void)` casts to restore the `nodiscard` warnings).
  No new env vars; generated code and runtime knobs unchanged.

**Warning counts:** plan-site incremental 3-TU build (local build logs not
included in this repo): **24 → 0** (6 `util_hip.cuh:106 hipGetLastError()` +
  2 each `exl3_{mgemv,gemv,gemv_multirow}_rdna.hip hipFree(p)` = 12 `nodiscard
  hipError_t`; 6 + 6 `pyconfig.h:1877/_POSIX_C_SOURCE` and `:1898/_XOPEN_SOURCE`
  `-Wmacro-redefined`; each TU emits 4 warnings twice for gfx1152 + host).
  the local build log has 3/3 hipcc lines with `-Wno-macro-redefined`, no `error:`,
  zero `warning:`. The 159-TU dependent recompile triggered by `util.cuh`
  (local dependent recompile log, not included in this repo) has **125 residual
  warnings, all
  pre-existing/upstream/external**: 76 `hipError_t` nodiscard in other `.cu` files,
  42 from external `/opt/rocm/include/hipblaslt/hipblaslt_e5m3.h` (24 strict-aliasing
  + 18 unused-but-set), 6 GCC-compiled `libtorch/*_hip.cpp` `pyconfig.h` macro
  collisions (outside `hip_cflags`), 1 `-Wunused-result`; **0 at S2 sites, 0
  `-Wmacro-redefined`**. Pre-edit full clean build (local build log, not
  included in this repo; 192 `.o`) had 802 warnings; not rerun post-edit (159-TU dependent recompile covers
  all `util.cuh` dependents). `BUILD_EXIT=0` (echo outside `tee` pipeline; corroborated
  by 3/3 compile lines and final linked `.so`).

**Build / hashes:** ROCm container `setup.py build_ext --inplace` (`ROCM_HOME=/opt/rocm`,
`MAX_JOBS=8`, `PYTORCH_ROCM_ARCH=gfx1152`). Baseline S1 `.so`
`e47f0a72cd53d1400038e7e1e4cb72f531b37bdb1ed5c25161b61c40a7fe32e0`
(local baseline `.so`) → new installed `.so`
`6e4599657754d13903453ba0e13fbeeecb998ef57e77a86cb36c086db18703f5`
(local new `.so`). `.so` sha changes
from build metadata despite identical host `.text`.

**Correctness (no perf benchmark — warning-only, no speed change expected or claimed):**
2+2 interleaved greedy 24-token digest runs byte-identical, sha
`0f74b52300a6151f112ee90b71483895153071e889b04222a93fdf2d98af01fa`; cache-less
192-pos prefill logits (192, 248077) and teacher-forced 24-step decode logits
(24, 248077) both KLD(A‖B)/KLD(B‖A)/sym mean=median=max **0**, max abs diff **0**,
top-1 / confident top-1 **100%** (186/186 prefill, 23/23 decode). Import-isolated
`env -u PYTHONPATH` + `.so` sha assertions on every arm swap; installed `.so`
restored to `6e459965…` after verifier gates. Residual upstream/full-clean warning
noise remains a known limitation. S3a (expandable-segments, rejected as default)
and S3b (graceful OOM messages + final-failure cleanup, accepted) follow below.

## Stability Fix S3a (REJECTED): `EXL3_EXPANDABLE_SEGMENTS=1` as gfx1152 default (2026-12-24)

Independent verifier (**REJECT**; local report not included in this repo; no source
change, `EXL3_EXPANDABLE_SEGMENTS` stays default `0` on ROCm/gfx1152, retained as
an opt-in long-context capacity lever). Same-build env-knob A/B, installed `.so`
`6e459965…` unchanged, TabbyAPI idle, one GPU job at a time.

**Memory win (real but narrow):** at SEQ=2304, fragmented `inactive_split`
0.84 GiB / 180 segments → **0.00 GiB / 0 segments**, torch reserved 17.07 →
16.29 GiB, load +3.81 s (24.72 → 28.53 s). At SEQ=230400 FP16 reserved 21.57 →
21.33 GiB, load +4.96 s (29.18 → 34.14 s). Under an extra committed 384 MiB GTT
hold, `=0` OOMs cleanly at `model_ls.py:603` while `=1` loads at 22.14/22.35 GiB
(0.22 GiB free). Under +512 MiB GTT hold `=0` fails cleanly 2/2, but `=1` hits
`HSA_STATUS_ERROR_MEMORY_FAULT` / `torch.AcceleratorError` / `SIGABRT` **2/2**
(`exl3_gemm_kernel<8,...>`), a worse uncatchable failure mode.

**Decisive throughput regression (d0 PP2048/TG128):** 12 runs in 6 interleaved
order-reversed pairs (`bench_uboost_steady.py 2048 128`, SEQ=2560, sclk 2836–2916
MHz, mclk 1000, no arm bias; ±5% single-pair clock caveat):
`=1` vs `=0` PP mean **−8.73%** / median **−8.18%** (clock-normalized −8.67% /
−8.15%), **6/6 pairs negative** (−5.67% to −15.09%, all outside the noise band).
TG +0.75% mean neutral. d16K spot check (2 reversed pairs, SEQ=18432): PP
−2.02%/−3.89%, TG −2.05%/−1.52% — within noise; the d0 PP loss appears
concentrated in the first large prefill/VA-page-mapping phase.

**Correctness / env behavior:** greedy 24-token digest `0f74b523…` byte-identical
2+2; `=0`/unset leaves allocator settings empty, `=1` sets
`expandable_segments:True`, explicit `PYTORCH_HIP_ALLOC_CONF` /
`PYTORCH_ALLOC_CONF` takes precedence (all confirmed). No KLD run
(allocator-only, bit-exact digest). **Verdict:** ~9% d0 prefill loss plus hard
HSA fault risk near full GTT outweigh the ~0.84 GiB fragmentation saving; do not
flip the default. Advertise `=1` only as an opt-in trade-off with both caveats
(S3b's error hints follow this rule).

## Stability Fix S3b (ACCEPTED): actionable OOM errors + final-failure cleanup (2026-12-24)

Independent implementer and verifier reports (**ACCEPT**; not included in
this repo). Python-only, 9 files, 320 insertions / 17 deletions, **no `.so` change** (`6e459965…` unchanged; no
rebuild, `py_compile` OK; no new env vars, no compile gate, no success-path GPU
sync). Files: `exllamav3/util/memory.py` (`is_oom_error`,
`format_device_headroom`, `oom_error`, `oom_context`, `CACHE_OOM_HINTS`,
`SCRATCH_OOM_HINTS`), `exllamav3/cache/cache.py` (`alloc_cache_layer`),
`exllamav3/modules/{attn,mla_attn,dsv4}.py` (4 `cl.alloc` sites),
`exllamav3/model/model_ls.py` (`_autosplit_oom_message`, `_load_single` +
`abort_deferred_load`, pinned-attention OOM, terminal `_load_autosplit_body`
cleanup), `exllamav3/modules/block_sparse_mlp.py` (`_alloc_fused_scratch` at
3 FUSED_DET `torch.empty` sites), `exllamav3/modules/qsa_indexer.py`
(dequant-window `kd`/`vd`), `exllamav3/modules/ple.py` (slab `delta` /
`conv_stream`).

**Mechanism:** allocation failures are enriched with failing component, requested
bytes, device total/free/allocated/reserved/reusable/budget/largest transient/
margin, cache layer type/kv bits/tokens/B-per-token, an approximate max feasible
`max_seq_len` + shortfall, and remediation hints (lower `max_seq_len`, q8 KV via
`EXL3_CACHE_BITS=8` / `CacheLayer_quant` / `cache_mode 8,8`, lower batch /
`EXL3_PREFILL_SUB_CHUNK` / `EXL3_MOE_FUSED_DET=0`, `EXL3_EXPANDABLE_SEGMENTS=1`
**only** as opt-in with S3a's ~9% d0 PP regression and hard HSA fault caveats,
close other GPU users, tighter `EXL3_AUTOSPLIT_MARGIN_MB` /
`EXL3_AUTOSPLIT_PREPARE=0`). Original exception type and `__cause__` are
preserved (`raise type(original)(msg) from original`); non-OOM errors pass
through untouched. Terminal autosplit failure now builds the message before
unloading all placed/pinned/attached modules + `free_mem()`, so an in-process
small-cache retry can succeed.

**OOM-path evidence (baseline HEAD tree vs new, same `.so`, +384/448/512 MiB GTT
hold or SEQ=462848 FP16):** baseline left 44/45 (or 35/45) modules resident with
bare `RuntimeError: Insufficient VRAM in split for model and cache` and broke
in-process retry; S3b leaves **0/45 modules** (259 MiB torch_alloc), chains
`from OutOfMemoryError`, and `RETRY_OK` (`rc=0`) in all pressure cases with no
HSA fault at default `EXL3_EXPANDABLE_SEGMENTS=0`. q8 KV (+384 MiB) and opt-in
`EXL3_EXPANDABLE_SEGMENTS=1` (+384 MiB) long-context loads still succeed. Mock
and real `Generator` allocation failures verify component/bytes/hints and
type+cause preservation, and non-OOM errors pass unchanged.

**Correctness gates:** greedy 24-token digest `0f74b52300a6151f…` byte-identical
3/3; cache-less 192-pos prefill (192, 248077) and teacher-forced 24-step decode
(24, 248077) baseline-vs-new KLD mean/median/max **0**, max abs diff **0**,
top-1 / confident top-1 **100%** (186/186, 23/23). No perf benchmark or speed
claim (error-path-only; no kernel, launch, allocator or env-default change).

**Caveats / follow-ups:** estimated max feasible `max_seq_len` is approximate
(headroom minus largest transient and `EXL3_AUTOSPLIT_MARGIN_MB`, divided by
cache B/token; excludes allocator fragmentation and future transient variation);
reported `free` is post-`free_mem()`, not the exact failing instant; pinned-child
`unload()` is called redundantly (idempotent in base `Module`); `is_oom_error()`
has an `"out of memory"` substring fallback; `EXL3_CACHE_BITS=8` is a
benchmark/TabbyAPI knob, not read by core `exllamav3`; HIP hard faults near full
GTT (especially with opt-in `EXL3_EXPANDABLE_SEGMENTS=1`) are not Python
exceptions and cannot be caught. Real (non-mock) OOM in `qsa_indexer`,
`ple`, `_load_single`, pinned attention and multi-device autosplit remain
unmeasured.

## Speed Fix 4 (ACCEPTED, marginal): wide K=5.0 MoE prefill tile (2026-12-25)

Independent implementer and verifier reports (**ACCEPT, marginal ~1–2σ**; not
included in this repo). One tracked file, `exllamav3/exllamav3_ext/quant/exl3_moe_kernel.cuh`
(+13/−1), compiled behind `EXL3_MOE_WIDE_K5` (default `1`;
`-DEXL3_MOE_WIDE_K5=0` restores the exact old 16-row path). In
`moe_gemm_rows_pipe`'s `t_bits == 0, cb == 2` runtime switch, `case 10` (K = 5.0)
now calls `PIPE_DISPATCH_WIDE(5)` = 64-row `moe_gemm_pipe<5, cb, 4, 32, N_TILE>`
when `size_m > 24`, else 16-row. Required specializations already exist in the
uniform-K `k5_cb2` / `h2_cb2` instances → **zero new template instantiations or
TUs**. No host changes, no 32/48-row ladder, `cb == 1` `case 10` left 16-row
(unused by this model's mul1 down_proj). Off path checked by hipcc `-E`
preprocessor expansion only (`=0` matches old call exactly), **no second full
build**.

**Routing / B-tile evidence (read-only PP2048 probe, 64 `exl3_moe` launches):**
K = 5.0 occurs only on `down_proj`: 1841/30720 = 5.99% of expert matrices,
8.95% of expert trellis bytes (1206.5/5163.3 MB of down), 581 active down
matrices and **97,950/655,360 = 14.94% of down rows** across the 40 main layers,
**14.56% of row×K weighted B-tile work**. Wide K=5.0 dispatch removes **10.15%**
of that B-tile work. Adding a 32/48-row ladder gives **+0.00% extra** (96.4% of
rows belong to experts with >64 rows), so it was skipped; the 48-row tile also
risks out-of-loop spills in the K=0 runtime-switch kernel.

**Build / `.so`:** ROCm container `setup.py build_ext --inplace`, log
`build/build_fix4.log`, `BUILD_EXIT=0`, **0 warnings / 0 errors**, **23/23
`exl3_moe_inst_*.o` TUs rebuilt** after deleting stale objects (header-depfix
`1293c14f`). Baseline `.so` `6e4599657754d13903453ba0e13fbeeecb998ef57e77a86cb36c086db18703f5`
→ new `c3e00357052e5bbd2d0c43c10ec3d59d6658f61c1a7c379633c8e867c465c856`.

**Correctness (bit-exact; 3+2 interleaved impl, 2+2 verifier, sha-asserted arms):**
greedy 24-token digest `0f74b52300a6151f112ee90b71483895153071e889b04222a93fdf2d98af01fa`
byte-identical on all 10 runs; cache-less 192-pos prefill logits and
teacher-forced 24-step decode logits KLD(A‖B)/KLD(B‖A)/sym mean=median=max
**0**, max abs diff **0**, top-1 / confident top-1 **100%** (192/192 & 186/186
prefill; 24/24 & 23/23 decode). Same k-order B decode and per-row `reduce()`
accumulation → arithmetic order unchanged.

**Resource attrs (4 order-reversed rocprofv3 traces, 118 common dispatches):**
`exl3_moe_kernel<0,256,2,16,false,true,false>` VGPR **128 → 128**, SGPR 128,
grid 4096/512 = **8 blocks (2/WGP)** unchanged, `Scratch_Size` **352 → 336**
(decreased; nonzero in both arms, pre-existing contrary to plan's `0` expectation;
trace reports `LDS_Block_Size=0` on this ROCm build). Decode kernel attrs
identical; control kernel families within ≤2.5% normalized.

**A/B (PP2048/TG128 d0, `env -u PYTHONPATH`, mclk 1000, sclk ramps 720→3000 MHz;
±5% single-pair caveat):**
- Cold `profile_igpu`, 6 order-reversed pairs: PP mean **+0.48%** / median
  +3.13% (4/6 positive), TG −0.61% — noise.
- Warm steady `bench_uboost_steady.py`, 6 pairs: PP mean **+5.15%** raw /
  +6.12% clock-norm, median +2.33% (3/6), but driven by two 4.62/5.10 s
  baseline outliers; excluding them 0.0% gain, TG −1.15%.
- **Decisive** 8-pair prefill-clock-sampled warm harness: PP **+2.13% raw /
  +1.58% clock-normalized** mean, +2.40% / +1.33% median, 6/8 positive
  (5/8 raw); arm mean 4.3628 → 4.2743 s; mean `sclk_pp` 2743.7 vs 2757.8 MHz
  (+0.5%, does not explain gain); TG **+0.42%** neutral.
- Trace paired by `Dispatch_Id`: no ≥3–5% normalized `exl3_moe_kernel` drop
  (order-reversed mean +1.86% slower, robust per-dispatch median ~+0.7% slower)
  because sporadic 100–400 ms GPU stalls hit both arms on identical dispatch IDs;
  a ~1% kernel-level effect is below this trace's outlier noise floor.

**Caveats / follow-ups:** small real win (~1–2σ, could shrink under other
prompts/routing); trace mechanism not directly resolved; d16K PP spot not run;
`-DEXL3_MOE_WIDE_K5=0` full build not performed; `cb==1` `case 10` still 16-row.
Do **not** retry the 32/48-row ladder on this model (0% modeled gain) or
**Fix 3** (`__ldcs`/`slc dlc` evict-first loads: neutral on b128 stream,
+13–15% slower on `exl3_ld_g` saddr gather; see the local Fix 3 scout report).
Next ranked levers: Fix 6 async/device-side MoE tier planning preserving wide
tiles, or `lm_head` U-single bits 7–8 sweep (see the local roofline fix plan).

## Speed Fix 1b (REJECTED, reverted): full `EXL3_GEMV_U_BOOST2` U boost (2026-12-28)

Compile-time gate `EXL3_GEMV_U_BOOST2` (+22/−3 in
`rocm/quant/exl3_gemv_tiles_rdna.cuh`, default `0` = HEAD) raised the U table
further: half T2 2→3, split-K T≥2 bits≤3/≥4 3/2→4/3, T=1 4/3/2→5/4/3.
Correctness was bit-exact (greedy digest `0f74b523…`, 192-pos prefill and
24-step teacher-forced decode KLD 0, top-1 100%), VGPR ≤112 / scratch 0.

Decisive d0 PP2048/TG128 interleaved A/B (6 order-reversed warm pairs):
**+0.45% raw / +0.64% clock-normalized** TG, below the ≥1–2% gate; d16K 2 pairs
+3.28% / +2.31% (underpowered). Per-kernel trace: dense `mr_dot_single` GEMV
+9–10%, but MoE down `exl3_moe_dec_dot_mixed<2,true,4>` **−5.2% / −4.5%**
from an occupancy cliff (VGPR 88→104 → 5→4 blocks/CU at 128 threads).
Change reverted to HEAD, stale hipify mirror removed, deterministic rebuild
restored `.so` `c3e00357…` and digest `0f74b523…`. Local implementer/verifier
reports for Fix 1b are no longer on disk; figures above are from the preserved
Fix 1c scout audit and the Fix 1b revert report.

## Speed Fix 1c (REJECTED, reverted): selective `EXL3_GEMV_U_BOOST2=2` (2026-12-28)

Tri-state compile gate in 3 files (+66/−34) in `exl3_gemv_tiles_rdna.cuh`,
`exl3_gemv_kernel_rdna.cuh`, `exl3_gemv_multirow_rdna.cu`: `0` = HEAD/Fix 4,
`1` = Fix 1b full boost, `2` = boost all paths except `c_fp32=true` MoE decode
down (uniform, mixed-K, grouped, grouped-mixed), which keeps the base U table.
`BOOST_U` is a `constexpr` template parameter (no runtime branch, no new global
kernel instantiations: 1739 kernels in both arms). Gate 3 triggers `#error`.

Code-object metadata (extracted from `.hip_fatbin`, as `rocprofv3` aborted on
HSA init or hung with GPU idle): MoE down VGPR **81→81** (grouped 112→112)
unchanged, dense `mr_dot_single` 59→64, gate/up 81→99 (grouped 111→134),
vspill/scratch 0 everywhere. Absolute VGPR values differ from Fix 1b's traced
88→104 due to compiler/build provenance, but the baseline-vs-selective down
VGPR is identical. Correctness bit-exact: digest `0f74b523…` 4/4, prefill KLD
0 (192/192, confident 186/186), teacher-forced decode KLD 0 (24/24, 23/23).

Decisive d0 PP2048/TG128 A/B (8 order-reversed warm pairs, sclk-balanced
~2885 MHz): **+0.016% raw / −0.006% clock-normalized** mean TG (median +0.272%
/ +0.103%; 7/8 raw positive with one −2.0% outlier), PP −0.10% — no measurable
gain inside ±5% clock/thermal noise. d16K 2-pair spot: +3.09% raw / +1.47%
clock-normalized, but new arm averaged +1.6% higher sclk and 2 pairs is
underpowered. Sparing down preserved occupancy while dense/gate-up gains netted
to ~0 at d0. Verdict **REJECT**; source reverted to HEAD blobs, stale mirrors
removed, `.so` restored `c3e00357…` and digest `0f74b523…` verified. Caveats:
no fp16 reference; grouped `bsz≥4` paths checked only via static metadata; no
per-kernel duration trace obtained.

## Upstream master sync (`a7c9ade`, 2026-12-28)

Clean `--no-ff` merge of upstream `master` `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
(post-`v1.7.6`, 2026-12-25) into `gfx1152-tuning` on top of Fix 4 `57a3f717`.
Delta from our fork base `fd83de62`: 16 commits / 14 files / +692/−128; zero
overlap with our 39 fork-changed files, conflict-free (`git merge-tree` RC=0).
Rebase was deliberately avoided to preserve published `release/main` (`6e8b41bf`)
ancestry.

Upstream contents: `version.py` `1.7.5 → 1.7.6`; Windows CI ROCm deps via
`python -m pip`; brace-only `moe_unswizzle.cu` change (no arithmetic/launch
change); Generator banned/stop-string checks before early returns (#841),
failed-batch job cancellation, and pinned `draft_step_seqlens` to remove an
MTP `cache_seqlens` race with async HtoD; `eval/ppl.py` lazy `datasets` import
and GGUF BOS handling (#839); HyV4Flash DFly2-LC MTP; Exaone4 `<think>` tags;
chat-template inspector (`--no-system`).

Merge commit `d2c01177` (parents `57a3f717` + `a7c9ade`, 16 files, +745/−131)
is local and unpushed (published `release/main` `6e8b41bf`; local branch ahead).

**Rebuild and correctness gates (2026-12-28, post-merge):** full ROCm extension
rebuild `BUILD_EXIT=0`, 192/192 TUs, 395 pre-existing warnings / 0 errors
(`build/build_upstream_sync.log`). Installed `.so` sha256
`b3fafbd99ce076d54a5226f0af0da20de847d75af8c30db1c51b2b175bab3892` vs
pre-merge Fix 4 `c3e00357052e5bbd2d0c43c10ec3d59d6658f61c1a7c379633c8e867c465c856`.
Sha-asserted gates vs the pre-merge Fix 4 `.so` under the merged Python tree:
greedy 24-token digest `0f74b52300a6151f112ee90b71483895153071e889b04222a93fdf2d98af01fa`
3+3 repeats byte-identical; cache-less 192-pos prefill logits KLD 0, max abs
diff 0, top-1 192/192 (confident 186/186); teacher-forced 24-step decode logits
KLD 0, max abs diff 0, top-1 24/24 (confident 23/23); upstream Config/Model/
Cache/Tokenizer/Generator/MTP paths clean with 0 Python warnings. The `.cu`
delta is brace-only around an existing `else` body, consistent with bit-exactness.

No post-sync benchmark or trace was run; upstream Generator/MTP/chat/eval
changes are not independently re-benchmarked, and there is no fp16 reference.
Because the master delta has no kernel, env-default, dependency or model-loader
change affecting Qwen4-35B-A3B PP2048/TG128, the earlier import-isolated upstream
`fd83de62` vs fork benchmark above remains a valid proxy within the ±5% clock
caveat. Follow-ups from the audit: selective gated cherry-picks from upstream
`dev` (`#797 EXL3_ROCM_GR_FIN_CPB`, `#781` QSA KV-block slicing, `#852`
dynamic QSA score buffer) rather than merging all of `dev`.

## Profile refresh, knob sweep and CPU-fallback audit (2026-12-28)

Local read-only profile refresh and CPU-fallback audit (reports not included in
this repo; no new GPU timing in this integration step):

- **Corrected steady decode:** ~39–41 ms/tok (**24.5–25.8 T/s**), ~0 host gap,
  ~65.5 GB/s (~64.6% of the read roof). The earlier 52.6 ms/tok / ~19 T/s was
  contaminated by a 1.15 s cold-start stall at decode step 2; the depth-
  invariance conclusion (cold-start amortization) is unchanged.
- **Top decode deficits:** dense GEMV dots 13.26 ms/tok, MoE gate/up 4.27 +
  down 2.94, HC 8.37; `lm_head` 5.18 ms/tok at 97% of roof (already saturated).
- **Prefill PP2048:** ~475–493 T/s; `exl3_moe_kernel` 31.3%, HC Triton 20.7%,
  WMMA 11.3%, Hadamard 13.5%, torch glue 20–25%.
- **Remaining levers are marginal:** Fix 6 (async/device-side MoE tier planning)
  ceiling ≤1–2% PP because `.cpu()` / QSA sort are GPU-drain waits and Python
  planning is ~0.02 s/chunk; Fix 2b is marginal/high-risk; speculative MTP is a
  separate system-level path. Post-S1 knob sweep: all geometries safe and
  digest-identical, none helps (`MOE_BPS=1` −8.7% PP, `MOE_PIPE=0` −28.5%,
  `HALF_MOE_PIPE=0` −13.1%; `DEC_GROUP`/`GROUP` noise). HC Triton
  `num_stages=2` / `BM=64` dead end; `GR_DECODE_UNROLL>5` no-op; Fix 3 skipped
  (negative microbench, above).
- **CPU-fallback audit:** no hot-path op is routed to CPU for missing ROCm
  support; all host/sync sites are GPU-drain waits or deliberate. Stale doc
  caveat about a missing gfx1152 WMMA table fixed above; optional
  `gated_delta_rule.py:171` `.tolist()` cleanup is minor.
