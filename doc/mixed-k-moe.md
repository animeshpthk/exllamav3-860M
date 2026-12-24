# Mixed-K expert dispatch in BlockSparseMLP

Status: design note with measured results. Option A (§ "Result") was rejected;
option B is implemented and default-on for eligible mixed-K mul1 layers (see
`doc/gfx1152-profile.md` and `doc/gfx1152-860M.md`). The sections below up to
"Result" record the original prototype context and design rationale. Model
motivating it: Qwen4-35B-A3B EXL3-KFC 3.50bpw, whose experts span six bitrates
(2.0/2.5/3.0/3.5/4.0/5.0 across all 30,720 expert projections).

## Why it matters today

`block_sparse_mlp.py` `load_local`:

```python
# MultiLinear stores one bitrate and codebook per projection, so both must match across its experts.
uniform_k = self.is_quantized and all(
    len({(l.inner.K, l.inner.mcg, l.inner.mul1) for l in group}) <= 1
    for group in (self.gates, self.ups, self.downs)
)
```

`uniform_k` gates `support_quant_paths` (MultiLinear, mgemm/BC) and
`support_bc_bszn` (the fused bsz-N kernels). With mixed K nothing fused is
built and every batch runs the dense per-expert path: measured ~8.5 % of
prefill kernel time in torch glue alone (gather/index_copy/add/elementwise,
25k-call kernels in decode) plus the per-expert small GEMMs.

## Constraints found in the code

1. K is a launch parameter, not a per-expert property. `BC_BlockSparseMLP`
   takes `gate_K`, `up_K`, `down_K` floats (`blocksparse_mlp_hip.cpp:406-418`),
   and the RDNA GEMVs select compile-time instances from `kcode(K)` (`:552`).
   `TORCH_CHECK(!gated || gate_K == up_K, ...)` also requires gate and up to
   share a bit width within one launch.
2. The routing interface is dense: `run_bszN(y, selected_experts,
   routing_weights, ...)` assumes exactly `num_experts_per_tok` picks per
   token (`[tokens, K]`).
3. Expert-range masking exists only in the output `add` kernel:
   `add.cu:206` skips `e < min_expert || e >= max_expert` and indexes the
   pointer table from `e - min_expert`. The cooperative GEMV stage does not
   consult the range, so an out-of-group pick would still be computed (its
   weight could be zeroed, but the GEMV work would not disappear).
4. The fused kernel reduces per (token, chunk) inside one launch with
   counters (`exl3_moe_coop_kernel.cuh:656, 854, 913`), so partial results
   from separate launches would need a separate accumulation step.

## Options

### A. Per-group launches with a compacted (ragged) pick list
Sort (token, expert, weight) picks by expert K group, compact, and let the
fused kernel consume explicit per-expert run counts instead of the dense
`[tokens, K]` routing. Each group launches with its own K, expert table and
partial output; a small sum kernel merges groups (or the final reduce
accumulates).

- Pros: no wasted GEMV work, one kernel code path per K, groups reuse the
  existing templates.
- Cons: needs a routing-only entry point, a ragged input format in the
  kernel, per-group output buffers and a merge.

### B. Per-expert K inside one launch
Read each expert's K code from a device array and switch per expert run
inside the kernel.

- Pros: one launch, no routing changes, exact.
- Cons: every K instantiation must be compiled into the same kernel
  (code size, register pressure), and shared-memory layout depends on K;
  the templated inner loops lose some specialization. Most invasive.

### C. Requantize to uniform K
Not engine work: a uniform-K model takes the existing fused path today.
Useful as the payoff reference for A/B even though this note targets A.

## Recommended path

A, in three steps:

1. Add a routing-only entry point and a ragged pick representation
   (expert-sorted rows, per-expert counts, token index and weight per pick).
2. Teach the fused kernel to consume it (the kernel already builds such a
   queue internally from the dense routing; this exposes that stage).
3. Python: group experts by K at load, one BC instance per group, dispatch
   groups, merge outputs.

Quality gate: fork build vs upstream exllamav3 at the same config, KLD on
saved logits (no fp16 reference).

## Open questions

- ~~Do gate and up ever differ in K within a layer?~~ Resolved: the trellis
  shapes in the model's `tensor_storage` give the per-expert K, and gate == up
  for every expert in all 40 layers (0 mismatches over 30720 tensors); only
  down differs (it reaches 5.0 where gate/up stop at 4.0). A layer has 3-4
  distinct K values per projection, so one group dispatch per projection is
  enough and the launch check `gate_K == up_K` holds per group.
- How much of the dense-path cost is the GEMVs themselves vs the torch glue?
  A decode trace with the fused path disabled on a uniform-K model would
  bound it.

## Result (prototype, EXL3_MIXED_K=1)

Implemented option A for the all-fused branch (num_tokens <= fused_rows): one
`exl3_moe` launch per (gate/up, down) bitrate pair with per-pair MultiLinears,
group-major row order and merged slot tables. Greedy 24-token output is
identical to the dense path, so the dispatch is numerically correct.

It is slower:

| arm | prefill (PP 2048) | decode (TG 128) |
|---|---:|---:|
| dense (EXL3_MIXED_K=0) | 429.4 T/s | 12.2 T/s |
| grouped (EXL3_MIXED_K=1) | 331.8 T/s | 6.2 T/s |

(replayed with EXL3_MOE_FUSED_ROWS=2048 so the prefill batch is eligible;
decode ran at the default row cap.)

Why: ~10 pair groups per layer, each with per-layer bookkeeping
(`nonzero` host syncs, pointer-table gathers, count slicing) and its own
launch at max concurrency; per-group row counts are too small for the
grouped kernel to be efficient, and the existing batched-recon dense tier
already exploits the same expert-sorted rows well.

Conclusion: per-group launches are not the right mechanism. The remaining
engine option is per-expert K inside one launch (option B), or requantizing
to a uniform-K model (option C) for the existing fused path.

## Option B result: per-expert K inside one launch (in-kernel switch)

Implemented for ROCm (gfx1152 verified), mul1 codebook (mixed mcg stays dense):

- `exl3_moe` accepts optional per-expert K code tables (gate/up/down, int32 in
  half-bit units, `2*K + half`); the kernel reads the expert's code in its
  expert loop and the host forces the `K = 0` runtime-switch instances (the
  pipelined `k0_n128/n256_cb2` mainloop already dispatches every integer and
  half rate, including the wide row tiles for 2.0..4.0).  Uniform-K launches
  pass no tables and keep the compile-time instances.
- `BC_BlockSparseMLP` / `exl3_rocm_moe_decode` accept optional per-expert K
  code tables (decode encoding: integer 1..8, or 17..19 = `EXL3_HALF_BITS(1..3)`)
  and launch the mixed-K GEMV kernels (`exl3_moe_dec_dot_mixed` and the grouped
  variant), which switch on the expert's code once per block.  40 layers of the
  target model take this path at decode bsz <= 8, and the fused `exl3_moe` tier
  takes prefill.
- Python: `MultiLinear(..., allow_mixed_k=True)` builds `K2` (fused kernel
  encoding) and `K_dec` (decode encoding) tensors for the expert lists; the
  fused tier, `bc` decode path and `support_fused` are enabled when the layer's
  codebook is mul1, all bitrates are dispatchable, dims are 128-aligned, there
  are no biases, and the activation is supported.  `EXL3_MIXED_K_FUSED=0` leaves
  mixed-K layers on the dense per-expert path for A/B; `EXL3_ROCM_MOE_DECODE=0`
  also declines the fused decode tier.

Correctness (same model/config, reference = the fork's dense mixed-K path; no
upstream build or fp16 reference was present in this session):

- Greedy 24-token digest through prefill + decode is byte-identical to the
  dense path (`tools/gen_digest.py`, diff identical).
- Cache-less full-sequence logits, 192 positions (mixed vs dense):
  mean KLD 0.001420, median 0.000182, p90 0.002239, max 0.0768;
  top-1 agreement 99.5% overall and 100% on the 186 confident positions
  (reference top-2 lead > 1.0).
- Teacher-forced prefill + decode logits, 24 decode steps (same prefix and
  forced suffix so both arms see identical tokens):
  mean KLD 0.003255, median 0.000251, max 0.0532; top-1 100% (23/23 confident).
  (An unconstrained decode-logit diff on an ambiguous prompt flips the first
  token between English repetition and a Chinese translation, a near-tie
  butterfly effect — the forced run is the valid decode comparison.)

Performance, same build, interleaved (`EXL3_MIXED_K_FUSED=0` dense vs mixed),
single-run ±5% clock noise:

| arm | PP 2048 @ d0 (T/s) | TG 128 (T/s) |
|---|---:|---:|
| dense | 389.9 / 391.8 | 9.9 / 9.3 |
| mixed-K option B | 412.4 / 419.4 | 13.9 / 13.8 |
| delta | +6.4% | +44% |

16K depth spot check (one pair, not interleaved; PP512 TG64 @ d16384):

| arm | prefill (T/s) | decode (T/s) |
|---|---:|---:|
| dense | 207.3 | 9.3 |
| mixed-K option B | 214.4 | 14.3 |
| delta | +3.4% | +54% |

The dense baseline's absolute rates in that session were lower than earlier
runs (clock/thermal drift), so only the paired deltas should be compared.  The
prefill win is modest because the dense tier already batched experts well; the
decode win is large because the per-expert GEMV loop and torch glue (~7158
launches/token, 71% GPU idle) are replaced by one fused MoE kernel per tier per
layer plus the two-launch ROCm decode path.

Build note: `setup.py` does not call `patch_hip_ninja_file_writer` (only the
JIT `ext.py` does), so a header edit does not rebuild dependent `.o` files.
After this change, a stale build that only recompiled `exl3_moe.cu` links old
kernel instances with the new host arg layout and hangs (the shifted `locks`
argument).  Remove `build/temp.../*/exl3_moe_inst_*.o` (or do a clean build)
when rebuilding an existing tree.  Instance objects for `exl3_moe_inst_*` and
the decode kernels were force-rebuilt for the numbers above.
