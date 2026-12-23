# Mixed-K expert dispatch in BlockSparseMLP

Status: design note, no code yet. Model motivating it: Qwen4-35B-A3B EXL3-KFC
3.50bpw, whose experts span six bitrates (2.0/2.5/3.0/3.5/4.0/5.0 across all
30,720 expert projections).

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
