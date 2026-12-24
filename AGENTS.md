# AGENTS.md — exllamav3 gfx1152 tuning fork

This is a personal tuning fork of `turboderp-org/exllamav3` (`gfx1152-tuning`)
for AMD Radeon 860M / gfx1152 (Krackan, 8 CU, 22.35 GiB GTT, ROCm 10.2).
The model is `Qwen4-35B-A3B-EXL3-KFC-3.50bpw` at
`/var/home/fine/AI-slop/exllamav3/models/Qwen4-35B-A3B-EXL3-KFC-3.50bpw`.

## Read first

1. `.opencode/HANDOFF.md` — live state, exact commits/measurements, compaction
   block, active jobs and next moves.
2. `.opencode/skills/tuning-loop/SKILL.md` — the operating loop.
3. `doc/gfx1152-profile.md` — all measured history/verdicts.
4. `doc/mixed-k-moe.md` — mixed-K design and option B result.
5. `git log --oneline -20`.

After a context compaction, treat these files as the durable state and re-read
them; never trust recalled numbers over them.

## Agents

Configured in `.opencode/opencode.json` and `.opencode/agents/`:

- **`exl3-orchestrator`** (primary, `opencode-go/deepseek-v4.1-flash`): collects
  evidence, delegates read-only profiling/benchmarking/research to fresh
  `hy4-scout` subagents, then implements, builds, verifies and commits.
- **`hy4-scout`** (subagent, `opencode-go/hy4-flash`, fresh context per phase):
  read-only info gathering, llama.cpp fork doc mining, kernel/host profiling,
  benchmark matrices, roofline analysis and concrete fix proposals. Writes only
  `/tmp/opencode/**`; never edits tracked files or commits.

Workflow: delegate read-only work to `hy4-scout`; do not duplicate it in the
main context; validate the artifacts it returns; implement/measure/commit in the
orchestrator. One GPU job at a time; keep TabbyAPI idle; no concurrent builds
during measurements.

## Rules

- Work on branch `gfx1152-tuning`; never touch the user's clean `dev` checkout;
  never push or open PRs without explicit approval.
- Build inside the container:
  `distrobox enter steambox -- bash -lc 'cd /var/home/fine/AI-slop/exllamav3/exllamav3 && ROCM_HOME=/opt/rocm PATH=/opt/rocm/bin:$PATH MAX_JOBS=8 PYTORCH_ROCM_ARCH=gfx1152 /var/home/fine/AI-slop/exllamav3/venv/bin/python setup.py build_ext --inplace'`.
- Quality gate: same-config **fork build vs dense/reference path** KLD on saved
  logits (there is no fp16 reference) plus greedy digest equality; use
  teacher-forced decode logits for decode kernels (unconstrained decode can flip
  on near-ties). Prefill changes: cache-less full-sequence logits.
- A/Bs: interleaved pairs where possible, record config/env, ±5% clock caveat
  (sclk ramps 720→3000 MHz); scratch and traces in `/tmp/opencode/`.
- Commits: every significant step, with measured before/after, config and
  quality evidence in the same commit; one coherent change per commit; no
  unrelated files; use `git commit --no-gpg-sign` if unattended signing blocks.
- Scratch files never go in the repo root; do not commit models/binaries/logs.
- Update `.opencode/HANDOFF.md` at milestones and before compaction; keep
  durable benchmark notes in `doc/gfx1152-profile.md` / `doc/mixed-k-moe.md`.
