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

Configured in `.opencode/opencode.json` and `.opencode/agents/` (fresh Hy4.1
flash context per phase):

- **`exl3-orchestrator`** (primary, `opencode-go/deepseek-v4.1-flash`): thin
  dispatcher only. Launches fresh subagents with self-contained prompts, reads
  only their concise finals plus `AGENTS.md`, `.opencode/HANDOFF.md` and
  `SKILL.md`, and decides the next phase. Does not read source trees, traces,
  logs or full reports; does not edit files, build, run GPU jobs or commit
  (shell limited to `git status`, `git log`, `git diff --stat`).
- **`hy4-scout`** (subagent, `opencode-go/hy4-flash`, read-only): info gathering,
  llama.cpp fork doc mining, source audit, kernel/host profiling, benchmark
  matrices, roofline analysis and concrete fix proposals. Writes only
  `/tmp/opencode/**` (deliverable `/tmp/opencode/scout-<topic>.md`); never edits
  tracked files, rebuilds the main `.so`, commits or pushes.
- **`hy4-implementer`** (subagent, `opencode-go/hy4-flash`, write-enabled):
  implements exactly one approved plan behind an env/compile gate (off path =
  old behavior), saves the baseline `.so` under `/tmp/opencode/`, builds in
  distrobox `steambox`, and runs correctness gates only (greedy digest +
  prefill/decode logits KLD). No performance benchmarks/traces, no docs/HANDOFF
  edits, no commits/push, no scratch files in the repo. Deliverable
  `/tmp/opencode/impl-<topic>.md`.
- **`hy4-verifier`** (subagent, `opencode-go/hy4-flash`, read-only): independent
  verification of the built change — interleaved A/B benchmarks, traces,
  digest/KLD re-checks and an ACCEPT/REJECT/NEEDS-WORK verdict. May copy saved
  untracked baseline/new `.so` from `/tmp/opencode/` for same-code A/B and must
  restore the new-build `.so` on every exit path. No source/doc edits, builds,
  commits or push. Deliverable `/tmp/opencode/verify-<topic>.md`.
- **`hy4-integrator`** (subagent, `opencode-go/hy4-flash`, write-enabled):
  updates durable docs (`doc/gfx1152-profile.md`, `doc/mixed-k-moe.md` as
  relevant) and `.opencode/HANDOFF.md` from the accepted implementer + verifier
  reports, then makes one coherent commit with measured before/after, config
  and quality evidence (`git commit --no-gpg-sign`). No source edits, builds,
  GPU jobs or push. Deliverable `/tmp/opencode/integrate-<topic>.md`.

Workflow: scout -> implementer -> verifier -> integrator, each in a fresh
context; the orchestrator reads only concise finals and artifact paths and
never duplicates subagent work. A reject/needs-work verdict goes to a fresh
implementer or scout. One GPU owner at a time; keep TabbyAPI idle; no
concurrent builds or measurements during a GPU job.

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
