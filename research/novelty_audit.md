# Novelty audit

## Scope

The proposed contribution requires all of the following in one system:

1. An external frontier LLM acts as a persistent meta-controller.
2. It writes or revises executable genetic operators.
3. Operators directly modify LoRA adapter tensors.
4. Fitness comes from executable coding-agent tasks.
5. Operator revisions use experiment history and measured outcomes.

## Current evidence

| Work | LoRA population | Tensor mutation/crossover | External LLM writes operators | Executable coding fitness | Persistent operator revision |
|---|---:|---:|---:|---:|---:|
| NoRA, 2024 | Yes | Yes | Not found | No | No |
| PopuLoRA, 2026 | Yes | Yes | No, fixed catalog | No, self-play verifiers | No |
| EvoPref, 2026 | Yes | Yes | No, fixed evolutionary method | No, alignment objectives | No |
| Nature-Inspired Population-Based Evolution of LLMs, 2026 | Yes | Full-model merging/evolution | No | Dataset task accuracy | No |
| DARWIN, 2026 | No direct LoRA evidence | Code/training evolution | Yes | Synthetic/training objectives | Iterative code proposals |
| OPAL, 2026 | No direct LoRA evidence | Optimizer code updates | Yes | Training dynamics | Within-run optimizer revision |
| Language Model Crossover, 2024 | Text/code genotypes | Textual crossover | LLM is variation operator | Program benchmarks | No LoRA tensor control |
| EGPO / Weight-Space Teleportation, 2026 (under review) | Yes | Fixed Differential Evolution with SVD-stratified LoRA mutation | No | GSM8K/MATH verifiable rewards | No coding-agent tasks; no teacher-authored operator revision |

## Provisional conclusion

The full combination remains plausibly underexplored, but this is a provisional result. EGPO adds a close fixed-operator hybrid of LoRA evolution and gradient refinement, so generic claims about evolutionary LoRA operators or hybrid evolution-plus-training are not novel. The defensible contribution must focus on dimensions not established by the reviewed work: external teacher-authored operator synthesis and revision, coding-agent execution fitness, and persistent operator memory under controlled budgets. Reassess after checking EGPO's full appendices and any released implementation.

