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
| PopuLoRA public WIP implementation, commit `f6d12af` | Yes | Yes, fixed built-in registry | Not found in inspected snapshot | Not found in inspected snapshot | No operator-code revision documented |
| EvoPref, 2026 | Yes | Yes | No, fixed evolutionary method | No, alignment objectives | No |
| Nature-Inspired Population-Based Evolution of LLMs, 2026 | Yes | Full-model merging/evolution | No | Dataset task accuracy | No |
| DARWIN v1 paper, 2026 | No | Agent edits nanoGPT training code | Yes | Training efficiency and perplexity | Five-iteration code revision; full metadata/method details remain to verify |
| DARWIN v2 repository, snapshot 2026-12-08 | LoRA fine-tuning in recipe | Agent-authored training/model recipe changes; direct tensor crossover not reported | Yes | Coding/math/reasoning fitness described; live loop deferred | Population-based recipe evolution, memory, and coding-oriented fitness are close precedent; GPU/Docker/API dependencies remain |
| OPAL paper and v0.3.10 repository | Not reported | Optimizer-update and analysis programs | Yes | Training metrics and examples | Within-run executable optimizer revision; documentation says safety is protocol-based, not sandbox-based |
| Language Model Crossover, 2024 | Text/code genotypes | Textual crossover | LLM is variation operator | Program benchmarks | No LoRA tensor control |
| EGPO / Weight-Space Teleportation, 2026 (under review) | Yes | Fixed Differential Evolution with SVD-stratified LoRA mutation | No | GSM8K/MATH verifiable rewards | No coding-agent tasks; no teacher-authored operator revision |

## Provisional conclusion

The full combination remains plausibly underexplored, but this is a provisional result. DARWIN v2 narrows novelty around agent-authored population recipes and coding-oriented fitness; OPAL narrows it around executable, within-run optimization revision. EGPO adds a close fixed-operator hybrid of LoRA evolution and gradient refinement. Generic claims about evolutionary LoRA, agent-authored training recipes, coding-task fitness, or hybrid evolution-plus-training are therefore not novel. The remaining research question is whether externally authored and persistently revised operators that directly edit LoRA tensors improve verified coding-agent outcomes under controlled compute budgets. Reassess after checking full papers, appendices, and code for the close comparators.

The pinned third-party PopuLoRA software snapshot adds a public implementation-level comparator: it contains teacher/student population abstractions and an extensive fixed operator registry, but the inspected code does not document LLM-authored operator programs or coding-agent repair fitness. Because the repository identifies itself as work in progress and does not claim to be the official paper implementation, these source observations are kept distinct from the paper's primary-method claims. The snapshot is recorded in the bibliography at commit `f6d12af816e303cc5049d0eae88cdced6cca13b8`; the paper's final author/version metadata still requires primary-source verification.

