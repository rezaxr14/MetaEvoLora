# Qwen3.5-2B checkpoint source audit

Audit date: 2026-12-08

## Checked source

The official Qwen repository README was retrieved from the immutable commit
[`2ea10dc725823bf7c3e21ce8557cbe15245132ae`](https://github.com/QwenLM/Qwen3.8/blob/2ea10dc725823bf7c3e21ce8557cbe15245132ae/README.md#L52).
Its release list says Qwen3.5-2B is available through the Qwen Hugging Face
and ModelScope collections.

## What this establishes

The official repository announcement establishes that a checkpoint with the
Qwen3.5-2B name was released and identifies the model collections where its
files are published.

## What remains unknown

The checked README does not expose the checkpoint's `config.json`, architecture
dimensions, exact module paths, or immutable model-repository revision. It is
not evidence for an exact adapter-module inventory. The Transformers 5.27.0
default-config inventory in `experiments/results/qwen_architecture_manifest_default.json`
therefore remains a package-default planning artifact. The checkpoint-specific
inventory and per-rank costs remain TODOs in the paper.

## Reproducible follow-up

When model-hub access is available, resolve and record the full immutable
40-character Qwen3.5-2B model commit SHA, then run the pinned inventory command
in `kaggle/README.md`. The inspector constructs the matching Transformers model
class on meta tensors and disables remote model code. Retain the resulting JSON
manifest, source revision, and SHA-256 with the experiment artifacts before
replacing any checkpoint-specific manuscript placeholder.
