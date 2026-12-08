# Deduplication and leakage plan

No large dataset was downloaded in the CPU workspace. Before combination, normalize repository names, commit hashes, issue identifiers, task text, patches, and trajectory message content. The current helper emits exact SHA-256 fingerprints and duplicate counts; near-duplicate candidate detection still needs to be added before combining corpora. Repository-level splits take precedence over random row splits. Exclude and quarantine any training row whose repository, issue, commit, or normalized patch overlaps a held-out task.

The 491-row OpenHands-SFT-Trajectories split is MIT-licensed and named `train.success.oss`; its top-level schema exposes only role/content messages. Confirm the meaning of “success” and investigate whether repository/task identifiers are embedded in messages before splitting.

For materialized JSONL files, run `python -m src.data_audit train.jsonl --against heldout.jsonl` before combining or splitting. The command streams input rows and flags any training row sharing an exact repository, task, commit, or patch with the held-out file. Its fingerprint index still uses memory proportional to the number of distinct held-out keys. It is an exact-match preflight only; it does not establish near-duplicate absence or license compliance. Review unidentifiable rows separately.

SWE-Hero reports 34,269 trajectories from 11,766 issues, with `repo`, `instance_id`, `license`, `trajectory`, `model_patch`, and source-dataset fields. Its sources include SWE-Gym, R2E-Gym-Subset, and SWE-rebench. Multiple trajectories per issue make row-random splits unsafe. The card does not expose an explicit `resolved` label; verify quality using recorded outcomes or executable checks before training.

SWE-Zero reports 318,115 execution-free trajectories, with no explicit success field in the documented schema. Its 12.2 GB corpus exceeds the current 10 GB experiment storage cap, so any future use must stream/select shards and first pass quality and leakage checks.

Open-SWE-Traces documents repository, instance, harness/model metadata, messages, patches, and a `resolved` field (1, 0, or -1). Its v2.0 card describes a 489k-row configuration while the Hub page reports 1,138,945 total rows and 97.9 GB; pin the config and revision and stream a small shard rather than downloading the corpus. Its sources include Scale-SWE and SWE-rebench-V2, so repository, issue, and patch overlap with benchmarks must be checked.
