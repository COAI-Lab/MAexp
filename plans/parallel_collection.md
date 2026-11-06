# Parallel collection implementation plan

> Execution: inline via superpowers:executing-plans; independent final review.

Goal: implement the user's accepted four-process episode collection design, retaining exact accepted-episode target, sample format, final PNG and current 15×40 /8.0 m/s/CUDA settings.

Architecture: optional collection.workers (positive int, default1); spawn persistent independent processes, each executes one episode at a time in a unique hidden staging directory. Parent alone publishes completed episodes, map GT and metadata into the existing batch layout and updates counters. Reserve at most target-saved slots including in-flight jobs; no accepted overshoot. Ordinary episode errors are logged/retried, CUDA backend failure or dead process aborts the batch. SIGTERM/interrupt cleans up children and marks stopped. No thread executor, no shared mutable collector files, no new dependencies, no auto-resume or schema migration.

Alternatives considered: independent full batches require manual quotas/merging; directly shared collector directories need cross-process locks throughout existing metadata code. Staging keeps the existing sample writer unchanged and preserves the dataset reader.

Files: runners/batch.py extracts episode execution and reuses existing progress accounting; new runners/parallel_collection.py owns process lifecycle, bounded scheduling and publishing; core/config.py validates workers; tests/test_parallel_collection.py covers integration and failures; collection YAML and README document operation.

- [x] Add regression tests first: workers validation/default, real spawned CPU collection matches sequential samples with unique seeds and shared map GT, target smaller than workers, exact target with rejected/failed attempts, process death and CUDA error, metadata conflicts, no remaining child processes.
- [x] Implement scheduling and publication; preserve sequential/evaluation behavior. Run focused tests and the full suite.
- [x] Benchmark 1/2/4 workers on real CUDA using identical finite episodes; validate outputs/PNG and dataset loading. Obtain independent code review and fix material findings.
- [x] Existing production batch completed its1000 accepted target during implementation; retain it and deliver workers4 config without launching a duplicate batch. Verified completion via metadata and all1500 episode records.

Review focus: out-of-order completion versus target reservation; worker crash while parent waits; SIGTERM child cleanup; per-map metadata provenance conflict; rejected episodes and partial output visibility. Tests must exercise these paths rather than only checking implementation structure.

Review: independent reviewer found signal interruption during publication/accounting and stale video paths. Both reproduced by failing tests, fixed with deferred SIGTERM/SIGINT handling and published video-path rewriting; 10/10 parallel tests now pass. Prior full real-GPU suite passed217/217; final post-fix suite and benchmark pending.

Scope update after service recovery: existing sequential batch collect_20261029T155341Z_25476761 has already completed1500 attempts,1000 accepted episodes,32460 samples, verified against metadata and episode log. Do not launch a duplicate1000-episode production batch; finish and deliver parallel code/benchmark for future collection.

Real L20 benchmark, same maps0..3/seeds4..7,600 physical steps,local interval15,speed8.0: workers1=49.991s,workers2=28.855s,workers4=24.961s (~2.00x versus1). All modes saved3 accepted episodes/88 samples, four terminal PNGs; rollout metrics, every saved NPZ field and CollectionDataset fingerprints identical. Times include process startup and measure only this four-episode workload. Report: runs/parallel_collection_validation/verification.json.

Final verification:219/219 tests passed on real L20 in42.654s, no skips. Review fixes both RED→GREEN and included in full suite. No deferred review findings. Existing1000-accepted production batch retained; no extra production collector launched.
