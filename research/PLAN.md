# Chu alpha-beta implementation plan

1. Pin the lishogi experiment to the C++ referee and the fourfold/1000-ply policy of az/eval_match.py. Benchmark existing generateLegal. Reuse Position::apply and record the unique changed squares for undo. Compare against copy/apply and the referee.
2. Add a single-thread USI-Chu player with incremental material, iterative alpha-beta, bounded tactical search, full-history-aware TT, clocks and stop. Test with shallow exhaustive search and constructed endgames.
3. Run a serial, paired USI match pilot. Train a small sparse NNUE on reproducible handcrafted search labels. Freeze games before splitting, deduplicate, and verify scalar incremental inference against export and refresh.
4. Measure a switchable search improvement and run a small resumable SPSA test. Keep the conservative configuration. Compare at two wall-clock controls and publish uncertainty and training costs. A principal AZ comparison needs a specific trained checkpoint.
