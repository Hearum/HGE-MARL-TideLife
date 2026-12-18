# Code provenance and archive policy

This private repository combines two stages of one research handoff.

- `hge-marl/original/` preserves the colleague-provided HGE-MARL source snapshot and report materials used for reproduction.
- `hge-marl/work/` contains the separate working copy with evaluation and reset fixes described in `hge-marl/REPRODUCE.md`. The colleague's original development directory was not modified.
- `hge-marl/repro/`, `hge-marl/jobs/`, and `hge-marl/results/` contain the handoff audit, reproduction utilities, and compact evidence.
- `tidelife/` contains the subsequently developed TideLife environments, coordination methods, evaluation code, and aggregate experimental evidence.
- `hge-marl/original/hanabi_hge/vendor/` contains the bundled third-party JaxMARL source snapshot needed by that implementation. Third-party code remains subject to its original terms.

No open-source license is asserted for the combined repository. The repository is private because it contains unpublished research and colleague-provided code.

Large checkpoints, NumPy arrays, runtime environments, and raw logs are intentionally excluded from Git. Aggregate CSV/JSON results, source hashes, checkpoint hashes, and reproduction commands are retained. See `docs/ARTIFACTS.md` for the original artifact locations.
