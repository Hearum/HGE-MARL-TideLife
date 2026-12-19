# Complete experiment artifacts

## GitHub raw archives

The complete raw experiment outputs are available in the private GitHub release [Complete experiment artifacts — 2026-12-19](https://github.com/Hearum/HGE-MARL-TideLife/releases/tag/complete-experiments-20261219).

- `hge-marl-complete-20261219.tar.gz`: the original `hge-marl-1216/` source tree, training and evaluation jobs, logs, checkpoints, replay data, figures, and result tables.
- `tidelife-complete-20261219.tar.gz`: the original `tidelife-1216/` source tree, all run directories, logs, serialized policies, checkpoints, NumPy arrays, evaluation outputs, and result tables.
- `hge-marl-tidelife-SHA256SUMS-20261219.txt`: SHA-256 checksums for both archives.

The archives preserve the original directory structures. Only rebuildable Python/CUDA runtime environments, virtual environments, and caches are excluded. Raw source outputs are kept unchanged; normalized or locally regenerated summaries remain separately tracked in the main repository.

## In-repository code and evidence

The main branch contains the latest portable source code, all project Markdown documents, aggregate tables, per-seed results, paired comparisons, source and checkpoint hashes, and the multi-game visualization. The complete course report and presentation outline are under `docs/`.

## Original experiment locations

### HGE-MARL

- Remote project: `sa1:/home/shm/experiments/hge-marl-1216`
- Original source snapshot: `original/`
- Fixed working copy: `work/`
- Training and evaluation outputs: `jobs/`

### TideLife

- Remote project: `sa1:~/experiments/tidelife-1216`
- Main mixed-rescue runs: `runs/mixed-v1` and `runs/parcel-v1`
- Partial-observability and dynamic-relation runs: `runs/rel-v1` and `runs/rel-hard-v1`
- Uniform-attention control: `runs/rel-v1/check`
- Earlier ecology and coordination runs remain in their respective run directories.

Access to `sa1` is environment-specific and is not required to download the GitHub archives or inspect the included results.
