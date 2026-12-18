# Large artifacts and original experiment locations

The Git repository is a source-and-evidence archive, not a checkpoint distribution. Large files remain in the original local and remote experiment directories.

## HGE-MARL handoff

- Remote project: `sa1:/home/shm/experiments/hge-marl-1216`
- Original colleague snapshot: `original/`
- Fixed working copy: `work/`
- Training and evaluation outputs: `jobs/`
- Checkpoints and runtime environments are retained remotely; compact hashes and metrics are included under `hge-marl/results/`.

## TideLife

- Remote project: `sa1:~/experiments/tidelife-1216`
- Main mixed-rescue runs: `runs/mixed-v1` and `runs/parcel-v1`
- Partial-observability and dynamic-relation runs: `runs/rel-v1` and `runs/rel-hard-v1`
- Uniform-attention control: `runs/rel-v1/check`
- Earlier ecology and coordination runs remain in their respective run directories.

The following file classes are not pushed to GitHub: model checkpoints (`*.pt`, `*.pkl`, and similar), serialized policy JSON files named `actors.json` or `students.json`, NumPy binary arrays (`*.npz`, `*.npy`), compiled libraries, virtual environments, and raw logs. Aggregate tables, per-seed results, paired bootstrap comparisons, source hashes, and checkpoint hashes are tracked where available.

Access to `sa1` and the original local data is environment-specific and is not granted by this repository. All reported headline metrics can be inspected from the included CSV and Markdown tables without downloading checkpoints.
