# Archive validation

Validation was performed on the isolated GitHub export without changing the original experiment directories.

## HGE-MARL evidence

Command:

```bash
cd hge-marl
python3 -B repro/validate_local.py
```

Result:

- Full isolated export: 168 original source files and 17 working-copy source files verified.
- Tracked-files-only fresh-clone simulation: 143 original source files and all 17 working-copy source files verified; excluded checkpoint/binary artifacts are not required by this audit.
- Six figure hashes and 32 reported metrics verified.
- 30 job records verified.
- `Complete: False` is the expected audit flag because optional legacy retraining controls were deliberately stopped; the primary reproduction tasks are complete. See `hge-marl/REPRODUCE.md` for the distinction.

## TideLife ecology and replay tests

Command:

```bash
node --test tidelife/tests/*.test.mjs
```

Result: **18/18 tests passed** in the full isolated export, including conservation checks, paired-world controls, action validity, exported-policy replay, and source/coverage checks. The repository now includes the inference policies in `tidelife/results/six/actors.json` and `tidelife/results/reef/actors.json`. All **18/18 tests** also passed using only the tracked files, without the training archives.

## TideLife PyTorch tests

The local Mac does not have PyTorch installed, so these tests were rerun in the original `sa1:~/experiments/tidelife-1216` environment. No training or evaluation jobs were launched.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/rel_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/mixed_test.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B rl/coord_test.py
```

Result: **7 + 7 + 6 = 20/20 tests passed**.

## Cross-project benchmark regeneration

The `tidelife/rl/compare_hge.py` path was adjusted only for the merged repository's lowercase `hge-marl` directory. Running it regenerated and verified **222 pairwise comparisons** against the archived CSV evidence.

## Additional checks

- Shell syntax checks passed for all archived `*.sh` files.
- No private keys, GitHub tokens, AWS access keys, or obvious hard-coded password/token assignments were detected in the staged files.
- Large checkpoints and NumPy arrays are excluded by `.gitignore`; aggregate evidence and checkpoint hashes remain tracked.

These checks validate archival integrity and lightweight correctness. They are not a fresh end-to-end retraining of every benchmark.
