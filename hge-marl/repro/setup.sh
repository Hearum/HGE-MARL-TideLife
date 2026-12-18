#!/bin/bash
# Prepare a new run directory on sa1. Only the private snapshot and the existing
# interpreter are read. Training and evaluation outputs go in new directories.
set -euo pipefail
cd "$(dirname "$0")"/..
umask 077
src=$PWD
dest=${1:?Pass a new absolute path on sa1}
[[ "$dest" = /* && ! -e "$dest" && ! -L "$dest" ]]
test -x jax-env/bin/python
test -r original/v72/models/0-0.npz
test -s original/final_report_bundle/all_metrics.json
mkdir "$dest"
ln -s "$src/original" "$dest/original"
ln -s "$src/jax-env" "$dest/jax-env"
mkdir "$dest"/{logs,jobs,results}
cp -a repro "$dest/"
cd "$dest"
mkdir -p work/{smax_hge,hanabi_hge,sts2_real/{algos,env},v74/{algos,env_ma},final_report_bundle}
cp original/smax_hge/train_smax.py work/smax_hge/
cp original/hanabi_hge/train_hanabi.py work/hanabi_hge/
ln -s "$PWD/original/hanabi_hge/vendor" work/hanabi_hge/vendor
ln -s "$PWD/original/v72" work/v72
cp original/sts2_real/algos/*.py work/sts2_real/algos/
cp original/sts2_real/env/*.{py,cpp,sh} work/sts2_real/env/
cp original/v74/algos/*.py work/v74/algos/
cp original/v74/env_ma/*.{py,cpp,sh} work/v74/env_ma/
cp original/final_report_bundle/*.json work/final_report_bundle/
sed 's|Path("/home/wjh/tidecompare_1214/final_report_bundle")|Path(__file__).resolve().parent|' original/final_report_bundle/generate_figures.py > work/final_report_bundle/generate_figures.py
sed -i 's|"/home/wjh/tidecompare_1214/hanabi_hge/vendor"|str(Path(__file__).resolve().parents[1] / "hanabi_hge" / "vendor")|' work/smax_hge/train_smax.py work/hanabi_hge/train_hanabi.py
sed -i 's/v_step_ev = jax.vmap(env.step)$/v_step_ev = jax.vmap(env.step_env)/' work/hanabi_hge/train_hanabi.py
sed -i '/^    def reset(self, first: int, ctrl_mask=15):/a\        # Native reset does not initialize every seat energy or the pending relic.\n        self._buf.fill(0)' work/sts2_real/env/__init__.py
bash work/sts2_real/env/build.sh
bash work/v74/env_ma/build.sh
(cd work && sha256sum -c "$src/results/work.sha256")
PYTHONPATH=$PWD/work /usr/bin/python3 -B repro/test_reset.py > results/reset_after.json
/usr/bin/python3 -B repro/audit_bundle.py original/final_report_bundle/all_metrics.json > results/bundle.csv
echo "Ready at $PWD. Check the GPU assignments before launching jobs."
