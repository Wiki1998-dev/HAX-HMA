#!/usr/bin/env bash
# Run in a new directory each time. Never modify the source tree or a prior run.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
rev=$(tr -d '\r\n' < scripts/snax.rev)
mkdir -p .build
stage=$(mktemp -d "$root/.build/run.XXXXXXXX")
echo "Integration directory $stage"
git init -q "$stage/snax_cluster"
upstream=https://github.com/KULeuven-MICAS/snax_cluster.git
git -C "$stage/snax_cluster" remote add origin "$upstream"
git -C "$stage/snax_cluster" fetch --depth 1 origin "$rev"
git -C "$stage/snax_cluster" -c core.longpaths=true checkout -q --detach FETCH_HEAD
test "$(git -C "$stage/snax_cluster" rev-parse HEAD)" = "$rev"
# Source archives include the exported revision even without Git metadata.
if grep -Eq '^[0-9a-f]{40}$' scripts/project.rev; then
    cp -R scripts "$stage/"
    cp -R snax_cluster/. "$stage/snax_cluster/"
    cp scripts/project.rev "$stage/project.rev"
else
    git archive HEAD scripts snax_cluster | tar -x -C "$stage"
    git rev-parse HEAD > "$stage/project.rev"
fi
test -f "$stage/snax_cluster/util/sim/snax_utils.py"
test -f "$stage/snax_cluster/target/snitch_cluster/cfg/snax_KUL_cluster.hjson"
if [[ ${1:-} == --stage-only ]]; then exit 0; fi
ln -s "$root/.venv" "$stage/.venv"
ln -s "$root/external" "$stage/external"
cd "$stage"
test -x .venv/bin/python || { echo "Create the project venv first" >&2; exit 1; }
cd snax_cluster
cfg=cfg/snax_KUL_cluster.hjson
t=target/snitch_cluster
exec > >(tee ../build.log) 2>&1
pixi --version
pixi install --locked
pixi run make -C "$t" CFG_OVERRIDE="$cfg" rtl-gen
pixi run make -C "$t" CFG_OVERRIDE="$cfg" bin/snitch_cluster.vlt
cp "$t/bin/snitch_cluster.vlt" "$t/bin/snitch_cluster.kul.vlt"
bash ../scripts/snax_cluster_mode.sh gemmx
pixi run make -C "$t/sw/math" CFG_OVERRIDE="$cfg" all
pixi run make -C "$t/sw/snax/gemmx" CFG_OVERRIDE="$cfg" all
mkdir -p run/logs
for i in 0 1; do ln -s /dev/null "run/logs/trace_chip_00_hart_0000$i.dasm"; done
run_app() {
    local app=$1 name=$2
    shift 2
    pixi run make -C "$t/sw/apps/xai/$app" CFG_OVERRIDE="$cfg" "$@" all
    (cd run && "../$t/bin/snitch_cluster.vlt" "../$t/sw/apps/xai/$app/build/$name.elf") | tee "../$name.log"
    if grep -q FAIL "../$name.log"; then return 1; fi
    if [[ $app == toyadmos_gemmx ]]; then
        for mode in 0 1 2; do grep -Eq "mode $mode: total=[1-9][0-9]* .*all checks OK" "../$name.log"; done
    else
        grep -Eq 'check class +OK' "../$name.log"
        grep -Eq '\[E2E\] [1-9][0-9]* cycles' "../$name.log"
        if [[ $name == resnet8_*_n16_* ]]; then
            grep -Eq 'check attr +OK' "../$name.log"
        else
            grep -Eq 'check logits +OK' "../$name.log"
            grep -Eq 'check add3 +OK' "../$name.log"
            if [[ $name == resnet8_gemmx_* ]]; then grep -Eq 'check cam +OK' "../$name.log"; fi
        fi
    fi
}
run_app toyadmos_gemmx toyadmos_gemmx_test_patterns PROG=test_patterns
if [[ ${1:-} == --resnet ]]; then
    base=../external/tiny/benchmark/training/image_classification
    sha256sum ../external/cifar-10-batches-py/{data_batch_1,test_batch} \
        "$base/perf_samples_idxs.npy" "$base/trained_models/pretrainedResnet_quant.tflite" > ../inputs.sha256
    run_app resnet8_gemmx resnet8_inference_s1 R8_SAMPLE=1 R8_METHOD=inference
    run_app resnet8_gemmx resnet8_gemmx_s1 R8_SAMPLE=1
    for m in ig shap; do
        run_app resnet8_gemmx "resnet8_${m}_n16_s1" R8_SAMPLE=1 R8_METHOD="$m" R8X_N=16
    done
    ../.venv/bin/python ../scripts/timing_report.py .. | tee ../timing.json
fi
