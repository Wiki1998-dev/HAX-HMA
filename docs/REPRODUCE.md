# Reproducing the ResNet-8 experiments

## Environment and inputs

Use Linux x86-64, Python 3.11, Git, Bash, tar and Pixi for the simulator path. From a committed checkout, create .venv at the repository root and install requirements-experiments.txt. Use requirements-test.txt alone for host tests and test_patterns. The pinned upstream revision in scripts/snax.rev is an integration baseline. The original logs did not identify an exact upstream revision. Historical numbers cannot be attributed to this pin.

The project is an overlay on [SNAX](https://github.com/KULeuven-MICAS/snax_cluster). The bootstrap supports a Git checkout or the distributed source archive. It exports committed scripts and SNAX changes over a new upstream checkout in .build/run.* without editing either source tree. It retains the upstream license and locked Pixi environment. The full script expects the upstream build prerequisites. No original dataset or simulator is bundled.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-experiments.txt
python -m pytest tests -q -rs
# Optional long finite-difference and full model checks
RUN_SLOW=1 python -m pytest tests/test_benchmark_models.py -q
bash scripts/bootstrap_snax.sh --stage-only
~~~

Set PYTHONPATH to the printed integration directory's snax_cluster/util/sim for host-side scheduler tests. Run python -m pytest tests/test_sampling.py -q -rs and confirm no skips. Host C checks use CC, cc, gcc, clang or zig. Windows supports host testing but the simulator workflow targets Linux.

Run bash scripts/bootstrap_snax.sh without arguments for the three synthetic configuration modes. For the matched real runs, place these files under external/ at the original project root before running the next command. Use trusted original datasets because CIFAR batches are serialized Python objects.

- cifar-10-batches-py/data_batch_1 and cifar-10-batches-py/test_batch from CIFAR-10 Python.
- tiny/benchmark/training/image_classification/perf_samples_idxs.npy and trained_models/pretrainedResnet_quant.tflite under that same image_classification directory from [MLPerf Tiny](https://github.com/mlcommons/tiny).
- For ToyAdmos comparisons, prepare the ToyCar archives and model as described in scripts/toyadmos_data.py. Run python scripts/toyadmos_data.py at the root before combined review items.

~~~bash
bash scripts/bootstrap_snax.sh --resnet
~~~

Each run stores the project revision, upstream checkout, build log, application logs and timing.json in its own directory. In that directory use the linked .venv and external folders. Keep the environment, input digests and raw logs with any publication. A checksum records identity but cannot authenticate an unknown source. Verify inputs against the original provider.

## Timing contract

Use the [E2E] line from each program. Both cores synchronize before setup and after output. Measured work includes initial image transfer, first weights, placement or accumulator initialization, prediction and the requested output. It excludes data preparation, host verification and printing. [TOTAL] remains the narrower program interval. Do not mix the two.

The baseline uses R8_METHOD=inference and stops after argmax. Grad-CAM uses the default build. The two gradient methods use R8_SAMPLE=1, R8X_N=16. Check the same predicted class, logits and last feature buffer for inference, CAM for Grad-CAM and accumulated attribution bytes for gradient methods. The report rejects missing or failed checks. Total ratio is elapsed divided by baseline. Incremental overhead is 100 times the ratio minus 100. Repeat with additional inputs before making population claims.

## Sampling and reruns

Supported hardware counts are 4, 8 and 16. IG uses right endpoints across the full path, ordered from x down to 1/N. Fused SHAP draws N distinct backgrounds from a fixed pool of 512, draws integer coefficients from 0 through 16, forces the first to 16, then sorts pairs together. This gives one guaranteed inference endpoint. Other draws can also be endpoints. Calibration retains the prior unforced distribution. The 32-sample sweep is emulator-only.

From the printed integration directory with the environment active, run

~~~bash
python scripts/resnet8_xai_fidelity.py --images 200 --samples 16
python scripts/resnet8_xai_fidelity.py --images 200 --samples 16 --unforced
python scripts/review_experiments.py r8 --images 200
python scripts/review_experiments.py r8sweep --images 50
python scripts/review_experiments.py 13 --images 200 --workers 1
# With the audio inputs prepared
for i in 2 4 5; do python scripts/review_experiments.py "$i" --images 200; done
python scripts/review_experiments.py 9 --images 50
~~~

Compare the fingerprint printed by fidelity evaluation to plan_sha256 in the generated header. Repeat SHAP with several --seed values, retaining 100 for hardware parity. Report matched-sample agreement separately from independent high-sample comparisons. Retain the paired deletion and insertion intervals against random. ResNet cache reads reject missing or changed manifests. Rebuild both caches after code, environment or input changes. Do not reuse the historical r8sweep results for the fused policy.

The original item 6 script uses fixed historical cycle constants. New utilization measurements must use the matching measured interval and schedule counts. Compare memory traffic and mask time before considering packed masks or window batching. Neither optimization has a validated speedup in this revision.
