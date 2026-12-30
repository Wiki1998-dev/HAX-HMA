# Historical SNAX GeMMX benchmark

The tables summarize the pre-correction snapshot 0f29a8c. The updated synchronized runs and endpoint-forced ResNet-8 SHAP evaluation have no published measurements yet. Follow [the reproduction protocol](../REPRODUCE.md). Retain historical results for comparison.

## Timing and utilization

[Recorded MAC counts](../review_raw/item6.txt) use an 8 ? 8 ? 8 mesh. Useful throughput is useful MACs divided by 512 times total cycles. Busy share is elapsed time attributed to running the accelerator. Padding and unused lanes can make these measures very different.

| Workload | Simulator cycles | Busy share | Useful throughput / peak |
|---|---:|---:|---:|
| ToyAdmos inference | 9,227 | 55% | 5.6% |
| ToyAdmos IG or SHAP | 91,517 | 26% | 18.0% |
| ResNet-8 with Grad-CAM | 57,461 | 67% | 42.5% |
| ResNet-8 IG or SHAP | 6,027,558 | 21% | 13.0% |
| Keyword spotting with Grad-CAM | 53,811 | 45% | 9.7% |
| Visual wake words with Grad-CAM | 189,788 | 34% | 7.7% |

The legacy ResNet-8 timers include different setup work. The 3,841-cycle Grad-CAM phase implies 53,620 baseline cycles by subtraction. The roughly 112-fold IG ratio is approximate. KWS and VWW Grad-CAM phases added 5,787 and 1,538 cycles. At an assumed 100 MHz, 91,517 cycles take 0.915 ms, excluding feature extraction. No energy measurement is available.

## Model agreement and explanation quality

- [Full CIFAR-10 test](../review_raw/item1.txt) gives 8,704 correct emulator predictions and 8,702 correct TFLite predictions out of 10,000. They disagree on 187 inputs.
- [200-image comparison](../review_raw/item2.txt) gives mean ResNet-8 map Pearson r and bootstrap 95% intervals of 0.9974 [0.9971, 0.9977] for Grad-CAM, 0.9444 [0.9413, 0.9475] for IG and 0.9126 [0.9093, 0.9158] for unforced SHAP. The old SHAP evaluator did not force the endpoint used by hardware.
- [50-image sweep](../review_raw/item9.txt) gives SHAP r of 0.916 for matching 16 samples, 0.580 against independent float N=128, and 0.590 for float N=16 against float N=128. The larger estimate also has sampling uncertainty.
- [Completeness](../review_raw/item4.txt) shows 41.49% median relative IG error against integer logits and 27.59% for float. [Small logit differences](../review_raw/item4_diag.txt) inflate relative errors. [Perturbation tests](../review_raw/item13.txt) show SHAP deletion AUC 0.1628 vs random 0.1573 (lower is better), insertion 0.3434 vs 0.2799 (higher is better). Report paired intervals before claiming superiority.
- ToyAdmos AUC was 0.8406 vs TFLite 0.8416 on 2,459 clips. On 100 windows IG and SHAP means were 0.7315 and 0.7072, minima -0.2635 and -0.3419. [Precision tests](../review_raw/item12.txt) show little improvement with wider gradients. [Forward ablations](../review_raw/item12_diag.txt) implicate forward quantization.
- [Mobile tasks](MOBILE_GEMMX.md) reported KWS accuracy 0.9180 on 4,890 clips and VWW accuracy 0.848 on 1,000 images. Grad-CAM correlations on 500 samples each were 0.994 and 0.997.

## Not yet measured

- Time between frames: feature extraction (log-mel) for ToyAdmos, image capture for ResNet-8.
- IG / SHAP on keyword spotting and visual wake words (only Grad-CAM so far).
- MobileBERT is out of scope: it has no integer softmax / layernorm kernels.

## Sources

`TOYADMOS_XAI_GEMMX.md`, `RESNET8_GEMMX.md`, `MOBILE_GEMMX.md`, `CONFIG_OVERHEAD.md`, `INFERENCE_GEMMX.md` (per-layer, simplified ResNet-8), `GRADCAM_GEMMX.md`, `SHAP_GEMMX.md` (GAP+FC test model).
