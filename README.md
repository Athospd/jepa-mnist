# A JEPA learns MNIST without labels

A reproducible [targets](https://docs.ropensci.org/targets/) pipeline that
trains a **JEPA** (joint-embedding predictive architecture) on MNIST with
[torch for R](https://torch.mlverse.org/), then asks what it learned. It's the
analysis behind a video on the channel.

**Browse the pipeline:** [athospd.github.io/jepa-mnist](https://athospd.github.io/jepa-mnist/) is a
[targetsboard](https://athospd.github.io/targetsboard/) snapshot of this run: the graph, every
target's value (plots, tables cut to their first 1,000 rows, the reports), and the code of every
function and global the targets use. It runs in the browser, no R needed.

The model is **LeJEPA** (Balestriero & LeCun, 2025,
[arXiv:2511.08544](https://arxiv.org/abs/2511.08544)) with a small CNN:

- every training image is seen through 2 *global* views (shifted by up to 2
  pixels) and 4 *local* views (blocks of 4 × 4-pixel patches hidden);
- every view's embedding must predict the centre of the global views'
  embeddings: the **JEPA** loss. It never reconstructs pixels and never sees a
  label;
- **SIGReg** pushes each batch of embeddings towards an isotropic Gaussian,
  so the trivial answer (every image → the same point, *collapse*) is ruled
  out with no EMA teacher and no stop-gradient.

The same model is trained twice, with and without SIGReg. Both frozen
encoders, a random encoder and the raw pixels then get the same linear and
k-NN probes, with 10, 100, 1,000 or all labels per digit. Then the model is
put to use (per-image predictions, confidence, speed), and compared with the
standard way: the same CNN trained on the labels alone, and LeJEPA
fine-tuned, each with 3 seeds.

## The pipeline

```
data:        mnist_files → mnist → digits_plot, views → views_plot → report_data
training:    mnist → model_lejepa, model_no_sigreg → history → training_plot → report_training
evaluation:  models → features_* → probe_* → probe_results → label_plot
             features_* → spectrum (collapse), pca, neighbours → report_evaluation
in practice: features_* → prediction_* → predictions; model_lejepa → inference
             mnist, model_lejepa → classifier_* (24: 2 starts × 4 budgets × 3 seeds) → classifier_results
             → standard_plot → report_practice
video:       history, probe_results, spectrum, predictions, inference, classifier_results → results/results.json
```

| folder | what |
|---|---|
| `_targets.R` | the pipeline |
| `R/data.R` | MNIST from the IDX files (checksums checked), pixel and encoder features |
| `R/jepa.R` | views and masks, the CNN encoder, SIGReg, `train_lejepa()` |
| `R/probe.R` | linear probe, k-NN, label budgets, per-image predictions, inference cost |
| `R/supervised.R` | the standard way: the CNN trained end-to-end on the labels (from scratch or from LeJEPA) |
| `R/plots.R` | figures (and the collapse spectrum) |
| `R/export.R` | `results/results.json`, every number the video shows |
| `reports/` | one Quarto report per stage, rendered by the pipeline |

## Run it

R ≥ 4.5 and Quarto. The package versions are pinned in `renv.lock`.

```r
# 1. packages (renv), and torch's CUDA build with its Windows fix
source("setup_gpu.R")    # or, CPU only: renv::restore(exclude = "torch"); install.packages("torch")

# 2. watch it on the board (optional), and run
targetsboard::tar_board()
targets::tar_make()
```

The two models train for 30 epochs each: about 20 minutes each on an RTX 3070
Laptop GPU, and several hours on a CPU. The pipeline picks the GPU when torch
finds one.

**Windows and the CUDA build.** torch 0.17.0's Windows `cu128` binary ships
copies of about 200 Windows system DLLs in `torch/lib`. Windows Code
Integrity refuses to load them ("An Application Control policy has blocked
this file"). `setup_gpu.R` moves them aside. `.Rprofile` puts `torch/lib` on
the `PATH` so cuDNN is found.

**Reproducibility.** Every target is seeded (targets' seed, plus
`torch_manual_seed()` in each torch step). On the CPU, a rerun gives the same
numbers. On a GPU, cuDNN's convolution algorithms aren't bitwise
deterministic (torch for R has no switch for it), so a rerun can differ in the
last decimals.

## Results

`reports/` has the human-friendly version: run the pipeline and open
`reports/1-data.html`, `2-training.html`, `3-evaluation.html` and
`4-in-practice.html`.

One seeded run, 30 epochs per model on an RTX 3070 Laptop GPU (about 33
minutes each). Every number is in `results/results.json`.

Test accuracy of a linear probe (logistic regression on frozen features),
by labelled training images per digit:

| features                 |    10 |   100 | 1,000 |   all |
|--------------------------|------:|------:|------:|------:|
| LeJEPA (λ = 0.05)        | 90.5% | 96.5% | 98.1% | 98.9% |
| JEPA without SIGReg (λ = 0) | 19.4% | 27.0% | 26.0% | 26.5% |
| same CNN, untrained      | 61.7% | 81.9% | 88.5% | 88.9% |
| raw pixels               | 71.0% | 85.3% | 89.7% | 92.6% |

- **Collapse without SIGReg.** Its prediction loss falls to about 4e-8, yet the
  spread of its embeddings ends at 0.0002 (LeJEPA: 0.99), and one direction
  holds 99.4% of its encoder features' variance (effective rank 1.0 of 128;
  LeJEPA 25.7).
- **Nearest neighbours.** A 10-nearest-neighbour vote on LeJEPA's features
  gets 82.7% with 10 labels per digit, and 98.0% with all of them.

### In practice, and against the standard way

With the read-out fit on 10 labels per digit, out of the 10,000 test images
LeJEPA's frozen encoder gets 954 wrong and the raw pixels 2,895. LeJEPA is
right where the pixels are wrong on 2,241 images, and the reverse on 300. Its
confidence is informative: 97.6% on average when right, 78.7% when wrong
(pixels: 91.3% even when wrong). Keeping only its 70% most confident
predictions leaves 70 mistakes in 7,000 (pixels: 1,272). The frozen encoder
embeds the 10,000 test images in under a second on the GPU.

The standard way, for comparison: the same CNN trained end-to-end on the
labelled images (±2 pixel shifts, AdamW, one-cycle, 1,500 steps, not tuned).
Mistakes out of 10,000, mean of 3 seeds for the trained networks:

| labels per digit | 10 | 100 | 1,000 | all |
|---|---:|---:|---:|---:|
| LeJEPA frozen + logistic regression | **954** | 353 | 188 | 113 |
| LeJEPA frozen + 10-NN | 1,733 | 621 | 304 | 198 |
| LeJEPA fine-tuned | 1,066 | **208** | 117 | 97 |
| same CNN, labels only | 1,633 | 214 | **82** | **51** |

Pretraining without labels pays when labels are scarce. By 100 per digit the
standard CNN has caught up, and with 1,000 or more it is best: on MNIST,
enough labels teach a small CNN everything it needs.

