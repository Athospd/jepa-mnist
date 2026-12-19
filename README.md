# A JEPA learns MNIST without labels

A reproducible [targets](https://docs.ropensci.org/targets/) pipeline that
trains a **JEPA** (joint-embedding predictive architecture) on MNIST with
[torch for R](https://torch.mlverse.org/), then asks what it learned. It's the
analysis behind a video on the channel.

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
k-NN probes, with 10, 100, 1,000 or all labels per digit.

## The pipeline

```
data:        mnist_files → mnist → digits_plot, views → views_plot → report_data
training:    mnist → model_lejepa, model_no_sigreg → history → training_plot → report_training
evaluation:  models → features_* → probe_* → probe_results → label_plot
             features_* → spectrum (collapse), pca, neighbours → report_evaluation
video:       history, probe_results, spectrum → results/results.json
```

| folder | what |
|---|---|
| `_targets.R` | the pipeline |
| `R/data.R` | MNIST from the IDX files (checksums checked), pixel and encoder features |
| `R/jepa.R` | views and masks, the CNN encoder, SIGReg, `train_lejepa()` |
| `R/probe.R` | linear probe, k-NN, label budgets |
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
`reports/1-data.html`, `2-training.html` and `3-evaluation.html`.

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
