<p align="center"><img src="assets/coati-logo.png" alt="COATI — Cross-Omics Aligned Trajectory Inference" width="100%"></p>

[Website](https://shankswang953.github.io/COATI_website/) · [Tutorials](https://shankswang953.github.io/COATI_website/tutorials.html) · [Paper reproduction models](https://github.com/shankswang953/COATI/releases/download/paper-models-v1/reproduce_results.zip)

# COATI

**Cross-Omics Aligned Trajectory Inference**

COATI learns continuous cell-state trajectories from time-indexed single-cell snapshots, with optional synchronization across RNA and ATAC modalities. It supports single- and multimodal inputs, balanced and unbalanced dynamics, and downstream trajectory analysis.

## Install

Use Python 3.10 or newer:

```bash
python -m pip install "coati-trajectory[notebooks,visualization] @ git+https://github.com/shankswang953/COATI.git"
```

For a fresh environment, Mac/Linux CPU or NVIDIA CUDA installation, and a short
installation check, see [Installation](INSTALL.md). Install the PyTorch build for
your machine first. Notebook dependencies are optional for Python scripts.

The package is imported as `coati`. For local development and the notebooks:

```bash
git clone https://github.com/shankswang953/COATI.git
cd COATI
python -m pip install -e '.[notebooks,visualization]'
```

- **System requirements.** COATI supports macOS and Linux. No GPU or other
  special hardware is required for the demo. See [pyproject.toml](pyproject.toml)
  for dependencies and version requirements. We tested COATI 0.1.0 on an Apple
  M3 Max running macOS 14.6 with Python 3.10.15 and PyTorch 2.14.1.
- **Installation time.** Installation typically takes about one minute,
  depending on network speed and hardware.
- **CPU demo.** Run all cells in the [Balanced Gaussian Bump notebook](notebooks/syntheticdata/balancedGaussianbump.ipynb)
  in Jupyter. The demo takes about 4 minutes on an Apple M3 Max CPU and produces
  trajectory plots and a table comparing balanced transport with and without
  synchronization.

## Structure

```text
src/coati/                 Python package and training engine
src/coati/downstream/      Reusable trajectory evaluation and downstream analyses
examples/                  Data preparation and standalone Python examples
notebooks/                 Executable tutorials
tests/                     Package tests
```

Dataset-specific notebook reproductions are maintained in [examples](examples/README.md), outside the installed package.

## Paper reproduction models

[Download the paper reproduction models (.zip)](https://github.com/shankswang953/COATI/releases/download/paper-models-v1/reproduce_results.zip) for gastrulation, pancreatic endocrinogenesis, palate development and human cerebral organoids. The archive contains 18 selected COATI checkpoints with their frozen cross-modal maps, normalization parameters and model metadata, organized by balanced/unbalanced and full/LOSO design.

## Basic workflow

COATI requires time-indexed primary embeddings, such as RNA PCA, and optionally
paired secondary embeddings, such as ATAC LSI. For biological data, we recommend
an AnnData object with `time`, `celltype` and `barcode` annotations. A typical run
prepares the data, trains or loads the cross-modal map, fits the vector field, and
then performs trajectory inference and downstream analysis.

Run a short mouse-gastrulation example from the repository root:

```bash
python -m examples.gastrulation.train_balanced \
  --iterations 200 \
  --output outputs/gastrulation-balanced-smoke
```

The Python API and `coati fit --device ...` accept `cpu`, `mps`, `cuda`, `cuda:N`
and `auto`. For example, `ct.fit(data, config, device="auto")` selects an available
accelerator; `ct.fit(data, config, device="cpu")` explicitly uses the CPU.
Training runs on the CPU by default. COATI prints the selected device and
absolute output path, then the final checkpoint and log paths. Full training logs
are saved whether or not live progress is enabled with `verbose=True`.

## Run COATI on your own data

Start with the [introductory notebook](notebooks/00_introduction.ipynb).
Replace the example data with your cell embeddings and observation times.
For paired data, match RNA and ATAC rows by cell identifier within each stage.
See [Input formats](https://shankswang953.github.io/COATI_website/inputs.html)
for AnnData, NumPy, CSV and NPZ examples.

```bash
python -m jupyter lab notebooks/00_introduction.ipynb
```

For dataset-specific training commands, see the [reproduction examples](examples/README.md).
To run inference without retraining, use the [paper checkpoints](#paper-reproduction-models).

## References

1. Wang, J., Zhao, Y., Nie, Q. and Cang, Z. [Synchronized Optimal Transport Reconstructs Coupled Transcriptomic and Chromatin Dynamics](https://arxiv.org/abs/2611.08853). arXiv:2611.08853, 2026.
2. Cang, Z., Wang, J., Wei, X. and Zhao, Y. [Synchronization of Unbalanced Dynamical Optimal Transport across Multiple Spaces](https://arxiv.org/abs/2602.18725). arXiv:2602.18725, 2026.
3. Cang, Z. and Zhao, Y. [Synchronized Optimal Transport for Joint Modeling of Dynamics Across Multiple Spaces](https://doi.org/10.1137/24M1667555). *SIAM Journal on Applied Mathematics* 85(1), 341–365, 2025.

## TraInfBench

[TraInfBench](https://github.com/shankswang953/TraInfBench) hosts the external-method benchmark code used to compare COATI with CytoBridge, TrajectoryNet, MIOFlow, TIGON and scMultiNODE. It includes method-specific running instructions, evaluation and figure-analysis scripts, and dataset information.
