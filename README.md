# ShiftForge AI

**Uncertainty-Guided and Coverage-Constrained Generative Data Augmentation for Robust Domain Generalization**

ShiftForge AI is a research project investigating whether uncertainty-guided, coverage-aware, and semantically consistent synthetic data selection can improve generalization to unseen visual domains.

The project studies generative data augmentation under domain shift, with a focus on rigorous evaluation, leakage prevention, reproducibility, and compute-aware experimentation.

> The proposed benefits are research hypotheses, not established results.

## Research Questions

- Does uncertainty-guided generation or selection improve unseen-domain performance over random selection?
- Does feature-space coverage improve synthetic-data diversity and downstream utility?
- Can semantic-consistency checks reduce harmful or incorrectly labelled synthetic samples?
- How do VAE, GAN, and diffusion models compare in quality, utility, and computational cost?
- Can intelligent selection achieve comparable generalization with fewer synthetic samples?

## Current Progress

### Completed and verified

- PACS dataset audit and split-integrity checks.
- PACS leave-one-domain-out ResNet-18 baseline.
- GPU-only training infrastructure and reproducibility utilities.
- Convolutional VAE architecture and training pipeline.
- Four-fold PACS LODO VAE training, 50 epochs per fold.
- VAE reconstruction evaluation, prior-sample inspection, latent diagnostics, and gradient audit.

### Preliminary experimental observations

The ResNet-18 baseline achieved an equal-weight mean target-domain accuracy of **51.06%** across the four PACS domains in the reported single-seed experiment.

The VAE completed all four training folds. Initial visual inspection found blurry prior samples and reconstructions that preserve coarse structure but lose fine details. It is therefore treated as a trained generative baseline, not yet as a high-quality augmentation solution.

These results are preliminary and do not establish the effectiveness of the proposed research method.

## Repository Structure

```text
src/          Project source code
tests/        Automated tests
configs/      Dataset, model, compute and experiment configs
docs/         Technical and experimental documentation
scripts/      Validation and experiment scripts
requirements/ Dependency specifications
```

Datasets, model checkpoints, generated outputs, and local environments are not included in this repository.

## Environment

The locally verified development environment:

- Python 3.11.9
- PyTorch 2.6.0 + CUDA 12.4
- torchvision 0.21.0
- NVIDIA RTX 4050 Laptop GPU (6 GB VRAM)
- Windows 11

All model training, validation, evaluation, and inference are designed to require CUDA. CPU fallback for model computation is not permitted.

## Setup

Create and activate a project virtual environment, then install the CUDA 12.4 dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/local-cu124.txt
```

Verify the CUDA-enabled PyTorch installation:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

The PACS dataset is not bundled. Obtain it separately, respect its access and licensing conditions, and place it in the expected project data directory before running PACS experiments.

## Tests

Run the automated test suite from the project root:

```powershell
python -m unittest discover -s tests -v
```

## Research Roadmap

1. Research foundation and dataset integrity.
2. Baseline domain-generalization experiments.
3. Generative model comparisons: VAE, GAN, and diffusion.
4. Predictive uncertainty, feature coverage, semantic consistency, and selection.
5. Integrated augmentation pipeline and optimization.
6. Ablations, multiple seeds, secondary datasets, and statistical evaluation.
7. Research manuscript and reproducibility package.

## Research Integrity

- Held-out target domains must not influence training, selection, or hyperparameter tuning.
- Report domain-wise results and limitations.
- Do not claim statistical significance without appropriate testing.
- Distinguish completed experiments from proposed work.
- Respect dataset and model licenses.

## Status

**Active research and development.**

This repository represents an evolving research project. Components and experimental findings will be added as they are implemented and validated.
