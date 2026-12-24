# ShiftForge AI Configuration Files

## Purpose

This directory contains explicit, versionable configuration for project paths,
datasets, compute environments, models, and experiments. Configuration files
should make experimental assumptions visible and reproducible.

## Initial configuration files

- `paths.yaml` - project-relative locations for data, experiments, checkpoints,
  results, reports, and artifacts.
- `dataset/pacs.yaml` - PACS dataset identity, domains, classes, image
  expectations, audit metadata locations, and split-policy notes.
- `compute/local_gpu.yaml` - the locally verified Python, PyTorch, CUDA,
  hardware, and conservative execution policy.

## Path convention

All paths in these YAML files are written as paths relative to the project
root (`SHIFTFORGE_AI/`), using forward slashes. They are not relative to the
YAML file's own directory. A future configuration loader must resolve these
paths against the actual project root and reject paths that escape it.

## Dataset and evaluation integrity

- Treat raw dataset files as immutable.
- Keep raw, interim, processed, synthetic, selected, and test data logically
  separate.
- Preserve official benchmark split metadata and document deviations.
- For PACS, the audit found that each supplied domain's `test` split file is
  the full domain inventory (`train` union `crossval`), not an independent
  held-out subset. Follow the documented leave-one-domain-out protocol and
  never use held-out target-domain information for training, selection,
  hyperparameter tuning, or feedback.

## Reproducibility

Experiment configurations and run records should eventually capture the
configuration snapshot, random seed, split policy, package versions, hardware,
code revision, logs, metrics, and checkpoint references. The configuration
files alone do not constitute a complete experiment record.

## Change policy

- Make assumptions explicit; do not silently override configuration values
  from the environment.
- Keep model- and experiment-specific hyperparameters in their own future
  configuration files rather than placing them in `paths.yaml`.
- Add new dataset/model/experiment configurations incrementally when those
  phases are approved.
- Do not store credentials, personal secrets, raw datasets, or checkpoints in
  this directory.
- Do not claim a configuration has been validated by the application until a
  loader and validation tests exist.

## Current scope

This initial set defines configuration content only. A YAML loader, schema
validation, command-line overrides, seed utilities, and experiment tracking
are separate later tasks and are not included here.
