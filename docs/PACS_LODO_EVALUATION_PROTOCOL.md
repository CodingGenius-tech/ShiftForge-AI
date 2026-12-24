# PACS Leave-One-Domain-Out Evaluation Protocol

**Status: verified for the ShiftForge ResNet-18 ERM baseline.**
**Scope:** protocol interpretation and leakage boundary; this document does not report experimental results.

## 1. Benchmark task

PACS is a four-domain, seven-class domain-generalization benchmark. Each LODO
fold holds one complete visual domain out as the unseen target domain and uses
the other three domains as source domains. The four target folds are
`art_painting`, `cartoon`, `photo`, and `sketch`.

The original PACS paper describes the PACS experiment as splitting images from
the training/source domains into a 9:1 train/validation split and testing on the
whole held-out domain (Li et al., ICCV 2017, Sec. 4.3.1). It also frames domain
generalization as applying a source-trained model to an unseen domain without
using target examples for adaptation.

## 2. Operational mapping to the supplied PACS split files

The supplied PACS release contains per-domain files named
`<domain>_train_kfold.txt`, `<domain>_crossval_kfold.txt`, and
`<domain>_test_kfold.txt`. The stable-datasets PACS documentation describes the
official `train` and `crossval` files as the source train/validation partitions
and the held-out domain's `test` file as every image in that target domain.
This matches the split behavior observed in the ShiftForge PACS audit.

For a fold with held-out domain `T` and source-domain set `S = D \\ {T}`:

| Purpose | Files permitted | Domains |
|---|---|---|
| Fit model parameters | `<s>_train_kfold.txt` | Each `s` in the three source domains only |
| Select checkpoint | `<s>_crossval_kfold.txt` | The same three source domains only |
| Final evaluation | `<T>_test_kfold.txt` | Held-out target domain only, after fitting and checkpoint selection |

The runner must not open or consume `<T>_train_kfold.txt` or
`<T>_crossval_kfold.txt` for any purpose in that fold. In particular, target
images and labels must not influence training, augmentation, sample selection,
model selection, hyperparameter tuning, early stopping, feedback, or decisions
about subsequent experiments.

## 3. Why the full-domain target test inventory is not automatically leakage

The ShiftForge audit found that, within each domain, the target `test` file
contains the full domain inventory (the union of that domain's train and
cross-validation memberships). This is consistent with the documented PACS
LODO setup: the held-out target test set is the entire target domain, not a
separate random 10% subset.

The split files have different roles depending on the fold. For a source
domain, use its official train and cross-validation files. For the held-out
domain, use only its full-domain test file and only for final evaluation. The
existence of overlapping path membership between the held-out domain's `test`
file and its own train/cross-validation files is not itself leakage when those
latter files are never accessed or used in that fold.

This distinction is essential: **do not reinterpret the target test file as a
small independent test subset**. It is the complete held-out domain under this
LODO protocol.

## 4. Checkpoint selection rule used by ShiftForge

The original PACS paper states that the best-performing model on validation is
used for testing, but Section 4.3.1 does not specify an exact validation metric.
ShiftForge therefore makes the following explicit, pre-experiment operational
choice for this ResNet-18 baseline:

- Train for the configured fixed epoch budget.
- Evaluate only on the combined validation loader made from the three source
domains' official cross-validation files.
- Select `best.pt` by minimum pooled source-validation cross-entropy loss
  (`source_validation_loss`).
- Load that checkpoint, then evaluate the held-out domain's full `test` file
  once for final metrics.

This is a transparent project-defined validation criterion, not a claim that
minimum cross-entropy exactly reproduces the original paper's unspecified
metric. No target-test result may be used to change the selected checkpoint,
training settings, or later fold decisions.

## 5. Four folds

| Held-out target | Source training and validation domains |
|---|---|
| `art_painting` | `cartoon`, `photo`, `sketch` |
| `cartoon` | `art_painting`, `photo`, `sketch` |
| `photo` | `art_painting`, `cartoon`, `sketch` |
| `sketch` | `art_painting`, `cartoon`, `photo` |

Each fold is an independent run with its own seed, model, optimizer, logs, and
checkpoints. The target test loader is not passed to the training controller.
It is consumed only after the fold's training and source-validation-based
checkpoint selection have completed.

## 6. Reporting and interpretation

- Report per-domain target accuracy and loss, plus the unweighted mean across
the four held-out domains.
- Report the four domain scores individually; the mean alone can hide domain
  difficulty.
- The current single-seed baseline is an initial reference, not a statistical
  conclusion. Later scientific evaluation must use multiple seeds and report
  variability as specified in the master project blueprint.
- Do not describe the ResNet-18 baseline as an exact reproduction of Li et al.;
  the paper's reported end-to-end architecture and training recipe differ.
- No benchmark score or training result is asserted by this protocol document.

## 7. Sources

1. Da Li, Yongxin Yang, Yi-Zhe Song, and Timothy M. Hospedales. “Deeper,
   Broader and Artier Domain Generalization.” ICCV 2017. Section 4.3.1 describes
   source-domain 9:1 train/validation splitting and testing on the whole held-out
   domain. https://arxiv.org/abs/1710.03077
2. stable-datasets, PACS dataset documentation. Documents the official
   `<domain>_train_kfold.txt` / `<domain>_crossval_kfold.txt` source partitions
   and the held-out `<domain>_test_kfold.txt` as every image in the target
   domain. This is a secondary implementation reference, used to map the
   paper's protocol to the split filenames in the supplied release.
   https://galilai-group.github.io/stable-datasets/datasets/pacs/
3. ShiftForge AI Master Project Blueprint, Sections 6.1, 8, 16. Requires strict
   held-out test-domain isolation, official split preservation, and no use of
   held-out test domains or labels for training, selection, tuning, or feedback.
