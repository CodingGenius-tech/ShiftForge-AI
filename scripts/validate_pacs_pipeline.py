
"""Full-iteration validation of the ShiftForge AI PACS data pipeline.

No model is created and no training is performed.
"""

import json
import random
import sys
import time
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml

from src.data.pacs_dataloader import build_lodo_dataloaders


CONFIG_PATH = PROJECT_ROOT / "configs" / "dataset" / "pacs.yaml"
REPORT_PATH = (
    PROJECT_ROOT
    / "reports"
    / "dataset_audits"
    / "pacs_complete_pipeline_validation.json"
)

BATCH_SIZE = 16
SEED = 42
IMAGE_SIZE = 224
EXPECTED_CLASSES = 7


def resolve_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_config():
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset = config["dataset"]

    return {
        "domains": dataset["domains"],
        "classes": dataset["classes"],
        "dataset_root": resolve_path(dataset["root"]),
        "image_root": resolve_path(dataset["image_root"]),
        "split_directory": resolve_path(
            dataset["official_split_directory"]
        ),
    }


def validate_loader(loader, role, held_out_domain, device):
    dataset = loader.dataset
    records = dataset.records

    expected_count = len(records)
    expected_domains = {record.domain for record in records}
    expected_distribution = Counter(record.label for record in records)

    if role in ("train", "validation"):
        assert held_out_domain not in expected_domains, (
            f"Target leakage in {role}: {held_out_domain}"
        )
    else:
        assert expected_domains == {held_out_domain}, (
            f"Unexpected target-test domains: {expected_domains}"
        )

    if role == "train":
        assert isinstance(loader.sampler, torch.utils.data.RandomSampler)
    else:
        assert isinstance(
            loader.sampler, torch.utils.data.SequentialSampler
        )

    observed_count = 0
    observed_distribution = Counter()
    batch_count = 0
    transfer_count = 0
    start_time = time.perf_counter()

    for images, labels in loader:
        batch_count += 1

        assert images.ndim == 4
        assert tuple(images.shape[1:]) == (
            3, IMAGE_SIZE, IMAGE_SIZE
        ), f"Unexpected image shape: {tuple(images.shape)}"

        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64
        assert images.shape[0] == labels.shape[0]
        assert torch.isfinite(images).all()

        assert labels.numel() > 0
        assert labels.min().item() >= 0
        assert labels.max().item() < EXPECTED_CLASSES

        observed_count += labels.numel()
        observed_distribution.update(
            labels.tolist()
        )

        # Transfer every batch to the selected device.
        images_device = images.to(
            device, non_blocking=True
        )
        labels_device = labels.to(
            device, non_blocking=True
        )

        assert images_device.device.type == device.type
        assert labels_device.device.type == device.type

        transfer_count += images.shape[0]

        del images_device, labels_device

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start_time

    assert observed_count == expected_count, (
        f"{role}: processed {observed_count}, "
        f"expected {expected_count}"
    )

    assert observed_distribution == expected_distribution, (
        f"{role}: class distribution mismatch"
    )

    assert set(observed_distribution) == set(range(EXPECTED_CLASSES)), (
        f"{role}: one or more classes are missing"
    )

    return {
        "role": role,
        "status": "PASSED",
        "dataset_size": expected_count,
        "processed_samples": observed_count,
        "batch_count": batch_count,
        "class_distribution": {
            str(label): observed_distribution[label]
            for label in range(EXPECTED_CLASSES)
        },
        "domains": sorted(expected_domains),
        "device": str(device),
        "device_transfer_samples": transfer_count,
        "elapsed_seconds": round(elapsed, 3),
        "samples_per_second": round(
            observed_count / elapsed, 2
        ) if elapsed > 0 else None,
    }


def validate_sampler_reproducibility(config):
    common = {
        "held_out_domain": config["domains"][0],
        "domains": config["domains"],
        "classes": config["classes"],
        "split_directory": str(config["split_directory"]),
        "image_root": str(config["image_root"]),
        "dataset_root": str(config["dataset_root"]),
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "num_workers": 0,
        "pin_memory": False,
    }

    loaders_a = build_lodo_dataloaders(
        **common, seed=SEED
    )
    loaders_b = build_lodo_dataloaders(
        **common, seed=SEED
    )
    loaders_c = build_lodo_dataloaders(
        **common, seed=SEED + 1
    )

    order_a = list(iter(loaders_a["train"].sampler))
    order_b = list(iter(loaders_b["train"].sampler))
    order_c = list(iter(loaders_c["train"].sampler))

    assert order_a == order_b, (
        "Same seed did not reproduce training sampler order"
    )

    assert order_a != order_c, (
        "Different seeds produced identical training sampler order"
    )

    eval_a = list(iter(loaders_a["validation"].sampler))
    eval_b = list(iter(loaders_b["validation"].sampler))

    assert eval_a == eval_b
    assert eval_a == list(range(len(loaders_a["validation"].dataset)))

    return {
        "same_seed_same_training_order": True,
        "different_seed_changes_training_order": True,
        "evaluation_order_is_sequential": True,
        "status": "PASSED",
    }


def main():
    config = load_config()

    assert len(config["domains"]) == 4
    assert len(config["classes"]) == EXPECTED_CLASSES

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "RUNNING",
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "training_performed": False,
        "model_created": False,
        "folds": {},
    }

    print("=" * 68)
    print("SHIFTFORGE AI — COMPLETE PACS PIPELINE VALIDATION")
    print("=" * 68)
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print("Full loader iteration enabled.")
    print("Model training: DISABLED")

    total_samples = 0
    total_batches = 0

    for fold_index, held_out_domain in enumerate(config["domains"]):
        print(f"\nFOLD {fold_index + 1}/4: {held_out_domain}")

        loaders = build_lodo_dataloaders(
            held_out_domain=held_out_domain,
            domains=config["domains"],
            classes=config["classes"],
            split_directory=str(config["split_directory"]),
            image_root=str(config["image_root"]),
            dataset_root=str(config["dataset_root"]),
            batch_size=BATCH_SIZE,
            seed=SEED,
            image_size=IMAGE_SIZE,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

        fold_results = {}

        for role in ("train", "validation", "target_test"):
            print(f"  Processing {role}...", flush=True)

            result = validate_loader(
                loaders[role],
                role,
                held_out_domain,
                device,
            )

            fold_results[role] = result
            total_samples += result["processed_samples"]
            total_batches += result["batch_count"]

            print(
                f"    PASSED | "
                f"samples={result['processed_samples']} | "
                f"batches={result['batch_count']} | "
                f"time={result['elapsed_seconds']}s | "
                f"rate={result['samples_per_second']} samples/s"
            )

        report["folds"][held_out_domain] = fold_results

    print("\nChecking seeded sampler reproducibility...")
    report["reproducibility"] = validate_sampler_reproducibility(
        config
    )
    print("  Reproducibility checks: PASSED")

    report["total_processed_samples"] = total_samples
    report["total_batches"] = total_batches

    if device.type == "cuda":
        torch.cuda.synchronize()
        report["gpu_peak_memory_allocated_mb"] = round(
            torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            2,
        )
        report["gpu_peak_memory_reserved_mb"] = round(
            torch.cuda.max_memory_reserved(device) / (1024 ** 2),
            2,
        )
    else:
        report["gpu_peak_memory_allocated_mb"] = None
        report["gpu_peak_memory_reserved_mb"] = None

    report["status"] = "PASSED"

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 68)
    print("COMPLETE PACS PIPELINE VALIDATION PASSED")
    print(f"Total processed samples: {total_samples}")
    print(f"Total batches: {total_batches}")
    print(f"GPU peak allocated memory: "
          f"{report['gpu_peak_memory_allocated_mb']} MB")
    print(f"Report: {REPORT_PATH}")
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nVALIDATION FAILED — FULL TRACEBACK:")
        traceback.print_exc()
        sys.exit(1)
