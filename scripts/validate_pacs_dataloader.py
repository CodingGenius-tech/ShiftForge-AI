
"""Validate real PACS DataLoaders and optional CUDA batch transfer."""

import json
import sys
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
    / "pacs_dataloader_validation.json"
)


def resolve_project_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def check_batch(loader, role, held_out_domain, device):
    images, labels = next(iter(loader))

    assert images.ndim == 4, f"{role}: expected 4D images"
    assert images.shape[1:] == (3, 224, 224), (
        f"{role}: unexpected image shape {tuple(images.shape)}"
    )
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64
    assert images.shape[0] == labels.shape[0]
    assert torch.isfinite(images).all()
    assert labels.min().item() >= 0
    assert labels.max().item() <= 6

    records = loader.dataset.records
    record_domains = {record.domain for record in records}

    if role in ("train", "validation"):
        assert held_out_domain not in record_domains, (
            f"Target leakage detected in {role}"
        )
    else:
        assert record_domains == {held_out_domain}, (
            f"Target test contains unexpected domains: {record_domains}"
        )

    batch_device = device
    images_on_device = images.to(batch_device, non_blocking=True)
    labels_on_device = labels.to(batch_device, non_blocking=True)

    assert images_on_device.device.type == batch_device.type
    assert labels_on_device.device.type == batch_device.type

    if batch_device.type == "cuda":
        assert images_on_device.device.index == torch.cuda.current_device()
        assert labels_on_device.device.index == torch.cuda.current_device()

    return {
        "role": role,
        "batch_size": int(images.shape[0]),
        "image_shape": list(images.shape),
        "image_dtype": str(images.dtype),
        "label_dtype": str(labels.dtype),
        "label_min": int(labels.min().item()),
        "label_max": int(labels.max().item()),
        "dataset_size": len(loader.dataset),
        "dataset_domains": sorted(record_domains),
        "device": str(batch_device),
        "gpu_transfer": batch_device.type == "cuda",
        "status": "PASSED",
    }


def main():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing configuration: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    dataset_config = config.get("dataset", config)

    domains = dataset_config["domains"]
    classes = dataset_config["classes"]

    dataset_root = resolve_project_path(dataset_config["root"])
    image_root = resolve_project_path(
        dataset_config.get("image_root", dataset_config["root"])
    )
    split_directory = resolve_project_path(
        dataset_config["official_split_directory"]
    )

    batch_size = 16
    seed = 42

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    results = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),
        "batch_size": batch_size,
        "image_size": 224,
        "folds": {},
        "status": "PASSED",
    }

    print("=" * 65)
    print("SHIFTFORGE AI — PACS DATALOADER VALIDATION")
    print("=" * 65)
    print(f"Device: {device}")
    print(f"Dataset root: {dataset_root}")

    for held_out_domain in domains:
        print(f"\nValidating held-out domain: {held_out_domain}")

        loaders = build_lodo_dataloaders(
            held_out_domain=held_out_domain,
            domains=domains,
            classes=classes,
            split_directory=str(split_directory),
            image_root=str(image_root),
            dataset_root=str(dataset_root),
            batch_size=batch_size,
            seed=seed,
            image_size=224,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

        fold_results = {}

        for role in ("train", "validation", "target_test"):
            result = check_batch(
                loaders[role],
                role,
                held_out_domain,
                device,
            )
            fold_results[role] = result
            print(
                f"  {role:12s}: PASSED | "
                f"batch={result['batch_size']} | "
                f"dataset={result['dataset_size']} | "
                f"device={result['device']}"
            )

        results["folds"][held_out_domain] = fold_results

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("VALIDATION PASSED")
    print(f"Report saved: {REPORT_PATH}")
    print("=" * 65)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        print("\nVALIDATION FAILED — FULL TRACEBACK:")
        traceback.print_exc()
        sys.exit(1)
