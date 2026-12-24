
"""Validate the real PACS dataset and leakage-aware LODO loader.

This script performs validation only. It does not train a model or modify
the original PACS images or official split files.
"""
from __future__ import annotations

import json
import sys
import traceback
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.pacs_dataset import (  # noqa: E402
    build_lodo_datasets,
    read_official_split,
)


SPLITS = ("train", "crossval", "test")


def main() -> int:
    config_path = PROJECT_ROOT / "configs" / "dataset" / "pacs.yaml"

    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    dataset_config = config["dataset"]

    dataset_root = (PROJECT_ROOT / dataset_config["root"]).resolve()
    image_root = (PROJECT_ROOT / dataset_config["image_root"]).resolve()
    split_directory = (
        PROJECT_ROOT / dataset_config["official_split_directory"]
    ).resolve()

    domains = dataset_config["domains"]
    classes = dataset_config["classes"]

    expected_width = dataset_config["image"]["expected_width"]
    expected_height = dataset_config["image"]["expected_height"]

    report = {
        "dataset": "PACS",
        "validation_timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(dataset_root),
        "image_root": str(image_root),
        "split_directory": str(split_directory),
        "status": "RUNNING",
        "checks": {},
        "split_statistics": {},
        "domain_statistics": {},
        "lodo_statistics": {},
        "image_validation": {},
        "errors": [],
    }

    all_records = {}
    failures = []

    def check(name: str, passed: bool, details: str) -> None:
        report["checks"][name] = {
            "passed": bool(passed),
            "details": details,
        }
        if not passed:
            failures.append(f"{name}: {details}")

    try:
        check(
            "dataset_root_exists",
            dataset_root.is_dir(),
            str(dataset_root),
        )
        check(
            "image_root_exists",
            image_root.is_dir(),
            str(image_root),
        )
        check(
            "split_directory_exists",
            split_directory.is_dir(),
            str(split_directory),
        )

        if failures:
            raise RuntimeError("One or more required PACS directories are missing.")

        # 1. Parse all 12 official split files.
        for domain in domains:
            report["domain_statistics"][domain] = {}

            for split in SPLITS:
                records = read_official_split(
                    domain=domain,
                    split=split,
                    split_directory=split_directory,
                    image_root=image_root,
                    dataset_root=dataset_root,
                    classes=classes,
                )

                all_records[(domain, split)] = records

                class_counts = Counter(
                    record.class_name for record in records
                )

                report["split_statistics"][f"{domain}_{split}"] = {
                    "total_images": len(records),
                    "class_counts": {
                        class_name: class_counts.get(class_name, 0)
                        for class_name in classes
                    },
                }

                report["domain_statistics"][domain][split] = len(records)

        check(
            "all_12_split_files_parsed",
            len(all_records) == len(domains) * len(SPLITS),
            f"Parsed {len(all_records)} of "
            f"{len(domains) * len(SPLITS)} expected split files.",
        )

        # 2. Verify per-domain split relationships.
        for domain in domains:
            train_paths = {
                record.path.resolve()
                for record in all_records[(domain, "train")]
            }
            crossval_paths = {
                record.path.resolve()
                for record in all_records[(domain, "crossval")]
            }
            test_paths = {
                record.path.resolve()
                for record in all_records[(domain, "test")]
            }

            overlap = train_paths.intersection(crossval_paths)
            expected_test_paths = train_paths.union(crossval_paths)

            check(
                f"{domain}_train_crossval_disjoint",
                len(overlap) == 0,
                f"Overlap count: {len(overlap)}",
            )

            check(
                f"{domain}_test_equals_train_union_crossval",
                test_paths == expected_test_paths,
                (
                    f"Test count={len(test_paths)}, "
                    f"train union crossval count={len(expected_test_paths)}, "
                    f"missing={len(expected_test_paths - test_paths)}, "
                    f"unexpected={len(test_paths - expected_test_paths)}"
                ),
            )

        # 3. Validate every unique image referenced by the split files.
        unique_paths = {
            record.path.resolve()
            for records in all_records.values()
            for record in records
        }

        decoded_count = 0
        invalid_images = []
        invalid_dimensions = []

        for image_path in sorted(unique_paths):
            try:
                # Ensure the image remains inside the dataset directory.
                image_path.relative_to(dataset_root)

                with Image.open(image_path) as image:
                    image.verify()

                with Image.open(image_path) as image:
                    image = image.convert("RGB")
                    if image.size != (expected_width, expected_height):
                        invalid_dimensions.append({
                            "path": str(image_path),
                            "actual_size": list(image.size),
                        })

                decoded_count += 1

            except Exception as exc:
                invalid_images.append({
                    "path": str(image_path),
                    "error": str(exc),
                })

        report["image_validation"] = {
            "unique_images_checked": len(unique_paths),
            "successfully_decoded": decoded_count,
            "decode_failures": invalid_images,
            "dimension_mismatches": invalid_dimensions,
            "expected_dimensions": [expected_width, expected_height],
        }

        check(
            "all_images_decode",
            len(invalid_images) == 0
            and decoded_count == len(unique_paths),
            f"Decoded {decoded_count}/{len(unique_paths)} unique images; "
            f"failures={len(invalid_images)}",
        )

        check(
            "all_images_have_expected_dimensions",
            len(invalid_dimensions) == 0,
            f"Dimension mismatches: {len(invalid_dimensions)}",
        )

        # 4. Build and validate all four LODO folds.
        for held_out_domain in domains:
            datasets = build_lodo_datasets(
                held_out_domain=held_out_domain,
                domains=domains,
                classes=classes,
                split_directory=split_directory,
                image_root=image_root,
                dataset_root=dataset_root,
            )

            train_records = datasets["train"].records
            validation_records = datasets["validation"].records
            target_records = datasets["target_test"].records

            source_domains = set(domains) - {held_out_domain}

            train_domains = {
                record.domain for record in train_records
            }
            validation_domains = {
                record.domain for record in validation_records
            }
            target_domains = {
                record.domain for record in target_records
            }

            labels = [
                record.label
                for record in (
                    list(train_records)
                    + list(validation_records)
                    + list(target_records)
                )
            ]

            valid_labels = all(
                0 <= label < len(classes) for label in labels
            )

            train_source_only = train_domains == source_domains
            validation_source_only = validation_domains == source_domains
            target_only = target_domains == {held_out_domain}

            # Confirm exact membership against the official source splits.
            expected_train = {
                record.path.resolve()
                for domain in source_domains
                for record in all_records[(domain, "train")]
            }
            expected_validation = {
                record.path.resolve()
                for domain in source_domains
                for record in all_records[(domain, "crossval")]
            }
            expected_target = {
                record.path.resolve()
                for record in all_records[(held_out_domain, "test")]
            }

            actual_train = {
                record.path.resolve() for record in train_records
            }
            actual_validation = {
                record.path.resolve() for record in validation_records
            }
            actual_target = {
                record.path.resolve() for record in target_records
            }

            exact_membership = (
                actual_train == expected_train
                and actual_validation == expected_validation
                and actual_target == expected_target
            )

            fold_passed = (
                train_source_only
                and validation_source_only
                and target_only
                and valid_labels
                and exact_membership
            )

            report["lodo_statistics"][held_out_domain] = {
                "source_domains": sorted(source_domains),
                "train_images": len(train_records),
                "validation_images": len(validation_records),
                "target_test_images": len(target_records),
                "train_domains": sorted(train_domains),
                "validation_domains": sorted(validation_domains),
                "target_test_domains": sorted(target_domains),
                "labels_in_zero_based_range": valid_labels,
                "exact_official_split_membership": exact_membership,
                "passed": fold_passed,
            }

            check(
                f"lodo_{held_out_domain}",
                fold_passed,
                (
                    f"train_source_only={train_source_only}, "
                    f"validation_source_only={validation_source_only}, "
                    f"target_only={target_only}, "
                    f"valid_labels={valid_labels}, "
                    f"exact_membership={exact_membership}"
                ),
            )

    except Exception as exc:
        failures.append(f"Fatal validation error: {exc}")
        report["fatal_error"] = str(exc)
        report["traceback"] = traceback.format_exc()

    report["errors"] = failures
    report["status"] = "PASSED" if not failures else "FAILED"

    output_directory = PROJECT_ROOT / "reports" / "dataset_audits"
    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / "pacs_loader_validation.json"

    with output_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("SHIFTFORGE AI - PACS LOADER VALIDATION")
    print("=" * 65)
    print(f"Status: {report['status']}")
    print(f"Checks: {len(report['checks'])}")
    print(f"Passed: {sum(v['passed'] for v in report['checks'].values())}")
    print(f"Failed: {sum(not v['passed'] for v in report['checks'].values())}")

    if report["split_statistics"]:
        print("\nSplit counts:")
        for name, stats in report["split_statistics"].items():
            print(f"  {name}: {stats['total_images']} images")

    if report["lodo_statistics"]:
        print("\nLODO folds:")
        for domain, stats in report["lodo_statistics"].items():
            print(
                f"  Held out: {domain} | "
                f"train={stats['train_images']} | "
                f"validation={stats['validation_images']} | "
                f"target_test={stats['target_test_images']} | "
                f"passed={stats['passed']}"
            )

    if failures:
        print("\nValidation errors:")
        for error in failures:
            print(f"  ERROR: {error}")

    print(f"\nJSON report: {output_path}")
    print("=" * 65)

    return 0 if report["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
