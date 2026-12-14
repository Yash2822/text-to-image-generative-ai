from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

# Support both `python scripts/audit_coco_dataset.py` and module execution
# from the repository root without requiring an editable package install.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, UnidentifiedImageError

from src.data.coco_annotations import COCOAnnotationLoader
from src.data.coco_sampling import COCOSampler
from src.data.coco_statistics import COCOStatistics
from src.data.coco_validation import COCOValidator
from src.data.coco_visualization import COCOVisualizer


DEFAULT_DATA_ROOT = Path.home() / "fiftyone" / "coco-2017" / "raw"


@dataclass(frozen=True)
class ImageAuditResult:
    total_images_expected: int
    total_images_checked: int
    readable_images: int
    missing_files: tuple[str, ...]
    unreadable_files: tuple[str, ...]
    dimension_mismatches: tuple[dict[str, Any], ...]
    skipped: bool = False

    @property
    def is_complete(self) -> bool:
        """True only when every expected image was decoded and verified."""
        return not self.skipped and self.total_images_checked == self.total_images_expected

    @property
    def issue_count(self) -> int:
        return (
            len(self.missing_files)
            + len(self.unreadable_files)
            + len(self.dimension_mismatches)
        )


def _resolve_image_dir(
    data_root: Path,
    images: Sequence[dict[str, Any]],
    explicit_image_dir: Path | None = None,
) -> Path:
    """Resolve the COCO image folder without assuming one extractor layout."""
    if explicit_image_dir is not None:
        resolved = explicit_image_dir.expanduser().resolve()
        if not resolved.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {resolved}")
        return resolved

    if not images:
        raise ValueError("Cannot auto-detect the image folder: no image records exist")

    data_root = data_root.expanduser().resolve()
    candidates = [
        data_root / "train2017",
        data_root / "val2017",
        data_root / "validation" / "data",
        data_root / "validation",
        data_root / "data",
        data_root,
    ]

    # Check several metadata filenames. This avoids choosing an unrelated folder
    # merely because it happens to contain the first image in the annotation list.
    filenames = [
        str(item["file_name"])
        for item in images[: min(25, len(images))]
        if isinstance(item.get("file_name"), str) and item["file_name"]
    ]
    ranked: list[tuple[int, int, Path]] = []
    seen: set[Path] = set()
    for order, candidate in enumerate(candidates):
        candidate = candidate.resolve()
        if candidate in seen or not candidate.is_dir():
            continue
        seen.add(candidate)
        hits = sum((candidate / name).is_file() for name in filenames)
        if hits:
            ranked.append((hits, -order, candidate))

    if not ranked:
        checked = ", ".join(str(path) for path in candidates)
        raise FileNotFoundError(
            "Could not auto-detect the COCO image directory. Checked: "
            f"{checked}. Pass --images with the directory containing file_name entries."
        )

    return max(ranked, key=lambda item: (item[0], item[1]))[2]


def audit_image_files(
    images: Sequence[dict[str, Any]],
    image_dir: Path,
    *,
    skip_decode: bool = False,
    max_checks: int = 0,
    progress_every: int = 500,
) -> ImageAuditResult:
    """Check image presence, decoding and metadata dimensions.

    ``max_checks=0`` checks every metadata record. ``skip_decode=True`` still
    checks file presence and path safety, but does not open or decode images.
    A limited or decode-skipped run is diagnostic, never a complete audit.
    """
    if max_checks < 0:
        raise ValueError("max_checks must be non-negative")

    selected = list(images if max_checks == 0 else images[:max_checks])
    missing: list[str] = []
    unreadable: list[str] = []
    mismatches: list[dict[str, Any]] = []
    readable = 0

    root = image_dir.resolve()
    total = len(selected)
    for index, record in enumerate(selected, start=1):
        file_name = record.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            missing.append(str(file_name))
        else:
            path = (root / file_name).resolve()
            try:
                path.relative_to(root)
            except ValueError:
                unreadable.append(f"{file_name} (path escapes image directory)")
            else:
                if not path.is_file():
                    missing.append(file_name)
                elif not skip_decode:
                    try:
                        # verify() checks file integrity. Reopen to read dimensions.
                        with Image.open(path) as image:
                            image.verify()
                        with Image.open(path) as image:
                            actual_width, actual_height = image.size
                    except (OSError, ValueError, UnidentifiedImageError) as exc:
                        unreadable.append(
                            f"{file_name} ({type(exc).__name__}: {exc})"
                        )
                    else:
                        readable += 1
                        expected_width = record.get("width")
                        expected_height = record.get("height")
                        if (actual_width, actual_height) != (
                            expected_width,
                            expected_height,
                        ):
                            mismatches.append(
                                {
                                    "file_name": file_name,
                                    "expected": [expected_width, expected_height],
                                    "actual": [actual_width, actual_height],
                                }
                            )

        if progress_every > 0 and index % progress_every == 0:
            print(f"Image integrity: checked {index:,}/{total:,}")

    return ImageAuditResult(
        total_images_expected=len(images),
        total_images_checked=total,
        readable_images=readable,
        missing_files=tuple(missing),
        unreadable_files=tuple(unreadable),
        dimension_mismatches=tuple(mismatches),
        skipped=skip_decode,
    )


def _summary_statistics(stats: COCOStatistics) -> dict[str, Any]:
    """Collect metrics independently so one malformed field does not hide others."""
    result: dict[str, Any] = {
        "dataset": stats.dataset_summary(),
        "category_frequencies": {},
        "least_common_categories": [],
        "images_without_objects": None,
        "objects_per_image": None,
        "captions_per_image": None,
        "caption_word_lengths": None,
        "image_widths": None,
        "image_heights": None,
        "image_areas": None,
        "aspect_ratios": None,
        "orientation_counts": {},
        "category_imbalance_ratio": None,
        "metric_errors": {},
    }

    metric_calls = {
        "category_frequencies": stats.category_frequencies,
        "least_common_categories": lambda: stats.least_common_categories(15),
        "images_without_objects": stats.images_without_objects,
        "objects_per_image": lambda: asdict(stats.objects_per_image()),
        "captions_per_image": lambda: asdict(stats.captions_per_image()),
        "caption_word_lengths": lambda: asdict(stats.caption_word_lengths()),
        "image_widths": lambda: asdict(stats.image_widths()),
        "image_heights": lambda: asdict(stats.image_heights()),
        "image_areas": lambda: asdict(stats.image_areas()),
        "aspect_ratios": lambda: asdict(stats.aspect_ratios()),
        "orientation_counts": stats.orientation_counts,
        "category_imbalance_ratio": stats.category_imbalance_ratio,
    }
    for metric_name, metric_call in metric_calls.items():
        try:
            result[metric_name] = metric_call()
        except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            result["metric_errors"][metric_name] = f"{type(exc).__name__}: {exc}"

    return result


def _sample_manifest(loader: COCOAnnotationLoader, sample: Any) -> dict[str, Any]:
    image = loader.get_image(sample.image_id)
    annotations: list[dict[str, Any]] = []
    for annotation in loader.get_annotations(sample.image_id):
        category_id = annotation.get("category_id")
        try:
            category_name = loader.get_category_name(category_id)
        except (KeyError, TypeError):
            category_name = f"unknown_category_{category_id}"
        annotations.append(
            {
                "annotation_id": annotation.get("id"),
                "category_id": category_id,
                "category_name": category_name,
                "bbox_xywh": annotation.get("bbox"),
                "area": annotation.get("area"),
                "iscrowd": annotation.get("iscrowd"),
            }
        )

    return {
        "image_id": sample.image_id,
        "file_name": image.get("file_name"),
        "width": image.get("width"),
        "height": image.get("height"),
        "reason": sample.reason,
        "captions": loader.get_captions(sample.image_id),
        "objects": annotations,
    }


def render_qualitative_grid(
    loader: COCOAnnotationLoader,
    image_dir: Path,
    samples: Sequence[Any],
    output_path: Path,
    *,
    split_name: str = "Validation",
    max_boxes_per_image: int = 25,
) -> None:
    """Render real COCO images, their boxes, categories and captions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    flat_axes = list(axes.flat)

    for axis, sample in zip(flat_axes, samples):
        image_meta = loader.get_image(sample.image_id)
        image_path = image_dir / image_meta["file_name"]
        axis.axis("off")
        try:
            with Image.open(image_path) as image:
                axis.imshow(image.convert("RGB"))
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            axis.text(0.5, 0.5, f"Could not open image\n{exc}", ha="center", va="center")
            axis.set_title(f"Image {sample.image_id}: unavailable")
            continue

        object_annotations = loader.get_annotations(sample.image_id)
        for annotation in object_annotations[:max_boxes_per_image]:
            bbox = annotation.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            x, y, width, height = bbox
            try:
                values = [float(v) for v in (x, y, width, height)]
            except (TypeError, ValueError):
                continue
            if not all(map(lambda value: value == value and abs(value) != float("inf"), values)):
                continue
            x, y, width, height = values
            if width <= 0 or height <= 0:
                continue
            axis.add_patch(
                Rectangle(
                    (x, y), width, height,
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.1,
                )
            )

        axis.set_title(
            f"{sample.reason}\nID {sample.image_id} | {len(object_annotations)} objects",
            fontsize=10,
        )
        captions = loader.get_captions(sample.image_id)
        valid_captions = [
            caption.strip()
            for caption in captions
            if isinstance(caption, str) and caption.strip()
        ]
        caption_text = "\n".join(valid_captions[:2])
        if len(captions) > 2:
            caption_text += f"\n… (+{len(captions) - 2} more captions)"
        if len(object_annotations) > max_boxes_per_image:
            caption_text += f"\nShowing first {max_boxes_per_image} of {len(object_annotations)} boxes"
        if caption_text:
            axis.text(
                0.01, 0.01, caption_text,
                transform=axis.transAxes,
                fontsize=7,
                color="black",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 3},
            )

    for axis in flat_axes[len(samples):]:
        axis.axis("off")

    fig.suptitle(f"COCO 2017 {split_name} Split: Representative Qualitative Audit", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


def _write_markdown_report(
    path: Path,
    *,
    data_root: Path,
    image_dir: Path,
    split_name: str,
    summary: dict[str, Any],
    validation: Any,
    image_audit: ImageAuditResult,
    sample_error: str | None,
    audit_status: str,
    output_dir: Path,
) -> None:
    dataset = summary["dataset"]
    validation_status = "PASS" if validation.is_valid else "FAIL"
    if image_audit.issue_count:
        image_status = "FAIL"
    elif image_audit.skipped:
        image_status = "PRESENCE ONLY (DECODE SKIPPED)"
    elif not image_audit.is_complete:
        image_status = "INCOMPLETE (PARTIAL SCAN)"
    else:
        image_status = "PASS"
    no_object_count = summary["images_without_objects"]
    no_object_text = (
        f"{no_object_count:,}"
        if isinstance(no_object_count, (int, float))
        else "unavailable"
    )
    lines = [
        f"# COCO 2017 {split_name} Split Audit",
        "",
        f"- Overall audit status: **{audit_status}**",
        f"- Data root: `{data_root}`",
        f"- Image directory: `{image_dir}`",
        f"- Output directory: `{output_dir}`",
        "",
        "## Dataset counts",
        "",
        f"- Images: {dataset['images']:,}",
        f"- Categories: {dataset['categories']:,}",
        f"- Object annotations: {dataset['annotations']:,}",
        f"- Captions: {dataset['captions']:,}",
        f"- Images without object annotations: {no_object_text}",
        "",
        "## Integrity checks",
        "",
        f"- Annotation validation: **{validation_status}**",
        f"- Image file decode and dimension audit: **{image_status}**",
        f"- Image records checked: {image_audit.total_images_checked:,} / {image_audit.total_images_expected:,}",
        f"- Images decoded and verified: {image_audit.readable_images:,}",
        f"- Missing files: {len(image_audit.missing_files):,}",
        f"- Unreadable files: {len(image_audit.unreadable_files):,}",
        f"- Dimension mismatches: {len(image_audit.dimension_mismatches):,}",
        "",
        "### Validator errors",
        "",
    ]
    lines.extend([f"- {error}" for error in validation.errors] or ["- None"])
    lines.extend(["", "### Validator warnings", ""])
    lines.extend([f"- {warning}" for warning in validation.warnings] or ["- None"])
    if image_audit.missing_files:
        lines.extend(["", "### Missing image examples", ""])
        lines.extend([f"- `{name}`" for name in image_audit.missing_files[:20]])
    if image_audit.unreadable_files:
        lines.extend(["", "### Unreadable image examples", ""])
        lines.extend([f"- {name}" for name in image_audit.unreadable_files[:20]])
    if image_audit.dimension_mismatches:
        lines.extend(["", "### Image dimension mismatch examples", ""])
        lines.extend(
            f"- `{item['file_name']}`: expected {item['expected']}, actual {item['actual']}"
            for item in image_audit.dimension_mismatches[:20]
        )
    if summary["metric_errors"]:
        lines.extend(["", "### Statistics metric errors", ""])
        lines.extend(
            f"- {name}: {error}"
            for name, error in summary["metric_errors"].items()
        )
    lines.extend(["", "## Top 15 object categories", "", "| Category | Annotations |", "|---|---:|"])
    lines.extend(
        f"| {name} | {count:,} |"
        for name, count in list(summary["category_frequencies"].items())[:15]
    )
    lines.extend(["", "## Generated evidence", "", "- `figures/`: five exploratory charts"])
    if sample_error:
        lines.extend(["- Representative sample image and manifest were not generated.", "", "### Sampling note", "", sample_error])
    else:
        lines.extend([
            "- `representative_samples.png`: sampled COCO images with bounding boxes and captions",
            "- `representative_samples.json`: sample metadata, annotations and captions",
        ])
    lines.extend(["- `coco_audit_summary.json`: machine-readable statistics and integrity results", ""])
    path.write_text("\n".join(lines), encoding="utf-8")



def default_output_dir(split: str) -> Path:
    """Keep train and validation reports separate by default."""
    if split == "train":
        return Path("outputs/task1/coco_train_audit")
    return Path("outputs/task1/coco_audit")


def determine_audit_status(
    *,
    annotation_valid: bool,
    image_audit: ImageAuditResult,
    metric_errors: dict[str, str],
    sampling_error: str | None,
) -> str:
    """Return PASS only when integrity checks and diagnostics are complete."""
    if not annotation_valid or image_audit.issue_count:
        return "FAIL"
    if not image_audit.is_complete or metric_errors or sampling_error:
        return "INCOMPLETE"
    return "PASS"


def run_audit(args: argparse.Namespace) -> int:
    data_root = args.data_root.expanduser().resolve()
    split_name = "Training" if args.split == "train" else "Validation"
    default_suffix = "train2017" if args.split == "train" else "val2017"
    instances_path = args.instances or (data_root / f"instances_{default_suffix}.json")
    captions_path = args.captions or (data_root / f"captions_{default_suffix}.json")
    instances_path = instances_path.expanduser().resolve()
    captions_path = captions_path.expanduser().resolve()

    print(f"=== COCO 2017 {split_name.upper()} SPLIT AUDIT ===")
    print(f"Data root: {data_root}")
    print(f"Instances: {instances_path}")
    print(f"Captions:  {captions_path}")

    loader = COCOAnnotationLoader(instances_path, captions_path)
    image_dir = _resolve_image_dir(data_root, loader.instances["images"], args.images)
    print(f"Images:    {image_dir}")

    output_dir = (args.output_dir or default_output_dir(args.split)).expanduser().resolve()
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    validation = COCOValidator(loader, image_dir).validate()
    image_audit = audit_image_files(
        loader.instances["images"],
        image_dir,
        skip_decode=args.skip_image_decode,
        max_checks=args.max_image_checks,
    )
    statistics = COCOStatistics(loader)
    summary = _summary_statistics(statistics)

    print("\n--- Dataset summary ---")
    for key, value in summary["dataset"].items():
        print(f"{key.replace('_', ' ').title():22s}: {value:,}")
    images_without_objects = summary["images_without_objects"]
    if isinstance(images_without_objects, (int, float)):
        print(f"Images without objects: {images_without_objects:,}")
    else:
        print("Images without objects: unavailable")
    print(f"Object category imbalance: {summary['category_imbalance_ratio']}")
    if summary["metric_errors"]:
        print("Statistics metric errors:")
        for metric, error in summary["metric_errors"].items():
            print(f"WARNING: {metric}: {error}")

    print("\n--- Annotation validation ---")
    print("Status:", "PASS" if validation.is_valid else "FAIL")
    for error in validation.errors:
        print("ERROR:", error)
    for warning in validation.warnings:
        print("WARNING:", warning)

    print("\n--- Image integrity ---")
    print(
        f"Image records checked: {image_audit.total_images_checked:,}/"
        f"{image_audit.total_images_expected:,}"
    )
    if image_audit.skipped:
        print("Image decoding skipped by request; file presence was checked.")
    else:
        print(f"Readable/decode-verified: {image_audit.readable_images:,}")
    print(f"Missing: {len(image_audit.missing_files):,}")
    print(f"Unreadable: {len(image_audit.unreadable_files):,}")
    print(f"Dimension mismatches: {len(image_audit.dimension_mismatches):,}")

    visualizer = COCOVisualizer(loader, figures_dir)
    plot_methods = (
        visualizer.plot_category_distribution,
        visualizer.plot_objects_per_image,
        visualizer.plot_caption_lengths,
        visualizer.plot_aspect_ratios,
        visualizer.plot_orientation_distribution,
    )
    for method in plot_methods:
        plot_path = method()
        print(f"Saved plot: {plot_path}")

    sample_error: str | None = None
    sample_records: list[dict[str, Any]] = []
    try:
        samples = COCOSampler(loader).representative_samples()
        sample_records = [_sample_manifest(loader, sample) for sample in samples]
        manifest_path = output_dir / "representative_samples.json"
        manifest_path.write_text(
            json.dumps(sample_records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        grid_path = output_dir / "representative_samples.png"
        render_qualitative_grid(
            loader, image_dir, samples, grid_path, split_name=split_name
        )
        print(f"Saved representative sample grid: {grid_path}")
        print(f"Saved sample manifest: {manifest_path}")
    except (AttributeError, TypeError, ValueError, OSError, KeyError) as exc:
        sample_error = f"Representative sampling could not be completed: {exc}"
        print("WARNING:", sample_error)

    audit_status = determine_audit_status(
        annotation_valid=validation.is_valid,
        image_audit=image_audit,
        metric_errors=summary["metric_errors"],
        sampling_error=sample_error,
    )
    image_audit_payload = asdict(image_audit)
    image_audit_payload["is_complete"] = image_audit.is_complete
    image_audit_payload["issue_count"] = image_audit.issue_count
    report_data = {
        "audit_status": audit_status,
        "split": args.split,
        "data_root": str(data_root),
        "instances_path": str(instances_path),
        "captions_path": str(captions_path),
        "image_dir": str(image_dir),
        "summary": summary,
        "annotation_validation": {
            "is_valid": validation.is_valid,
            "errors": validation.errors,
            "warnings": validation.warnings,
        },
        "image_audit": image_audit_payload,
        "representative_samples": sample_records,
        "sampling_error": sample_error,
    }
    summary_path = output_dir / "coco_audit_summary.json"
    summary_path.write_text(
        json.dumps(_json_safe(report_data), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    markdown_path = output_dir / "coco_audit_report.md"
    _write_markdown_report(
        markdown_path,
        data_root=data_root,
        image_dir=image_dir,
        split_name=split_name,
        summary=summary,
        validation=validation,
        image_audit=image_audit,
        sample_error=sample_error,
        audit_status=audit_status,
        output_dir=output_dir,
    )

    print("\n--- Audit outputs ---")
    print(f"Report: {markdown_path}")
    print(f"JSON:   {summary_path}")
    print("Final status:", audit_status)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3}[audit_status]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a complete integrity, statistics and qualitative audit of a COCO 2017 split."
    )
    parser.add_argument(
        "--split",
        choices=("train", "validation"),
        default="validation",
        help="Dataset split to audit. Defaults to validation to preserve previous behavior.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"Folder containing COCO split annotation JSON files (default: {DEFAULT_DATA_ROOT})",
    )
    parser.add_argument("--instances", type=Path, default=None, help="Optional path to instances JSON")
    parser.add_argument("--captions", type=Path, default=None, help="Optional path to captions JSON")
    parser.add_argument("--images", type=Path, default=None, help="Optional folder containing COCO image files")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for audit reports, figures and sample evidence "
            "(default: outputs/task1/coco_audit for validation, "
            "outputs/task1/coco_train_audit for train)"
        ),
    )
    parser.add_argument(
        "--skip-image-decode",
        action="store_true",
        help="Check file presence but skip image decoding and dimension verification; status is INCOMPLETE",
    )
    parser.add_argument(
        "--max-image-checks",
        type=int,
        default=0,
        help="Limit image decode checks for a quick diagnostic. Default 0 checks every image.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.max_image_checks < 0:
        parser.error("--max-image-checks must be non-negative")
    try:
        return run_audit(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"COCO audit could not start: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
