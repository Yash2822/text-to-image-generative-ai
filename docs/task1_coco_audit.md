# Task 1: COCO 2017 dataset audit

This tool orchestrates the existing COCO annotation loader, validator, statistics, visualizer and deterministic representative sampler. It does not modify source annotations, images, model code, checkpoints or frozen experiments.

## Dataset locations

The annotation files are expected under:

`C:\Users\<user>\fiftyone\coco-2017\raw`

The default split is `validation`, using `instances_val2017.json` and `captions_val2017.json`. The training split uses `instances_train2017.json` and `captions_train2017.json`.

Pass `--images` when the image folder is stored outside the annotation root. The training images can remain on a separate drive, for example `D:\datasets\coco-2017\train2017`.

## Complete validation audit

Run from the repository root with the project virtual environment active:

```powershell
python scripts/audit_coco_dataset.py
```

Run the training split with separate image and annotation locations:

```powershell
python scripts/audit_coco_dataset.py `
    --split train `
    --data-root "C:\Users\<user>\fiftyone\coco-2017\raw" `
    --instances "C:\Users\<user>\fiftyone\coco-2017\raw\instances_train2017.json" `
    --captions "C:\Users\<user>\fiftyone\coco-2017\raw\captions_train2017.json" `
    --images "D:\datasets\coco-2017\train2017"
```

By default, validation output is written to `outputs/task1/coco_audit/` and training output is written to `outputs/task1/coco_train_audit/`. The two splits therefore do not overwrite one another. `--output-dir` overrides the split-specific default.

The default run checks file presence, decodes every image, verifies image integrity and compares actual dimensions with COCO metadata. A limited scan is diagnostic only:

```powershell
python scripts/audit_coco_dataset.py --max-image-checks 100
```

`--skip-image-decode` checks image file presence and path safety, but does not decode images or compare dimensions. Both limited scans and decode-skipped scans are reported as `INCOMPLETE`, never `PASS`.

## Outputs

Each split's output directory contains:

- `coco_audit_report.md`: human-readable report
- `coco_audit_summary.json`: machine-readable statistics and integrity results
- `figures/`: five exploratory charts
- `representative_samples.png`: representative images with bounding boxes and captions
- `representative_samples.json`: sample metadata, captions and object annotations

## Audit status and exit codes

- `0`: `PASS`. Annotation validation passed, every image was decoded and dimension-checked, and report diagnostics completed.
- `1`: `FAIL`. Annotation errors or image-integrity issues were found.
- `2`: The audit could not start because an input path, annotation file or required input was unavailable or invalid.
- `3`: `INCOMPLETE`. The run intentionally checked only part of the images, skipped image decoding, or could not complete a statistics or representative-sampling diagnostic.

Validator warnings are recorded separately and do not by themselves fail the audit. Known source annotation exceptions must remain documented; do not edit the original COCO JSON files just to force a passing result.

## Tests

Run focused COCO tests:

```powershell
python -m pytest tests/test_coco_core.py tests/test_coco_sampling.py tests/test_coco_audit.py -v
```

Then run the full project suite:

```powershell
python -m pytest -v
```

Unit tests verify helper behavior. The real training and validation audits must still be run against the downloaded COCO files before Task 1 is closed.
