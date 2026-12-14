from __future__ import annotations

from pathlib import Path

from PIL import Image

from scripts.audit_coco_dataset import _resolve_image_dir, audit_image_files


def _write_image(path: Path, size: tuple[int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(120, 130, 140)).save(path)


def test_resolve_image_dir_detects_coco_val2017_layout(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    image_dir = root / "val2017"
    _write_image(image_dir / "000000000001.jpg", (640, 480))
    _write_image(image_dir / "000000000002.jpg", (480, 640))
    records = [
        {"id": 1, "file_name": "000000000001.jpg"},
        {"id": 2, "file_name": "000000000002.jpg"},
    ]

    assert _resolve_image_dir(root, records) == image_dir.resolve()


def test_resolve_image_dir_detects_coco_train2017_layout(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    image_dir = root / "train2017"
    _write_image(image_dir / "000000000001.jpg", (640, 480))
    records = [{"id": 1, "file_name": "000000000001.jpg"}]

    assert _resolve_image_dir(root, records) == image_dir.resolve()


def test_resolve_image_dir_prefers_folder_with_most_matching_files(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    _write_image(root / "val2017" / "000000000001.jpg", (640, 480))
    _write_image(root / "validation" / "data" / "000000000001.jpg", (640, 480))
    _write_image(root / "validation" / "data" / "000000000002.jpg", (480, 640))
    records = [
        {"id": 1, "file_name": "000000000001.jpg"},
        {"id": 2, "file_name": "000000000002.jpg"},
    ]

    assert _resolve_image_dir(root, records) == (root / "validation" / "data").resolve()


def test_resolve_image_dir_accepts_explicit_image_folder(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()

    assert _resolve_image_dir(tmp_path, [{"id": 1, "file_name": "missing.jpg"}], image_dir) == image_dir.resolve()


def test_resolve_image_dir_errors_when_it_cannot_find_images(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    root.mkdir()

    try:
        _resolve_image_dir(root, [{"id": 1, "file_name": "missing.jpg"}])
    except FileNotFoundError as exc:
        assert "--images" in str(exc)
    else:
        raise AssertionError("Expected image directory detection to fail")


def test_audit_image_files_reports_missing_unreadable_and_dimension_mismatch(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    _write_image(image_dir / "valid.jpg", (640, 480))
    (image_dir / "broken.jpg").write_text("not an image", encoding="utf-8")
    _write_image(image_dir / "wrong_size.jpg", (300, 200))
    records = [
        {"file_name": "valid.jpg", "width": 640, "height": 480},
        {"file_name": "missing.jpg", "width": 640, "height": 480},
        {"file_name": "broken.jpg", "width": 640, "height": 480},
        {"file_name": "wrong_size.jpg", "width": 640, "height": 480},
    ]

    result = audit_image_files(records, image_dir)

    assert result.total_images_checked == 4
    assert result.readable_images == 2
    assert result.missing_files == ("missing.jpg",)
    assert len(result.unreadable_files) == 1
    assert result.dimension_mismatches == (
        {"file_name": "wrong_size.jpg", "expected": [640, 480], "actual": [300, 200]},
    )
    assert result.issue_count == 3


def test_audit_image_files_can_limit_checks(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    _write_image(image_dir / "one.jpg", (10, 10))
    _write_image(image_dir / "two.jpg", (10, 10))
    records = [
        {"file_name": "one.jpg", "width": 10, "height": 10},
        {"file_name": "two.jpg", "width": 10, "height": 10},
    ]

    result = audit_image_files(records, image_dir, max_checks=1)

    assert result.total_images_checked == 1
    assert result.readable_images == 1
    assert result.issue_count == 0
    assert result.total_images_expected == 2
    assert result.is_complete is False


def test_full_image_audit_is_complete(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    _write_image(image_dir / "one.jpg", (10, 10))
    records = [{"file_name": "one.jpg", "width": 10, "height": 10}]

    result = audit_image_files(records, image_dir)

    assert result.total_images_expected == 1
    assert result.total_images_checked == 1
    assert result.readable_images == 1
    assert result.is_complete is True


def test_audit_image_files_rejects_paths_outside_image_root(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    outside = tmp_path / "outside.jpg"
    _write_image(outside, (10, 10))
    records = [{"file_name": "../outside.jpg", "width": 10, "height": 10}]

    result = audit_image_files(records, image_dir)

    assert result.unreadable_files == ("../outside.jpg (path escapes image directory)",)
    assert result.issue_count == 1


def test_audit_image_files_skip_mode_checks_presence_without_decoding(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    _write_image(image_dir / "present.jpg", (10, 10))
    records = [
        {"file_name": "present.jpg", "width": 10, "height": 10},
        {"file_name": "missing.jpg", "width": 10, "height": 10},
    ]

    result = audit_image_files(records, image_dir, skip_decode=True)

    assert result.skipped is True
    assert result.total_images_expected == 2
    assert result.total_images_checked == 2
    assert result.readable_images == 0
    assert result.missing_files == ("missing.jpg",)
    assert result.issue_count == 1
    assert result.is_complete is False


def test_summary_statistics_records_malformed_caption_metric_without_crashing() -> None:
    from scripts.audit_coco_dataset import _summary_statistics
    from src.data.coco_statistics import COCOStatistics

    class MalformedCaptionLoader:
        images_by_id = {1: {"id": 1, "width": 640, "height": 480}}
        categories_by_id = {1: "person"}
        instances = {
            "images": [{"id": 1, "file_name": "one.jpg", "width": 640, "height": 480}],
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [],
        }
        captions = {"annotations": [{"id": 1, "image_id": 1, "caption": None}]}
        num_images = 1
        num_categories = 1
        num_annotations = 0
        num_captions = 1

        def get_annotations(self, image_id: int):
            return []

        def get_captions(self, image_id: int):
            return [None]

        def get_category_name(self, category_id: int):
            return "person"

    result = _summary_statistics(COCOStatistics(MalformedCaptionLoader()))

    assert result["dataset"]["images"] == 1
    assert result["caption_word_lengths"] is None
    assert "caption_word_lengths" in result["metric_errors"]
    assert result["objects_per_image"]["mean"] == 0.0


def test_build_parser_defaults_to_validation_for_backward_compatibility() -> None:
    from scripts.audit_coco_dataset import build_parser

    args = build_parser().parse_args([])

    assert args.split == "validation"


def test_build_parser_accepts_training_split() -> None:
    from scripts.audit_coco_dataset import build_parser

    args = build_parser().parse_args(["--split", "train"])

    assert args.split == "train"


def test_default_output_directories_are_split_specific() -> None:
    from scripts.audit_coco_dataset import default_output_dir

    assert default_output_dir("validation") == Path("outputs/task1/coco_audit")
    assert default_output_dir("train") == Path("outputs/task1/coco_train_audit")
    assert default_output_dir("train") != default_output_dir("validation")


def test_parser_leaves_output_dir_unset_for_split_specific_default() -> None:
    from scripts.audit_coco_dataset import build_parser

    assert build_parser().parse_args([]).output_dir is None


def test_audit_status_requires_complete_image_decode_and_statistics() -> None:
    from scripts.audit_coco_dataset import ImageAuditResult, determine_audit_status

    incomplete_scan = ImageAuditResult(
        total_images_expected=10,
        total_images_checked=3,
        readable_images=3,
        missing_files=(),
        unreadable_files=(),
        dimension_mismatches=(),
    )
    assert determine_audit_status(
        annotation_valid=True,
        image_audit=incomplete_scan,
        metric_errors={},
        sampling_error=None,
    ) == "INCOMPLETE"

    complete_scan = ImageAuditResult(
        total_images_expected=10,
        total_images_checked=10,
        readable_images=10,
        missing_files=(),
        unreadable_files=(),
        dimension_mismatches=(),
    )
    assert determine_audit_status(
        annotation_valid=True,
        image_audit=complete_scan,
        metric_errors={},
        sampling_error=None,
    ) == "PASS"
    assert determine_audit_status(
        annotation_valid=True,
        image_audit=complete_scan,
        metric_errors={"caption_word_lengths": "bad input"},
        sampling_error=None,
    ) == "INCOMPLETE"
    assert determine_audit_status(
        annotation_valid=False,
        image_audit=complete_scan,
        metric_errors={},
        sampling_error=None,
    ) == "FAIL"


def test_json_safe_converts_non_finite_floats_to_null() -> None:
    import math

    from scripts.audit_coco_dataset import _json_safe

    assert _json_safe({"valid": 1.5, "nan": math.nan, "infinity": math.inf}) == {
        "valid": 1.5,
        "nan": None,
        "infinity": None,
    }


def test_qualitative_grid_ignores_non_string_captions(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from scripts.audit_coco_dataset import render_qualitative_grid

    image_dir = tmp_path / "images"
    _write_image(image_dir / "one.jpg", (20, 20))

    class Loader:
        def get_image(self, image_id: int):
            return {"file_name": "one.jpg", "width": 20, "height": 20}

        def get_annotations(self, image_id: int):
            return []

        def get_captions(self, image_id: int):
            return [None, "  A valid caption.  ", "Another caption."]

    output = tmp_path / "grid.png"
    render_qualitative_grid(
        Loader(), image_dir, [SimpleNamespace(image_id=1, reason="test")], output
    )

    assert output.is_file()
