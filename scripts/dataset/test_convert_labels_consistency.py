from pathlib import Path

import pytest

from scripts.dataset.convert_labels_to_pascal_format import convert_sequence_labels_to_pascal
from scripts.dataset.convert_labels_to_yolo_format import convert_sequence_labels_to_image_labels


def test_edge_boxes_match_original_visible_pixels_in_both_formats(tmp_path: Path):
    for kind in ("images", "labels_original"):
        (tmp_path / kind / "train").mkdir(parents=True)
    (tmp_path / "images" / "train" / "Seq01_000001.png").touch()
    (tmp_path / "labels_original" / "train" / "Seq01.txt").write_text(
        "1 7 1 -10 20 40 40\n"
        "1 8 3 320 200 40 80\n"
        "1 9 18 400 20 10 10\n"
    )

    assert convert_sequence_labels_to_pascal(str(tmp_path), "train")
    assert convert_sequence_labels_to_image_labels(str(tmp_path), "train")

    pascal = (tmp_path / "labels_pascal" / "train" / "Seq01_000001.txt").read_text().splitlines()
    yolo = (tmp_path / "labels" / "train" / "Seq01_000001.txt").read_text().splitlines()
    assert pascal == ["0 0.00 20.00 30.00 60.00", "2 320.00 200.00 336.00 256.00"]
    assert len(yolo) == len(pascal)
    for yolo_line, pascal_line in zip(yolo, pascal):
        yc, xc, ycenter, width, height = map(float, yolo_line.split())
        pc, x1, y1, x2, y2 = map(float, pascal_line.split())
        assert yc == pc
        assert ((xc - width / 2) * 336, (ycenter - height / 2) * 256) == pytest.approx((x1, y1), abs=0.01)
        assert ((xc + width / 2) * 336, (ycenter + height / 2) * 256) == pytest.approx((x2, y2), abs=0.01)


def test_yolo_conversion_can_stage_without_overwriting_existing_labels(tmp_path: Path):
    for kind in ("images", "labels_original", "labels"):
        (tmp_path / kind / "train").mkdir(parents=True)
    (tmp_path / "images" / "train" / "Seq01_000001.png").touch()
    (tmp_path / "labels_original" / "train" / "Seq01.txt").write_text("1 7 1 10 20 30 40\n")
    existing = tmp_path / "labels" / "train" / "Seq01_000001.txt"
    existing.write_text("old label\n")
    staged = tmp_path / "new_labels" / "train"

    assert convert_sequence_labels_to_image_labels(str(tmp_path), "train", output_dir=staged)
    assert existing.read_text() == "old label\n"
    assert (staged / "Seq01_000001.txt").read_text().startswith("0 ")
