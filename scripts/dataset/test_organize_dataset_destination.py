from pathlib import Path

import pytest

from scripts.dataset.organize_dataset import ensure_empty_destination


@pytest.mark.parametrize("kind", ["images", "labels", "labels_original", "labels_pascal"])
def test_organizer_rejects_existing_split_data(tmp_path: Path, kind: str) -> None:
    existing = tmp_path / kind / "val"
    existing.mkdir(parents=True)
    (existing / "Seq21_000001.txt").write_text("old data")

    with pytest.raises(ValueError, match="non-empty"):
        ensure_empty_destination(tmp_path)


def test_organizer_accepts_fresh_destination(tmp_path: Path) -> None:
    ensure_empty_destination(tmp_path)
