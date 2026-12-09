from pathlib import Path

import pytest
from PIL import Image

from dgfpgd.data import IMAGENET_WNIDS, ImageNetVal, imagenet_class_indices


def make_val(root: Path, wnids: list[str]) -> Path:
    for wnid in wnids:
        (root / wnid).mkdir(parents=True)
        Image.new("RGB", (4, 4)).save(root / wnid / "img.JPEG")
    return root


def test_canonical_list_has_the_1000_imagenet_classes_in_order() -> None:
    indices = imagenet_class_indices()

    assert len(indices) == 1000
    assert list(indices) == sorted(indices)
    assert indices["n01440764"] == 0 and indices["n15075141"] == 999


def test_labels_are_imagenet_indices_when_classes_are_missing(tmp_path: Path) -> None:
    wnids = IMAGENET_WNIDS.read_text().split()
    present = [wnids[0], wnids[2], wnids[999]]  # wnids[1] is missing
    dataset = ImageNetVal(str(make_val(tmp_path, present)))

    assert sorted(label for _, label in dataset.samples) == [0, 2, 999]


def test_rejects_a_folder_that_is_not_an_imagenet_class(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n99999999"):
        ImageNetVal(str(make_val(tmp_path, ["n01440764", "n99999999"])))
