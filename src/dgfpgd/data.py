"""Evaluation images: the CIFAR-100 test set or the ImageNet validation set."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from dgfpgd.config import ROOT, Dataset, DatasetConfig

log = logging.getLogger(__name__)

# The 1000 ImageNet-1k wnids, line i holding the class of output index i.
IMAGENET_WNIDS = ROOT / "configs" / "imagenet_wnids.txt"


def imagenet_class_indices() -> dict[str, int]:
    """Map each ImageNet-1k wnid to the output index of the classifiers."""
    return {wnid: index for index, wnid in enumerate(IMAGENET_WNIDS.read_text().split())}


class ImageNetVal(torchvision.datasets.ImageFolder):
    """ImageNet validation folder labelled with the ImageNet-1k class indices.

    A plain ImageFolder numbers the class folders it finds, so a single missing
    class shifts every later label and the models look fooled on clean images.
    """

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        canonical = imagenet_class_indices()
        present = sorted(entry.name for entry in Path(directory).iterdir() if entry.is_dir())
        unknown = sorted(set(present) - set(canonical))
        if unknown:
            raise ValueError(f"{directory}: not ImageNet-1k classes: {unknown[:5]}")
        if len(present) < len(canonical):
            log.warning(
                "%s holds %d of the %d ImageNet classes", directory, len(present), len(canonical)
            )
        return present, {wnid: canonical[wnid] for wnid in present}


def load_dataset(dataset: Dataset, config: DatasetConfig) -> torch.utils.data.Dataset:
    if dataset is Dataset.CIFAR100:
        return torchvision.datasets.CIFAR100(
            root=str(config.data_dir),
            train=False,
            download=True,
            transform=transforms.ToTensor(),
        )
    val_dir = config.data_dir / "val"
    if not val_dir.is_dir():
        raise FileNotFoundError(
            f"ImageNet validation images not found: expected {val_dir}/<wnid>/*.JPEG"
        )
    return ImageNetVal(
        str(val_dir),
        transform=transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(config.image_size),
                transforms.ToTensor(),
            ]
        ),
    )


def sample_indices(total: int, count: int, seed: int) -> list[int]:
    """The first ``count`` indices of a random permutation drawn with ``seed``.

    A smaller ``count`` gives a prefix of a larger one, so the images of the figure
    are the first images of the evaluation.
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(total, generator=generator)[:count].tolist()


def load_data(dataset: Dataset, config: DatasetConfig, device: str) -> DataLoader:
    """A fixed random subset of ``config.run.num_samples`` images, drawn with ``run.seed``."""
    images = load_dataset(dataset, config)
    run = config.run
    return DataLoader(
        Subset(images, sample_indices(len(images), run.num_samples, run.seed)),
        batch_size=run.batch_size,
        num_workers=run.num_workers,
        pin_memory=device.startswith("cuda"),
    )
