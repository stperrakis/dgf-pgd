"""Classifiers under attack, all taking images in [0, 1]."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import torch
import torchvision
from torch import Tensor, nn

from dgfpgd.config import Dataset, DatasetConfig, Family, Normalization

log = logging.getLogger(__name__)

CIFAR_HUB_REPO = "chenyaofo/pytorch-cifar-models"
ROBUSTBENCH_THREAT_MODEL = "Linf"


class Normalized(nn.Module):
    """Wrap a model trained on normalised inputs so that it takes [0, 1] images."""

    def __init__(self, model: nn.Module, normalization: Normalization) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(normalization.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(normalization.std).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.model((x - self.mean) / self.std)


def use_models_dir(models_dir: Path) -> None:
    """Cache every downloaded weight (torchvision, torch.hub) under ``models_dir``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(models_dir / "torch_hub"))


def load_model(
    name: str, dataset: Dataset, family: Family, config: DatasetConfig, models_dir: Path
) -> nn.Module:
    """Load one model, taking images in [0, 1]; download its weights if needed."""
    if family is Family.ROBUSTBENCH:
        from robustbench.utils import load_model as load_robustbench

        return load_robustbench(
            model_name=name,
            dataset=dataset.value,
            threat_model=ROBUSTBENCH_THREAT_MODEL,
            model_dir=str(models_dir),
        )
    if dataset is Dataset.IMAGENET:
        weights = config.torchvision_weights
        if name not in weights:
            raise ValueError(
                f"no torchvision weights for ImageNet model {name!r} in the config; "
                f"known: {sorted(weights)}"
            )
        kwargs = {"transform_input": False} if name == "googlenet" else {}
        model = torchvision.models.get_model(name, weights=weights[name], **kwargs)
        return Normalized(model, config.normalization)
    model = torch.hub.load(
        CIFAR_HUB_REPO,
        f"{dataset.value}_{name}",
        pretrained=True,
        trust_repo=True,
        skip_validation=True,
    )
    return Normalized(model, config.normalization)


def load_models(
    names: Sequence[str],
    dataset: Dataset,
    family: Family,
    config: DatasetConfig,
    models_dir: Path,
    device: str,
) -> dict[str, nn.Module]:
    if not names:
        raise ValueError(f"no {family} models for {dataset} in the config")
    use_models_dir(models_dir)
    models = {}
    for name in names:
        log.info("loading %s", name)
        model = load_model(name, dataset, family, config, models_dir)
        models[name] = model.to(device).eval()
    return models
