from pathlib import Path

import pytest
import torch

from dgfpgd import download as download_module
from dgfpgd.config import Dataset, Family, load_config

CONFIGS = load_config().datasets


@pytest.fixture
def fake_loader(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Dataset, Family, str]]:
    calls: list[tuple[Dataset, Family, str]] = []

    def load_model(name, dataset, family, config, models_dir):
        if name == "resnet44":
            raise RuntimeError("network down")
        calls.append((dataset, family, name))

    monkeypatch.setattr(download_module, "load_model", load_model)
    return calls


def test_downloads_every_model_of_the_config(fake_loader, tmp_path: Path) -> None:
    attempted, failed = download_module.download(CONFIGS, list(Dataset), list(Family), tmp_path)

    expected = sum(len(names) for c in CONFIGS.values() for names in c.models.values())
    assert expected == 32 == attempted
    assert len(fake_loader) + len(failed) == expected


def test_reports_failures_and_keeps_going(fake_loader, tmp_path: Path) -> None:
    _, failed = download_module.download(
        CONFIGS, [Dataset.CIFAR100], [Family.PRETRAINED], tmp_path
    )

    assert failed == ["cifar100/pretrained/resnet44"]
    assert len(fake_loader) == len(CONFIGS[Dataset.CIFAR100].models[Family.PRETRAINED]) - 1


def test_weights_are_cached_in_models_dir(fake_loader, tmp_path: Path) -> None:
    download_module.download(CONFIGS, [Dataset.IMAGENET], [Family.PRETRAINED], tmp_path)

    assert Path(torch.hub.get_dir()) == tmp_path / "torch_hub"


def test_a_dataset_missing_from_the_config_is_skipped(fake_loader, tmp_path: Path) -> None:
    only_cifar = {Dataset.CIFAR100: CONFIGS[Dataset.CIFAR100]}

    attempted, failed = download_module.download(
        only_cifar, [Dataset.IMAGENET], list(Family), tmp_path
    )

    assert (attempted, failed, fake_loader) == (0, [], [])
