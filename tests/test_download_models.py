from pathlib import Path

import pytest
import torch

import download_models
from evaluate import MODELS


@pytest.fixture
def fake_loader(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    calls: list[tuple[str, str, str]] = []

    def load_model(name, settings):
        if name == "resnet44":
            raise RuntimeError("network down")
        calls.append((settings.dataset, settings.family, name))

    monkeypatch.setattr(download_models, "load_model", load_model)
    return calls


def test_downloads_every_model_of_the_paper(fake_loader, tmp_path: Path) -> None:
    failed = download_models.download(
        ["cifar100", "imagenet"], ["pretrained", "robustbench"], tmp_path
    )

    expected = sum(len(names) for names in MODELS.values())
    assert len(fake_loader) + len(failed) == expected


def test_reports_failures_and_keeps_going(fake_loader, tmp_path: Path) -> None:
    failed = download_models.download(["cifar100"], ["pretrained"], tmp_path)

    assert failed == ["cifar100/pretrained/resnet44"]
    assert len(fake_loader) == len(MODELS[("cifar100", "pretrained")]) - 1


def test_main_returns_nonzero_on_failure(fake_loader, tmp_path: Path) -> None:
    code = download_models.main(
        ["--dataset", "cifar100", "--family", "pretrained", "--models-dir", str(tmp_path)]
    )

    assert code == 1


def test_weights_are_cached_in_models_dir(fake_loader, tmp_path: Path) -> None:
    download_models.download(["imagenet"], ["pretrained"], tmp_path)

    assert Path(torch.hub.get_dir()) == tmp_path / "torch_hub"
