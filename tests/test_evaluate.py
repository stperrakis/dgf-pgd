import json
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from dgfpgd.evaluate import mean_transfer, save_results, success_rates


class Constant(nn.Module):
    """Always predicts ``label``."""

    def __init__(self, label: int, classes: int = 3) -> None:
        super().__init__()
        self.logits = nn.functional.one_hot(torch.tensor(label), classes).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.logits.expand(x.shape[0], -1)


def test_success_rate_counts_misclassified_adversarial_images() -> None:
    labels = torch.tensor([0, 0, 1, 2])
    loader = DataLoader(TensorDataset(torch.zeros(4, 3, 2, 2), labels), batch_size=3)
    targets = {"always0": Constant(0), "always1": Constant(1)}

    rates = success_rates(lambda x, y: x, targets, loader, "cpu")

    assert rates == {"always0": 50.0, "always1": 75.0}


def test_mean_transfer_ignores_the_diagonal() -> None:
    matrix = {"a": {"a": 100.0, "b": 40.0}, "b": {"a": 60.0, "b": 100.0}}

    assert mean_transfer(matrix) == pytest.approx(50.0)


def test_mean_transfer_of_a_single_model_is_undefined() -> None:
    assert mean_transfer({"a": {"a": 100.0}}) is None


def test_save_results_writes_the_matrix_and_the_summary(tmp_path: Path) -> None:
    matrix = {"a": {"a": 100.0, "b": 40.0}, "b": {"a": 60.0, "b": 99.95}}

    save_results(matrix, {"mean_transfer_asr": 50.0}, tmp_path / "out")

    rows = (tmp_path / "out" / "asr.csv").read_text().splitlines()
    assert rows == ["source \\ target,a,b", "a,100.0,40.0", "b,60.0,100.0"]
    assert json.loads((tmp_path / "out" / "summary.json").read_text()) == {
        "mean_transfer_asr": 50.0
    }


def test_run_folder_is_named_after_the_settings(tmp_path) -> None:
    from dgfpgd.config import Dataset, Family, load_config
    from dgfpgd.evaluate import run_dir

    imagenet = load_config().datasets[Dataset.IMAGENET]

    assert run_dir(tmp_path, Dataset.IMAGENET, Family.PRETRAINED, imagenet) == (
        tmp_path / "imagenet_pretrained_eps4_g1_n1000"
    )


def test_default_figure_model_is_the_model_of_the_paper_figure() -> None:
    from dgfpgd.config import Dataset, Family, load_config
    from dgfpgd.evaluate import default_figure_model

    datasets = load_config().datasets

    assert default_figure_model(datasets[Dataset.IMAGENET], Family.PRETRAINED) == "regnet_y_8gf"
    assert default_figure_model(datasets[Dataset.CIFAR100], Family.ROBUSTBENCH) == (
        "Chen2024Data_WRN_34_10"
    )
