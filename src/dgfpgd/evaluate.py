"""Effectiveness and transferability of DGF-PGD on CIFAR-100 and ImageNet.

Every model of a family is used in turn as the source of the attack, and the
adversarial images it yields are classified by all models of the family. The
result is the matrix of attack success rates (ASR) reported in the paper:
the diagonal measures white-box effectiveness, the rest transferability.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from dgfpgd.attack import DGFPGD, GaborOperators, build_operators
from dgfpgd.config import Dataset, DatasetConfig, Family
from dgfpgd.data import load_data
from dgfpgd.models import load_models

log = logging.getLogger(__name__)


@torch.no_grad()
def predict(model: nn.Module, x: Tensor) -> Tensor:
    return model(x).argmax(dim=1)


def success_rates(
    attack: DGFPGD, targets: dict[str, nn.Module], loader: DataLoader, device: str
) -> dict[str, float]:
    """ASR (%) on every target of the adversarial images crafted by ``attack``."""
    fooled = dict.fromkeys(targets, 0)
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = attack(x, y)
        for name, target in targets.items():
            fooled[name] += int((predict(target, x_adv) != y).sum())
        total += y.numel()
    return {name: 100.0 * count / total for name, count in fooled.items()}


def mean_transfer(matrix: dict[str, dict[str, float]]) -> float | None:
    """Mean ASR over the source-target pairs with different models."""
    off_diagonal = [
        rate for source, row in matrix.items() for target, rate in row.items() if source != target
    ]
    return sum(off_diagonal) / len(off_diagonal) if off_diagonal else None


def build_attack_operators(config: DatasetConfig) -> GaborOperators:
    """Gabor operators of the dataset; warn if the steps cannot reach the boundary."""
    operators = build_operators(config.image_size, config.a, config.b, seed=config.run.seed)
    attack = config.attack
    radius = operators.eta * attack.epsilon / 255
    log.info("eta = %.4f, eps_dgf = eta * %g/255 = %.4f", operators.eta, attack.epsilon, radius)
    if attack.steps * attack.step_size < radius:
        log.warning(
            "%d steps of size %g cannot reach the boundary of the perturbation set "
            "(eps_dgf = %.4f): the constraint is inactive",
            attack.steps,
            attack.step_size,
            radius,
        )
    return operators


def run_dir(output_dir: Path, dataset: Dataset, family: Family, config: DatasetConfig) -> Path:
    """Folder of one run: ``<dataset>_<family>_eps<epsilon>_g<step size>_n<samples>``.

    It holds both the ASR matrix and the figure of adversarial examples.
    """
    attack = config.attack
    return output_dir / (
        f"{dataset}_{family}_eps{attack.epsilon:g}_g{attack.step_size:g}"
        f"_n{config.run.num_samples}"
    )


def default_figure_model(config: DatasetConfig, family: Family) -> str:
    """The model of the paper's first example figure of ``family``, else its first model."""
    for example in config.paper.examples:
        if example.family is family:
            return example.model
    return config.models[family][0]


def evaluate(
    dataset: Dataset,
    family: Family,
    config: DatasetConfig,
    models_dir: Path,
    output_dir: Path,
    device: str,
    model_names: Sequence[str] | None = None,
    figure_model: str | None = None,
    figure: bool = True,
) -> dict:
    """Run the transfer evaluation, write its results and return the summary.

    Everything goes to :func:`run_dir`: the ASR matrix and, unless ``figure`` is
    false, the figure of adversarial examples crafted on ``figure_model`` (by
    default the model of the paper's example figure).
    """
    torch.manual_seed(config.run.seed)
    settings = config.attack
    log.info(
        "%s / %s: epsilon %g/255, gamma %g, K %d, %d samples, batch %d, lattice (%d, %d) %s",
        dataset, family, settings.epsilon, settings.step_size, settings.steps,
        config.run.num_samples, config.run.batch_size, config.a, config.b, config.window,
    )
    operators = build_attack_operators(config).to(device)
    loader = load_data(dataset, config, device)
    names = list(model_names) if model_names else list(config.models.get(family, ()))
    models = load_models(names, dataset, family, config, models_dir, device)

    matrix = {}
    for name, source in models.items():
        attack = DGFPGD(
            source,
            operators,
            epsilon=settings.epsilon / 255,
            step_size=settings.step_size,
            steps=settings.steps,
        )
        matrix[name] = success_rates(attack, models, loader, device)
        log.info(
            "source %-40s white-box ASR %5.1f%%  mean ASR over all targets %5.1f%%",
            name,
            matrix[name][name],
            sum(matrix[name].values()) / len(models),
        )

    summary = {
        "dataset": dataset.value,
        "family": family.value,
        "models": list(models),
        "epsilon": settings.epsilon / 255,
        "eta": operators.eta,
        "eps_dgf": operators.eta * settings.epsilon / 255,
        "steps": settings.steps,
        "step_size": settings.step_size,
        "gabor_lattice": {"a": config.a, "b": config.b, "window": config.window},
        "num_samples": len(loader.dataset),
        "batch_size": config.run.batch_size,
        "seed": config.run.seed,
        "mean_white_box_asr": sum(matrix[m][m] for m in models) / len(models),
        "mean_transfer_asr": mean_transfer(matrix),
    }
    out_dir = run_dir(output_dir, dataset, family, config)
    save_results(matrix, summary, out_dir)
    if summary["mean_transfer_asr"] is not None:
        log.info("mean transfer ASR: %.1f%%", summary["mean_transfer_asr"])
    if figure:
        from dgfpgd.figure import make_figure  # figure.py imports this module

        name = figure_model or default_figure_model(config, family)
        if name not in models:
            name = next(iter(models))
        make_figure(
            dataset=dataset, family=family, config=config, models_dir=models_dir,
            output_dir=output_dir, device=device, model_name=name,
            num_images=config.paper.num_images, model=models[name],
        )
    log.info("results written to %s", out_dir)
    return summary


def save_results(matrix: dict[str, dict[str, float]], summary: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    names = list(matrix)
    with open(out_dir / "asr.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source \\ target", *names])
        for source in names:
            writer.writerow([source, *(f"{matrix[source][target]:.1f}" for target in names)])
    with open(out_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    _plot(matrix, out_dir / "asr.png")


def _plot(matrix: dict[str, dict[str, float]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: skipping the heatmap")
        return
    names = list(matrix)
    values = [[matrix[source][target] for target in names] for source in names]
    side = 1.5 + 0.8 * len(names)
    fig, ax = plt.subplots(figsize=(side, side))
    image = ax.imshow(values, cmap="coolwarm", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Target model")
    ax.set_ylabel("Source model")
    for i, row in enumerate(values):
        for j, rate in enumerate(row):
            ax.text(j, i, f"{rate:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=0.046, label="ASR (%)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
