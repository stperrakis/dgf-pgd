"""Figure of adversarial examples and their Gabor spectrograms, as in the paper.

One column per image; the rows are the original image, the adversarial image
(with its SSIM), the perturbation ``delta`` in the spatial domain and its Gabor
spectrogram ``|Psi delta Psi^T|`` (averaged over the colour channels), as in
Fig. 1b and Fig. 7 of the paper.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset

from dgfpgd.attack import DGFPGD, gabor_frame
from dgfpgd.config import Dataset, DatasetConfig, Family
from dgfpgd.data import load_dataset, sample_indices
from dgfpgd.evaluate import build_attack_operators, predict, run_dir
from dgfpgd.models import load_models

log = logging.getLogger(__name__)

SPECTROGRAM_CMAP = "plasma"  # colour map of the paper's frequency representation
ROW_TITLES = ("Original", "Adversarial", "Perturbation δ", "Gabor spectrogram |Ψ δ Ψᵀ|")
_SSIM_WINDOW, _SSIM_SIGMA = 11, 1.5
_SSIM_C1, _SSIM_C2 = 0.01**2, 0.03**2  # constants for images in [0, 1]


def figure_stem(out_dir: Path, model_name: str) -> Path:
    """``<out_dir>/figure_<model>``: the figure is saved with suffixes .png, .pdf and .json."""
    return out_dir / f"figure_{model_name}"


def psnr(x: Tensor, y: Tensor) -> Tensor:
    """PSNR (dB) of every pair of images in [0, 1]: (B,)."""
    mse = ((x - y) ** 2).mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / mse.clamp_min(1e-12))


def gabor_spectrogram(images: Tensor, psi: Tensor) -> Tensor:
    """``|Psi x Psi^T|`` of every image, averaged over channels: (B, C, n, n) -> (B, N, N)."""
    x = images.to(psi.dtype)
    return (psi @ x @ psi.T).abs().mean(dim=1)


def ssim(x: Tensor, y: Tensor) -> Tensor:
    """SSIM of every pair of images in [0, 1] (Gaussian window 11, sigma 1.5): (B,)."""
    coords = torch.arange(_SSIM_WINDOW, dtype=x.dtype, device=x.device) - _SSIM_WINDOW // 2
    gauss = torch.exp(-(coords**2) / (2 * _SSIM_SIGMA**2))
    gauss = gauss / gauss.sum()
    channels = x.shape[1]
    kernel = (gauss[:, None] * gauss[None, :]).expand(channels, 1, -1, -1).contiguous()

    def blur(t: Tensor) -> Tensor:
        return F.conv2d(t, kernel, groups=channels)

    mu_x, mu_y = blur(x), blur(y)
    var_x = blur(x * x) - mu_x**2
    var_y = blur(y * y) - mu_y**2
    cov = blur(x * y) - mu_x * mu_y
    index = ((2 * mu_x * mu_y + _SSIM_C1) * (2 * cov + _SSIM_C2)) / (
        (mu_x**2 + mu_y**2 + _SSIM_C1) * (var_x + var_y + _SSIM_C2)
    )
    return index.mean(dim=(1, 2, 3))


def class_names(dataset: Dataset, config: DatasetConfig) -> list[str]:
    """Names of the classes, in the order of the labels of the dataset."""
    if dataset is Dataset.IMAGENET:  # every torchvision ImageNet model lists the same 1000
        model_name, weights_name = next(iter(config.torchvision_weights.items()))
        weights = torchvision.models.get_model_weights(model_name)
        return list(weights[weights_name].meta["categories"])
    return list(torchvision.datasets.CIFAR100(str(config.data_dir), train=False).classes)


def make_figure(
    dataset: Dataset,
    family: Family,
    config: DatasetConfig,
    models_dir: Path,
    output_dir: Path,
    device: str,
    model_name: str,
    num_images: int,
    model: nn.Module | None = None,
) -> Path:
    """Attack the first ``num_images`` images of the evaluation sample and draw the grid.

    The figure goes to the folder of the run (:func:`run_dir`), next to its ASR
    matrix. ``model`` is the loaded ``model_name``, if the caller has it.
    """
    torch.manual_seed(config.run.seed)
    images = load_dataset(dataset, config)
    subset = Subset(images, sample_indices(len(images), num_images, config.run.seed))
    x, y = next(iter(DataLoader(subset, batch_size=num_images)))
    x, y = x.to(device), y.to(device)

    if model is None:
        model = load_models([model_name], dataset, family, config, models_dir, device)[model_name]
    operators = build_attack_operators(config).to(device)
    settings = config.attack
    attack = DGFPGD(
        model, operators, epsilon=settings.epsilon / 255,
        step_size=settings.step_size, steps=settings.steps,
    )
    x_adv = attack(x, y)
    delta = x_adv - x

    psi = gabor_frame(config.image_size, config.a, config.b).to(device)
    spectrograms = gabor_spectrogram(delta, psi)
    scores = ssim(x, x_adv)
    peak = psnr(x, x_adv)
    clean_pred, adv_pred = predict(model, x), predict(model, x_adv)

    names = class_names(dataset, config)
    label = names.__getitem__
    records = [
        {
            "index": int(index),
            "label": label(int(y[k])),
            "clean_prediction": label(int(clean_pred[k])),
            "adversarial_prediction": label(int(adv_pred[k])),
            "ssim": float(scores[k]),
            "psnr": float(peak[k]),
        }
        for k, index in enumerate(subset.indices)
    ]

    out_dir = run_dir(output_dir, dataset, family, config)
    out_dir.mkdir(parents=True, exist_ok=True)
    title = (
        f"DGF-PGD on {model_name} ({dataset}), ε = {settings.epsilon:g}/255, "
        f"ε_DGF = {operators.eta * settings.epsilon / 255:.3f}, γ = {settings.step_size:g}, "
        f"K = {settings.steps}"
    )
    stem = figure_stem(out_dir, model_name)
    _draw(x, x_adv, delta, spectrograms, records, title, stem)
    with open(stem.with_suffix(".json"), "w") as handle:
        json.dump({"model": model_name, "images": records}, handle, indent=2)
    fooled = sum(r["adversarial_prediction"] != r["label"] for r in records)
    log.info("%d of %d images fooled; figure written to %s", fooled, len(records), out_dir)
    return out_dir


def _draw(
    x: Tensor, x_adv: Tensor, delta: Tensor, spectrograms: Tensor,
    records: list[dict], title: str, stem: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def rgb(t: Tensor):
        return t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    columns = len(records)
    fig, axes = plt.subplots(
        4, columns, figsize=(2.0 * columns, 9.6), squeeze=False, layout="constrained"
    )
    for k, record in enumerate(records):
        scale = 2 * delta[k].abs().max().clamp_min(1e-12)
        panels = (
            (rgb(x[k]), None, record["label"]),
            (rgb(x_adv[k]), None, _quality(record)),
            (rgb(delta[k] / scale + 0.5), None, None),  # mid-grey is delta = 0
            (spectrograms[k].cpu().numpy(), SPECTROGRAM_CMAP, None),
        )
        for row, (image, cmap, text) in enumerate(panels):
            ax = axes[row, k]
            ax.imshow(image, cmap=cmap, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if text:
                ax.set_title(_shorten(text), fontsize=8)
            if k == 0:
                ax.set_ylabel(ROW_TITLES[row], fontsize=9)
    fig.suptitle(title, fontsize=10)
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _quality(record: dict) -> str:
    """Title of an adversarial image: SSIM and PSNR, as in the paper, then the new prediction."""
    return (
        f"SSIM: {record['ssim']:.2f} – PSNR: {record['psnr']:.1f} dB\n"
        f"→ {record['adversarial_prediction']}"
    )


def _shorten(text: str, width: int = 26) -> str:
    return "\n".join(line if len(line) <= width else line[: width - 1] + "…" for line in text.split("\n"))
