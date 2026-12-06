"""Effectiveness and transferability of DGF-PGD on CIFAR-100 and ImageNet.

Every model of a family is used in turn as the source of the attack, and the
adversarial images it yields are classified by all models of the family. The
result is the matrix of attack success rates (ASR) reported in the paper:
the diagonal measures white-box effectiveness, the rest transferability.

Examples::

    python evaluate.py --dataset cifar100 --family pretrained --epsilon 8
    python evaluate.py --dataset imagenet --family robustbench --epsilon 4 \
        --data-dir /path/to/imagenet
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import torch
import torchvision
from torch import Tensor, nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from dgf_pgd import DGFPGD, build_operators

log = logging.getLogger("evaluate")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Image side, Gabor lattice (a, b) and batch size used in the paper.
SETTINGS = {
    "cifar100": {"size": 32, "a": 1, "b": 16, "batch_size": 32},
    "imagenet": {"size": 224, "a": 1, "b": 112, "batch_size": 8},
}

# torchvision weights of the pretrained ImageNet models.
IMAGENET_WEIGHTS = {
    "resnet50": "IMAGENET1K_V2",
    "densenet121": "IMAGENET1K_V1",
    "mobilenet_v2": "IMAGENET1K_V2",
    "efficientnet_b0": "IMAGENET1K_V1",
    "googlenet": "IMAGENET1K_V1",
    "maxvit_t": "IMAGENET1K_V1",
    "mnasnet1_0": "IMAGENET1K_V1",
    "regnet_y_8gf": "IMAGENET1K_V2",
}

# Models evaluated in the paper.
MODELS = {
    ("cifar100", "pretrained"): [
        "resnet44",
        "resnet56",
        "shufflenetv2_x2_0",
        "shufflenetv2_x0_5",
        "mobilenetv2_x0_75",
        "mobilenetv2_x1_0",
        "repvgg_a1",
        "repvgg_a2",
    ],
    ("cifar100", "robustbench"): [
        "Addepalli2021Towards_WRN34",
        "Amini2024MeanSparse_S-WRN-70-16",
        "Bai2023Improving_trades",
        "Chen2024Data_WRN_34_10",
        "Cui2023Decoupled_WRN-34-10",
        "Jia2022LAS-AT_34_10",
        "Debenedetti2022Light_XCiT-L12",
        "Pang2022Robustness_WRN28_10",
    ],
    ("imagenet", "pretrained"): list(IMAGENET_WEIGHTS),
    ("imagenet", "robustbench"): [
        "Amini2024MeanSparse_ConvNeXt-L",
        "Bai2024MixedNUTS",
        "Debenedetti2022Light_XCiT-M12",
        "Engstrom2019Robustness",
        "Liu2023Comprehensive_ConvNeXt-B",
        "RodriguezMunoz2024Characterizing_Swin-B",
        "Salman2020Do_R50",
        "Singh2023Revisiting_ViT-B-ConvStem",
    ],
}


class Normalized(nn.Module):
    """Wrap a model trained on normalised inputs so that it takes [0, 1] images."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        return self.model((x - self.mean) / self.std)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", choices=sorted(SETTINGS), required=True)
    parser.add_argument(
        "--family",
        choices=["pretrained", "robustbench"],
        default="pretrained",
        help="standard pretrained models, or RobustBench Linf-robust models",
    )
    parser.add_argument(
        "--models", nargs="+", help="subset of models (default: those of the paper)"
    )
    parser.add_argument(
        "--epsilon", type=float, required=True, help="attack level, in units of 1/255"
    )
    parser.add_argument("--steps", type=int, default=20, help="attack iterations K")
    parser.add_argument("--step-size", type=float, default=0.1, help="step size")
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, help="default: 32 on CIFAR-100, 8 on ImageNet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="CIFAR-100 root (downloaded if absent), or directory holding ImageNet val/",
    )
    parser.add_argument(
        "--models-dir", type=Path, default=Path("models"), help="cache of the weights"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epsilon <= 0 or args.steps <= 0 or args.step_size <= 0:
        parser.error("--epsilon, --steps and --step-size must be positive")
    if args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def load_data(args: argparse.Namespace) -> DataLoader:
    if args.dataset == "cifar100":
        dataset = torchvision.datasets.CIFAR100(
            root=str(args.data_dir),
            train=False,
            download=True,
            transform=transforms.ToTensor(),
        )
    else:
        val_dir = args.data_dir / "val"
        if not val_dir.is_dir():
            raise FileNotFoundError(
                f"ImageNet validation images not found: expected {val_dir}/<wnid>/*.JPEG"
            )
        dataset = torchvision.datasets.ImageFolder(
            str(val_dir),
            transform=transforms.Compose(
                [
                    transforms.Resize(256),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                ]
            ),
        )

    generator = torch.Generator().manual_seed(args.seed)
    indices = torch.randperm(len(dataset), generator=generator)[: args.num_samples]
    return DataLoader(
        Subset(dataset, indices.tolist()),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
    )


def load_model(name: str, args: argparse.Namespace) -> nn.Module:
    if args.family == "robustbench":
        from robustbench.utils import load_model as load_robustbench

        return load_robustbench(
            model_name=name,
            dataset=args.dataset,
            threat_model="Linf",
            model_dir=str(args.models_dir),
        )
    if args.dataset == "imagenet":
        if name not in IMAGENET_WEIGHTS:
            raise ValueError(
                f"unknown ImageNet model {name!r}; choose from {sorted(IMAGENET_WEIGHTS)}"
            )
        kwargs = {"transform_input": False} if name == "googlenet" else {}
        model = torchvision.models.get_model(name, weights=IMAGENET_WEIGHTS[name], **kwargs)
        return Normalized(model)
    model = torch.hub.load(
        "chenyaofo/pytorch-cifar-models",
        f"cifar100_{name}",
        pretrained=True,
        trust_repo=True,
        skip_validation=True,
    )
    return Normalized(model)


def use_models_dir(models_dir: Path) -> None:
    """Cache every downloaded weight (torchvision, torch.hub) under ``models_dir``."""
    models_dir.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(models_dir / "torch_hub"))


def load_models(args: argparse.Namespace) -> dict[str, nn.Module]:
    use_models_dir(args.models_dir)
    names = args.models or MODELS[(args.dataset, args.family)]
    models = {}
    for name in names:
        log.info("loading %s", name)
        models[name] = load_model(name, args).to(args.device).eval()
    return models


@torch.no_grad()
def predict(model: nn.Module, x: Tensor) -> Tensor:
    return model(x).argmax(dim=1)


def success_rates(
    source: nn.Module,
    targets: dict[str, nn.Module],
    attack_args: dict,
    loader: DataLoader,
    device: str,
) -> dict[str, float]:
    """ASR (%) on every target of the adversarial images crafted on ``source``."""
    attack = DGFPGD(source, **attack_args)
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

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: skipping the heatmap")
        return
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
    fig.savefig(out_dir / "asr.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    args = parse_args()
    settings = SETTINGS[args.dataset]
    if args.batch_size is None:
        args.batch_size = settings["batch_size"]
    torch.manual_seed(args.seed)

    operators = build_operators(settings["size"], settings["a"], settings["b"], seed=args.seed)
    epsilon = args.epsilon / 255
    radius = operators.eta * epsilon
    log.info("eta = %.4f, eps_dgf = eta * %g/255 = %.4f", operators.eta, args.epsilon, radius)
    if args.steps * args.step_size < radius:
        log.warning(
            "%d steps of size %g cannot reach the boundary of the perturbation set "
            "(eps_dgf = %.4f): the constraint is inactive",
            args.steps,
            args.step_size,
            radius,
        )

    loader = load_data(args)
    models = load_models(args)
    attack_args = {
        "operators": operators.to(args.device),
        "epsilon": epsilon,
        "step_size": args.step_size,
        "steps": args.steps,
    }

    matrix = {}
    for name, source in models.items():
        matrix[name] = success_rates(source, models, attack_args, loader, args.device)
        log.info(
            "source %-40s white-box ASR %5.1f%%  mean ASR over all targets %5.1f%%",
            name,
            matrix[name][name],
            sum(matrix[name].values()) / len(models),
        )

    summary = {
        "dataset": args.dataset,
        "family": args.family,
        "models": list(models),
        "epsilon": epsilon,
        "eta": operators.eta,
        "eps_dgf": radius,
        "steps": args.steps,
        "step_size": args.step_size,
        "num_samples": len(loader.dataset),
        "seed": args.seed,
        "mean_white_box_asr": sum(matrix[m][m] for m in models) / len(models),
        "mean_transfer_asr": mean_transfer(matrix),
    }
    out_dir = args.output_dir / f"{args.dataset}_{args.family}_eps{args.epsilon:g}"
    save_results(matrix, summary, out_dir)
    if summary["mean_transfer_asr"] is not None:
        log.info("mean transfer ASR: %.1f%%", summary["mean_transfer_asr"])
    log.info("results written to %s", out_dir)


if __name__ == "__main__":
    main()
