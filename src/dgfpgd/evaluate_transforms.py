"""Transfer evaluation of DGF-PGD built from the original ``transforms.py``.

Same data, models and ASR bookkeeping as ``evaluate.py``, but the Gabor
operators, the dual norm and the projection come from ``transforms.py``,
assembled as in the authors' ``eval_transferability_cifar100.py`` /
``dgf_pgd.py`` (``generate_gabor_operators_*`` + ``attack_case1``):

    Psi   = DGT(n, a, b, "Hann"), rows normalised
    D     = diag_weights_from_mc_row_sums(Psi, mode="down")   (--weights mc_row_sums)
          | diag_frame_potential(Psi, rho)                      (--weights frame_potential)
    Dual  = dual_norm1(D, Psi)    # NB: inverts D in place, as in the original
    M     = weights1(D, Psi)      # so M is built from the inverted D, as in the original
    eps_dgf = eta * eps, eta from the eigenvalues of the Hermitian part of M
    step: delta += gamma * grad / ||grad||_Dual, then project_factorized_2d

Example::

    python evaluate_transforms.py --dataset imagenet --epsilon 4 \
        --data-dir /path/to/imagenet --models-dir ~/.cache/torch
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

import transforms as T
from config import DEFAULT_CONFIG, Dataset, Family, load_config
from evaluate import load_data, load_models, mean_transfer, predict, save_results

log = logging.getLogger("evaluate_transforms")

JITTER_SCALE = 1e-6
EIG_FLOOR = 1e-8
DUAL_FLOOR = 1e-10
PROJ_MAX_ITER = 25
PROJ_TOL = 1e-5
WEIGHT_CHOICES = ("mc_row_sums", "frame_potential")


@dataclass(frozen=True)
class Operators:
    dual: Tensor  # (n, n) complex, dual-norm operator
    eigenvalues: Tensor  # (n,) real
    eigenvectors: Tensor  # (n, n) complex
    eta: float


def build_operators_transforms(
    size: int, a: int, b: int, weights: str, rho: float, seed: int | None
) -> Operators:
    """Gabor operators exactly as the original pipeline builds them."""
    psi = T.DGT(size, a=a, b=b, window="Hann")
    psi = psi / torch.linalg.norm(psi, dim=1, keepdim=True)

    if weights == "mc_row_sums":
        d = T.diag_weights_from_mc_row_sums(psi, mode="down", seed=seed)
    elif weights == "frame_potential":
        d = T.diag_frame_potential(psi, rho, seed=0 if seed is None else seed)
    else:
        raise ValueError(f"weights must be one of {WEIGHT_CHOICES}, got {weights!r}")

    dual = T.dual_norm1(d, psi)  # mutates d in place (d <- 1/d), as the original does
    metric = T.weights1(d, psi)

    herm = 0.5 * (metric + metric.mH)
    herm = herm + JITTER_SCALE * herm.abs().mean() * torch.eye(size, dtype=herm.dtype)
    eigenvalues, eigenvectors = torch.linalg.eigh(herm.to(torch.complex64).cpu())
    eigenvalues = eigenvalues.real.clamp_min(0.0).to(torch.float32)

    dim = size * size
    log_det = torch.log(eigenvalues.clamp_min(EIG_FLOOR) ** 2).mean().item()
    eta = (
        math.sqrt(2 * dim / (math.e * math.pi))
        * math.sqrt(math.pi * dim) ** (1 / dim)
        * math.exp(log_det / (2 * dim))
    )
    return Operators(
        dual=dual, eigenvalues=eigenvalues, eigenvectors=eigenvectors.to(herm.dtype), eta=eta
    )


class TransformsDGFPGD:
    """``attack_case1`` of the original ``dgf_pgd.py`` (zero init, bf16 autocast)."""

    def __init__(
        self, model: nn.Module, ops: Operators, epsilon: float, step_size: float, steps: int
    ) -> None:
        self.model = model
        self.ops = ops
        self.radius = ops.eta * epsilon
        self.step_size = step_size
        self.steps = steps
        self.loss_fn = nn.CrossEntropyLoss()

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        signals = batch * channels
        dual = self.ops.dual
        on_cuda = x.device.type == "cuda"
        delta = torch.zeros_like(x)
        self.model.eval()

        for _ in range(self.steps):
            delta = delta.detach().requires_grad_(True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=on_cuda):
                loss = self.loss_fn(self.model(x + delta), y)
            grad = torch.autograd.grad(loss, delta)[0]

            g2 = grad.reshape(signals, height, width).to(dual.dtype)
            dual_sq = (g2.conj() * torch.einsum("ij,kjp,lp->kil", dual, g2, dual)).real.sum(
                dim=(-2, -1)
            )
            dual_norm = torch.sqrt(dual_sq + DUAL_FLOOR)

            with torch.no_grad():
                flat = delta.reshape(signals, height * width).detach()
                flat = flat + self.step_size * grad.reshape(signals, -1) / dual_norm.unsqueeze(-1)
                flat, _ = T.project_factorized_2d(
                    delta_flat=flat,
                    U=self.ops.eigenvectors,
                    mu=self.ops.eigenvalues,
                    H=height,
                    W=width,
                    eps=self.radius,
                    max_iter=PROJ_MAX_ITER,
                    tol=PROJ_TOL,
                )
            delta = flat.to(x.dtype).reshape(x.shape)

        return torch.clamp(x + delta.detach(), 0.0, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=Dataset, choices=list(Dataset), required=True)
    parser.add_argument("--family", type=Family, choices=list(Family), default=Family.PRETRAINED)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epsilon", type=float, required=True, help="in units of 1/255")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--step-size", type=float, help="default: that of the config")
    parser.add_argument("--weights", choices=WEIGHT_CHOICES, default="mc_row_sums")
    parser.add_argument("--rho", type=float, default=1.0, help="frame_potential exponent")
    parser.add_argument(
        "--weights-seed",
        type=int,
        default=None,
        help="seed of the sampled weights (default: unseeded, as the original)",
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("results_transforms"))
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epsilon, args.steps, args.num_samples) <= 0 or (
        args.step_size is not None and args.step_size <= 0
    ):
        parser.error("--epsilon, --steps, --step-size and --num-samples must be positive")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    args = parse_args()
    config = load_config(args.config)[args.dataset]
    if args.batch_size is None:
        args.batch_size = config.batch_size
    if args.step_size is None:
        args.step_size = config.step_size
    torch.manual_seed(args.seed)

    ops = build_operators_transforms(
        config.image_size, config.a, config.b, args.weights, args.rho, args.weights_seed
    )
    ops = Operators(
        dual=ops.dual.to(args.device),
        eigenvalues=ops.eigenvalues.to(args.device),
        eigenvectors=ops.eigenvectors.to(args.device),
        eta=ops.eta,
    )
    epsilon = args.epsilon / 255
    log.info(
        "weights=%s  eta=%.4f  eps_dgf=%.4f  gamma=%g  K=%d",
        args.weights, ops.eta, ops.eta * epsilon, args.step_size, args.steps,
    )

    loader = load_data(args, config)
    models = load_models(args, config)

    matrix = {}
    for name, source in models.items():
        attack = TransformsDGFPGD(source, ops, epsilon, args.step_size, args.steps)
        fooled, total = dict.fromkeys(models, 0), 0
        for x, y in loader:
            x, y = x.to(args.device), y.to(args.device)
            x_adv = attack(x, y)
            for target_name, target in models.items():
                fooled[target_name] += int((predict(target, x_adv) != y).sum())
            total += y.numel()
        matrix[name] = {t: 100.0 * c / total for t, c in fooled.items()}
        log.info(
            "source %-20s white-box ASR %5.1f%%  mean ASR over all targets %5.1f%%",
            name, matrix[name][name], sum(matrix[name].values()) / len(models),
        )

    summary = {
        "dataset": args.dataset.value,
        "family": args.family.value,
        "operators": "transforms.py",
        "weights": args.weights,
        "rho": args.rho if args.weights == "frame_potential" else None,
        "models": list(models),
        "epsilon": epsilon,
        "eta": ops.eta,
        "eps_dgf": ops.eta * epsilon,
        "steps": args.steps,
        "step_size": args.step_size,
        "num_samples": len(loader.dataset),
        "seed": args.seed,
        "mean_white_box_asr": sum(matrix[m][m] for m in models) / len(models),
        "mean_transfer_asr": mean_transfer(matrix),
    }
    out_dir = args.output_dir / (
        f"{args.dataset}_{args.family}_eps{args.epsilon:g}_{args.weights}_g{args.step_size:g}"
    )
    save_results(matrix, summary, out_dir)
    log.info("mean transfer ASR: %.1f%%", summary["mean_transfer_asr"])
    log.info("results written to %s", out_dir)


if __name__ == "__main__":
    main()
