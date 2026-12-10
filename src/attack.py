"""DGF-PGD: adversarial attacks constrained by a discrete Gabor frame.

Reference implementation of the attack introduced in

    V. Kouni, S. Perrakis, F. Bach, P. Frossard, Y. Chevaleyre.
    "Frame the adversary: a structure-aware attack methodology",
    NeurIPS 2026 - 40th Conference on Neural Information Processing Systems, 2026.
    https://hal.science/hal-05790109

The perturbation of every image channel is constrained to the ellipsoid

    C = { Delta in R^{n x n} : tr(Delta^T M Delta M) <= eps_dgf^2 },

whose metric ``M`` is built from an overcomplete discrete Gabor frame (DGF)
reweighted by its average coherence. The attack is projected gradient ascent
on ``C``; the projection has a closed form in the eigenbasis of ``M`` up to a
scalar multiplier, which is found by bisection.

Typical use::

    operators = build_operators(size=32, a=1, b=16)
    attack = DGFPGD(model, operators, epsilon=8 / 255)
    x_adv = attack(x, y)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch import Tensor, nn

__all__ = [
    "DGFPGD",
    "GaborOperators",
    "build_operators",
    "coherence_weights",
    "frame_norm",
    "gabor_frame",
    "project",
]

_JITTER = 1e-6  # relative diagonal loading before the eigendecomposition
_EIG_FLOOR = 1e-8  # floor on the eigenvalues inside the log-determinant
_DUAL_FLOOR = 1e-10  # keeps the gradient normalisation finite
_BRACKET_DOUBLINGS = 40  # at most 2^40 as upper bracket of the multiplier
_BISECTION_STEPS = 25
_BISECTION_TOL = 1e-5


def gabor_frame(size: int, a: int, b: int) -> Tensor:
    """Analysis operator of a 1D discrete Gabor frame with a Hann window.

    The frame elements are ``psi[k, p, j] = exp(-2i pi b p j / size) g(j - a k)``
    for the ``size / a`` spatial shifts ``k`` and the ``size / b`` modulations
    ``p``. Rows are normalised to unit l2-norm.

    Args:
        size: Signal length ``n`` (the image side).
        a: Spatial lattice step; must divide ``size``.
        b: Frequency lattice step; must divide ``size``, with ``a * b < size``.

    Returns:
        Complex tensor of shape ``(N, size)`` with ``N = size**2 / (a * b)``.
    """
    if a <= 0 or b <= 0 or size % a != 0 or size % b != 0:
        raise ValueError(
            f"size ({size}) must be divisible by both lattice steps a ({a}) and b ({b})"
        )
    if a * b >= size:
        raise ValueError(
            f"a * b must be smaller than size for an overcomplete frame, "
            f"got a * b = {a * b} and size = {size}"
        )

    shift, modulation, position = torch.meshgrid(
        torch.arange(size // a),
        torch.arange(size // b),
        torch.arange(size),
        indexing="ij",
    )
    shifted = (position - shift * a) % size
    window = 0.5 * (1 - torch.cos(2 * math.pi * shifted / (size - 1)))
    atoms = torch.exp(-2j * math.pi * modulation * b * position / size) * window

    psi = atoms.reshape(-1, size)
    return psi / torch.linalg.norm(psi, dim=1, keepdim=True)


def coherence_weights(
    psi: Tensor,
    tau: float = 1e-3,
    exact: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Coherence-based weight ``tau + c_i`` of every frame element.

    ``c_i = |sum_j <psi_i, psi_j>| / (N - 1)`` is the average coherence of the
    row-normalised frame element ``psi_i`` with the rest of the frame.

    Args:
        psi: Row-normalised analysis operator, shape ``(N, n)``.
        tau: Positive regulariser.
        exact: Sum over all ``N`` elements. The default instead sums over ``N``
            indices drawn uniformly with replacement, which is the estimator
            used for the experiments of the paper.
        generator: Random generator of the sampled estimator.

    Returns:
        Real tensor of shape ``(N,)``.
    """
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")

    num_elements = psi.shape[0]
    if exact:
        frame_sum = psi.sum(dim=0)
    else:
        sampled = torch.randint(0, num_elements, (num_elements,), generator=generator)
        frame_sum = psi[sampled.to(psi.device)].sum(dim=0)

    coherence = (psi * frame_sum.conj()).sum(dim=1).abs() / (num_elements - 1)
    return tau + coherence.to(torch.float32)


@dataclass(frozen=True)
class GaborOperators:
    """Everything the attack needs from the Gabor frame, for one image side.

    Attributes:
        metric: Matrix ``M`` of the perturbation set, complex ``(n, n)``.
        eigenvalues: Eigenvalues of the Hermitian part of ``M``, real ``(n,)``.
        eigenvectors: Matching eigenvectors as columns, complex ``(n, n)``.
        eta: Factor turning an l_inf radius into the radius of the ellipsoid
            of equal volume: ``eps_dgf = eta * eps``.
    """

    metric: Tensor
    eigenvalues: Tensor
    eigenvectors: Tensor
    eta: float

    @property
    def size(self) -> int:
        return self.metric.shape[0]

    def to(self, device: torch.device | str) -> "GaborOperators":
        return GaborOperators(
            metric=self.metric.to(device),
            eigenvalues=self.eigenvalues.to(device),
            eigenvectors=self.eigenvectors.to(device),
            eta=self.eta,
        )


def build_operators(
    size: int,
    a: int,
    b: int,
    tau: float = 1e-3,
    exact_coherence: bool = False,
    seed: int = 0,
) -> GaborOperators:
    """Build the metric of the perturbation set for ``size x size`` images.

    The metric is ``M = Psi^* W Psi``, with ``Psi`` the Gabor analysis operator
    and ``W = diag(tau + c_i)`` its coherence weights. Images are handled
    separably, so the ``n^2 x n^2`` metric ``M (x) M`` is never formed.

    Args:
        size: Image side ``n``.
        a: Spatial lattice step of the frame.
        b: Frequency lattice step of the frame.
        tau: Regulariser of the coherence weights.
        exact_coherence: See :func:`coherence_weights`.
        seed: Seed of the sampled coherence estimator.
    """
    psi = gabor_frame(size, a, b)
    weights = coherence_weights(
        psi,
        tau=tau,
        exact=exact_coherence,
        generator=torch.Generator().manual_seed(seed),
    )
    metric = psi.conj().T @ (weights.unsqueeze(-1) * psi)

    hermitian = 0.5 * (metric + metric.mH)
    hermitian = hermitian + _JITTER * hermitian.abs().mean() * torch.eye(
        size, dtype=hermitian.dtype
    )
    eigenvalues, eigenvectors = torch.linalg.eigh(hermitian)
    eigenvalues = eigenvalues.clamp_min(0.0).to(torch.float32)

    # Radius of the ellipsoid whose volume equals that of the l_inf ball.
    dim = size * size
    log_det = torch.log(eigenvalues.clamp_min(_EIG_FLOOR) ** 2).mean().item()
    eta = (
        math.sqrt(2 * dim / (math.e * math.pi))
        * math.sqrt(math.pi * dim) ** (1 / dim)
        * math.exp(log_det / (2 * dim))
    )

    return GaborOperators(
        metric=metric, eigenvalues=eigenvalues, eigenvectors=eigenvectors, eta=eta
    )


def _to_eigenbasis(delta: Tensor, eigenvectors: Tensor) -> Tensor:
    conj = eigenvectors.conj()
    return torch.einsum("ip,kij,jq->kpq", conj, delta.to(eigenvectors.dtype), conj)


def _from_eigenbasis(coefficients: Tensor, eigenvectors: Tensor) -> Tensor:
    return torch.einsum("ip,kpq,jq->kij", eigenvectors, coefficients, eigenvectors).real


def _multipliers(energy: Tensor, spectrum: Tensor, radius: float) -> Tensor:
    """Lagrange multiplier of the projection, one per signal (0 if feasible).

    Solves ``sum_pq s_pq e_pq / (1 + 2 lam s_pq)^2 = radius^2`` by bisection,
    with ``e`` the energy of the signal in the eigenbasis and ``s`` the
    separable spectrum of the metric.
    """
    radius_sq = radius * radius
    lam = torch.zeros(energy.shape[0], device=energy.device, dtype=torch.float32)

    outside = (energy * spectrum).sum(dim=(-2, -1)) > radius_sq
    if not outside.any():
        return lam
    energy = energy[outside]

    def constraint(candidate: Tensor) -> Tensor:
        shrink = (1.0 + 2.0 * candidate.view(-1, 1, 1) * spectrum).square()
        return (spectrum * energy / shrink).sum(dim=(-2, -1))

    low = torch.zeros_like(lam[outside])
    high = torch.ones_like(low)
    for _ in range(_BRACKET_DOUBLINGS):
        too_small = constraint(high) > radius_sq
        if not too_small.any():
            break
        high = torch.where(too_small, 2.0 * high, high)

    for _ in range(_BISECTION_STEPS):
        mid = 0.5 * (low + high)
        value = constraint(mid)
        feasible = value <= radius_sq
        high = torch.where(feasible, mid, high)
        low = torch.where(feasible, low, mid)
        if (value - radius_sq).abs().max().item() < _BISECTION_TOL:
            break

    lam[outside] = high
    return lam


def frame_norm(delta: Tensor, operators: GaborOperators) -> Tensor:
    """Norm ``sqrt(tr(Delta^T M Delta M))`` of a batch of ``(K, n, n)`` signals."""
    energy = _to_eigenbasis(delta, operators.eigenvectors).abs().square()
    spectrum = torch.outer(operators.eigenvalues, operators.eigenvalues)
    return (energy * spectrum).sum(dim=(-2, -1)).sqrt()


def project(delta: Tensor, operators: GaborOperators, radius: float) -> Tensor:
    """Project ``(K, n, n)`` signals onto the perturbation set of given radius.

    Feasible signals are returned unchanged. The others are mapped to
    ``(I + 2 lam M)^{-1} Delta (I + 2 lam M)^{-1}``, applied in the eigenbasis
    of ``M``, with ``lam > 0`` such that the result lies on the boundary.
    """
    coefficients = _to_eigenbasis(delta, operators.eigenvectors)
    spectrum = torch.outer(operators.eigenvalues, operators.eigenvalues)
    lam = _multipliers(coefficients.abs().square(), spectrum, radius)
    shrink = 1.0 + 2.0 * lam.view(-1, 1, 1) * spectrum
    return _from_eigenbasis(coefficients / shrink, operators.eigenvectors)


class DGFPGD:
    """Projected gradient ascent on the Gabor-frame perturbation set.

    Args:
        model: Classifier mapping images in ``[0, 1]`` to logits. It is put in
            evaluation mode when the attack runs.
        operators: Output of :func:`build_operators` for the image side.
        epsilon: Attack level in l_inf units (e.g. ``8 / 255``). The radius of
            the perturbation set is ``eps_dgf = operators.eta * epsilon``.
        step_size: Length of every ascent step, measured in the frame norm.
        steps: Number of iterations ``K``.
        loss_fn: Loss to maximise; cross-entropy by default.
        amp: Run the forward pass under automatic mixed precision on CUDA.
    """

    def __init__(
        self,
        model: nn.Module,
        operators: GaborOperators,
        epsilon: float,
        step_size: float = 0.1,
        steps: int = 20,
        loss_fn: Optional[Callable[[Tensor, Tensor], Tensor]] = None,
        amp: bool = True,
    ) -> None:
        if epsilon <= 0 or step_size <= 0 or steps <= 0:
            raise ValueError("epsilon, step_size and steps must all be positive")
        self.model = model
        self.operators = operators
        self.epsilon = epsilon
        self.step_size = step_size
        self.steps = steps
        self.loss_fn = loss_fn if loss_fn is not None else nn.CrossEntropyLoss()
        self.amp = amp

    @property
    def radius(self) -> float:
        """Radius ``eps_dgf`` of the perturbation set."""
        return self.operators.eta * self.epsilon

    def _gradient(self, x: Tensor, delta: Tensor, y: Tensor) -> Tensor:
        delta = delta.detach().requires_grad_(True)
        on_cuda = x.device.type == "cuda"
        dtype = torch.bfloat16 if on_cuda and torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast("cuda", dtype=dtype, enabled=on_cuda and self.amp):
            logits = self.model(x + delta)
        return torch.autograd.grad(self.loss_fn(logits, y), delta)[0]

    def perturb(self, x: Tensor, y: Tensor) -> Tensor:
        """Return the perturbation ``delta`` for a batch ``x`` of shape (B, C, n, n)."""
        size = self.operators.size
        if x.dim() != 4 or x.shape[-2:] != (size, size):
            raise ValueError(
                f"expected images of shape (B, C, {size}, {size}), got {tuple(x.shape)}"
            )

        self.model.eval()
        operators = self.operators.to(x.device)
        metric = operators.metric
        delta = torch.zeros_like(x)

        for _ in range(self.steps):
            grad = self._gradient(x, delta, y).reshape(-1, size, size)

            grad_c = grad.to(metric.dtype)
            dual_sq = (grad_c * (metric @ grad_c @ metric.T)).real.sum(dim=(-2, -1))
            direction = grad / torch.sqrt(dual_sq + _DUAL_FLOOR).view(-1, 1, 1)

            with torch.no_grad():
                candidate = delta.reshape(-1, size, size) + self.step_size * direction
                delta = project(candidate, operators, self.radius).reshape(x.shape)

        return delta.to(x.dtype).detach()

    def __call__(self, x: Tensor, y: Tensor) -> Tensor:
        """Return adversarial images, clipped to ``[0, 1]``."""
        return torch.clamp(x + self.perturb(x, y), 0.0, 1.0).detach()
