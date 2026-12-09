import pytest
import torch
from torch import nn

from dgfpgd.attack import (
    DGFPGD,
    build_operators,
    coherence_weights,
    frame_norm,
    gabor_frame,
    project,
)

SIZE, A, B = 32, 1, 16


@pytest.fixture(scope="module")
def operators():
    return build_operators(SIZE, A, B)


@pytest.fixture()
def model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * SIZE * SIZE, 10))


def test_frame_has_unit_norm_rows_and_expected_shape():
    psi = gabor_frame(SIZE, A, B)

    assert psi.shape == (SIZE * SIZE // (A * B), SIZE)
    assert torch.allclose(psi.norm(dim=1), torch.ones(psi.shape[0]), atol=1e-5)


def test_frame_is_overcomplete_and_spans_the_space():
    psi = gabor_frame(SIZE, A, B)

    assert psi.shape[0] > SIZE
    assert torch.linalg.matrix_rank(psi) == SIZE


@pytest.mark.parametrize("a, b", [(3, 16), (1, 5), (0, 16), (2, 16)])
def test_frame_rejects_invalid_lattice(a, b):
    with pytest.raises(ValueError):
        gabor_frame(SIZE, a, b)


def test_coherence_weights_are_positive_and_reproducible():
    psi = gabor_frame(SIZE, A, B)

    first = coherence_weights(psi, generator=torch.Generator().manual_seed(1))
    second = coherence_weights(psi, generator=torch.Generator().manual_seed(1))

    assert (first > 0).all()
    assert torch.equal(first, second)
    assert (coherence_weights(psi, exact=True) > 0).all()


def test_coherence_weights_reject_non_positive_tau():
    with pytest.raises(ValueError):
        coherence_weights(gabor_frame(SIZE, A, B), tau=0.0)


def test_operators_are_consistent(operators):
    assert operators.size == SIZE
    assert operators.eta > 0
    assert (operators.eigenvalues > 0).all()
    gram = operators.eigenvectors.mH @ operators.eigenvectors
    assert torch.allclose(gram, torch.eye(SIZE, dtype=gram.dtype), atol=1e-4)


def test_projection_leaves_feasible_points_unchanged(operators):
    delta = torch.randn(4, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    radius = 2.0 * frame_norm(delta, operators).max().item()

    projected = project(delta, operators, radius)

    assert torch.allclose(projected, delta, atol=1e-4)


def test_projection_maps_infeasible_points_to_the_boundary(operators):
    delta = torch.randn(4, SIZE, SIZE, generator=torch.Generator().manual_seed(0))
    radius = 0.1 * frame_norm(delta, operators).min().item()

    projected = project(delta, operators, radius)
    norms = frame_norm(projected, operators)

    assert (norms <= radius * (1 + 1e-4)).all()
    assert torch.allclose(norms, torch.full_like(norms, radius), rtol=1e-2)
    assert torch.allclose(project(projected, operators, radius), projected, atol=1e-5)


def test_attack_is_feasible_and_increases_the_loss(operators, model):
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, SIZE, SIZE, generator=generator)
    y = torch.randint(0, 10, (4,), generator=generator)
    attack = DGFPGD(model, operators, epsilon=8 / 255)

    delta = attack.perturb(x, y)
    x_adv = attack(x, y)

    norms = frame_norm(delta.reshape(-1, SIZE, SIZE), operators)
    assert (norms <= attack.radius * (1 + 1e-4)).all()
    assert x_adv.min() >= 0 and x_adv.max() <= 1
    loss = nn.CrossEntropyLoss()
    assert loss(model(x_adv), y) > loss(model(x), y)


def test_attack_does_not_modify_its_input(operators, model):
    x = torch.rand(2, 3, SIZE, SIZE)
    y = torch.zeros(2, dtype=torch.long)
    original = x.clone()

    DGFPGD(model, operators, epsilon=8 / 255, steps=2)(x, y)

    assert torch.equal(x, original)


def test_attack_rejects_wrong_image_size(operators, model):
    attack = DGFPGD(model, operators, epsilon=8 / 255)

    with pytest.raises(ValueError):
        attack(torch.rand(2, 3, SIZE + 1, SIZE + 1), torch.zeros(2, dtype=torch.long))


@pytest.mark.parametrize(
    "kwargs",
    [{"epsilon": 0.0}, {"epsilon": 0.1, "steps": 0}, {"epsilon": 0.1, "step_size": -1.0}],
)
def test_attack_rejects_invalid_hyperparameters(operators, model, kwargs):
    with pytest.raises(ValueError):
        DGFPGD(model, operators, **kwargs)
