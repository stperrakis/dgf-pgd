# Frame the adversary: a structure-aware attack methodology

[![arXiv](https://img.shields.io/badge/arXiv-2609.31128-b31b1b.svg)](https://arxiv.org/abs/2609.31128)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **DGF-PGD**, the adversarial attack introduced in

> **Frame the adversary: a structure-aware attack methodology**<br>
> Vicky Kouni, Stelios Perrakis, Francis Bach, Pascal Frossard, Yann Chevaleyre<br>
> [arXiv:2609.31128](https://arxiv.org/abs/2609.31128)

<p align="center">
  <img src="assets/teaser.png" width="90%" alt="Adversarial examples and perturbations of DGF-PGD, AutoAttack and F-PGD on ImageNet">
</p>

## Overview

Frequency-based attacks usually plug a fixed orthogonal transform (Fourier, DCT, wavelets) and a
hand-designed frequency mask into PGD. DGF-PGD is instead derived as the solution of an
optimization problem whose constraint set carries the structure of an overcomplete
spatial-frequency transform, the **discrete Gabor frame (DGF)**:

$$
\max_{\delta}\ \mathcal{L}(x + \delta, y)
\quad \text{such that} \quad
\delta \in \mathcal{C}_{M} = \lbrace \delta : \delta^{\top} M \delta \le \varepsilon_{\mathrm{DGF}}^{2} \rbrace .
$$

The metric $M$ of the perturbation set is built from the Gabor analysis operator, reweighted by
the average coherence of the frame. The problem is solved by projected gradient ascent on
$\mathcal{C}_{M}$: the projection is available in closed form,
$\Pi_{\mathcal{C}_{M}}(\delta) = (I + 2\lambda M)^{-1}\delta$, with a scalar $\lambda \ge 0$ found by
bisection. The formulas above are written for vectorised signals; images are processed
channel-wise with a separable 2D frame, where the constraint reads
$\mathrm{tr}(\Delta^{\top} M \Delta M) \le \varepsilon_{\mathrm{DGF}}^{2}$ and every operation involves
only $n \times n$ matrices for $n \times n$ images.

The attack level is set through an $\ell_\infty$ radius $\varepsilon$, mapped to the radius
$\varepsilon_{\mathrm{DGF}} = \eta\,\varepsilon$ of the ellipsoid of equal volume.

## Installation

```bash
git clone <repository-url> && cd dgf-pgd
pip install -r requirements.txt
```

Python ≥ 3.9 and PyTorch ≥ 2.1 are required. Evaluating adversarially robust models additionally
needs [RobustBench](https://github.com/RobustBench/robustbench):

```bash
pip install git+https://github.com/RobustBench/robustbench.git
```

### Model weights

To fetch every model used in the paper in one go (32 models), run:

```bash
python download_models.py                                  # everything
python download_models.py --dataset cifar100 --family pretrained   # a subset
```

The weights are downloaded from their original sources (torchvision,
[pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models),
[RobustBench](https://github.com/RobustBench/robustbench)) into `models/`, which `evaluate.py`
reads, so experiments then run offline. They are not redistributed with this repository: each
model is subject to the license of its authors. `evaluate.py` also downloads any missing model
on first use.

## Usage

The method is self-contained in [`dgf_pgd.py`](dgf_pgd.py) and works with any classifier that
takes images in `[0, 1]`:

```python
from dgf_pgd import DGFPGD, build_operators

operators = build_operators(size=32, a=1, b=16)  # 224, a=1, b=112 for ImageNet
attack = DGFPGD(model, operators, epsilon=8 / 255, steps=20)

x_adv = attack(x, y)  # x: (B, C, 32, 32) in [0, 1]
```

`build_operators` is called once per image size; `a` and `b` are the spatial and frequency
steps of the Gabor lattice.

## Experiments

[`evaluate.py`](evaluate.py) measures the attack success rate (ASR) of every source–target pair
of a model family: the diagonal of the resulting matrix is the white-box ASR, the rest the
transfer ASR.

```bash
# CIFAR-100 (downloaded automatically)
python evaluate.py --dataset cifar100 --family pretrained  --epsilon 8
python evaluate.py --dataset cifar100 --family robustbench --epsilon 8

# ImageNet (--data-dir must contain val/<wnid>/*.JPEG)
python evaluate.py --dataset imagenet --family pretrained  --epsilon 4 --data-dir /path/to/imagenet
python evaluate.py --dataset imagenet --family robustbench --epsilon 4 --data-dir /path/to/imagenet
```

`--epsilon` is given in units of 1/255. Model weights are fetched on first use from
torchvision, [pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models) and
[RobustBench](https://github.com/RobustBench/robustbench). Each run writes `asr.csv`,
`asr.png` and `summary.json` to `results/<dataset>_<family>_eps<epsilon>/`. Run
`python evaluate.py --help` for all options (models, number of samples, steps, seed, ...).

| Setting | CIFAR-100 | ImageNet |
|---|---|---|
| Image size | 32 × 32 | 224 × 224 |
| Gabor lattice $(a, b)$, window | (1, 16), Hann | (1, 112), Hann |
| Iterations $K$, step size $\gamma$ | 20, 0.1 | 20, 0.1 |
| Batch size | 32 | 8 |

### Results reported in the paper

Average transfer ASR (%) over all source–target pairs of distinct models, with
$\varepsilon = 4/255$ on ImageNet and $\varepsilon = 8/255$ on CIFAR-100 (Table 1 of the paper):

| Attack | ImageNet, pretrained | ImageNet, RobustBench | CIFAR-100, pretrained | CIFAR-100, RobustBench |
|---|:---:|:---:|:---:|:---:|
| **DGF-PGD** (spatial-frequency) | **74.5** | **63.4** | **96.5** | **85.1** |
| AutoAttack (spatial) | 33.6 | 30.9 | 90.1 | 44.4 |
| F-PGD (frequency) | 32.8 | 32.1 | 74.2 | 46.0 |

## Tests

```bash
python -m pytest
```

## Citation

```bibtex
@article{kouni2026frame,
  title   = {Frame the adversary: a structure-aware attack methodology},
  author  = {Kouni, Vicky and Perrakis, Stelios and Bach, Francis and Frossard, Pascal and Chevaleyre, Yann},
  journal = {arXiv preprint arXiv:2609.31128},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE). This code is intended for research on the robustness
of machine-learning models and its evaluation.
