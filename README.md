# Frame the adversary: a structure-aware attack methodology

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://hal.science/hal-05790109)
[![HAL](https://img.shields.io/badge/HAL-hal--05790109-b03532.svg)](https://hal.science/hal-05790109)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **DGF-PGD**, the adversarial attack introduced in

> **Frame the adversary: a structure-aware attack methodology**<br>
> Vicky Kouni, Stelios Perrakis, Francis Bach, Pascal Frossard, Yann Chevaleyre<br>
> NeurIPS 2026 - 40th Conference on Neural Information Processing Systems<br>
> [HAL:hal-05790109](https://hal.science/hal-05790109)

<p align="center">
  <img src="assets/teaser.png" width="90%" alt="Adversarial examples and perturbations of DGF-PGD, AutoAttack and F-PGD on ImageNet">
</p>

## Overview

Frequency-based attacks usually plug a fixed orthogonal transform (Fourier, DCT, wavelets) and a
hand-designed frequency mask into PGD. DGF-PGD is instead derived as the solution of an
optimization problem whose constraint set carries the structure of an overcomplete
spatial-frequency transform, the **discrete Gabor frame (DGF)**:

```math
\max_{\delta}\ \mathcal{L}(x + \delta, y)
\quad \text{such that} \quad
\delta \in \mathcal{C}_{M} = \lbrace \delta : \delta^{\top} M \delta \le \varepsilon_{\mathrm{DGF}}^{2} \rbrace .
```

The metric $`M`$ of the perturbation set is built from the Gabor analysis operator, reweighted by
the average coherence of the frame. The problem is solved by projected gradient ascent on
$`\mathcal{C}_{M}`$: the projection is available in closed form,
$`\Pi_{\mathcal{C}_{M}}(\delta) = (I + 2\lambda M)^{-1}\delta`$, with a scalar $`\lambda \ge 0`$ found by
bisection. The formulas above are written for vectorised signals; images are processed
channel-wise with a separable 2D frame, where the constraint reads
$`\mathrm{tr}(\Delta^{\top} M \Delta M) \le \varepsilon_{\mathrm{DGF}}^{2}`$ and every operation involves
only $`n \times n`$ matrices for $`n \times n`$ images.

The attack level is set through an $`\ell_\infty`$ radius $`\varepsilon`$, mapped to the radius
$`\varepsilon_{\mathrm{DGF}} = \eta\,\varepsilon`$ of the ellipsoid of equal volume.

## Installation

```bash
git clone <repository-url> && cd dgf-pgd
pip install -r requirements.txt
pip install git+https://github.com/RobustBench/robustbench.git   # for the robust models
```

Python ≥ 3.10 and PyTorch ≥ 2.1 are required. Model weights are fetched from their original
sources (torchvision, [pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models),
[RobustBench](https://github.com/RobustBench/robustbench)) on first use and are not
redistributed here. All paths in [`configs/default.yaml`](configs/default.yaml) are relative to
the repository root:

```
data/cifar100/     CIFAR-100, downloaded automatically
data/imagenet/     ImageNet validation set: val/<wnid>/*.JPEG (not downloaded; a symlink works)
models/            model weights, downloaded on first use
results/           one folder per run
```

To use files kept elsewhere, link them (`ln -s /path/to/imagenet data/imagenet`) or pass
`--data-dir` / `--models-dir`.

## Running the experiments

One command per dataset:

```bash
python main.py reproduce --dataset cifar100
python main.py reproduce --dataset imagenet
```

## Using the attack

The method is self-contained in [`src/dgfpgd/attack.py`](src/dgfpgd/attack.py) and works with any
classifier that takes images in `[0, 1]`:

```python
from dgfpgd import DGFPGD, build_operators   # with src/ on the path, or `pip install -e .`

operators = build_operators(size=224, a=1, b=112)  # size=32, a=1, b=16 for CIFAR-100
attack = DGFPGD(model, operators, epsilon=4 / 255, step_size=1.0, steps=20)
x_adv = attack(x, y)  # x: (B, C, 224, 224) in [0, 1]
```

## Layout

```
main.py                 command-line entry point
configs/default.yaml    every setting: paths, models, Gabor lattice, attack, run
src/dgfpgd/
    attack.py           the method: Gabor frame, metric, projection, DGFPGD
    config.py           reading and validating the config
    data.py, models.py  evaluation images and classifiers
    evaluate.py         white-box and transfer ASR matrix
    figure.py           adversarial examples and Gabor spectrograms
    reproduce.py        every figure of the paper for one dataset
    download.py         fetching the model weights
tests/                  python -m pytest
```

## Citation

```bibtex
@inproceedings{kouni:hal-05790109,
  TITLE = {{Frame the adversary: a structure-aware attack methodology}},
  AUTHOR = {Kouni, Vicky and Perrakis, Stelios and Bach, Francis and Frossard, Pascal and Chevaleyre, Yann},
  BOOKTITLE = {{NeurIPS 2026  - 40th Conference on Neural Information Processing System}},
  YEAR = {2026},
}
```

## License

Released under the [MIT License](LICENSE). This code is intended for research on the robustness
of machine-learning models and its evaluation.
