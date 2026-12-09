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
redistributed here. CIFAR-100 is downloaded automatically; for ImageNet, set `data_dir` under
`imagenet` in [`configs/default.yaml`](configs/default.yaml) to the folder holding
`val/<wnid>/*.JPEG`.

## Reproducing the paper

One command per dataset:

```bash
python main.py reproduce --dataset cifar100
python main.py reproduce --dataset imagenet
```

| Figure | ImageNet | CIFAR-100 |
|---|---|---|
| Fig. 3 (Table 1): ASR heatmaps | ε = 4/255 | ε = 8/255 |
| Fig. 5 / 6: ASR heatmaps at twice ε | ε = 8/255 | ε = 16/255 |
| Fig. 4 + 7: examples and spectrograms, pretrained | RegNet, ε = 8/255 | ResNet-44, ε = 16/255 |
| Fig. 1 / 2: examples and spectrograms, RobustBench | MeanSparse ConvNeXt-L, ε = 8/255 | Chen2024 WRN-34-10, ε = 16/255 |

Each setting gets a folder such as `results/imagenet_pretrained_eps4_g1_n1000/` with its ASR
matrix (`asr.csv`, `asr.png`, `summary.json`) and 10 adversarial examples with their Gabor
spectrograms (`figure_<model>.png`). `results/<dataset>_table1.csv` sets the mean transfer ASR
next to Table 1 of the paper. Finished settings are skipped, so an interrupted run resumes
(`--force` redoes them). Only the proposed attack is run: the AutoAttack and F-PGD baselines are
not part of this repository.

All settings live in [`configs/default.yaml`](configs/default.yaml):

| Setting | CIFAR-100 | ImageNet |
|---|---|---|
| Image size | 32 × 32 | 224 × 224 |
| Gabor lattice $`(a, b)`$, window | (1, 16), Hann | (1, 112), Hann |
| Iterations $`K`$, step size $`\gamma`$ | 20, 0.1 | 20, 1.0 |
| Samples, batch size | 1000, 32 | 1000, 48 |

Mean transfer ASR (%) reported in Table 1 of the paper (ε = 4/255 on ImageNet, 8/255 on CIFAR-100):

| Attack | ImageNet, pretrained | ImageNet, RobustBench | CIFAR-100, pretrained | CIFAR-100, RobustBench |
|---|:---:|:---:|:---:|:---:|
| **DGF-PGD** | **74.5** | **63.4** | **96.5** | **85.1** |
| AutoAttack | 33.6 | 30.9 | 90.1 | 44.4 |
| F-PGD | 32.8 | 32.1 | 74.2 | 46.0 |

`main.py` also has `evaluate` (one ASR matrix), `figure` (one example grid) and `download`
(all weights, for offline runs) subcommands; see `python main.py <command> --help`.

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
