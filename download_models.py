"""Download the weights of every model evaluated in the paper.

Weights are fetched from their original sources (torchvision,
pytorch-cifar-models, RobustBench) into ``--models-dir``, the cache that
``evaluate.py`` reads, so later runs work offline. They are not redistributed:
each model stays under the license of its authors.

Examples::

    python download_models.py                          # all 32 models
    python download_models.py --dataset cifar100       # CIFAR-100 only
    python download_models.py --family pretrained      # no RobustBench needed
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evaluate import MODELS, SETTINGS, load_model, use_models_dir

log = logging.getLogger("download_models")

FAMILIES = ("pretrained", "robustbench")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset", choices=sorted(SETTINGS), nargs="+", default=sorted(SETTINGS)
    )
    parser.add_argument("--family", choices=FAMILIES, nargs="+", default=list(FAMILIES))
    parser.add_argument(
        "--models-dir", type=Path, default=Path("models"), help="cache of the weights"
    )
    return parser.parse_args(argv)


def download(datasets: list[str], families: list[str], models_dir: Path) -> list[str]:
    """Fetch every model of the given settings; return the names that failed."""
    use_models_dir(models_dir)
    failed = []
    for dataset in datasets:
        for family in families:
            settings = argparse.Namespace(dataset=dataset, family=family, models_dir=models_dir)
            for name in MODELS[(dataset, family)]:
                log.info("%s / %s / %s", dataset, family, name)
                try:
                    load_model(name, settings)
                except Exception as error:  # report every failure, keep downloading
                    log.error("could not download %s: %s", name, error)
                    failed.append(f"{dataset}/{family}/{name}")
    return failed


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parse_args(argv)
    failed = download(args.dataset, args.family, args.models_dir)
    if failed:
        log.error("%d model(s) failed: %s", len(failed), ", ".join(failed))
        return 1
    log.info("all models are in %s", args.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
