"""Download the weights of every model listed in the config.

Weights are fetched from their original sources (torchvision,
pytorch-cifar-models, RobustBench) into the ``models_dir`` of the config, the
cache that the evaluation reads, so later runs work offline. They are not
redistributed: each model stays under the license of its authors.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

from dgfpgd.config import Dataset, DatasetConfig, Family
from dgfpgd.models import load_model, use_models_dir

log = logging.getLogger(__name__)


def download(
    configs: Mapping[Dataset, DatasetConfig],
    datasets: Sequence[Dataset],
    families: Sequence[Family],
    models_dir: Path,
) -> tuple[int, list[str]]:
    """Fetch every model of the given settings; return how many were tried and those that failed."""
    use_models_dir(models_dir)
    attempted, failed = 0, []
    for dataset in datasets:
        if dataset not in configs:
            log.warning("no settings for %s in the config: skipped", dataset)
            continue
        config = configs[dataset]
        for family in families:
            for name in config.models.get(family, ()):
                log.info("%s / %s / %s", dataset, family, name)
                attempted += 1
                try:
                    load_model(name, dataset, family, config, models_dir)
                except Exception as error:  # report every failure, keep downloading
                    log.error("could not download %s: %s", name, error)
                    failed.append(f"{dataset}/{family}/{name}")
    return attempted, failed
