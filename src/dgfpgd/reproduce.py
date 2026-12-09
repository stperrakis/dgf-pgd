"""Reproduce the figures of the paper for one dataset, as listed in the config.

Every setting (dataset, model family, attack level) gets one folder, named
like the folders of ``evaluate`` (``imagenet_pretrained_eps4_g1_n1000``), that
holds its ASR heatmap (Fig. 3, 5 and 6; the column of the proposed attack) and
its adversarial examples with their Gabor spectrograms (Fig. 1, 2, 4 and 7,
crafted on the model of the matching ``paper.examples`` entry).
``<dataset>_table1.csv`` gathers the mean transfer ASR next to the value of
Table 1 of the paper.

A figure whose results are already on disk is skipped, so an interrupted run
resumes where it stopped (``force=True`` makes everything again).
"""

from __future__ import annotations

import csv
import dataclasses
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from dgfpgd.config import Dataset, DatasetConfig, Family
from dgfpgd.evaluate import default_figure_model, evaluate, run_dir
from dgfpgd.figure import figure_stem, make_figure

log = logging.getLogger(__name__)

TABLE_FIELDS = (
    "figure",
    "folder",
    "family",
    "epsilon",
    "mean_transfer_asr",
    "paper_mean_transfer_asr",
    "mean_white_box_asr",
)


def with_epsilon(config: DatasetConfig, epsilon: float) -> DatasetConfig:
    return dataclasses.replace(config, attack=dataclasses.replace(config.attack, epsilon=epsilon))


def reproduce(
    dataset: Dataset,
    config: DatasetConfig,
    models_dir: Path,
    output_dir: Path,
    device: str,
    families: Sequence[Family],
    figures: Sequence[str] | None = None,
    force: bool = False,
) -> list[Path]:
    """Make the selected figures (all by default) and return the folders written."""
    paper = config.paper
    wanted = set(figures) if figures else None
    known = {f.name for f in paper.transfer} | {f.name for f in paper.examples}
    if wanted and wanted - known:
        raise ValueError(f"unknown figure(s) {sorted(wanted - known)}; known: {sorted(known)}")

    def figure_model(family: Family, epsilon: float) -> str:
        for example in paper.examples:
            if example.family is family and example.epsilon == epsilon:
                return example.model
        return default_figure_model(config, family)

    rows, folders = [], []
    for figure in paper.transfer:
        if wanted and figure.name not in wanted:
            continue
        for family in families:
            if not config.models.get(family):
                log.warning("%s: no %s models in the config, skipped", figure.name, family)
                continue
            settings = with_epsilon(config, figure.epsilon)
            out_dir = run_dir(output_dir, dataset, family, settings)
            model = figure_model(family, figure.epsilon)
            if force or not (out_dir / "summary.json").exists():
                log.info("%s / %s: epsilon %g/255 -> %s", figure.name, family, figure.epsilon, out_dir)
                evaluate(
                    dataset=dataset, family=family, config=settings, models_dir=models_dir,
                    output_dir=output_dir, device=device, figure_model=model,
                )
            elif not figure_stem(out_dir, model).with_suffix(".json").exists():
                _make_examples(dataset, family, settings, models_dir, output_dir, device, model)
            else:
                log.info("%s / %s: already done, skipped (%s)", figure.name, family, out_dir)
            summary = json.loads((out_dir / "summary.json").read_text())
            folders.append(out_dir)
            rows.append(
                {
                    "figure": figure.name,
                    "folder": out_dir.name,
                    "family": family.value,
                    "epsilon": f"{figure.epsilon:g}/255",
                    "mean_transfer_asr": _percent(summary.get("mean_transfer_asr")),
                    "paper_mean_transfer_asr": _percent(figure.paper_mean_transfer.get(family)),
                    "mean_white_box_asr": _percent(summary.get("mean_white_box_asr")),
                }
            )

    # Example figures at an attack level without a heatmap get a folder of their own.
    for example in paper.examples:
        if (wanted and example.name not in wanted) or example.family not in families:
            continue
        settings = with_epsilon(config, example.epsilon)
        out_dir = run_dir(output_dir, dataset, example.family, settings)
        if out_dir in folders:
            continue
        if force or not figure_stem(out_dir, example.model).with_suffix(".json").exists():
            _make_examples(
                dataset, example.family, settings, models_dir, output_dir, device, example.model
            )
        else:
            log.info("%s: already done, skipped (%s)", example.name, out_dir)
        folders.append(out_dir)

    if rows:
        write_table(rows, output_dir / f"{dataset}_table1.csv")
        for row in rows:
            log.info(
                "%-26s mean transfer ASR %6s%%  (paper: %s)",
                row["folder"], row["mean_transfer_asr"],
                f"{row['paper_mean_transfer_asr']}%" if row["paper_mean_transfer_asr"] else "-",
            )
    log.info("results in %s", ", ".join(str(f) for f in folders))
    return folders


def _make_examples(
    dataset: Dataset, family: Family, config: DatasetConfig, models_dir: Path,
    output_dir: Path, device: str, model: str,
) -> None:
    log.info("%s / %s: examples on %s, epsilon %g/255", dataset, family, model, config.attack.epsilon)
    make_figure(
        dataset=dataset, family=family, config=config, models_dir=models_dir,
        output_dir=output_dir, device=device, model_name=model,
        num_images=config.paper.num_images,
    )


def write_table(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TABLE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _percent(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"
