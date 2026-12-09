"""Experiment configuration read from YAML (default: ``configs/default.yaml``).

The dataset and the model family are enums because the code branches on them;
everything else (paths, models, weights, image size, Gabor lattice, attack and
run settings, normalisation) is data and lives in the YAML file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]  # src/config.py -> repository root
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
WINDOWS = ("Hann",)


class Dataset(str, Enum):
    CIFAR100 = "cifar100"
    IMAGENET = "imagenet"

    def __str__(self) -> str:
        return self.value


class Family(str, Enum):
    PRETRAINED = "pretrained"  # standard pretrained models
    ROBUSTBENCH = "robustbench"  # RobustBench Linf-robust models

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


@dataclass(frozen=True)
class AttackConfig:
    epsilon: float  # l_inf attack level, in units of 1/255
    step_size: float  # step size gamma, in the frame norm
    steps: int  # number of iterations K


@dataclass(frozen=True)
class RunConfig:
    num_samples: int
    batch_size: int
    num_workers: int
    seed: int


@dataclass(frozen=True)
class TransferFigure:
    """ASR heatmaps (one per model family) at one attack level."""

    name: str  # e.g. "fig3a"
    epsilon: float  # in units of 1/255
    paper_mean_transfer: Mapping[Family, float]  # Table 1 of the paper; empty if not reported


@dataclass(frozen=True)
class ExampleFigure:
    """Adversarial examples and their Gabor spectrograms, crafted on one model."""

    name: str  # e.g. "fig4_fig7a"
    family: Family
    model: str
    epsilon: float  # in units of 1/255


@dataclass(frozen=True)
class PaperConfig:
    num_images: int  # columns of the example figures
    transfer: tuple[TransferFigure, ...]
    examples: tuple[ExampleFigure, ...]


@dataclass(frozen=True)
class DatasetConfig:
    data_dir: Path
    image_size: int
    a: int  # spatial step of the Gabor lattice
    b: int  # frequency step of the Gabor lattice
    window: str
    normalization: Normalization
    attack: AttackConfig
    run: RunConfig
    paper: PaperConfig
    models: Mapping[Family, tuple[str, ...]]
    torchvision_weights: Mapping[str, str]


@dataclass(frozen=True)
class Config:
    models_dir: Path
    output_dir: Path
    datasets: Mapping[Dataset, DatasetConfig]


class ConfigError(ValueError):
    """The configuration file is missing a field or holds an invalid value."""


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    """Read and validate the experiment configuration."""
    try:
        with open(path) as handle:
            raw = yaml.safe_load(handle)
    except OSError as error:
        raise ConfigError(f"cannot read the configuration {path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"{path} is not valid YAML: {error}") from error

    where = str(path)
    paths = _field(raw, "paths", dict, where)
    datasets = _field(raw, "datasets", dict, where)
    unknown = set(datasets) - {d.value for d in Dataset}
    if unknown:
        raise ConfigError(f"{where}: unknown dataset(s) {sorted(unknown)}")
    parsed = {
        Dataset(name): _parse_dataset(entry, f"{where}: datasets.{name}")
        for name, entry in datasets.items()
    }
    imagenet = parsed.get(Dataset.IMAGENET)
    if imagenet is not None:
        missing = set(imagenet.models.get(Family.PRETRAINED, ())) - set(
            imagenet.torchvision_weights
        )
        if missing:
            raise ConfigError(
                f"{where}: datasets.imagenet.torchvision_weights has no entry for {sorted(missing)}"
            )
    return Config(
        models_dir=_path(paths, "models_dir", f"{where}: paths"),
        output_dir=_path(paths, "output_dir", f"{where}: paths"),
        datasets=MappingProxyType(parsed),
    )


def _parse_dataset(raw: Any, where: str) -> DatasetConfig:
    lattice = _field(raw, "gabor_lattice", dict, where)
    norm = _field(raw, "normalization", dict, where)
    families = _field(raw, "models", dict, where)
    unknown = set(families) - {f.value for f in Family}
    if unknown:
        raise ConfigError(f"{where}.models: unknown family(ies) {sorted(unknown)}")
    weights = raw.get("torchvision_weights") or {}
    if not isinstance(weights, dict):
        raise ConfigError(f"{where}.torchvision_weights must be a mapping")
    window = _field(lattice, "window", str, f"{where}.gabor_lattice")
    if window not in WINDOWS:
        raise ConfigError(f"{where}.gabor_lattice.window must be one of {WINDOWS}, got {window!r}")

    normalization = Normalization(
        mean=_triple(norm, "mean", f"{where}.normalization"),
        std=_triple(norm, "std", f"{where}.normalization"),
    )
    if min(normalization.std) <= 0:
        raise ConfigError(f"{where}.normalization.std must be positive")

    models = {
        Family(family): tuple(_names(names, f"{where}.models.{family}"))
        for family, names in families.items()
    }
    return DatasetConfig(
        data_dir=_path(raw, "data_dir", where),
        image_size=_positive_int(raw, "image_size", where),
        a=_positive_int(lattice, "a", f"{where}.gabor_lattice"),
        b=_positive_int(lattice, "b", f"{where}.gabor_lattice"),
        window=window,
        normalization=normalization,
        attack=_parse_attack(_field(raw, "attack", dict, where), f"{where}.attack"),
        run=_parse_run(_field(raw, "run", dict, where), f"{where}.run"),
        paper=_parse_paper(_field(raw, "paper", dict, where), f"{where}.paper", models),
        models=MappingProxyType(models),
        torchvision_weights=MappingProxyType(dict(weights)),
    )


def _parse_attack(raw: dict, where: str) -> AttackConfig:
    return AttackConfig(
        epsilon=_positive_float(raw, "epsilon", where),
        step_size=_positive_float(raw, "step_size", where),
        steps=_positive_int(raw, "steps", where),
    )


def _parse_run(raw: dict, where: str) -> RunConfig:
    num_workers = _field(raw, "num_workers", int, where)
    if num_workers < 0:
        raise ConfigError(f"{where}.num_workers must be non-negative, got {num_workers}")
    return RunConfig(
        num_samples=_positive_int(raw, "num_samples", where),
        batch_size=_positive_int(raw, "batch_size", where),
        num_workers=num_workers,
        seed=_field(raw, "seed", int, where),
    )


def _parse_paper(raw: dict, where: str, models: dict[Family, tuple[str, ...]]) -> PaperConfig:
    transfer = _field(raw, "transfer", list, where)
    examples = _field(raw, "examples", list, where)
    return PaperConfig(
        num_images=_positive_int(raw, "num_images", where),
        transfer=tuple(
            _parse_transfer(entry, f"{where}.transfer[{i}]") for i, entry in enumerate(transfer)
        ),
        examples=tuple(
            _parse_example(entry, f"{where}.examples[{i}]", models)
            for i, entry in enumerate(examples)
        ),
    )


def _parse_transfer(raw: Any, where: str) -> TransferFigure:
    reported = raw.get("paper_mean_transfer", {}) if isinstance(raw, dict) else {}
    if not isinstance(reported, dict) or set(reported) - {f.value for f in Family}:
        raise ConfigError(f"{where}.paper_mean_transfer must map model families to an ASR")
    return TransferFigure(
        name=_field(raw, "name", str, where),
        epsilon=_positive_float(raw, "epsilon", where),
        paper_mean_transfer=MappingProxyType(
            {Family(f): _positive_float(reported, f, f"{where}.paper_mean_transfer") for f in reported}
        ),
    )


def _parse_example(raw: Any, where: str, models: dict[Family, tuple[str, ...]]) -> ExampleFigure:
    family_name = _field(raw, "family", str, where)
    if family_name not in {f.value for f in Family}:
        raise ConfigError(f"{where}.family: unknown family {family_name!r}")
    family = Family(family_name)
    model = _field(raw, "model", str, where)
    if model not in models.get(family, ()):
        raise ConfigError(f"{where}.model {model!r} is not one of the {family} models")
    return ExampleFigure(
        name=_field(raw, "name", str, where),
        family=family,
        model=model,
        epsilon=_positive_float(raw, "epsilon", where),
    )


def _field(raw: Any, key: str, kind: type, where: str) -> Any:
    if not isinstance(raw, dict) or key not in raw:
        raise ConfigError(f"{where}: missing field {key!r}")
    if not isinstance(raw[key], kind) or (kind is int and isinstance(raw[key], bool)):
        raise ConfigError(f"{where}.{key} must be a {kind.__name__}")
    return raw[key]


def _positive_int(raw: Any, key: str, where: str) -> int:
    value = _field(raw, key, int, where)
    if value <= 0:
        raise ConfigError(f"{where}.{key} must be positive, got {value}")
    return value


def _positive_float(raw: Any, key: str, where: str) -> float:
    if not isinstance(raw, dict) or key not in raw:
        raise ConfigError(f"{where}: missing field {key!r}")
    value = raw[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ConfigError(f"{where}.{key} must be a number")
    if value <= 0:
        raise ConfigError(f"{where}.{key} must be positive, got {value}")
    return float(value)


def _path(raw: Any, key: str, where: str) -> Path:
    """A path field; ``~`` is expanded and relative paths are taken from the repo root."""
    path = Path(_field(raw, key, str, where)).expanduser()
    return path if path.is_absolute() else ROOT / path


def _triple(raw: Any, key: str, where: str) -> tuple[float, float, float]:
    value = _field(raw, key, list, where)
    if len(value) != 3 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
    ):
        raise ConfigError(f"{where}.{key} must be a list of 3 numbers")
    return tuple(float(v) for v in value)


def _names(raw: Any, where: str) -> list[str]:
    if not isinstance(raw, list) or not all(isinstance(n, str) for n in raw):
        raise ConfigError(f"{where} must be a list of model names")
    if len(set(raw)) != len(raw):
        raise ConfigError(f"{where} lists a model twice")
    return raw
