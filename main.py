"""DGF-PGD experiments: reproduce the paper's figures, evaluate the attack, or download weights.

Every setting comes from the config (default: ``configs/default.yaml``); the
options below override it for one run.

Reproduce every figure of the paper, one command per dataset::

    python main.py reproduce --dataset cifar100
    python main.py reproduce --dataset imagenet

Missing weights are downloaded on the way.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch  # noqa: E402

from dgfpgd.config import (  # noqa: E402
    DEFAULT_CONFIG,
    Config,
    ConfigError,
    Dataset,
    DatasetConfig,
    Family,
    load_config,
)

log = logging.getLogger("main")

# Command-line option -> field of the config section it overrides.
ATTACK_OPTIONS = {"epsilon": "epsilon", "step_size": "step_size", "steps": "steps"}
RUN_OPTIONS = {
    "num_samples": "num_samples",
    "batch_size": "batch_size",
    "num_workers": "num_workers",
    "seed": "seed",
}


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be non-negative, got {value}")
    return value


def positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    # Accepted both before and after the command; SUPPRESS keeps one from clobbering the other.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config", type=Path, default=argparse.SUPPRESS, help=f"YAML settings ({DEFAULT_CONFIG})"
    )
    common.add_argument(
        "--models-dir", type=Path, default=argparse.SUPPRESS, help="cache of the weights"
    )
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 2)[2],
        parents=[common],
    )
    commands = parser.add_subparsers(dest="command", required=True)

    # Options shared by evaluate and figure.
    experiment = argparse.ArgumentParser(add_help=False, parents=[common])
    experiment.add_argument("--dataset", type=Dataset, choices=list(Dataset), required=True)
    experiment.add_argument(
        "--family", type=Family, choices=list(Family), default=Family.PRETRAINED
    )
    experiment.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    experiment.add_argument("--data-dir", type=Path)
    experiment.add_argument("--output-dir", type=Path)
    attack = experiment.add_argument_group("attack (default: the config)")
    attack.add_argument("--epsilon", type=positive_float, help="l_inf level, in units of 1/255")
    attack.add_argument("--step-size", type=positive_float, help="step size gamma")
    attack.add_argument("--steps", type=positive_int, help="iterations K")
    settings = experiment.add_argument_group("run (default: the config)")
    settings.add_argument("--num-samples", type=positive_int)
    settings.add_argument("--batch-size", type=positive_int)
    settings.add_argument("--num-workers", type=non_negative_int)
    settings.add_argument("--seed", type=int)

    run = commands.add_parser(
        "evaluate", parents=[experiment], help="white-box and transfer ASR of DGF-PGD"
    )
    run.add_argument("--models", nargs="+", help="subset of the models of the config")
    run.add_argument("--figure-model", help="source model of the example figure (default: config)")
    run.add_argument(
        "--no-figure", action="store_true", help="skip the figure of adversarial examples"
    )

    draw = commands.add_parser(
        "figure",
        parents=[experiment],
        help="adversarial examples and their Gabor spectrograms in one grid",
    )
    draw.add_argument("--model", help="source model of the attack (default: the config)")
    draw.add_argument("--num-images", type=positive_int, help="columns (default: the config)")

    paper = commands.add_parser(
        "reproduce",
        parents=[common],
        help="the paper's figures for one dataset (heatmaps, examples, Table 1)",
    )
    paper.add_argument("--dataset", type=Dataset, choices=list(Dataset), required=True)
    paper.add_argument(
        "--family", type=Family, choices=list(Family), nargs="+", default=list(Family)
    )
    paper.add_argument("--figures", nargs="+", help="names from the config (default: all)")
    paper.add_argument("--force", action="store_true", help="redo figures already on disk")
    paper.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    paper.add_argument("--data-dir", type=Path)
    paper.add_argument("--output-dir", type=Path)
    quick = paper.add_argument_group("run (default: the config)")
    quick.add_argument("--num-samples", type=positive_int)
    quick.add_argument("--batch-size", type=positive_int)
    quick.add_argument("--num-workers", type=non_negative_int)

    fetch = commands.add_parser(
        "download", parents=[common], help="fetch the weights of the models of the config"
    )
    fetch.add_argument(
        "--dataset", type=Dataset, choices=list(Dataset), nargs="+", default=list(Dataset)
    )
    fetch.add_argument(
        "--family", type=Family, choices=list(Family), nargs="+", default=list(Family)
    )
    return parser


def _overrides(args: argparse.Namespace, options: dict[str, str]) -> dict:
    return {
        field: getattr(args, option)
        for option, field in options.items()
        if getattr(args, option, None) is not None
    }


def apply_overrides(config: DatasetConfig, args: argparse.Namespace) -> DatasetConfig:
    """A copy of ``config`` with the options given on the command line."""
    changes = {
        "attack": dataclasses.replace(config.attack, **_overrides(args, ATTACK_OPTIONS)),
        "run": dataclasses.replace(config.run, **_overrides(args, RUN_OPTIONS)),
    }
    if getattr(args, "data_dir", None) is not None:
        changes["data_dir"] = args.data_dir
    return dataclasses.replace(config, **changes)


def run_evaluate(config: Config, args: argparse.Namespace) -> int:
    from dgfpgd.evaluate import evaluate

    if args.dataset not in config.datasets:
        log.error("%s has no settings for %s", args.config, args.dataset)
        return 2
    evaluate(
        dataset=args.dataset,
        family=args.family,
        config=apply_overrides(config.datasets[args.dataset], args),
        models_dir=args.models_dir or config.models_dir,
        output_dir=args.output_dir or config.output_dir,
        device=args.device,
        model_names=args.models,
        figure_model=args.figure_model,
        figure=not args.no_figure,
    )
    return 0


def run_reproduce(config: Config, args: argparse.Namespace) -> int:
    from dgfpgd.reproduce import reproduce

    if args.dataset not in config.datasets:
        log.error("%s has no settings for %s", args.config, args.dataset)
        return 2
    try:
        reproduce(
            dataset=args.dataset,
            config=apply_overrides(config.datasets[args.dataset], args),
            models_dir=args.models_dir or config.models_dir,
            output_dir=args.output_dir or config.output_dir,
            device=args.device,
            families=args.family,
            figures=args.figures,
            force=args.force,
        )
    except ValueError as error:
        log.error("%s", error)
        return 2
    return 0


def run_figure(config: Config, args: argparse.Namespace) -> int:
    from dgfpgd.evaluate import default_figure_model
    from dgfpgd.figure import make_figure

    if args.dataset not in config.datasets:
        log.error("%s has no settings for %s", args.config, args.dataset)
        return 2
    settings = apply_overrides(config.datasets[args.dataset], args)
    make_figure(
        dataset=args.dataset,
        family=args.family,
        config=settings,
        models_dir=args.models_dir or config.models_dir,
        output_dir=args.output_dir or config.output_dir,
        device=args.device,
        model_name=args.model or default_figure_model(settings, args.family),
        num_images=args.num_images or settings.paper.num_images,
    )
    return 0


def run_download(config: Config, args: argparse.Namespace) -> int:
    from dgfpgd.download import download

    models_dir = args.models_dir or config.models_dir
    attempted, failed = download(config.datasets, args.dataset, args.family, models_dir)
    if not attempted:
        log.error("%s lists no %s model for %s", args.config,
                  "/".join(map(str, args.family)), "/".join(map(str, args.dataset)))
        return 2
    if failed:
        log.error("%d model(s) failed: %s", len(failed), ", ".join(failed))
        return 1
    log.info("all models are in %s", models_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    args = build_parser().parse_args(argv)
    args.config = getattr(args, "config", DEFAULT_CONFIG)
    args.models_dir = getattr(args, "models_dir", None)
    try:
        config = load_config(args.config)
    except ConfigError as error:
        log.error("%s", error)
        return 2
    commands = {
        "reproduce": run_reproduce,
        "evaluate": run_evaluate,
        "figure": run_figure,
        "download": run_download,
    }
    return commands[args.command](config, args)


if __name__ == "__main__":
    sys.exit(main())
