from pathlib import Path

import pytest

import main
from dgfpgd import download as download_module
from dgfpgd import evaluate as evaluate_module
from dgfpgd.config import Dataset, Family, load_config

IMAGENET = load_config().datasets[Dataset.IMAGENET]


def parse(*argv: str):
    return main.build_parser().parse_args(list(argv))


def test_without_options_the_config_is_unchanged() -> None:
    args = parse("evaluate", "--dataset", "imagenet")

    assert main.apply_overrides(IMAGENET, args) == IMAGENET


def test_options_override_the_config_without_changing_it() -> None:
    args = parse(
        "evaluate", "--dataset", "imagenet",
        "--step-size", "0.5", "--num-samples", "200", "--batch-size", "16",
        "--data-dir", "/elsewhere",
    )

    config = main.apply_overrides(IMAGENET, args)

    assert (config.attack.step_size, config.attack.epsilon, config.attack.steps) == (0.5, 4, 20)
    assert (config.run.num_samples, config.run.batch_size, config.run.num_workers) == (200, 16, 10)
    assert config.data_dir == Path("/elsewhere")
    assert IMAGENET.attack.step_size == 1.0 and IMAGENET.run.num_samples == 1000


@pytest.mark.parametrize(
    "option",
    [
        ("--step-size", "0"),
        ("--epsilon", "-4"),
        ("--steps", "0"),
        ("--num-samples", "0"),
        ("--batch-size", "-1"),
        ("--num-workers", "-1"),
    ],
)
def test_rejects_invalid_options(option: tuple[str, str]) -> None:
    with pytest.raises(SystemExit):
        parse("evaluate", "--dataset", "imagenet", *option)


def test_evaluate_runs_with_the_settings_of_the_config(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(evaluate_module, "evaluate", lambda **kwargs: calls.append(kwargs))

    code = main.main(
        ["evaluate", "--dataset", "imagenet", "--seed", "3", "--output-dir", str(tmp_path)]
    )

    assert code == 0
    (call,) = calls
    assert call["dataset"] is Dataset.IMAGENET and call["family"] is Family.PRETRAINED
    assert call["config"].attack == IMAGENET.attack
    assert call["config"].run.seed == 3
    assert call["output_dir"] == tmp_path
    assert call["models_dir"] == load_config().models_dir
    assert (call["figure"], call["figure_model"]) == (True, None)


def test_evaluate_options_for_the_figure(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(evaluate_module, "evaluate", lambda **kwargs: calls.append(kwargs))

    main.main(["evaluate", "--dataset", "imagenet", "--figure-model", "resnet50", "--no-figure"])

    assert (calls[0]["figure"], calls[0]["figure_model"]) == (False, "resnet50")


def test_evaluate_reports_a_dataset_missing_from_the_config(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("paths: {models_dir: m, output_dir: r}\ndatasets: {}\n")

    assert main.main(["--config", str(config), "evaluate", "--dataset", "imagenet"]) == 2


def test_reports_an_invalid_config(tmp_path: Path) -> None:
    assert main.main(["--config", str(tmp_path / "absent.yaml"), "download"]) == 2


@pytest.mark.parametrize(("failed", "code"), [([], 0), (["imagenet/pretrained/resnet50"], 1)])
def test_download_exit_code(monkeypatch, tmp_path: Path, failed: list[str], code: int) -> None:
    calls = []

    def fake_download(configs, datasets, families, models_dir):
        calls.append((datasets, families, models_dir))
        return 8, failed

    monkeypatch.setattr(download_module, "download", fake_download)

    result = main.main(
        ["--models-dir", str(tmp_path), "download", "--dataset", "imagenet", "--family", "pretrained"]
    )

    assert result == code
    assert calls == [([Dataset.IMAGENET], [Family.PRETRAINED], tmp_path)]


def test_download_fails_when_the_config_lists_no_model(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("paths: {models_dir: m, output_dir: r}\ndatasets: {}\n")

    code = main.main(["--config", str(config), "download", "--models-dir", str(tmp_path)])

    assert code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["--config", "c.yaml", "--models-dir", "w", "evaluate", "--dataset", "imagenet"],
        ["evaluate", "--dataset", "imagenet", "--config", "c.yaml", "--models-dir", "w"],
        ["download", "--config", "c.yaml", "--models-dir", "w"],
    ],
)
def test_config_and_models_dir_are_accepted_before_or_after_the_command(argv) -> None:
    args = parse(*argv)

    assert (args.config, args.models_dir) == (Path("c.yaml"), Path("w"))


def test_models_dir_given_after_the_command_reaches_evaluate(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(evaluate_module, "evaluate", lambda **kwargs: calls.append(kwargs))

    main.main(["evaluate", "--dataset", "imagenet", "--models-dir", str(tmp_path)])

    assert calls[0]["models_dir"] == tmp_path


def test_figure_uses_the_model_and_image_count_of_the_config(monkeypatch) -> None:
    from dgfpgd import figure as figure_module

    calls = []
    monkeypatch.setattr(figure_module, "make_figure", lambda **kwargs: calls.append(kwargs))

    assert main.main(["figure", "--dataset", "imagenet"]) == 0
    (call,) = calls
    assert (call["model_name"], call["num_images"]) == ("regnet_y_8gf", 10)
    assert call["config"].attack.step_size == 1.0


def test_figure_options_override_the_config(monkeypatch) -> None:
    from dgfpgd import figure as figure_module

    calls = []
    monkeypatch.setattr(figure_module, "make_figure", lambda **kwargs: calls.append(kwargs))

    main.main(["figure", "--dataset", "imagenet", "--model", "resnet50", "--num-images", "4"])

    assert (calls[0]["model_name"], calls[0]["num_images"]) == ("resnet50", 4)


def test_reproduce_runs_every_family_by_default(monkeypatch) -> None:
    from dgfpgd import reproduce as reproduce_module

    calls = []
    monkeypatch.setattr(reproduce_module, "reproduce", lambda **kwargs: calls.append(kwargs))

    assert main.main(["reproduce", "--dataset", "cifar100"]) == 0
    (call,) = calls
    assert call["dataset"] is Dataset.CIFAR100
    assert call["families"] == [Family.PRETRAINED, Family.ROBUSTBENCH]
    assert (call["figures"], call["force"]) == (None, False)


def test_reproduce_options(monkeypatch) -> None:
    from dgfpgd import reproduce as reproduce_module

    calls = []
    monkeypatch.setattr(reproduce_module, "reproduce", lambda **kwargs: calls.append(kwargs))

    main.main([
        "reproduce", "--dataset", "imagenet", "--family", "pretrained",
        "--figures", "fig3a", "--force", "--num-samples", "16",
    ])

    (call,) = calls
    assert call["families"] == [Family.PRETRAINED]
    assert (call["figures"], call["force"]) == (["fig3a"], True)
    assert call["config"].run.num_samples == 16
    assert call["config"].attack == IMAGENET.attack


def test_reproduce_reports_an_unknown_figure(monkeypatch) -> None:
    assert main.main(["reproduce", "--dataset", "imagenet", "--figures", "fig99"]) == 2


def test_figure_of_robustbench_defaults_to_the_paper_model(monkeypatch) -> None:
    from dgfpgd import figure as figure_module

    calls = []
    monkeypatch.setattr(figure_module, "make_figure", lambda **kwargs: calls.append(kwargs))

    main.main(["figure", "--dataset", "imagenet", "--family", "robustbench"])

    assert calls[0]["model_name"] == "Amini2024MeanSparse_ConvNeXt-L"
