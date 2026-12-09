from pathlib import Path

import pytest
import yaml

from dgfpgd.config import ROOT, ConfigError, Dataset, Family, load_config


def valid_dataset() -> dict:
    return {
        "data_dir": "data",
        "image_size": 32,
        "gabor_lattice": {"a": 1, "b": 16, "window": "Hann"},
        "attack": {"epsilon": 8, "step_size": 0.1, "steps": 20},
        "run": {"num_samples": 1000, "batch_size": 32, "num_workers": 4, "seed": 0},
        "paper": {
            "num_images": 10,
            "transfer": [
                {"name": "fig3b", "epsilon": 8, "paper_mean_transfer": {"pretrained": 96.5}}
            ],
            "examples": [
                {"name": "fig4b", "family": "pretrained", "model": "resnet44", "epsilon": 16}
            ],
        },
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.2, 0.2, 0.2]},
        "models": {"pretrained": ["resnet44"], "robustbench": ["Model_A"]},
    }


def valid_config(dataset: dict | None = None) -> dict:
    return {
        "paths": {"models_dir": "models", "output_dir": "results"},
        "datasets": {"cifar100": dataset if dataset is not None else valid_dataset()},
    }


def write(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


def test_paper_config_matches_the_paper() -> None:
    datasets = load_config().datasets

    cifar, imagenet = datasets[Dataset.CIFAR100], datasets[Dataset.IMAGENET]
    assert (cifar.image_size, cifar.a, cifar.b, cifar.window) == (32, 1, 16, "Hann")
    assert (imagenet.image_size, imagenet.a, imagenet.b, imagenet.window) == (224, 1, 112, "Hann")
    for config in datasets.values():
        assert all(len(config.models[family]) == 8 for family in Family)


def test_attack_settings_are_per_dataset() -> None:
    datasets = load_config().datasets

    cifar, imagenet = datasets[Dataset.CIFAR100].attack, datasets[Dataset.IMAGENET].attack
    assert (cifar.epsilon, cifar.step_size, cifar.steps) == (8, 0.1, 20)
    assert (imagenet.epsilon, imagenet.step_size, imagenet.steps) == (4, 1.0, 20)


def test_imagenet_run_settings() -> None:
    run = load_config().datasets[Dataset.IMAGENET].run

    assert (run.num_samples, run.batch_size, run.num_workers, run.seed) == (1000, 48, 10, 0)


def test_paper_figures_follow_the_paper() -> None:
    datasets = load_config().datasets

    imagenet, cifar = datasets[Dataset.IMAGENET].paper, datasets[Dataset.CIFAR100].paper
    assert [(f.name, f.epsilon) for f in imagenet.transfer] == [("fig3a", 4), ("fig5", 8)]
    assert [(f.name, f.epsilon) for f in cifar.transfer] == [("fig3b", 8), ("fig6", 16)]
    assert dict(imagenet.transfer[0].paper_mean_transfer) == {
        Family.PRETRAINED: 74.5,
        Family.ROBUSTBENCH: 63.4,
    }
    assert dict(cifar.transfer[0].paper_mean_transfer) == {
        Family.PRETRAINED: 96.5,
        Family.ROBUSTBENCH: 85.1,
    }
    assert [(f.model, f.epsilon) for f in imagenet.examples] == [
        ("regnet_y_8gf", 8),
        ("Amini2024MeanSparse_ConvNeXt-L", 8),
    ]
    assert [(f.model, f.epsilon) for f in cifar.examples] == [
        ("resnet44", 16),
        ("Chen2024Data_WRN_34_10", 16),
    ]
    assert imagenet.num_images == cifar.num_images == 10


def test_every_pretrained_imagenet_model_has_torchvision_weights() -> None:
    imagenet = load_config().datasets[Dataset.IMAGENET]

    assert set(imagenet.models[Family.PRETRAINED]) == set(imagenet.torchvision_weights)


def test_loads_a_custom_config(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, valid_config()))

    assert list(config.datasets) == [Dataset.CIFAR100]
    cifar = config.datasets[Dataset.CIFAR100]
    assert cifar.models[Family.ROBUSTBENCH] == ("Model_A",)
    assert cifar.normalization.std == (0.2, 0.2, 0.2)


def test_relative_paths_are_taken_from_the_repository_root(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, valid_config()))

    assert config.models_dir == ROOT / "models"
    assert config.datasets[Dataset.CIFAR100].data_dir == ROOT / "data"


def test_home_is_expanded_in_paths(tmp_path: Path) -> None:
    content = valid_config()
    content["paths"]["models_dir"] = "~/weights"

    assert load_config(write(tmp_path, content)).models_dir == Path.home() / "weights"


def test_config_is_read_only(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, valid_config()))

    with pytest.raises(TypeError):
        config.datasets[Dataset.CIFAR100].models[Family.PRETRAINED] = ("other",)
    with pytest.raises(TypeError):
        config.datasets[Dataset.IMAGENET] = config.datasets[Dataset.CIFAR100]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.pop("image_size"), "missing field 'image_size'"),
        (lambda d: d.pop("data_dir"), "missing field 'data_dir'"),
        (lambda d: d.pop("attack"), "missing field 'attack'"),
        (lambda d: d.pop("run"), "missing field 'run'"),
        (lambda d: d["run"].update(batch_size=0), "batch_size must be positive"),
        (lambda d: d["run"].update(batch_size=True), "batch_size must be a int"),
        (lambda d: d["run"].update(num_samples=-1), "num_samples must be positive"),
        (lambda d: d["run"].update(num_workers=-1), "num_workers must be non-negative"),
        (lambda d: d["run"].pop("seed"), "missing field 'seed'"),
        (lambda d: d["attack"].pop("step_size"), "missing field 'step_size'"),
        (lambda d: d["attack"].update(step_size=0), "step_size must be positive"),
        (lambda d: d["attack"].update(step_size="1"), "step_size must be a number"),
        (lambda d: d["attack"].update(step_size=True), "step_size must be a number"),
        (lambda d: d["attack"].update(epsilon=-4), "epsilon must be positive"),
        (lambda d: d["attack"].update(steps=0), "steps must be positive"),
        (lambda d: d["gabor_lattice"].update(b="16"), "b must be a int"),
        (lambda d: d["gabor_lattice"].update(window="Blackman"), "window must be one of"),
        (lambda d: d["gabor_lattice"].pop("window"), "missing field 'window'"),
        (lambda d: d["normalization"].update(mean=[0.5, 0.5]), "list of 3 numbers"),
        (lambda d: d["normalization"].update(std=[0.2, 0.0, 0.2]), "std must be positive"),
        (lambda d: d.pop("paper"), "missing field 'paper'"),
        (lambda d: d["paper"].update(num_images=0), "num_images must be positive"),
        (lambda d: d["paper"]["examples"][0].update(model="vgg16"), "not one of the pretrained"),
        (lambda d: d["paper"]["examples"][0].update(model="Model_A"), "not one of the pretrained"),
        (lambda d: d["paper"]["examples"][0].update(family="other"), "unknown family"),
        (lambda d: d["paper"]["examples"][0].update(epsilon=0), "epsilon must be positive"),
        (lambda d: d["paper"]["transfer"][0].pop("name"), "missing field 'name'"),
        (
            lambda d: d["paper"]["transfer"][0].update(paper_mean_transfer={"other": 1}),
            "must map model families",
        ),
        (lambda d: d["models"].update(other=["m"]), "unknown family"),
        (lambda d: d["models"].update(pretrained=["m", "m"]), "lists a model twice"),
        (lambda d: d["models"].update(pretrained="m"), "list of model names"),
        (lambda d: d.update(torchvision_weights=["x"]), "must be a mapping"),
    ],
)
def test_rejects_invalid_dataset_settings(tmp_path: Path, change, message: str) -> None:
    dataset = valid_dataset()
    change(dataset)

    with pytest.raises(ConfigError, match=message):
        load_config(write(tmp_path, valid_config(dataset)))


def test_rejects_a_config_without_paths(tmp_path: Path) -> None:
    content = valid_config()
    del content["paths"]

    with pytest.raises(ConfigError, match="missing field 'paths'"):
        load_config(write(tmp_path, content))


def test_rejects_an_unknown_dataset(tmp_path: Path) -> None:
    content = valid_config()
    content["datasets"] = {"mnist": valid_dataset()}

    with pytest.raises(ConfigError, match="unknown dataset"):
        load_config(write(tmp_path, content))


def test_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml")


def test_reports_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("datasets: [unclosed")

    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(path)


def test_rejects_an_imagenet_model_without_torchvision_weights(tmp_path: Path) -> None:
    imagenet = valid_dataset()
    imagenet["models"]["pretrained"] = ["resnet50", "vgg16"]
    imagenet["paper"]["examples"][0]["model"] = "resnet50"
    imagenet["torchvision_weights"] = {"resnet50": "IMAGENET1K_V2"}
    content = valid_config()
    content["datasets"]["imagenet"] = imagenet

    with pytest.raises(ConfigError, match="no entry for \\['vgg16'\\]"):
        load_config(write(tmp_path, content))
