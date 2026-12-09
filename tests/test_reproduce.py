import csv
import json
from pathlib import Path

import pytest

from dgfpgd import reproduce as reproduce_module
from dgfpgd.config import Dataset, Family, load_config
from dgfpgd.evaluate import run_dir
from dgfpgd.figure import figure_stem

IMAGENET = load_config().datasets[Dataset.IMAGENET]


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict]]:
    """Fake evaluate / make_figure that write their marker files into the run folder."""
    calls: dict[str, list[dict]] = {"evaluate": [], "figure": []}

    def folder(kwargs) -> Path:
        out_dir = run_dir(kwargs["output_dir"], kwargs["dataset"], kwargs["family"], kwargs["config"])
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def fake_evaluate(**kwargs):
        calls["evaluate"].append(kwargs)
        summary = {"mean_transfer_asr": 75.0, "mean_white_box_asr": 99.9}
        out_dir = folder(kwargs)
        (out_dir / "summary.json").write_text(json.dumps(summary))
        figure_stem(out_dir, kwargs["figure_model"]).with_suffix(".json").write_text("{}")
        return summary

    def fake_figure(**kwargs):
        calls["figure"].append(kwargs)
        figure_stem(folder(kwargs), kwargs["model_name"]).with_suffix(".json").write_text("{}")

    monkeypatch.setattr(reproduce_module, "evaluate", fake_evaluate)
    monkeypatch.setattr(reproduce_module, "make_figure", fake_figure)
    return calls


def run(tmp_path: Path, **kwargs) -> list[Path]:
    options = {"families": list(Family)} | kwargs
    return reproduce_module.reproduce(
        dataset=Dataset.IMAGENET, config=IMAGENET, models_dir=tmp_path / "m",
        output_dir=tmp_path, device="cpu", **options,
    )


def test_one_folder_per_setting_named_like_evaluate(runs, tmp_path: Path) -> None:
    folders = run(tmp_path)

    assert [f.name for f in folders] == [
        "imagenet_pretrained_eps4_g1_n1000",
        "imagenet_robustbench_eps4_g1_n1000",
        "imagenet_pretrained_eps8_g1_n1000",
        "imagenet_robustbench_eps8_g1_n1000",
    ]
    assert all(f.parent == tmp_path for f in folders)
    assert runs["figure"] == []  # every example figure is made by its evaluation


def test_examples_use_the_model_of_the_paper_figure(runs, tmp_path: Path) -> None:
    run(tmp_path)

    models = [(c["family"], c["config"].attack.epsilon, c["figure_model"]) for c in runs["evaluate"]]
    assert models == [
        (Family.PRETRAINED, 4, "regnet_y_8gf"),
        (Family.ROBUSTBENCH, 4, "Amini2024MeanSparse_ConvNeXt-L"),
        (Family.PRETRAINED, 8, "regnet_y_8gf"),  # Fig. 4a
        (Family.ROBUSTBENCH, 8, "Amini2024MeanSparse_ConvNeXt-L"),  # Fig. 1
    ]
    assert all(c["config"].attack.step_size == 1.0 for c in runs["evaluate"])


def test_table_compares_with_table_1_of_the_paper(runs, tmp_path: Path) -> None:
    run(tmp_path)

    with open(tmp_path / "imagenet_table1.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["folder"], r["paper_mean_transfer_asr"]) for r in rows] == [
        ("imagenet_pretrained_eps4_g1_n1000", "74.5"),
        ("imagenet_robustbench_eps4_g1_n1000", "63.4"),
        ("imagenet_pretrained_eps8_g1_n1000", ""),
        ("imagenet_robustbench_eps8_g1_n1000", ""),
    ]
    assert rows[0]["mean_transfer_asr"] == "75.0" and rows[0]["epsilon"] == "4/255"


def test_finished_settings_are_skipped(runs, tmp_path: Path) -> None:
    run(tmp_path)
    run(tmp_path)

    assert (len(runs["evaluate"]), len(runs["figure"])) == (4, 0)


def test_a_missing_figure_is_made_without_evaluating_again(runs, tmp_path: Path) -> None:
    run(tmp_path)
    (tmp_path / "imagenet_pretrained_eps4_g1_n1000" / "figure_regnet_y_8gf.json").unlink()

    run(tmp_path)

    assert len(runs["evaluate"]) == 4
    assert [c["model_name"] for c in runs["figure"]] == ["regnet_y_8gf"]


def test_force_redoes_finished_settings(runs, tmp_path: Path) -> None:
    run(tmp_path)

    run(tmp_path, force=True, figures=["fig3a"])

    assert len(runs["evaluate"]) == 6


def test_an_example_alone_goes_to_the_folder_of_its_setting(runs, tmp_path: Path) -> None:
    folders = run(tmp_path, figures=["fig1"])

    assert [f.name for f in folders] == ["imagenet_robustbench_eps8_g1_n1000"]
    assert runs["evaluate"] == []
    assert runs["figure"][0]["model_name"] == "Amini2024MeanSparse_ConvNeXt-L"


def test_selects_figures_and_families(runs, tmp_path: Path) -> None:
    run(tmp_path, families=[Family.PRETRAINED], figures=["fig3a", "fig1"])

    assert [c["family"] for c in runs["evaluate"]] == [Family.PRETRAINED]
    assert runs["figure"] == []  # fig1 is a RobustBench figure


def test_rejects_an_unknown_figure(runs, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown figure"):
        run(tmp_path, figures=["fig99"])
