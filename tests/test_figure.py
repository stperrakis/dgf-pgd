import torch

from dgfpgd.attack import gabor_frame
from dgfpgd.data import sample_indices
from dgfpgd.figure import _draw, _quality, figure_stem, gabor_spectrogram, psnr, ssim


def test_spectrogram_is_the_channel_mean_of_the_gabor_magnitudes() -> None:
    psi = gabor_frame(16, 1, 8)
    images = torch.rand(2, 3, 16, 16)

    spectrograms = gabor_spectrogram(images, psi)

    assert spectrograms.shape == (2, psi.shape[0], psi.shape[0])
    expected = (psi @ images[1, 2].to(psi.dtype) @ psi.T).abs()
    channel_mean = torch.stack(
        [(psi @ images[1, c].to(psi.dtype) @ psi.T).abs() for c in range(3)]
    ).mean(dim=0)
    assert torch.allclose(spectrograms[1], channel_mean)
    assert not torch.allclose(spectrograms[1], expected)


def test_spectrogram_of_no_perturbation_is_zero() -> None:
    psi = gabor_frame(16, 1, 8)

    assert gabor_spectrogram(torch.zeros(1, 3, 16, 16), psi).abs().max() == 0


def test_ssim_is_one_for_identical_images_and_lower_with_noise() -> None:
    torch.manual_seed(0)
    x = torch.rand(2, 3, 32, 32)
    noisy = (x + 0.2 * torch.randn_like(x)).clamp(0, 1)

    assert torch.allclose(ssim(x, x), torch.ones(2))
    assert (ssim(x, noisy) < 0.9).all()


def test_figure_images_are_the_first_images_of_the_evaluation() -> None:
    assert sample_indices(1000, 10, seed=0) == sample_indices(1000, 500, seed=0)[:10]


def test_draws_one_column_per_image(tmp_path) -> None:
    x = torch.rand(3, 3, 16, 16)
    delta = 0.01 * torch.randn_like(x)
    records = [
        {
            "label": "cat",
            "adversarial_prediction": "a very long class name indeed",
            "ssim": 0.97,
            "psnr": 31.2,
        }
    ] * 3

    _draw(x, x + delta, delta, torch.rand(3, 32, 32), records, "title", tmp_path / "figure")

    assert (tmp_path / "figure.png").stat().st_size > 0
    assert (tmp_path / "figure.pdf").stat().st_size > 0


def test_psnr_of_a_known_error() -> None:
    x = torch.zeros(1, 3, 8, 8)

    assert torch.allclose(psnr(x, x + 0.1), torch.tensor([20.0]))


def test_adversarial_titles_give_ssim_and_psnr_like_the_paper() -> None:
    title = _quality({"ssim": 0.981, "psnr": 34.27, "adversarial_prediction": "tray"})

    assert title == "SSIM: 0.98 – PSNR: 34.3 dB\n→ tray"


def test_figure_files_carry_the_model_name(tmp_path) -> None:
    assert figure_stem(tmp_path, "regnet_y_8gf") == tmp_path / "figure_regnet_y_8gf"
