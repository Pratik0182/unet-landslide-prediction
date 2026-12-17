import h5py
import numpy as np
import pytest
import torch

from src.landslide_dataloader import LandslideDataset, normalize_image


def _write_sample_h5(img_dir, mask_dir, name, img_arr, mask_arr):
    with h5py.File(img_dir / name, "w") as f:
        f.create_dataset("img", data=img_arr)
    with h5py.File(mask_dir / name, "w") as f:
        f.create_dataset("mask", data=mask_arr)


def test_normalize_image_handles_constant_and_nan_pixels():
    constant = np.full((4, 4, 14), 5.0, dtype=np.float32)
    out_const = normalize_image(constant)
    assert out_const.dtype == np.float32
    assert np.all(out_const == 0.0)

    with_nan = np.array([[[np.nan, 2.0], [4.0, np.inf]]], dtype=np.float32)
    out_nan = normalize_image(with_nan)
    assert np.isfinite(out_nan).all()
    assert out_nan.min() == pytest.approx(0.0)
    assert out_nan.max() == pytest.approx(1.0)


def test_landslide_dataset_loads_normalizes_and_augments(tmp_path):
    img_dir = tmp_path / "img"
    mask_dir = tmp_path / "mask"
    img_dir.mkdir()
    mask_dir.mkdir()

    rng = np.random.default_rng(0)
    img = rng.uniform(10.0, 20.0, size=(32, 32, 14)).astype(np.float32)
    img[0, 0, 0] = np.nan
    mask = (rng.random((32, 32)) > 0.5).astype(np.float32)
    _write_sample_h5(img_dir, mask_dir, "tile_0.h5", img, mask)

    names = tmp_path / "train.txt"
    names.write_text("tile_0.h5\n", encoding="utf-8")

    ds = LandslideDataset(str(img_dir), str(mask_dir), str(names), augment=False)
    assert len(ds) == 1
    img_t, mask_t = ds[0]
    assert img_t.shape == (14, 32, 32)
    assert mask_t.shape == (1, 32, 32)
    assert torch.isfinite(img_t).all()
    assert 0.0 <= img_t.min().item() <= img_t.max().item() <= 1.0

    ds_aug = LandslideDataset(str(img_dir), str(mask_dir), str(names), augment=True)
    aug_img_t, aug_mask_t = ds_aug[0]
    assert aug_img_t.shape == (14, 32, 32)
    assert aug_mask_t.shape == (1, 32, 32)


def test_landslide_dataset_rejects_empty_filename_list(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n  \n", encoding="utf-8")
    with pytest.raises(ValueError, match="No filenames found"):
        LandslideDataset(str(tmp_path), str(tmp_path), str(empty_file))
