# Landslide Segmentation with U-Net

A PyTorch U-Net that predicts pixel-level landslide masks from 14-channel multispectral satellite imagery. The repository includes a trained PyTorch checkpoint, a training and evaluation pipeline, and HDF5 batch inference.

![Example segmentation output](utils/results.gif)

## Features

- 14-channel multi-spectral HDF5 data loader with normalization and training-time augmentation.
- PyTorch `UNet` segmentation model outputting pixel-level landslide masks.
- CLI pipeline for training, evaluation (precision, recall, F1), and test-time augmentation inference.
- Interactive web interface entry point in [src/landslide_app.py](src/landslide_app.py).

## Install

From the repository root, create a Python virtual environment with `python -m venv .venv`. Activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then run:

```bash
python -m pip install -r requirements.txt
```

The project was originally tested with Python 3.12 and CUDA on Windows. The code selects CUDA when PyTorch detects it.

## Dataset

Point `--data_path` at the folder that directly contains `TrainData` and `TestData`. In the original layout, this is the `archive` directory.

```text
archive/
  TrainData/
    img/   # .h5 files with the img dataset
    mask/  # matching .h5 files with the mask dataset
  TestData/
    img/   # .h5 files with the img dataset
```

Images must have 14 channels in height × width × channels order. For a custom training split, place matching image and mask filenames in `train.txt` and `val.txt`, one per line, and pass their directory with `--filenames_dir`. The repository includes example splits in [utils/filenames](utils/filenames).

## Usage

Run these commands from the repository root. Replace `path/to/archive` with the dataset directory. Train a checkpoint for the current Attention U-Net first. The historical checkpoint `models/unet_landslide_torch.pth` was produced by a different architecture.

```bash
python src/landslide_main.py --mode train --data_path "path/to/archive" --model_path models/local-training.pth
python src/landslide_main.py --mode test --data_path "path/to/archive" --model_path models/local-training.pth --output_path predictions
python utils/evaluate.py --data_path "path/to/archive" --model_path models/local-training.pth
```

Test mode applies test-time augmentation and writes one HDF5 file with a `mask` dataset per test image. Evaluation runs on the labeled validation split. Training defaults to 50 epochs and accepts `--checkpoint_path` to resume from existing weights.

## CLI and Model API

- `src/landslide_main.py` accepts `--mode {train,test}`, `--data_path`, `--filenames_dir`, `--model_path`, `--output_path`, `--checkpoint_path`, `--epochs`, `--batch_size`, and `--learning_rate`.
- `src/landslide_model.py` exposes `UNet(in_channels=14, out_channels=1)` for downstream PyTorch integration.

## Testing and Verification

Check the CLI flags and verify the model instantiation locally:

```bash
python src/landslide_main.py --help
python -c "import torch; from src.landslide_model import UNet; m = UNet(14, 1); print(m(torch.zeros(1, 14, 128, 128)).shape)"
```

## Architecture

| Module | Role |
| --- | --- |
| [src/landslide_dataloader.py](src/landslide_dataloader.py) | Loads HDF5 image and mask pairs, normalizes imagery, and applies optional training augmentation |
| [src/landslide_model.py](src/landslide_model.py) | Defines a U-Net with a 14-channel input and one-channel output |
| [src/landslide_trainer.py](src/landslide_trainer.py) | Runs training and validation |
| [src/landslide_main.py](src/landslide_main.py) | Provides training and batch prediction commands |
| [utils/evaluate.py](utils/evaluate.py) | Reports validation metrics, including precision, recall, and F1 |

See the [license](LICENSE) for terms.
