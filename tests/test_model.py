import torch
from torch.utils.data import DataLoader, TensorDataset

from src.landslide_main import tta_predict
from src.landslide_model import AttentionUNet, UNet
from src.landslide_trainer import train_one_epoch, validate_one_epoch
from utils.metrics import BCEDiceLoss


def test_attention_unet_forward_and_backward():
    model = UNet(in_channels=14, out_channels=1)
    assert isinstance(model, AttentionUNet)

    x = torch.randn(2, 14, 64, 64)
    y = (torch.rand(2, 1, 64, 64) > 0.5).float()
    out = model(x)
    assert out.shape == (2, 1, 64, 64)
    assert 0.0 <= out.min().item() <= out.max().item() <= 1.0

    loss = BCEDiceLoss()(out, y)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_train_and_validate_one_epoch_run_cleanly():
    model = UNet(in_channels=14, out_channels=1)
    x = torch.randn(2, 14, 32, 32)
    y = (torch.rand(2, 1, 32, 32) > 0.5).float()
    loader = DataLoader(TensorDataset(x, y), batch_size=2)
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    device = torch.device("cpu")

    train_stats = train_one_epoch(model, loader, loss_fn, optimizer, device)
    val_stats = validate_one_epoch(model, loader, loss_fn, device)
    assert len(train_stats) == 4
    assert len(val_stats) == 4
    assert all(isinstance(v, float) for v in (*train_stats, *val_stats))


def test_tta_predict_returns_probability_map():
    model = UNet(in_channels=14, out_channels=1)
    model.eval()
    sample = torch.rand(1, 14, 32, 32)
    pred = tta_predict(model, sample, torch.device("cpu"))
    assert pred.shape == (32, 32)
    assert 0.0 <= float(pred.min()) <= float(pred.max()) <= 1.0
