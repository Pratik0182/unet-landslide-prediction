import torch
import torch.nn as nn

from utils.metrics import BCEDiceLoss, DiceLoss, calculate_metrics


def test_dice_loss_perfect_and_disjoint():
    loss_fn = DiceLoss()
    target = torch.tensor([[[[1.0, 0.0], [1.0, 0.0]]]])
    assert loss_fn(target, target).item() < 1e-5

    inverted = 1.0 - target
    assert loss_fn(inverted, target).item() > 0.99


def test_bce_dice_loss_combines_components_and_casts_integer_targets():
    preds = torch.tensor([[[[0.9, 0.1], [0.8, 0.2]]]])
    targets = torch.tensor([[[[1, 0], [1, 0]]]], dtype=torch.uint8)

    combined = BCEDiceLoss(bce_weight=0.4, dice_weight=0.6)(preds, targets)
    expected = 0.4 * nn.BCELoss()(preds, targets.float()) + 0.6 * DiceLoss()(preds, targets.float())
    assert torch.isclose(combined, expected)


def test_calculate_metrics_exact_and_mismatch():
    preds = torch.tensor([[[[0.9, 0.8], [0.1, 0.2]]]])
    targets = torch.tensor([[[[1, 0], [1, 0]]]], dtype=torch.uint8)
    precision, recall, f1 = calculate_metrics(preds, targets)
    assert abs(precision - 0.5) < 1e-6
    assert abs(recall - 0.5) < 1e-6
    assert abs(f1 - 0.5) < 1e-6

    perfect_p, perfect_r, perfect_f1 = calculate_metrics(targets.float(), targets)
    assert perfect_p > 0.99999
    assert perfect_r > 0.99999
    assert perfect_f1 > 0.99999
