"""训练模块的契约 + 集成测试。

覆盖：
- 单 batch 训练步骤：loss 有限、梯度非全零
- tiny batch 过拟合：证明 pipeline 学得动（loss → 0, acc → 1）
- checkpoint 保存 / 加载后权重逐字节一致
- evaluate 返回字典字段齐全

所有测试都在 CPU 上跑（不用 MPS / 预训练权重），单文件 < 30 秒。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader

from src import data as data_mod
from src import model as model_mod
from src import train as train_mod


def _build_tiny_setup(tiny_index, image_root):
    """生成 CPU 上的小模型 + 10 张图的 loader（每类各 1）。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_eval_transform())
    loader = DataLoader(ds, batch_size=10, shuffle=True, num_workers=0)
    model = model_mod.build_model(num_classes=10, pretrained=False)
    return model, loader, torch.device("cpu")


def test_one_step_loss_finite_and_grads_flow(tiny_index, image_root):
    """跑一次 train_one_epoch（仅 1 batch），loss 有限，至少一个参数有非零梯度。"""
    model, loader, device = _build_tiny_setup(tiny_index, image_root)
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    metrics = train_mod.train_one_epoch(model, loader, optim, loss_fn, device)

    assert torch.isfinite(torch.tensor(metrics["loss"])), f"loss={metrics['loss']}"
    # 至少有一个参数 grad 非全零（证明反向传播链通畅）
    has_grad = any(
        (p.grad is not None and p.grad.abs().sum().item() > 0)
        for p in model.parameters()
    )
    assert has_grad


def test_overfit_tiny_batch(tiny_index, image_root):
    """在 10 张固定图上跑 N 步，loss 应明显下降、训练 acc 应达 1.0。

    这是经典 sanity check：如果模型在 10 张图上都拟合不了，pipeline 必有 bug。
    """
    model, loader, device = _build_tiny_setup(tiny_index, image_root)
    model.to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    last = {"loss": float("inf"), "acc": 0.0}
    for _ in range(30):
        last = train_mod.train_one_epoch(model, loader, optim, loss_fn, device)

    assert last["acc"] >= 0.9, f"overfit failed, final train acc={last['acc']:.3f}"
    assert last["loss"] < 0.5, f"overfit failed, final loss={last['loss']:.3f}"


def test_evaluate_returns_required_keys(tiny_index, image_root):
    """evaluate 应返回包含 loss / acc / per_class_acc 的字典。"""
    model, loader, device = _build_tiny_setup(tiny_index, image_root)
    model.to(device).eval()
    loss_fn = nn.CrossEntropyLoss()

    metrics = train_mod.evaluate(model, loader, loss_fn, device)
    assert {"loss", "acc", "per_class_acc"}.issubset(metrics.keys())
    assert 0.0 <= metrics["acc"] <= 1.0
    assert len(metrics["per_class_acc"]) == 10


def test_checkpoint_roundtrip(tmp_path, tiny_index, image_root):
    """save_checkpoint → load_checkpoint 后模型权重逐张量相等。"""
    model, _, _ = _build_tiny_setup(tiny_index, image_root)
    ckpt = tmp_path / "tmp.pt"
    train_mod.save_checkpoint(model, ckpt, epoch=3, val_acc=0.42)

    fresh = model_mod.build_model(num_classes=10, pretrained=False)
    meta = train_mod.load_checkpoint(fresh, ckpt, map_location="cpu")

    for (n1, p1), (n2, p2) in zip(model.state_dict().items(), fresh.state_dict().items()):
        assert n1 == n2
        assert torch.equal(p1, p2), f"权重不一致: {n1}"
    assert meta["epoch"] == 3
    assert abs(meta["val_acc"] - 0.42) < 1e-6
