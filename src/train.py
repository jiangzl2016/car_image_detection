"""训练循环、评估与checkpoint工具。
- ``train_one_epoch``：跑一个 epoch，返回 {loss, acc}
- ``evaluate``：在验证 / 测试集上评估，返回 {loss, acc, per_class_acc}
- ``save_checkpoint`` / ``load_checkpoint``：包含 epoch / val_acc 元信息的检查点 IO
- ``fit``：训练函数，含早停与最佳权重保存

命令：``python -m src.train --epochs 10 --batch-size 32``。
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    IMAGE_ROOT,
    NUM_CLASSES,
    REPORTS_DIR,
    TEST_INDEX,
    TRAIN_INDEX,
)
from src.data import make_loaders
from src.model import build_model, get_device, split_param_groups


# 跑单个 epoch，然后评估

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    progress: bool = False,
) -> dict:
    """跑一个 epoch 的前向 + 反向 + 参数更新。
    返回：``{"loss": 平均 loss, "acc": top-1 训练准确率}``
    """
    model.train()
    total_loss, total_correct, total_n = 0.0, 0, 0
    iterator = tqdm(loader, desc="train", leave=False) if progress else loader
    for imgs, labels in iterator:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(imgs)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_loss += loss.item() * bs
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_n += bs
    return {"loss": total_loss / total_n, "acc": total_correct / total_n}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    progress: bool = False,
) -> dict:
    """在 loader 上评估，返回 {loss, acc, per_class_acc}。

    per_class_acc 是长度 10 的 list，索引即 0-indexed 标签。
    """
    model.eval()
    total_loss, total_correct, total_n = 0.0, 0, 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)

    iterator = tqdm(loader, desc="eval", leave=False) if progress else loader
    for imgs, labels in iterator:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs)
        loss = loss_fn(logits, labels)

        bs = labels.size(0)
        total_loss += loss.item() * bs
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_n += bs
        for c in range(NUM_CLASSES):
            mask = labels == c
            per_class_total[c] += mask.sum().item()
            per_class_correct[c] += (preds[mask] == c).sum().item()

    per_class_acc = [
        (per_class_correct[c] / per_class_total[c]) if per_class_total[c] else 0.0
        for c in range(NUM_CLASSES)
    ]
    return {
        "loss": total_loss / total_n,
        "acc": total_correct / total_n,
        "per_class_acc": per_class_acc,
    }


def save_checkpoint(model: nn.Module, path: Path, *, epoch: int, val_acc: float) -> None:
    """保存模型权重 + 元信息"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "epoch": int(epoch), "val_acc": float(val_acc)},
        path,
    )


def load_checkpoint(model: nn.Module, path: Path, map_location="cpu") -> dict:
    """加载权重并返回 ``{epoch, val_acc}`` 元信息。"""
    blob = torch.load(Path(path), map_location=map_location, weights_only=True)
    model.load_state_dict(blob["state_dict"])
    return {"epoch": blob.get("epoch"), "val_acc": blob.get("val_acc")}


def fit(
    epochs: int = 10,
    batch_size: int = 32,
    backbone_lr: float = 1e-4,
    fc_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_frac: float = 0.1,
    seed: int = 42,
    num_workers: int = 2,
    patience: int = 3,
    pretrained: bool = True,
    checkpoint_path: Path | None = None,
    log_path: Path | None = None,
) -> Path:
    """训练全流程：建 loaders / 建模 / AdamW + Cosine / 早停 / 保最佳权重。

    返回最佳权重文件路径。
    """
    device = get_device()
    print(f"[fit] device={device}")

    loaders = make_loaders(
        image_root=IMAGE_ROOT,
        train_index=TRAIN_INDEX,
        test_index=TEST_INDEX,
        batch_size=batch_size,
        val_frac=val_frac,
        seed=seed,
        num_workers=num_workers,
    )
    print(
        f"[fit] dataset: train={len(loaders.train.dataset)} "
        f"val={len(loaders.val.dataset)} test={len(loaders.test.dataset)}"
    )

    model = build_model(num_classes=NUM_CLASSES, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(
        split_param_groups(model, fc_lr=fc_lr, backbone_lr=backbone_lr),
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = -1.0
    epochs_since_best = 0
    history: list[dict] = []
    if checkpoint_path is None:
        checkpoint_path = CHECKPOINTS_DIR / "best.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, loaders.train, optimizer, loss_fn, device, progress=True)
        va = evaluate(model, loaders.val, loss_fn, device, progress=True)
        scheduler.step()
        dt = time.time() - t0

        row = {"epoch": epoch, "lr": optimizer.param_groups[-1]["lr"], **{f"train_{k}": v for k, v in tr.items() if k != "per_class_acc"}, **{f"val_{k}": v for k, v in va.items() if k != "per_class_acc"}, "elapsed_s": dt}
        history.append(row)
        print(
            f"[epoch {epoch:02d}/{epochs}] "
            f"train_loss={tr['loss']:.4f} train_acc={tr['acc']:.4f} | "
            f"val_loss={va['loss']:.4f} val_acc={va['acc']:.4f} | "
            f"elapsed={dt:.1f}s"
        )

        if va["acc"] > best_acc:
            best_acc = va["acc"]
            epochs_since_best = 0
            save_checkpoint(model, checkpoint_path, epoch=epoch, val_acc=va["acc"])
            print(f"  \n new best, saved to {checkpoint_path}")
        else:
            epochs_since_best += 1
            if epochs_since_best >= patience:
                print(f"[early stop] no improvement for {patience} epochs (best={best_acc:.4f})")
                break

    if log_path is None:
        log_path = REPORTS_DIR / "train_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[fit] best val_acc={best_acc:.4f}, log → {log_path}")
    return Path(checkpoint_path)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--backbone-lr", type=float, default=1e-4)
    p.add_argument("--fc-lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=3)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    fit(
        epochs=args.epochs,
        batch_size=args.batch_size,
        backbone_lr=args.backbone_lr,
        fc_lr=args.fc_lr,
        weight_decay=args.weight_decay,
        val_frac=args.val_frac,
        seed=args.seed,
        num_workers=args.num_workers,
        patience=args.patience,
    )
