"""测试集评估脚本。

加载 ``checkpoints/best.pt``，在 5000 张测试图上推理，产出：
- ``reports/test_metrics.json``：overall acc / macro F1 / per-class acc
- ``reports/confusion_matrix.png``：10×10 混淆矩阵
- ``reports/predictions.csv``：path, true_label, pred_label, top1_prob

CLI：``python -m src.eval --checkpoint checkpoints/best.pt``
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from tqdm import tqdm

from src.config import (
    BRAND_NAMES,
    CHECKPOINTS_DIR,
    IMAGE_ROOT,
    NUM_CLASSES,
    REPORTS_DIR,
    TEST_INDEX,
    TRAIN_INDEX,
)
from src.data import make_loaders
from src.model import build_model, get_device
from src.train import load_checkpoint


@torch.no_grad()
def predict_test_set(checkpoint_path: Path, batch_size: int = 64, num_workers: int = 2) -> dict:
    """加载 checkpoint 并在 test loader 上推理，返回结构化结果。

    返回字典：
        - acc: overall top-1 准确率
        - macro_f1
        - per_class_acc: list[10]
        - confusion: 10×10 numpy.ndarray
        - rows: list[(path, true, pred, top1_prob)]
    """
    device = get_device()
    print(f"[eval] device={device}")

    loaders = make_loaders(
        image_root=IMAGE_ROOT,
        train_index=TRAIN_INDEX,
        test_index=TEST_INDEX,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_loader = loaders.test
    print(f"[eval] test set size: {len(test_loader.dataset)}")

    model = build_model(num_classes=NUM_CLASSES, pretrained=False).to(device)
    meta = load_checkpoint(model, checkpoint_path, map_location=device)
    print(f"[eval] loaded {checkpoint_path} (epoch={meta['epoch']}, val_acc={meta['val_acc']:.4f})")
    model.eval()

    all_true: list[int] = []
    all_pred: list[int] = []
    all_prob: list[float] = []

    for imgs, labels in tqdm(test_loader, desc="test"):
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        top1 = probs.argmax(dim=1)
        all_true.extend(labels.tolist())
        all_pred.extend(top1.cpu().tolist())
        all_prob.extend(probs.gather(1, top1.unsqueeze(1)).squeeze(1).cpu().tolist())

    true_arr = np.array(all_true)
    pred_arr = np.array(all_pred)

    overall_acc = float((true_arr == pred_arr).mean())
    macro_f1 = float(f1_score(true_arr, pred_arr, average="macro"))
    cm = confusion_matrix(true_arr, pred_arr, labels=list(range(NUM_CLASSES)))
    per_class_acc = (cm.diagonal() / cm.sum(axis=1)).tolist()

    # path 数据：从 test dataset (Subset 不存在 here，是 CarDataset 直接) 拿
    test_ds = test_loader.dataset
    paths = [str(p) for p in test_ds.paths]
    rows = list(zip(paths, all_true, all_pred, all_prob))

    return {
        "acc": overall_acc,
        "macro_f1": macro_f1,
        "per_class_acc": per_class_acc,
        "confusion": cm,
        "rows": rows,
        "checkpoint_meta": meta,
    }


def write_reports(result: dict, reports_dir: Path = REPORTS_DIR) -> None:
    """写出 metrics.json / confusion_matrix.png / predictions.csv。"""
    reports_dir.mkdir(parents=True, exist_ok=True)

    metrics = {
        "overall_acc": result["acc"],
        "macro_f1": result["macro_f1"],
        "per_class_acc": {
            BRAND_NAMES[c + 1][1]: result["per_class_acc"][c]
            for c in range(NUM_CLASSES)
        },
        "checkpoint_meta": result["checkpoint_meta"],
    }
    (reports_dir / "test_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    _plot_confusion(result["confusion"], reports_dir / "confusion_matrix.png")

    with (reports_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true_label", "pred_label", "top1_prob", "true_name", "pred_name"])
        for path, t, p, prob in result["rows"]:
            w.writerow([path, t, p, f"{prob:.4f}", BRAND_NAMES[t + 1][1], BRAND_NAMES[p + 1][1]])

    print(f"[eval] overall_acc={result['acc']:.4f}  macro_f1={result['macro_f1']:.4f}")
    print(f"[eval] reports → {reports_dir}")


def _plot_confusion(cm: np.ndarray, out_path: Path) -> None:
    """画 10×10 归一化混淆矩阵热图。"""
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    names = [BRAND_NAMES[c + 1][1] for c in range(NUM_CLASSES)]
    ax.set_xticks(range(NUM_CLASSES), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(NUM_CLASSES), names, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Test confusion matrix (row-normalized)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            v = cm_norm[i, j]
            if v > 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7, color="white" if v > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=CHECKPOINTS_DIR / "best.pt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = predict_test_set(args.checkpoint, batch_size=args.batch_size, num_workers=args.num_workers)
    write_reports(result)
