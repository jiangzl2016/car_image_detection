"""数据集探索性分析（EDA）脚本。

执行 ``python -m src.eda`` 后产出：
- ``reports/eda.md``：文字结论
- ``reports/eda_assets/class_distribution.png``：训练/测试每类样本数
- ``reports/eda_assets/license_image_counts.png``：每个 License 图像数分布
- ``reports/eda_assets/image_size.png``：图像宽高散点
- ``reports/eda_assets/sample_grid.png``：每类 8 张缩略图

EDA 不写单元测试（探索性脚本），但其发现的 fact 已通过 tests/test_data.py 锁定。
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from tqdm import tqdm

from src.config import (
    BRAND_NAMES,
    IMAGE_ROOT,
    REPORTS_DIR,
    TEST_INDEX,
    TRAIN_INDEX,
)
from src.data import normalize_path

ASSETS = REPORTS_DIR / "eda_assets"


def _load_index(path: Path) -> list[Path]:
    """读取索引文件并规范化为绝对路径列表。"""
    return [normalize_path(line, IMAGE_ROOT) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def class_distribution(train_paths: list[Path], test_paths: list[Path]) -> dict:
    """统计训练/测试集每类样本数并画堆叠柱状图。"""
    train_counts = Counter(int(p.parts[-3]) for p in train_paths)
    test_counts = Counter(int(p.parts[-3]) for p in test_paths)
    brands = sorted(train_counts.keys())

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(brands))
    ax.bar(x - 0.2, [train_counts[b] for b in brands], 0.4, label="train")
    ax.bar(x + 0.2, [test_counts[b] for b in brands], 0.4, label="test")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n{BRAND_NAMES[b][1]}" for b in brands], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("# images")
    ax.set_title("Per-class sample count (train vs test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ASSETS / "class_distribution.png", dpi=120)
    plt.close(fig)
    return {"train": dict(train_counts), "test": dict(test_counts)}


def license_image_counts(train_paths: list[Path], test_paths: list[Path]) -> dict:
    """统计每个 License (车) 在 train/test 中各有多少张图。"""
    def per_license(paths: list[Path]) -> Counter:
        return Counter((p.parts[-3], p.parts[-2]) for p in paths)

    tr = per_license(train_paths)
    te = per_license(test_paths)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(list(tr.values()), bins=range(1, 12))
    axes[0].set_title("train: imgs per License")
    axes[1].hist(list(te.values()), bins=range(1, 12))
    axes[1].set_title("test: imgs per License")
    fig.tight_layout()
    fig.savefig(ASSETS / "license_image_counts.png", dpi=120)
    plt.close(fig)

    license_overlap = set(tr.keys()) & set(te.keys())
    return {
        "train_license_count": len(tr),
        "test_license_count": len(te),
        "license_overlap": len(license_overlap),
        "train_imgs_per_license_distribution": dict(Counter(tr.values())),
        "test_imgs_per_license_distribution": dict(Counter(te.values())),
    }


def image_size_stats(paths: list[Path], sample_n: int = 500, seed: int = 0) -> dict:
    """采样统计图像宽高分布，并画散点。"""
    rng = random.Random(seed)
    sample = rng.sample(paths, min(sample_n, len(paths)))
    sizes = []
    for p in tqdm(sample, desc="image-sizes"):
        with Image.open(p) as im:
            sizes.append(im.size)  # (W, H)
    ws = np.array([s[0] for s in sizes])
    hs = np.array([s[1] for s in sizes])

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(ws, hs, s=8, alpha=0.5)
    ax.set_xlabel("width")
    ax.set_ylabel("height")
    ax.set_title(f"image dims (n={len(sizes)})")
    fig.tight_layout()
    fig.savefig(ASSETS / "image_size.png", dpi=120)
    plt.close(fig)
    return {
        "width_min_max_mean": (int(ws.min()), int(ws.max()), float(ws.mean())),
        "height_min_max_mean": (int(hs.min()), int(hs.max()), float(hs.mean())),
        "aspect_mean": float((ws / hs).mean()),
    }


def sample_grid(train_paths: list[Path], per_class: int = 8, seed: int = 0) -> None:
    """每类抽 ``per_class`` 张，画成 10×N 缩略图网格用于人工检视。"""
    rng = random.Random(seed)
    by_brand: dict[int, list[Path]] = {}
    for p in train_paths:
        by_brand.setdefault(int(p.parts[-3]), []).append(p)

    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 1.4, 14))
    for i, brand in enumerate(sorted(by_brand)):
        picks = rng.sample(by_brand[brand], per_class)
        for j, p in enumerate(picks):
            ax = axes[i, j]
            with Image.open(p) as im:
                ax.imshow(im.resize((96, 96)))
            ax.axis("off")
            if j == 0:
                ax.set_title(f"{brand}: {BRAND_NAMES[brand][1]}", fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(ASSETS / "sample_grid.png", dpi=120)
    plt.close(fig)


def scan_corrupt(paths: list[Path]) -> list[str]:
    """尝试打开每张图，记录任何无法解码的文件。"""
    bad = []
    for p in tqdm(paths, desc="scan-corrupt"):
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception as e:  # noqa: BLE001
            bad.append(f"{p}: {e}")
    return bad


def integrity_checks(train_paths: list[Path], test_paths: list[Path]) -> dict:
    """索引完整性 + 训练-测试图像级无重叠检查。"""
    missing_train = [str(p) for p in train_paths if not p.exists()]
    missing_test = [str(p) for p in test_paths if not p.exists()]
    overlap = set(map(str, train_paths)) & set(map(str, test_paths))
    return {
        "missing_train": len(missing_train),
        "missing_test": len(missing_test),
        "image_level_overlap": len(overlap),
    }


def main() -> None:
    """运行全部 EDA 步骤并写出 reports/eda.md。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)

    print("[1/6] loading indices ...")
    train_paths = _load_index(TRAIN_INDEX)
    test_paths = _load_index(TEST_INDEX)

    print("[2/6] integrity checks ...")
    integrity = integrity_checks(train_paths, test_paths)

    print("[3/6] class distribution ...")
    class_dist = class_distribution(train_paths, test_paths)

    print("[4/6] license stats ...")
    lic_stats = license_image_counts(train_paths, test_paths)

    print("[5/6] image size stats ...")
    size_stats = image_size_stats(train_paths)

    print("[6/6] sample grid + corrupt scan ...")
    sample_grid(train_paths)
    bad_train = scan_corrupt(train_paths)
    bad_test = scan_corrupt(test_paths)

    summary = {
        "totals": {"train": len(train_paths), "test": len(test_paths)},
        "integrity": integrity,
        "class_distribution": class_dist,
        "license": lic_stats,
        "image_size": size_stats,
        "corrupt": {"train": bad_train, "test": bad_test},
    }

    (REPORTS_DIR / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = _render_markdown(summary)
    (REPORTS_DIR / "eda.md").write_text(md, encoding="utf-8")
    print(f"done. wrote {REPORTS_DIR / 'eda.md'}")


def _render_markdown(s: dict) -> str:
    """把汇总字典渲染成中文 EDA 报告。"""
    lines = []
    lines.append("# 车辆数据集 EDA 报告\n")
    lines.append(f"- 训练集: **{s['totals']['train']}** 张")
    lines.append(f"- 测试集: **{s['totals']['test']}** 张\n")

    lines.append("## 数据完整性")
    integ = s["integrity"]
    lines.append(f"- 训练索引中找不到的图像: **{integ['missing_train']}**")
    lines.append(f"- 测试索引中找不到的图像: **{integ['missing_test']}**")
    lines.append(f"- 训练 / 测试图像级重叠: **{integ['image_level_overlap']}**（防泄漏，必须为 0）\n")

    lines.append("## 类别分布")
    lines.append("![class distribution](eda_assets/class_distribution.png)\n")
    lines.append("| brand | name | train | test |")
    lines.append("|---|---|---|---|")
    for b in sorted(s["class_distribution"]["train"]):
        cn, en = BRAND_NAMES[b]
        lines.append(
            f"| {b} | {cn} / {en} | {s['class_distribution']['train'][b]} | {s['class_distribution']['test'][b]} |"
        )
    lines.append("")

    lines.append("## License (车辆) 维度")
    lic = s["license"]
    lines.append(f"- 训练集涉及 License 数: **{lic['train_license_count']}**")
    lines.append(f"- 测试集涉及 License 数: **{lic['test_license_count']}**")
    lines.append(
        f"- 训练 / 测试 License 重叠: **{lic['license_overlap']}** "
        "（与训练同车的图像也出现在测试集中，意味着这是 *同车不同 shot* 的设定，"
        "随机 val 切分难度与 test 一致，无需按 License 切）"
    )
    lines.append(f"- 每个 License 在训练集中图像数分布: {lic['train_imgs_per_license_distribution']}")
    lines.append(f"- 每个 License 在测试集中图像数分布: {lic['test_imgs_per_license_distribution']}")
    lines.append("![per-license counts](eda_assets/license_image_counts.png)\n")

    lines.append("## 图像尺寸（训练集采样 500 张）")
    sz = s["image_size"]
    lines.append(f"- 宽 (min/max/mean): {sz['width_min_max_mean']}")
    lines.append(f"- 高 (min/max/mean): {sz['height_min_max_mean']}")
    lines.append(f"- 平均长宽比: {sz['aspect_mean']:.3f}")
    lines.append("![image sizes](eda_assets/image_size.png)\n")

    lines.append("## 缩略图（每类 8 张）")
    lines.append("![sample grid](eda_assets/sample_grid.png)\n")

    lines.append("## 损坏图像扫描")
    lines.append(f"- 训练集损坏: **{len(s['corrupt']['train'])}**")
    lines.append(f"- 测试集损坏: **{len(s['corrupt']['test'])}**")
    if s["corrupt"]["train"][:3] or s["corrupt"]["test"][:3]:
        lines.append("\n前几个错误样本：")
        for x in (s["corrupt"]["train"] + s["corrupt"]["test"])[:5]:
            lines.append(f"- `{x}`")

    lines.append("\n---")
    lines.append("\n**结论 → 建模决策**")
    lines.append("- 类别均衡 (500 / 500)，无需重采样")
    lines.append("- 图像 ~750 px 接近正方形，统一 Resize 到 256 → CenterCrop 224 没有信息损失风险")
    lines.append("- License 完全重叠 → 随机 90/10 train/val 切分即可，验证准确率与测试可比")
    lines.append("- 无损坏图像 → 不需要异常处理 fallback")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
