"""数据模块的契约测试。

覆盖：
- 路径规范化（Windows 反斜杠 → POSIX 风格）
- 标签解析（folder index 1..10 → 0..9）
- CarDataset 的长度、样本形状与标签范围
- 训练/测试索引在图像文件级别完全无重叠（防数据泄漏）
- 索引引用的所有图像文件都存在于磁盘
- 训练增强应产生随机性，验证/测试增强应是确定性的
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src import data as data_mod
from src.config import IMAGE_ROOT


# ---------- 纯函数：路径与标签 ----------

def test_normalize_path_windows_to_posix():
    """Windows 反斜杠路径应被规范化为 image_root 下的 POSIX 路径。"""
    raw = "1\\License_1\\foo.jpg"
    out = data_mod.normalize_path(raw, IMAGE_ROOT)
    assert isinstance(out, Path)
    assert out == IMAGE_ROOT / "1" / "License_1" / "foo.jpg"


def test_label_from_path_zero_indexed():
    """品牌目录 "1" 应映射为 label 0；"10" 应映射为 label 9。"""
    p1 = IMAGE_ROOT / "1" / "License_1" / "x.jpg"
    p10 = IMAGE_ROOT / "10" / "License_5" / "y.jpg"
    assert data_mod.label_from_path(p1) == 0
    assert data_mod.label_from_path(p10) == 9


# ---------- Dataset 契约 ----------

def test_dataset_length_matches_index(tiny_index, image_root):
    """CarDataset 长度应等于索引文件行数。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_eval_transform())
    assert len(ds) == 10


def test_dataset_item_shape_and_label(tiny_index, image_root):
    """__getitem__ 应返回 (3,224,224) float tensor 与 [0,9] 范围的 int label。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_eval_transform())
    img, label = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    assert img.dtype == torch.float32
    assert isinstance(label, int)
    assert 0 <= label <= 9


def test_dataset_covers_all_ten_classes(tiny_index, image_root):
    """tiny_index 每类各 1 张，遍历后应覆盖 0..9 共 10 个 label。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_eval_transform())
    labels = sorted({ds[i][1] for i in range(len(ds))})
    assert labels == list(range(10))


# ---------- 增强与确定性 ----------

def test_train_transform_is_random(tiny_index, image_root):
    """同一图像在训练增强下两次取样应不相等（HFlip / Crop 引入随机性）。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_train_transform())
    a, _ = ds[0]
    b, _ = ds[0]
    # 两次张量完全相等的概率极低；若发生，说明增强未生效
    assert not torch.equal(a, b)


def test_eval_transform_is_deterministic(tiny_index, image_root):
    """eval 变换应为确定性的：同一索引取样两次张量逐元素相等。"""
    ds = data_mod.CarDataset(tiny_index, image_root, transform=data_mod.build_eval_transform())
    a, _ = ds[0]
    b, _ = ds[0]
    assert torch.equal(a, b)


# ---------- 数据完整性 / 防泄漏（基于真实索引文件） ----------

def test_no_image_overlap_between_train_and_test(train_index_path, test_index_path):
    """训练/测试索引在图像文件级别必须无交集（防止测试数据泄漏到训练）。"""
    train_paths = set(train_index_path.read_text(encoding="utf-8").splitlines())
    test_paths = set(test_index_path.read_text(encoding="utf-8").splitlines())
    overlap = train_paths & test_paths
    assert not overlap, f"训练与测试集存在 {len(overlap)} 张重叠图像"


def test_per_class_balanced_500_each(train_index_path, test_index_path):
    """训练与测试每个品牌各 500 张（已知事实，用断言锁定）。"""
    for path in (train_index_path, test_index_path):
        counts: dict[str, int] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            brand = line.split("\\", 1)[0]
            counts[brand] = counts.get(brand, 0) + 1
        assert set(counts.keys()) == {str(i) for i in range(1, 11)}
        assert all(c == 500 for c in counts.values()), f"{path.name} 类别不均衡: {counts}"


@pytest.mark.slow
def test_all_indexed_files_exist(train_index_path, test_index_path, image_root):
    """所有索引中的路径都应能在磁盘上找到对应文件（执行较慢，标记 slow）。"""
    missing = []
    for idx_file in (train_index_path, test_index_path):
        for line in idx_file.read_text(encoding="utf-8").splitlines():
            fp = data_mod.normalize_path(line, image_root)
            if not fp.exists():
                missing.append(str(fp))
    assert not missing, f"{len(missing)} 个索引文件在磁盘上缺失，前 5 个: {missing[:5]}"


# ---------- DataLoader 工厂 ----------

def test_make_loaders_returns_three_loaders(image_root, train_index_path, test_index_path):
    """make_loaders 应返回 (train, val, test) 三个 DataLoader，且训练+验证 = 5000。"""
    loaders = data_mod.make_loaders(
        image_root=image_root,
        train_index=train_index_path,
        test_index=test_index_path,
        batch_size=32,
        val_frac=0.1,
        seed=42,
        num_workers=0,
    )
    assert hasattr(loaders, "train") and hasattr(loaders, "val") and hasattr(loaders, "test")
    n_train = len(loaders.train.dataset)
    n_val = len(loaders.val.dataset)
    n_test = len(loaders.test.dataset)
    assert n_train + n_val == 5000
    assert n_test == 5000
    # 验证集占比应接近 0.1
    assert abs(n_val / 5000 - 0.1) < 0.01
