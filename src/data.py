"""数据加载与变换模块。

职责：
1. 把 Windows 风格反斜杠路径规范化为 image_root 下的 POSIX 路径
2. 从图像路径解析 0-indexed 品牌标签
3. CarDataset：按索引文件加载图像 + 标签
4. 训练 / 验证 / 测试 三套 transform（训练带随机增强，eval 确定性）
5. make_loaders：产出 train/val/test 三个 DataLoader（验证集从训练集随机切 10%）
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.config import IMAGENET_MEAN, IMAGENET_STD


def normalize_path(raw: str, image_root: Path) -> Path:
    """把训练/测试索引中的一行转成绝对 Path。

    参数：
        raw: 形如 ``"1\\License_1\\xxx.jpg"`` 的原始字符串
        image_root: image/ 目录的绝对路径

    返回：
        ``image_root / 1 / License_1 / xxx.jpg``
    """
    rel = raw.strip().replace("\\", "/")
    return image_root / rel


def label_from_path(path: Path) -> int:
    """从normalize以后的图像路径中解析 0-indexed 品牌标签。

    路径形如 `.../image/{brand}/License_{k}/xxx.jpg`。 其中brand是[1,10]的一个整数
    映射为 label -> brand-1 是[0, 9]的一个整数
    """
    return int(path.parts[-3]) - 1


def build_train_transform(size: int = 224) -> transforms.Compose:
    """训练增强：Resize → RandomCrop → HFlip → ColorJitter → Normalize。"""
    return transforms.Compose([
        transforms.Resize(size + 32),
        transforms.RandomCrop(size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def build_eval_transform(size: int = 224) -> transforms.Compose:
    """评估变换：Resize → CenterCrop → Normalize（确定性）。"""
    return transforms.Compose([
        transforms.Resize(size + 32),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CarDataset(Dataset):
    """按索引文件加载图像-标签对的 PyTorch Dataset。"""

    def __init__(self, index_file: Path, image_root: Path, transform=None):
        """初始化。

        参数：
            index_file: re_id_1000_train.txt 或 re_id_1000_test.txt 之类的索引文件路径
            image_root: image/ 目录绝对路径
            transform: torchvision transform，作用于 PIL.Image
        """
        self.image_root = Path(image_root)
        self.transform = transform
        lines = Path(index_file).read_text(encoding="utf-8").splitlines()
        self.paths: list[Path] = [normalize_path(line, self.image_root) for line in lines if line.strip()]
        self.labels: list[int] = [label_from_path(p) for p in self.paths]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """返回 (img_tensor, label)。"""
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


@dataclass
class Loaders:
    """三个 DataLoader 的命名元组（dataclass 便于属性访问）。"""
    train: DataLoader
    val: DataLoader
    test: DataLoader


def make_loaders(
    image_root: Path,
    train_index: Path,
    test_index: Path,
    batch_size: int = 32,
    val_frac: float = 0.1,
    seed: int = 42,
    num_workers: int = 2,
) -> Loaders:
    """构建训练/验证/测试三个 DataLoader。

    验证集从训练集中随机抽 ``val_frac``；由于训练与测试索引共享 License 目录，
    随机切分验证集和测试集难度近似一致，无需按 License 切。

    返回：
        Loaders(train, val, test) 三元 dataclass
    """
    train_full = CarDataset(train_index, image_root, transform=build_train_transform())
    # 用相同索引但 eval transform 构造一份镜像 dataset，给 val 子集用
    train_full_eval = CarDataset(train_index, image_root, transform=build_eval_transform())
    test_ds = CarDataset(test_index, image_root, transform=build_eval_transform())

    n = len(train_full)
    n_val = int(round(n * val_frac))
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_subset = Subset(train_full, train_idx)
    # val子集需要用 eval transform（确定性）
    val_subset = Subset(train_full_eval, val_idx)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    return Loaders(
        train=DataLoader(train_subset, shuffle=True, **common),
        val=DataLoader(val_subset, shuffle=False, **common),
        test=DataLoader(test_ds, shuffle=False, **common),
    )
