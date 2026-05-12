"""pytest 公共 fixtures。

提供小规模数据集 fixtures，使所有单元测试在数秒内完成且无需访问磁盘上完整的 5000 张训练图。
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.config import IMAGE_ROOT, TEST_INDEX, TRAIN_INDEX


@pytest.fixture(scope="session")
def image_root() -> Path:
    """返回数据集中 image/ 目录的绝对路径。"""
    return IMAGE_ROOT


@pytest.fixture(scope="session")
def train_index_path() -> Path:
    """返回训练索引文件 re_id_1000_train.txt 的绝对路径。"""
    return TRAIN_INDEX


@pytest.fixture(scope="session")
def test_index_path() -> Path:
    """返回测试索引文件 re_id_1000_test.txt 的绝对路径。"""
    return TEST_INDEX


@pytest.fixture(scope="session")
def tiny_index(tmp_path_factory, train_index_path) -> Path:
    """从训练索引中抽取每类 1 行，写入临时文件，供超快单元测试使用。

    生成的索引共 10 行，每个品牌各 1 张图；用于 Dataset 形状/转换/checkpoint
    等不需要大数据量的契约测试。
    """
    raw = train_index_path.read_text(encoding="utf-8").splitlines()
    picks: dict[str, str] = {}
    for line in raw:
        brand = line.split("\\", 1)[0]
        if brand not in picks:
            picks[brand] = line
        if len(picks) == 10:
            break
    out = tmp_path_factory.mktemp("idx") / "tiny.txt"
    out.write_text("\n".join(picks[str(i)] for i in range(1, 11)) + "\n", encoding="utf-8")
    return out
