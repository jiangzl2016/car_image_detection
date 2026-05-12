"""模型模块的契约测试。

覆盖：
- 输入 (B,3,224,224) → 输出 (B,10) 的 forward 形状
- 分类头被替换为 10 类
- 预训练权重确实被加载（conv1 与随机初始化的同结构网络不等）
- get_device 在 MPS 可用时返回 mps，否则 cpu
"""
from __future__ import annotations

import torch

from src import model as model_mod


def test_model_forward_shape():
    """forward 输入 (2,3,224,224) → 输出 (2,10)。"""
    m = model_mod.build_model(num_classes=10, pretrained=False).eval()
    x = torch.zeros(2, 3, 224, 224)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 10)


def test_classifier_head_replaced():
    """fc 输出应是 num_classes。"""
    m = model_mod.build_model(num_classes=10, pretrained=False)
    assert m.fc.out_features == 10


def test_pretrained_backbone_loaded():
    """带 pretrained=True 与 pretrained=False 时 conv1 权重应不同（前者是 ImageNet 权重）。"""
    m_pre = model_mod.build_model(num_classes=10, pretrained=True)
    m_rand = model_mod.build_model(num_classes=10, pretrained=False)
    # 概率上几乎不可能相等
    assert not torch.allclose(m_pre.conv1.weight, m_rand.conv1.weight)


def test_get_device_returns_torch_device():
    """get_device 应返回 torch.device 且 type 是 'mps' 或 'cpu'。"""
    dev = model_mod.get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in {"mps", "cpu"}
