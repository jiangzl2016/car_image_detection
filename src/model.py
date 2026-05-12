"""模型构建模块

基于 torchvision ResNet50（ImageNet V2 权重， 把最后的全连接层替换成 ``num_classes`` 输出
"""
from __future__ import annotations

import os

if "SSL_CERT_FILE" not in os.environ:
    try:
        import certifi
        os.environ["SSL_CERT_FILE"] = certifi.where()
    except ImportError:
        pass

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


def build_model(num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    """构建并返回ResNet50 （带分类头）

        num_classes: 分类数（默认 10）
        pretrained: 是否加载 ImageNet 预训练权重；测试中可设为 False 以避免下载
    """
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_device() -> torch.device:
    """优先使用 Apple MPS，否则 CPU"""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_param_groups(model: nn.Module, fc_lr: float, backbone_lr: float) -> list[dict]:
    """把模型参数切成两组：fc 用大 lr，backbone 用小 lr
    返回 optimzer可以直接使用的list
    """
    fc_params = list(model.fc.parameters())
    fc_param_ids = {id(p) for p in fc_params}
    backbone_params = [p for p in model.parameters() if id(p) not in fc_param_ids]
    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": fc_params, "lr": fc_lr},
    ]
