# -*- coding: utf-8 -*-
"""
模型结构：基于 ResNet18 的迁移学习，二分类（normal / abnormal）
"""

import torch
import torch.nn as nn
from torchvision import models


def build_model(
    num_classes: int = 2,
    pretrained: bool = True,
    dropout: float = 0,
) -> nn.Module:
    """
    构建 ResNet18 二分类模型。
    0 = normal, 1 = abnormal。

    Args:
        num_classes: 输出类别数，默认 2
        pretrained: 是否使用 ImageNet 预训练权重
        dropout: 分类头前 Dropout 比例，默认 0 不用；>0 时加 Dropout 缓解过拟合

    Returns:
        model
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    in_features = model.fc.in_features
    if dropout and dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(in_features, num_classes)
    return model


if __name__ == "__main__":
    m = build_model(num_classes=2)
    x = torch.randn(2, 3, 224, 224)
    y = m(x)
    print(y.shape)  # (2, 2)
