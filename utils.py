# -*- coding: utf-8 -*-
"""
工具函数：随机种子、指标计算等
"""

import random
import numpy as np
import torch
from typing import List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def set_seed(seed: int = 42) -> None:
    """
    设置随机种子，保证实验可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = True


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 2,
    class_names: Optional[List[str]] = None,
) -> dict:
    """
    计算二分类指标：accuracy, precision, recall, f1, confusion_matrix,
    以及 normal_accuracy 和 abnormal_accuracy。

    Args:
        y_true: 真实标签 (0=normal, 1=abnormal)
        y_pred: 预测标签
        num_classes: 类别数，默认 2
        class_names: 类别名称，默认 ['normal', 'abnormal']

    Returns:
        包含各项指标的字典
    """
    if class_names is None:
        class_names = ["normal", "abnormal"]

    # 转为 numpy（若为 tensor）
    if torch.is_tensor(y_true):
        y_true = y_true.cpu().numpy()
    if torch.is_tensor(y_pred):
        y_pred = y_pred.cpu().numpy()
    if hasattr(y_true, "ravel"):
        y_true = np.asarray(y_true).ravel()
    if hasattr(y_pred, "ravel"):
        y_pred = np.asarray(y_pred).ravel()

    # 二分类指标（macro 使两类权重相等）
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    # 每类准确率：normal_accuracy = 正确预测为 normal 的 / 真实 normal 总数
    # abnormal_accuracy = 正确预测为 abnormal 的 / 真实 abnormal 总数
    normal_accuracy = 0.0
    abnormal_accuracy = 0.0
    if cm.shape[0] >= 2 and cm.shape[1] >= 2:
        # 行=真实类别，列=预测类别
        # 第0类(normal)准确率 = cm[0,0] / (cm[0,0]+cm[0,1])
        n_normal = cm[0, 0] + cm[0, 1]
        n_abnormal = cm[1, 0] + cm[1, 1]
        if n_normal > 0:
            normal_accuracy = float(cm[0, 0]) / n_normal
        if n_abnormal > 0:
            abnormal_accuracy = float(cm[1, 1]) / n_abnormal

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm,
        "normal_accuracy": float(normal_accuracy),
        "abnormal_accuracy": float(abnormal_accuracy),
        "class_names": class_names,
    }
