# -*- coding: utf-8 -*-
"""
训练脚本：ResNet18 二分类（normal / abnormal）
默认配置优化为在类别极不均衡场景下更稳定、两类更均衡：
  1. 先冻结 backbone，只训练分类头，尽快收敛到合理判别边界；
  2. 在较早轮次解冻 backbone（默认第 5 轮），用较小学习率微调；
  3. loss 对 abnormal 使用中等权重（默认 4.0，接近样本比例），结合 WeightedRandomSampler；
  4. 使用略偏向 abnormal 的阈值（默认 0.4）计算训练/验证指标；
  5. 使用带偏差惩罚的综合分作为监控指标；
  6. AdamW + CosineAnnealingLR；
  7. CSV 日志持久化；
  8. 设备检测：MPS > CUDA > CPU。
"""

import os
import csv
import time
import argparse

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data_processing import build_dataloaders, DATASET_DIR, BATCH_SIZE, NUM_WORKERS
from model_architecture import build_model
from utils import set_seed, calculate_metrics


# ──────────────────────────────────────────────
# CSV 日志
# ──────────────────────────────────────────────
_LOG_FIELDS = [
    "epoch", "train_loss", "train_acc",
    "val_loss", "val_acc",
    "val_normal_recall", "val_abnormal_recall",
    "val_balanced_acc", "val_score",
    "lr", "elapsed_sec", "frozen",
]


def _init_log(path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=_LOG_FIELDS).writeheader()


def _append_log(path: str, row: dict) -> None:
    with open(path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=_LOG_FIELDS).writerow(row)


# ──────────────────────────────────────────────
# 监控指标：带偏差惩罚的综合分
#   score = balanced_acc - |normal - abnormal| * 0.5
#   两类差距越大扣分越多
# ──────────────────────────────────────────────
def _penalized_score(normal_r: float, abnormal_r: float) -> float:
    balanced = (normal_r + abnormal_r) / 2.0
    penalty  = abs(normal_r - abnormal_r) * 0.5
    return balanced - penalty


# ──────────────────────────────────────────────
# 冻结 / 解冻工具
# ──────────────────────────────────────────────
def freeze_backbone(model: nn.Module) -> None:
    """冻结所有层，只保留 fc（分类头）可训练。"""
    for name, param in model.named_parameters():
        param.requires_grad = ("fc" in name)


def unfreeze_all(model: nn.Module) -> None:
    """解冻全部参数。"""
    for param in model.parameters():
        param.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ──────────────────────────────────────────────
# 单轮训练
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer, device, threshold=0.35):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        probs = torch.softmax(outputs, dim=1)
        preds = (probs[:, 1] > threshold).long()
        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

    avg_loss = running_loss / len(loader)
    metrics  = calculate_metrics(torch.cat(all_labels), torch.cat(all_preds))
    return avg_loss, metrics


# ──────────────────────────────────────────────
# 单轮验证
# ──────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device, threshold=0.35):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        running_loss += loss.item()
        probs = torch.softmax(outputs, dim=1)
        preds = (probs[:, 1] > threshold).long()
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    avg_loss = running_loss / len(loader)
    metrics  = calculate_metrics(torch.cat(all_labels), torch.cat(all_preds))
    return avg_loss, metrics


# ──────────────────────────────────────────────
# 主函数
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="高原眼底图像二分类训练")
    parser.add_argument("--dataset_dir",     type=str,   default=DATASET_DIR)
    parser.add_argument("--batch_size",      type=int,   default=BATCH_SIZE)
    parser.add_argument("--epochs",          type=int,   default=60)
    parser.add_argument("--patience",        type=int,   default=10,
                        help="综合分连续无提升轮数后早停，0=不早停")
    parser.add_argument("--lr",              type=float, default=1e-4,
                        help="初始学习率（分类头），默认 1e-4")
    parser.add_argument("--unfreeze_epoch",  type=int,   default=5,
                        help="第几轮开始解冻全部参数微调 backbone，0=从不解冻")
    parser.add_argument("--dropout",         type=float, default=0.5)
    parser.add_argument("--threshold",       type=float, default=0.4,
                        help="abnormal 分类阈值，默认 0.4（略偏向召回 abnormal）")
    parser.add_argument("--abnormal_weight", type=float, default=4.0,
                        help="abnormal 损失权重，默认 4.0（约等于样本比例）")
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--save_path",       type=str,   default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--log_path",        type=str,   default="outputs/logs/training_log.csv")
    parser.add_argument("--num_workers",     type=int,   default=NUM_WORKERS)
    args = parser.parse_args()

    set_seed(args.seed)

    # ── 设备：MPS（M2）> CUDA > CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    pin_memory = torch.cuda.is_available()

    # ── 数据
    train_loader, val_loader, _, _ = build_dataloaders(
        dataset_root=args.dataset_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        use_weighted_sampler=True,
    )

    # 手动覆盖 class_weights，强力补偿 abnormal 少数类
    class_weights = torch.tensor(
        [1.0, args.abnormal_weight], dtype=torch.float32
    ).to(device)
    print(f"Class weights  — normal: {class_weights[0]:.1f},  abnormal: {class_weights[1]:.1f}")
    print(f"Threshold: {args.threshold}  |  Unfreeze at epoch: {args.unfreeze_epoch}")

    # ── 模型：强 dropout 防过拟合
    model = build_model(num_classes=2, pretrained=True, dropout=args.dropout).to(device)

    # ── 初始冻结 backbone，只训练分类头
    freeze_backbone(model)
    print(f"Backbone frozen. Trainable params: {count_trainable(model):,}")

    # ── 优化器 & 调度器（只优化可训练参数）
    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-7)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── 输出目录 & 日志
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
    _init_log(args.log_path)

    best_score        = -999.0
    epochs_no_improve = 0
    is_frozen         = True

    print(f"\n{'─'*84}")
    print(f"{'Epoch':>6} {'TrLoss':>8} {'VaLoss':>8} "
          f"{'Normal':>8} {'Abnormal':>9} {'Balanced':>9} {'Score':>7} "
          f"{'LR':>9} {'Time':>6} {'State':>8}")
    print(f"{'─'*84}")

    for epoch in range(1, args.epochs + 1):

        # ── 解冻：到达指定轮次后放开全部参数，用差分学习率重建优化器
        if is_frozen and args.unfreeze_epoch > 0 and epoch >= args.unfreeze_epoch:
            unfreeze_all(model)
            is_frozen = False
            optimizer = AdamW([
                {"params": [p for n, p in model.named_parameters() if "fc" not in n],
                 "lr": args.lr * 0.1},          # backbone 用 1/10 学习率
                {"params": [p for n, p in model.named_parameters() if "fc" in n],
                 "lr": args.lr},                 # 分类头保持原 lr
            ], weight_decay=1e-4)
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max(args.epochs - epoch + 1, 1),
                eta_min=1e-7,
            )
            print(f"\n>>> Epoch {epoch}: backbone unfrozen. "
                  f"Trainable: {count_trainable(model):,} params  "
                  f"(backbone lr={args.lr*0.1:.1e}, fc lr={args.lr:.1e})\n")

        t0 = time.time()
        train_loss, train_m = train_one_epoch(
            model, train_loader, criterion, optimizer, device, args.threshold
        )
        val_loss, val_m = validate(
            model, val_loader, criterion, device, args.threshold
        )

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        elapsed    = time.time() - t0

        normal_r   = val_m["normal_accuracy"]
        abnormal_r = val_m["abnormal_accuracy"]
        balanced   = (normal_r + abnormal_r) / 2.0
        score      = _penalized_score(normal_r, abnormal_r)
        state      = "frozen" if is_frozen else "full"

        # ── 保存最优模型（单一入口）
        is_best = score > best_score
        if is_best:
            best_score        = score
            epochs_no_improve = 0
            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            torch.save(
                {
                    "epoch":                epoch,
                    "model_state_dict":     model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_normal_recall":    normal_r,
                    "val_abnormal_recall":  abnormal_r,
                    "val_balanced_acc":     balanced,
                    "val_score":            score,
                    "val_accuracy":         val_m["accuracy"],
                    "val_f1_score":         val_m["f1_score"],
                    "threshold":            args.threshold,
                },
                args.save_path,
            )
            tag = " <- best"
        else:
            epochs_no_improve += 1
            tag = ""

        goal_tag = " [GOAL]" if (normal_r >= 0.70 and abnormal_r >= 0.70) else ""

        print(
            f"{epoch:>6} {train_loss:>8.4f} {val_loss:>8.4f} "
            f"{normal_r:>8.3f} {abnormal_r:>9.3f} {balanced:>9.3f} "
            f"{score:>7.3f} {current_lr:>9.2e} {elapsed:>5.1f}s "
            f"{state:>8}{tag}{goal_tag}"
        )

        # ── CSV 日志
        _append_log(args.log_path, {
            "epoch":               epoch,
            "train_loss":          round(train_loss, 4),
            "train_acc":           round(train_m["accuracy"], 4),
            "val_loss":            round(val_loss, 4),
            "val_acc":             round(val_m["accuracy"], 4),
            "val_normal_recall":   round(normal_r, 4),
            "val_abnormal_recall": round(abnormal_r, 4),
            "val_balanced_acc":    round(balanced, 4),
            "val_score":           round(score, 4),
            "lr":                  f"{current_lr:.2e}",
            "elapsed_sec":         round(elapsed, 1),
            "frozen":              int(is_frozen),
        })

        # ── 早停
        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"\nEarly stopping: score 连续 {args.patience} 轮无提升。")
            break

    print(f"{'─'*84}")
    print(f"训练结束。最优 score = {best_score:.4f}")
    print(f"最优模型：{args.save_path}")
    print(f"训练日志：{args.log_path}")


if __name__ == "__main__":
    main()