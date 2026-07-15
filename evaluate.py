# -*- coding: utf-8 -*-
"""
在 test 集上评估模型：Accuracy, Precision, Recall, F1, Confusion Matrix, Normal/Abnormal Accuracy
"""

import argparse
import torch
from data_processing import build_dataloaders, DATASET_DIR, BATCH_SIZE, NUM_WORKERS
from model_architecture import build_model
from utils import set_seed, calculate_metrics


@torch.no_grad()
def evaluate(model, test_loader, device, threshold=0.5):
    """
    评估时使用与训练/验证一致的分类阈值（默认 0.5；若 checkpoint 中保存了 threshold 则用该值）。
    """
    model.eval()
    all_preds = []
    all_labels = []
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = (probs[:, 1] > threshold).long()
        all_preds.append(preds.cpu())
        all_labels.append(labels)
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    return calculate_metrics(all_labels, all_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/best_model.pth",
                        help="与 train.py --save_path 一致")
    parser.add_argument("--dataset_dir", type=str, default=DATASET_DIR)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num_workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    # 与 train.py 一致：MPS > CUDA > CPU
    mps_available = getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    if mps_available:
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    _, _, test_loader, _ = build_dataloaders(
        dataset_root=args.dataset_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False,
    )
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    threshold = ckpt.get("threshold", 0.5)  # 与训练/验证一致，旧 checkpoint 无则用 0.5
    print(f"Using classification threshold: {threshold}")
    use_dropout = "fc.1.weight" in state  # 新模型为 Sequential(Dropout, Linear)
    model = build_model(num_classes=2, dropout=0.3 if use_dropout else 0)
    model.load_state_dict(state, strict=True)
    model = model.to(device)

    metrics = evaluate(model, test_loader, device, threshold=threshold)
    print("=== Test Set Evaluation ===")
    print(f"Accuracy:         {metrics['accuracy']:.4f}")
    print(f"Precision (macro): {metrics['precision']:.4f}")
    print(f"Recall (macro):   {metrics['recall']:.4f}")
    print(f"F1-score (macro): {metrics['f1_score']:.4f}")
    print(f"Normal Accuracy:  {metrics['normal_accuracy']:.4f}")
    print(f"Abnormal Accuracy: {metrics['abnormal_accuracy']:.4f}")
    print("Confusion Matrix (rows=true, cols=pred):")
    print(f"  {metrics['class_names']}")
    print(metrics["confusion_matrix"])


if __name__ == "__main__":
    main()
