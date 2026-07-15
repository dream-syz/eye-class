# -*- coding: utf-8 -*-
"""
单张眼底图像预测：输入 image_path，输出类别（normal/abnormal）及概率
"""

import argparse
import torch
from torchvision import transforms
from PIL import Image
from model_architecture import build_model

# 与 data_processing 一致
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASS_NAMES = ["normal", "abnormal"]
IMG_SIZE = 224


def get_inference_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def predict(image_path: str, checkpoint_path: str = "best_model.pth", device=None):
    """
    对单张图像进行预测。
    Returns:
        class_name: "normal" 或 "abnormal"
        prob_normal: P(normal)
        prob_abnormal: P(abnormal)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = get_inference_transform()
    img = Image.open(image_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    threshold = ckpt.get("threshold", 0.5)  # 与训练时一致，旧 checkpoint 无则 0.5
    use_dropout = "fc.1.weight" in state
    model = build_model(num_classes=2, dropout=0.3 if use_dropout else 0)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
    # 使用与训练/验证相同的阈值
    pred = 1 if float(probs[1]) > threshold else 0
    return CLASS_NAMES[pred], float(probs[0]), float(probs[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_path", type=str, help="输入图像路径")
    parser.add_argument("--checkpoint", type=str, default="best_model.pth")
    args = parser.parse_args()
    class_name, prob_normal, prob_abnormal = predict(args.image_path, args.checkpoint)
    print(f"Prediction: {class_name}")
    print(f"P(normal):  {prob_normal:.4f}")
    print(f"P(abnormal): {prob_abnormal:.4f}")


if __name__ == "__main__":
    main()
