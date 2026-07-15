# -*- coding: utf-8 -*-
"""
数据预处理：自动划分 train/val/test，构建 DataLoader
"""

import shutil
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image


# 数据根目录：若原始数据在 data/ 下则用 "data"，若在项目根目录则用 "."
DATA_DIR = "data"
# 划分后输出目录
DATASET_DIR = "dataset"
# 类别名与索引：0=normal, 1=abnormal
CLASS_NAMES = ["normal", "abnormal"]
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4
PIN_MEMORY = True

# ImageNet 标准化（ResNet 预训练用）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _label_map_imagefolder_to_01(y: int) -> int:
    """ImageFolder 按字母序 abnormal=0, normal=1；转为 0=normal, 1=abnormal，供 DataLoader 多进程 pickle 使用。"""
    return 1 - y


# 常见图像扩展名
_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_train_transform():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15)),
    ])


def get_train_transform_abnormal():
    """abnormal 类别专用：更强的 RandomRotation、RandomAffine、ColorJitter"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),  # 更大角度
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            shear=10,
        ),
        transforms.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_test_transform():
    """验证/测试集：仅 Resize + 标准化"""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class FundusTrainDataset(Dataset):
    """
    训练集：normal 用默认增强，abnormal 用更强增强（RandomRotation/RandomAffine/ColorJitter）。
    保证 .samples 为 [(path, label), ...]，供 WeightedRandomSampler 与 class_weights 使用。
    """
    def __init__(self, root_dir):
        root_dir = Path(root_dir)
        self.samples = []  # (path_str, label), label: 0=normal, 1=abnormal
        for idx, cls_name in enumerate(CLASS_NAMES):
            d = root_dir / cls_name
            if not d.exists():
                continue
            for f in d.iterdir():
                if f.is_file() and f.suffix.lower() in _IMG_EXTENSIONS:
                    self.samples.append((str(f), idx))
        self.transform_normal = get_train_transform()
        self.transform_abnormal = get_train_transform_abnormal()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        transform = self.transform_abnormal if label == 1 else self.transform_normal
        return transform(img), label


def split_dataset(
    data_root: str = DATA_DIR,
    output_root: str = DATASET_DIR,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """
    将 data_root 下的 normal/ 与 abnormal/ 按比例划分到 output_root 的
    train / val / test 目录中。
    """
    import random
    random.seed(seed)

    data_root = Path(data_root)
    output_root = Path(output_root)
    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            (output_root / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in CLASS_NAMES:
        src_dir = data_root / cls
        if not src_dir.exists():
            raise FileNotFoundError(f"目录不存在: {src_dir}")
        # 只取常见图像格式
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        files = [
            f for f in src_dir.iterdir()
            if f.is_file() and f.suffix.lower() in exts
        ]
        random.shuffle(files)
        n = len(files)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        n_test = n - n_train - n_val

        splits = [
            (files[:n_train], "train"),
            (files[n_train : n_train + n_val], "val"),
            (files[n_train + n_val :], "test"),
        ]
        for file_list, split_name in splits:
            for f in file_list:
                dst = output_root / split_name / cls / f.name
                shutil.copy2(f, dst)

    print(f"划分完成: {output_root}")
    for split in ["train", "val", "test"]:
        n_normal = len(list((output_root / split / "normal").iterdir()))
        n_abnormal = len(list((output_root / split / "abnormal").iterdir()))
        print(f"  {split}: normal={n_normal}, abnormal={n_abnormal}")


def get_class_weights_and_sampler(dataset):
    """
    根据类别样本数计算 class_weights，并生成 WeightedRandomSampler。
    支持 ImageFolder 或 FundusTrainDataset（均有 .samples: [(path, label), ...]）。
    """
    targets = [s[1] for s in dataset.samples]
    class_counts = torch.bincount(torch.tensor(targets))
    total = len(targets)
    # 每个样本的权重 = 1 / (该类样本数)，这样每类被采到的次数趋于平衡
    weights = 1.0 / class_counts.float()
    sample_weights = torch.tensor([weights[t] for t in targets])
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    # class_weights 用于 Loss：0=normal=1.0, 1=abnormal=n_normal/n_abnormal
    w_normal = 1.0
    w_abnormal = class_counts[0].float().item() / max(class_counts[1].float().item(), 1)
    class_weights = torch.tensor([w_normal, w_abnormal], dtype=torch.float32)
    return class_weights, sampler


def build_dataloaders(
    dataset_root: str = DATASET_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    pin_memory: bool = None,
    use_weighted_sampler: bool = True,
):
    """
    构建 train / val / test DataLoader。
    train 使用 WeightedRandomSampler 缓解类别不平衡；
    同时返回 class_weights 供 CrossEntropyLoss 使用。
    pin_memory 默认仅在 CUDA 下为 True，避免 MPS/CPU 时的警告。
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    dataset_root = Path(dataset_root)
    # 训练集：abnormal 用更强增强（RandomRotation/RandomAffine/ColorJitter）
    train_dataset = FundusTrainDataset(dataset_root / "train")
    val_dataset = ImageFolder(
        str(dataset_root / "val"),
        transform=get_val_test_transform(),
        target_transform=_label_map_imagefolder_to_01,
    )
    test_dataset = ImageFolder(
        str(dataset_root / "test"),
        transform=get_val_test_transform(),
        target_transform=_label_map_imagefolder_to_01,
    )

    class_weights, train_sampler = get_class_weights_and_sampler(train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler if use_weighted_sampler else None,
        shuffle=(not use_weighted_sampler),
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader, class_weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DATA_DIR,
                        help="原始数据目录，内含 normal/ 与 abnormal/")
    parser.add_argument("--output_dir", type=str, default=DATASET_DIR,
                        help="划分后输出目录")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_dataset(
        data_root=args.data_dir,
        output_root=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
