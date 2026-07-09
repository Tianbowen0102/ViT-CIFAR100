"""
ViT + CIFAR-100 — 数据加载模块（PNG 目录格式）
=================================================
适配 cifar2png 格式：train/<超类>/<细类>/<图片>.png
自动划分 train/val/test，图像 Resize 到 224×224 适配 ViT。
"""

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image

# ═══════ 路径配置 ═══════
DATA_DIR = Path(__file__).resolve().parent / "data" / "cifar100" / "cifar100"
TRAIN_DIR = DATA_DIR / "train"

# ImageNet 标准化参数（ViT 预训练使用）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class CIFAR100PNGDataset(Dataset):
    """从 PNG 目录结构加载 CIFAR-100，自动按细类（100类）打标签"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)

        return img, label


def collect_images(train_dir):
    """
    遍历 train/<超类>/<细类>/ 目录，收集所有图片路径并分配标签。

    Returns
    -------
    image_paths : list[Path]
    labels : list[int]
    class_names : list[str]  （100 个细类名）
    """
    class_dirs = sorted(train_dir.glob("*/*"))  # 两级目录: 超类/细类
    class_dirs = [d for d in class_dirs if d.is_dir()]

    image_paths = []
    labels = []
    class_names = []

    print(f"扫描目录: {train_dir}")
    print(f"  超类数: {len(set(d.parent.name for d in class_dirs))}")
    print(f"  细类数: {len(class_dirs)}")

    for class_idx, class_dir in enumerate(class_dirs):
        class_name = f"{class_dir.parent.name}/{class_dir.name}"  # 如 aquatic_mammals/beaver
        class_names.append(class_name)

        png_files = sorted(class_dir.glob("*.png"))
        for png_path in png_files:
            image_paths.append(png_path)
            labels.append(class_idx)

        if class_idx < 5 or class_idx >= len(class_dirs) - 1:
            print(f"  [{class_idx:3d}] {class_name}: {len(png_files)} 张")

    print(f"  总图片数: {len(image_paths)}")
    return image_paths, labels, class_names


def get_transforms(train=True):
    """训练/验证的数据增强"""
    if train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def get_dataloaders(batch_size=64, num_workers=4, val_ratio=0.1):
    """
    主入口：返回训练/验证/测试 DataLoader。

    train/ 用于训练+验证（内部划分），test/ 用于独立测试。

    Returns
    -------
    train_loader, val_loader, test_loader
    num_classes : int
    """
    print(f"\n加载 CIFAR-100 PNG 数据集...")

    # ─── 训练集：从 train/ 目录加载 ───
    train_paths, train_labels, class_names = collect_images(TRAIN_DIR)
    num_classes = len(class_names)

    # 划分 train / val（先算索引，再建 Dataset）
    n_total = len(train_paths)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    gen = torch.Generator().manual_seed(42)
    indices = torch.randperm(n_total, generator=gen).tolist()
    train_indices = indices[:n_train]
    val_indices = indices[n_train:]

    train_split = Subset(
        CIFAR100PNGDataset(train_paths, train_labels, get_transforms(train=True)),
        train_indices,
    )
    val_split = Subset(
        CIFAR100PNGDataset(train_paths, train_labels, get_transforms(train=False)),
        val_indices,
    )

    # ─── 测试集：从 test/ 目录加载 ───
    test_dir = DATA_DIR / "test"
    test_paths, test_labels, _ = collect_images(test_dir)

    # 构建类名→标签映射，确保 test 标签与 train 一致
    class_to_label = {name: idx for idx, name in enumerate(class_names)}

    # 对 test 中的图片按类名重新打标签
    test_paths_mapped = []
    test_labels_mapped = []
    skipped = 0
    for p, lbl in zip(test_paths, test_labels):
        # 从路径重建类名: train/<超类>/<细类>/xxx.png → 超类/细类
        class_name = f"{p.parent.parent.name}/{p.parent.name}"
        if class_name in class_to_label:
            test_paths_mapped.append(p)
            test_labels_mapped.append(class_to_label[class_name])
        else:
            skipped += 1

    if skipped:
        print(f"  注: test 中有 {skipped} 张图片的类别不在 train 中，已跳过")

    test_ds = CIFAR100PNGDataset(test_paths_mapped, test_labels_mapped,
                                 get_transforms(train=False))

    print(f"\n数据集划分:")
    print(f"  训练集: {n_train}, 验证集: {n_val}, 测试集: {len(test_ds)}")
    print(f"  类别数: {num_classes}")

    train_loader = DataLoader(train_split, batch_size=batch_size, shuffle=True,
                              pin_memory=True, num_workers=num_workers)
    val_loader = DataLoader(val_split, batch_size=batch_size, shuffle=False,
                            pin_memory=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             pin_memory=True, num_workers=num_workers)

    return train_loader, val_loader, test_loader, num_classes


# ═══════ 自测 ═══════
if __name__ == "__main__":
    print("=" * 50)
    print("测试 CIFAR-100 PNG 数据加载")
    print("=" * 50)

    train_loader, val_loader, test_loader, num_classes = get_dataloaders(batch_size=32)

    for batch in train_loader:
        imgs, labels = batch
        print(f"\nBatch 图像 shape: {imgs.shape}")
        print(f"Batch 标签 shape: {labels.shape}")
        print(f"图像值范围: [{imgs.min():.2f}, {imgs.max():.2f}]")
        print(f"标签范围: [{labels.min()}, {labels.max()}]")
        print(f"数据加载通过")
        break
