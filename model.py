"""
ViT + CIFAR-100 — 模型定义
============================
使用 timm 库加载预训练 Vision Transformer，替换分类头为 100 类。
"""

import os
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# HuggingFace 镜像（国内加速）
if "HF_ENDPOINT" not in os.environ:
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import torch.nn as nn
import timm


def count_parameters(model):
    """返回 (总参数量, 可训练参数量)"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def create_vit_model(model_name="vit_small_patch16_224", num_classes=100,
                     pretrained=True, freeze_backbone=True):
    """
    创建 Vision Transformer 模型。

    Parameters
    ----------
    model_name : str
        timm 模型名: vit_small_patch16_224 (轻量) 或 vit_base_patch16_224 (标准)
    num_classes : int
        分类类别数（CIFAR-100 = 100）
    pretrained : bool
        是否加载 ImageNet 预训练权重
    freeze_backbone : bool
        是否冻结 backbone（仅训练分类头）

    Returns
    -------
    model : nn.Module
    """
    print(f"\n加载预训练模型: {model_name}")
    model = timm.create_model(
        model_name, pretrained=pretrained, num_classes=num_classes,
    )

    if freeze_backbone:
        print("  冻结 backbone，仅训练分类头...")
        for name, param in model.named_parameters():
            # 只解冻 head / classifier
            if "head" not in name:
                param.requires_grad = False

    total, trainable = count_parameters(model)
    frozen = total - trainable
    print(f"  总参数量: {total:,}")
    print(f"  可训练:   {trainable:,} ({trainable / total * 100:.1f}%)")
    print(f"  已冻结:   {frozen:,}")

    return model


# ═══════ 自测 ═══════
if __name__ == "__main__":
    print("=" * 50)
    print("ViT 模型自测")
    print("=" * 50)

    # 测试小模型（更快下载）
    model = create_vit_model(
        "vit_small_patch16_224", num_classes=100,
        pretrained=True, freeze_backbone=True,
    )

    # 前向传播测试
    dummy = torch.randn(2, 3, 224, 224)
    model.eval()
    with torch.no_grad():
        out = model(dummy)
    print(f"\n输入: {dummy.shape} → 输出: {out.shape}")  # (2, 100)
    print("模型通过自测 ✓")
