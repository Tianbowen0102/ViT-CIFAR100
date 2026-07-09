# ViT + CIFAR-100：Vision Transformer 图像分类

> 用预训练 Vision Transformer 对 CIFAR-100 进行图像分类，展示 Transformer 在视觉中的迁移学习能力。

---

## 🎯 做什么？

判断一张图片属于 100 个类别中的哪一类。

```
输入: 🐕                  输入: 🚗
  ↓                        ↓
ViT-Small (21.7M params)  ViT-Small
  ↓                        ↓
"狗" (53)                "车" (58)
```

---

## 🧠 方法核心

### ViT 原理：把图片当句子读

```
图片 224×224×3
  → 切成 14×14 = 196 个 16×16 个小块
  → 每块压平成一个"视觉词向量"
  → 加上位置编码（让模型知道每块在哪）
  → Transformer Encoder（自注意力，所有块互相"看"）
  → 分类头 → 100 个类别
```

**CNN vs ViT**：CNN 像用放大镜一片一片看；ViT 像退后一步，同时看所有区域的关系。

### 迁移学习策略

```
阶段 0：预训练（ImageNet 上完成，我们直接复用）
  120 万张图，1000 类 → ViT 学会通用视觉特征

阶段 1：冻结 backbone 训练分类头（我们做的）
  21.7M 参数不动，仅训练 12K 参数（0.1%）
  → 在 CIFAR-100 上快速适应新任务
```

**为什么只训练 0.1% 参数就够了？** 预训练 ViT 已经学会了识别边缘、纹理、形状——这些都是通用的。分类头只需学会"把这些特征映射到 CIFAR-100 的 100 个类别"。

---

## 📊 核心结果

| 指标 | 值 | 说明 |
|------|------|------|
| **Top-1 Accuracy** | **81.81%** | 最可能的答案是否正确 |
| **Top-5 Accuracy** | **97.75%** | 正确答案是否在前 5 名中 |
| F1-Score (macro) | 0.818 | 100 类的平均 F1 |
| 训练参数量 | 12,320 | 仅总参数的 0.06% |
| 模型总参数量 | 21,700,000 | ViT-Small (timm) |
| 训练时间 | ~6 分钟 / 10 epoch | RTX 5060 Laptop |
| 推理速度 | 1.86 ms/张 | — |

### 训练曲线

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|----------|---------|
| 1 | 1.156 | 66.4% | 0.674 | 78.4% |
| 5 | 0.572 | 81.8% | 0.568 | 80.3% |
| 10 | **0.505** | **84.1%** | **0.550** | **81.0%** |

---

## 🏗️ 项目架构（4 文件设计）

| 文件 | 职责 | 亮点 |
|------|------|------|
| `dataset.py` | PNG 格式 CIFAR-100 加载，train/val/test 划分 | 自定义 Dataset 适配非标准目录结构 |
| `model.py` | timm 库加载预训练 ViT，替换分类头 | 支持冻结/解冻切换，参数量统计 |
| `train.py` | 两阶段训练 + 混合精度 + 早停 | Trainer 类可复用到其他分类项目 |
| `evaluate.py` | Top-1/Top-5/F1 + 推理速度 + 训练曲线绘制 | sklearn 指标 + matplotlib 可视化 |

---

## 🚀 运行

```bash
cd ViT/ViT-CIFAR100

# 阶段 1：仅训练分类头（推荐，6 分钟）
python train.py --skip_stage2 --stage1_epochs 10

# 完整两阶段（分类头 + 全参数微调）
python train.py --stage1_epochs 10 --stage2_epochs 5

# 评估
python evaluate.py

# 可选模型
python train.py --model_name vit_tiny_patch16_224   # 5.7M 参数，更快
python train.py --model_name vit_base_patch16_224   # 86.6M 参数，更准
```

---

## 📁 输出

| 文件 | 内容 |
|------|------|
| `outputs/vit_small_patch16_224_best.pth` | 训练最佳权重 |
| `outputs/vit_small_patch16_224_history.json` | 逐 epoch 的 loss/acc |
| `outputs/vit_small_patch16_224_metrics.json` | Top-1/Top-5/F1 指标 |
| `outputs/training_curves.png` | 训练曲线图 |

---

## 🔑 技术要点

| 技术 | 作用 |
|------|------|
| **迁移学习** | 预训练 ViT → CIFAR-100，避免从头训练 |
| **参数冻结** | 只训练分类头，防止小数据集过拟合 |
| **混合精度 (AMP)** | float16 加速推理，节省显存 |
| **AdamW** | Adam + 权重衰减，当前最常用的优化器 |
| **CosineAnnealingLR** | 学习率余弦衰减，平滑收敛 |
| **Early Stopping** | 5 epoch 不涨就停，防止过拟合 |
| **数据增强** | RandomCrop + Flip + ColorJitter，扩充 32×32 小图 |

---

## 📖 详细讲解

参见同目录下的 [入门讲解.md](./入门讲解.md)，含 ViT 原理图文讲解 + 核心概念速查表。
