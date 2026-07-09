"""
ViT + CIFAR-100 — 评估与可视化模块
=====================================
测试集评估 + Top-1/Top-5 准确率 + 推理速度。
"""

import json
import time
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)

# ═══════ 路径 ═══════
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# CIFAR-100 类别名
CIFAR100_CLASSES = [
    "苹果", "水族馆鱼", "婴儿", "熊", "海狸", "床", "蜜蜂", "甲虫", "自行车", "瓶子",
    "碗", "男孩", "桥", "巴士", "蝴蝶", "骆驼", "罐", "城堡", "毛毛虫", "牛",
    "椅子", "黑猩猩", "钟", "云", "蟑螂", "沙发", "螃蟹", "鳄鱼", "杯子", "恐龙",
    "海豚", "大象", "比目鱼", "森林", "狐狸", "女孩", "仓鼠", "房子", "袋鼠", "键盘",
    "灯", "割草机", "豹", "狮子", "蜥蜴", "龙虾", "男人", "枫树", "摩托车", "山",
    "老鼠", "蘑菇", "橡树", "橙子", "兰花", "水獭", "棕榈树", "梨", "皮卡车", "松树",
    "平原", "盘子", "罂粟", "豪猪", "负鼠", "兔子", "浣熊", "鳐鱼", "路", "火箭",
    "玫瑰", "海", "海豹", "鲨鱼", "鼩鼱", "臭鼬", "摩天大楼", "蜗牛", "蛇", "蜘蛛",
    "松鼠", "有轨电车", "向日葵", "甜椒", "桌子", "坦克", "电话", "电视", "老虎", "拖拉机",
    "火车", "鳟鱼", "郁金香", "乌龟", "衣柜", "鲸鱼", "柳树", "狼", "女人", "蠕虫",
]


@torch.no_grad()
def evaluate(model, loader):
    """返回预测结果"""
    model.eval()
    all_preds, all_labels = [], []

    for imgs, labels in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = outputs.argmax(1).cpu()
        all_preds.append(preds)
        all_labels.append(labels)

    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


@torch.no_grad()
def top_k_accuracy(model, loader, k=5):
    """计算 Top-K 准确率"""
    model.eval()
    correct, total = 0, 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        outputs = model(imgs)
        _, topk = outputs.topk(k, dim=1)
        correct += (topk == labels.unsqueeze(1)).any(dim=1).sum().item()
        total += labels.size(0)

    return correct / total


def measure_inference_speed(model, loader, warmup=5, runs=30):
    """测量推理速度"""
    model.eval()
    model = model.to(DEVICE)

    for i, (imgs, _) in enumerate(loader):
        if i >= warmup:
            break
        _ = model(imgs.to(DEVICE))

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    times = []
    count = 0
    for i, (imgs, _) in enumerate(loader):
        if count >= runs:
            break
        t0 = time.perf_counter()
        _ = model(imgs.to(DEVICE))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000 / imgs.size(0))
        count += 1

    mean_t, std_t = np.mean(times), np.std(times)
    print(f"推理速度: {mean_t:.3f} ± {std_t:.3f} ms/sample")
    return mean_t, std_t


def plot_training_curves(history_path, save_path=None):
    """绘制训练曲线"""
    if not Path(history_path).exists():
        print(f"未找到 {history_path}")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        hist = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(hist["train_loss"]) + 1)

    # 标记阶段分界线
    colors = ["#2196F3", "#FF5722"]
    stage1_end = hist.get("epochs", 10)

    axes[0].plot(epochs, hist["train_loss"], color=colors[0], label="Train")
    axes[0].plot(epochs, hist["val_loss"], color=colors[1], label="Val")
    axes[0].set_title("Loss 曲线", fontsize=14, fontweight="bold")

    axes[1].plot(epochs, hist["train_acc"], color=colors[0], label="Train")
    axes[1].plot(epochs, hist["val_acc"], color=colors[1], label="Val")
    axes[1].set_title("Accuracy 曲线", fontsize=14, fontweight="bold")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = save_path or (OUTPUT_DIR / "training_curves.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"训练曲线已保存: {save_path}")


# ═══════ CLI ═══════
if __name__ == "__main__":
    import argparse
    from dataset import get_dataloaders
    from model import create_vit_model, count_parameters

    parser = argparse.ArgumentParser(description="评估 ViT + CIFAR-100")
    parser.add_argument("--model_name", type=str, default="vit_small_patch16_224")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="模型权重路径（默认 outputs/{model_name}_best.pth）")
    args = parser.parse_args()

    print(f"设备: {DEVICE}")

    # 加载数据
    _, _, test_loader, num_classes = get_dataloaders(batch_size=args.batch_size)

    # 加载模型
    print(f"\n加载模型: {args.model_name}")
    ckpt_path = args.checkpoint or (OUTPUT_DIR / f"{args.model_name}_best.pth")
    if not Path(ckpt_path).exists():
        print(f"错误: 未找到 {ckpt_path}")
        sys.exit(1)

    model = create_vit_model(args.model_name, num_classes=num_classes,
                             pretrained=False, freeze_backbone=False)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)

    total, _ = count_parameters(model)
    print(f"参数量: {total:,}")

    # 评估
    preds, labels = evaluate(model, test_loader)
    acc = accuracy_score(labels, preds)
    top5 = top_k_accuracy(model, test_loader, k=5)

    print(f"\n{'=' * 40}")
    print(f"测试集评估结果")
    print(f"{'=' * 40}")
    print(f"  Top-1 Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  Top-5 Accuracy: {top5:.4f} ({top5 * 100:.2f}%)")
    print(f"  Precision (macro): {precision_score(labels, preds, average='macro', zero_division=0):.4f}")
    print(f"  Recall (macro):    {recall_score(labels, preds, average='macro', zero_division=0):.4f}")
    print(f"  F1-Score (macro):  {f1_score(labels, preds, average='macro', zero_division=0):.4f}")

    # 推理速度
    measure_inference_speed(model, test_loader)

    # 训练曲线
    hist_path = OUTPUT_DIR / f"{args.model_name}_history.json"
    plot_training_curves(str(hist_path))

    # 保存指标
    metrics = {
        "model": args.model_name,
        "top1_accuracy": acc,
        "top5_accuracy": top5,
        "precision": float(precision_score(labels, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(labels, preds, average="macro", zero_division=0)),
        "f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    with open(OUTPUT_DIR / f"{args.model_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\n指标已保存: {args.model_name}_metrics.json")
