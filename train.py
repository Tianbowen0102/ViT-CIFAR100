"""
ViT + CIFAR-100 — 训练模块
============================
两阶段训练：
  阶段 1: 冻结 backbone，仅训练分类头（快速收敛）
  阶段 2: 解冻全部，低学习率微调（提升精度）

支持混合精度、早停、checkpoint。
"""

import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast

# ═══════ 路径配置 ═══════
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Trainer:
    """
    图像分类训练器 — 支持两阶段训练、混合精度、早停。
    """

    def __init__(self, model, train_loader, val_loader, name="vit",
                 epochs=10, lr=1e-3, weight_decay=1e-4, patience=5):
        self.model = model.to(DEVICE)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.name = name
        self.epochs = epochs
        self.patience = patience

        self.criterion = nn.CrossEntropyLoss()
        self.use_amp = DEVICE.type == "cuda"
        self.scaler = GradScaler("cuda") if self.use_amp else None

        self.history = {
            "name": name, "epochs": epochs, "lr": lr, "device": str(DEVICE),
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
        }

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0

        self._create_optimizer(lr, weight_decay)

    def _create_optimizer(self, lr, weight_decay):
        self.optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.epochs,
        )

    def _train_one_epoch(self):
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in self.train_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast("cuda"):
                    outputs = self.model(imgs)
                    loss = self.criterion(outputs, labels)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        return total_loss / total, correct / total

    @torch.no_grad()
    def _validate(self):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in self.val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)

            total_loss += loss.item() * imgs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += imgs.size(0)

        return total_loss / total, correct / total

    def train_stage(self, stage_name=""):
        """执行一个训练阶段，返回最佳验证准确率"""
        print(f"\n{'─' * 40}")
        print(f"训练阶段: {stage_name}")
        print(f"Epochs: {self.epochs} | Patience: {self.patience}")
        print(f"{'─' * 40}")

        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        stage_start = time.time()

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self._train_one_epoch()
            val_loss, val_acc = self._validate()
            self.scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            lr_now = self.optimizer.param_groups[0]["lr"]
            better = "↑" if val_acc > self.best_val_acc else " "

            print(f"Epoch {epoch:3d}/{self.epochs} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                  f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} {better} | "
                  f"LR: {lr_now:.2e} | {time.time() - t0:.1f}s")

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.patience_counter = 0
                torch.save(self.model.state_dict(),
                           OUTPUT_DIR / f"{self.name}_best.pth")
            else:
                self.patience_counter += 1

            if self.patience_counter >= self.patience:
                print(f"\n早停 — {self.patience} 轮未提升")
                break

        elapsed = time.time() - stage_start
        print(f"阶段完成 — 最佳 Val Acc: {self.best_val_acc:.4f} (Epoch {self.best_epoch}) "
              f"用时: {elapsed:.0f}s")

        return self.best_val_acc

    def unfreeze_all(self, lr=1e-5):
        """解冻所有参数，降低学习率用于微调"""
        print(f"\n解冻所有参数，设置 LR={lr:.1e}...")
        for param in self.model.parameters():
            param.requires_grad = True

        total, trainable = (sum(p.numel() for p in self.model.parameters()),
                            sum(p.numel() for p in self.model.parameters() if p.requires_grad))
        print(f"  可训练参数: {trainable:,} / {total:,}")

        self._create_optimizer(lr, weight_decay=1e-4)


# ═══════ CLI ═══════
if __name__ == "__main__":
    import argparse
    from dataset import get_dataloaders
    from model import create_vit_model, count_parameters

    parser = argparse.ArgumentParser(description="训练 ViT + CIFAR-100")
    parser.add_argument("--model_name", type=str, default="vit_small_patch16_224",
                        choices=["vit_small_patch16_224", "vit_base_patch16_224",
                                 "vit_tiny_patch16_224"])
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--stage1_epochs", type=int, default=10)
    parser.add_argument("--stage2_epochs", type=int, default=5)
    parser.add_argument("--stage1_lr", type=float, default=1e-3)
    parser.add_argument("--stage2_lr", type=float, default=1e-5)
    parser.add_argument("--skip_stage2", action="store_true",
                        help="跳过微调阶段（仅训练分类头）")
    args = parser.parse_args()

    print(f"设备: {DEVICE}")

    # 加载数据
    train_loader, val_loader, test_loader, num_classes = get_dataloaders(
        batch_size=args.batch_size,
    )

    # 创建模型
    model = create_vit_model(
        args.model_name, num_classes=num_classes,
        pretrained=True, freeze_backbone=True,
    )

    # ─── 阶段 1: 训练分类头 ───
    trainer = Trainer(
        model, train_loader, val_loader, name=args.model_name,
        epochs=args.stage1_epochs, lr=args.stage1_lr, patience=5,
    )
    trainer.train_stage("阶段 1 — 训练分类头（backbone 冻结）")

    # ─── 阶段 2: 微调全部 ───
    if not args.skip_stage2:
        # 加载阶段 1 最佳权重
        ckpt = OUTPUT_DIR / f"{args.model_name}_best.pth"
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))

        trainer.unfreeze_all(lr=args.stage2_lr)
        trainer.epochs = args.stage2_epochs
        trainer.patience = 3
        trainer.train_stage("阶段 2 — 全局微调（全参数）")

    # 保存训练历史
    with open(OUTPUT_DIR / f"{args.model_name}_history.json", "w", encoding="utf-8") as f:
        json.dump(trainer.history, f, indent=2, ensure_ascii=False)

    print(f"\n训练完成！输出目录: {OUTPUT_DIR}")
