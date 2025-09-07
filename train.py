import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from config import Config
from model.model import get_model
from data.dataset import get_dataloader
from utils import set_seed, get_device, get_lr_scheduler, accuracy, save_checkpoint

def train():
    # 设置随机种子
    set_seed(Config.seed)
    
    # 获取设备
    device = get_device()
    print(f"Using device: {device}")
    
    # 创建保存目录
    os.makedirs(Config.save_path, exist_ok=True)
    
    # 获取数据加载器
    train_dataloader = get_dataloader(split="train", batch_size=Config.batch_size)
    val_dataloader = get_dataloader(split="test", batch_size=Config.batch_size)
    
    # 获取模型
    model = get_model().to(device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=Config.weight_decay)
    
    # 学习率调度器
    scheduler = get_lr_scheduler(optimizer, Config.warmup_steps, Config.d_model)
    
    # 训练统计
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    
    # 训练循环
    for epoch in range(Config.epochs):
        print(f"\nEpoch {epoch+1}/{Config.epochs}")
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        train_steps = 0
        
        for batch in tqdm(train_dataloader, desc="Training"):
            # 获取数据
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            # 前向传播
            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            
            # 更新统计
            train_loss += loss.item()
            train_acc += accuracy(logits, labels)
            train_steps += 1
        
        # 计算平均损失和准确率
        train_loss /= train_steps
        train_acc /= train_steps
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Accuracy: {train_acc:.4f}")
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        val_steps = 0
        
        with torch.no_grad():
            for batch in tqdm(val_dataloader, desc="Validation"):
                # 获取数据
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                
                # 前向传播
                logits = model(input_ids, attention_mask)
                loss = criterion(logits, labels)
                
                # 更新统计
                val_loss += loss.item()
                val_acc += accuracy(logits, labels)
                val_steps += 1
        
        # 计算平均损失和准确率
        val_loss /= val_steps
        val_acc /= val_steps
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.4f}")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(
                model, optimizer, epoch,
                os.path.join(Config.save_path, "best_model.pth")
            )
            print(f"Best model saved with accuracy: {best_val_acc:.4f}")
        
        # 保存最后一个epoch的模型
        save_checkpoint(
            model, optimizer, epoch,
            os.path.join(Config.save_path, "last_model.pth")
        )
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Accuracy Curves")
    
    plt.tight_layout()
    plt.savefig(os.path.join(Config.save_path, "training_curves.png"))
    plt.close()
    
    print(f"Training completed. Best validation accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train()