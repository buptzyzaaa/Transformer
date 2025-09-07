import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from config import Config
from model.model import get_model
from data.dataset import get_dataloader
from utils import set_seed, get_device, load_checkpoint, accuracy

def evaluate():
    # 设置随机种子
    set_seed(Config.seed)
    
    # 获取设备
    device = get_device()
    print(f"Using device: {device}")
    
    # 获取数据加载器
    test_dataloader = get_dataloader(split="test", batch_size=Config.batch_size)
    
    # 获取模型
    model = get_model().to(device)
    
    # 加载最佳模型
    model_path = os.path.join(Config.save_path, "best_model.pth")
    if os.path.exists(model_path):
        epoch = load_checkpoint(model, None, model_path)
        print(f"Loaded model from epoch {epoch+1}")
    else:
        print("No saved model found. Using randomly initialized model.")
    
    # 定义损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 评估模式
    model.eval()
    test_loss = 0.0
    test_acc = 0.0
    test_steps = 0
    
    # 收集预测和真实标签
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(test_dataloader, desc="Evaluating"):
            # 获取数据
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            # 前向传播
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            # 更新统计
            test_loss += loss.item()
            test_acc += accuracy(logits, labels)
            test_steps += 1
            
            # 收集预测和标签
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # 计算平均损失和准确率
    test_loss /= test_steps
    test_acc /= test_steps
    
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    
    # 转换为numpy数组
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # 打印分类报告
    target_names = ["World", "Sports", "Business", "Sci/Tech"]  # AG News的类别
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=target_names, yticklabels=target_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    
    # 创建保存目录
    os.makedirs(Config.save_path, exist_ok=True)
    plt.savefig(os.path.join(Config.save_path, "confusion_matrix.png"))
    plt.close()
    
    return test_acc

if __name__ == "__main__":
    evaluate()