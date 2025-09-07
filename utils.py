import torch
import random
import numpy as np
from torch.optim.lr_scheduler import LambdaLR

def set_seed(seed):
    """设置随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
def get_device():
    """获取可用的设备"""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_lr_scheduler(optimizer, warmup_steps, d_model):
    """获取学习率调度器，使用Transformer论文中的学习率调度策略"""
    def lr_lambda(step):
        # 论文中的学习率调度公式: min(step^(-0.5), step * warmup_steps^(-1.5))
        step = max(1, step)
        return min(step ** (-0.5), step * (warmup_steps ** (-1.5)))
    
    return LambdaLR(optimizer, lr_lambda)

def accuracy(preds, labels):
    """计算准确率"""
    preds = preds.argmax(dim=1)
    return (preds == labels).float().mean().item()

def save_checkpoint(model, optimizer, epoch, path):
    """保存模型检查点"""
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
    }, path)

def load_checkpoint(model, optimizer, path):
    """加载模型检查点"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch']