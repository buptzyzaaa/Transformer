import torch
import torch.nn as nn
from config import Config

class PositionwiseFeedForward(nn.Module):
    """位置前馈网络"""
    def __init__(self, d_model=512, d_ff=2048, dropout=0.1):
        super(PositionwiseFeedForward, self).__init__()
        
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        self.activation = nn.GELU()  
        
    def forward(self, x):
        """前向传播
        Args:
            x: 输入张量，形状为 [batch_size, seq_len, d_model]
        Returns:
            输出张量，形状为 [batch_size, seq_len, d_model]
        """
        residual = x
        
        x = self.activation(self.w_1(x))
        x = self.dropout(self.w_2(x))
        x = self.layer_norm(x + residual)
        
        return x