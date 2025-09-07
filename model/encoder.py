import torch
import torch.nn as nn
from model.attention import MultiHeadAttention
from model.feed_forward import PositionwiseFeedForward
from config import Config

class EncoderLayer(nn.Module):
    """Transformer编码器层"""
    def __init__(self, d_model=512, n_heads=8, d_ff=2048, dropout=0.1):
        super(EncoderLayer, self).__init__()
        
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
    def forward(self, x, mask=None):
        """前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, seq_len, d_model]
            mask: 掩码张量，形状为 [batch_size, seq_len]
            
        Returns:
            输出张量，形状为 [batch_size, seq_len, d_model]
        """
        # 自注意力层
        attn_output, _ = self.self_attn(x, x, x, mask)
        
        # 前馈网络层
        output = self.feed_forward(attn_output)
        
        return output

class TransformerEncoder(nn.Module):
    """Transformer编码器"""
    def __init__(self, vocab_size, d_model=512, n_heads=8, num_layers=6, d_ff=2048, max_seq_len=512, dropout=0.1):
        super(TransformerEncoder, self).__init__()
        
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = nn.Embedding(max_seq_len, d_model)
        
        # 编码器层堆叠
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        """前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, seq_len]
            mask: 掩码张量，形状为 [batch_size, seq_len]
            
        Returns:
            输出张量，形状为 [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        device = x.device
        
        # 词嵌入
        x = self.embedding(x)  # [batch_size, seq_len, d_model]
        
        # 位置编码
        positions = torch.arange(0, seq_len, device=device).unsqueeze(0)  # [1, seq_len]
        pos_embed = self.pos_encoding(positions)  # [1, seq_len, d_model]
        
        # 词嵌入 + 位置编码
        x = self.dropout(x + pos_embed)
        x = self.layer_norm(x)
        
        # 通过编码器层
        for layer in self.layers:
            x = layer(x, mask)
            
        return x