import torch
import torch.nn as nn
from model.encoder import TransformerEncoder
from config import Config

class TransformerClassifier(nn.Module):
    """基于Transformer编码器的文本分类模型"""
    def __init__(self, vocab_size, num_classes, d_model=512, n_heads=8, num_layers=6, d_ff=2048, max_seq_len=512, dropout=0.1):
        super(TransformerClassifier, self).__init__()
        
        # Transformer编码器
        self.encoder = TransformerEncoder(
            vocab_size=vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            dropout=dropout
        )
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_classes)
        )
        
    def forward(self, input_ids, attention_mask=None):
        """前向传播
        Args:
            input_ids: 输入ID张量，形状为 [batch_size, seq_len]
            attention_mask: 注意力掩码张量，形状为 [batch_size, seq_len] 
        Returns:
            logits: 分类logits，形状为 [batch_size, num_classes]
        """
        # 通过编码器获取序列表示
        # encoder_output shape: [batch_size, seq_len, d_model]
        encoder_output = self.encoder(input_ids, attention_mask)
        
        # 使用[CLS]标记（第一个位置）的表示进行分类
        # cls_output shape: [batch_size, d_model]
        cls_output = encoder_output[:, 0, :]
        
        # 通过分类头获取logits
        # logits shape: [batch_size, num_classes]
        logits = self.classifier(cls_output)
        
        return logits

def get_model():
    """获取模型实例"""
    model = TransformerClassifier(
        vocab_size=Config.vocab_size,
        num_classes=Config.num_classes,
        d_model=Config.d_model,
        n_heads=Config.n_heads,
        num_layers=Config.num_layers,
        d_ff=Config.d_ff,
        max_seq_len=Config.max_seq_length,
        dropout=Config.dropout
    )
    return model