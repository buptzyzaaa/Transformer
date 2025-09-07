# 模型和训练的配置参数

class Config:
    # 数据参数
    max_seq_length = 128  # 序列最大长度
    batch_size = 32       # 批次大小
    num_workers = 2       # 数据加载线程数
    
    # 模型参数
    vocab_size = 30000    # 词表大小
    d_model = 512         # 模型维度
    n_heads = 8           # 注意力头数
    num_layers = 6        # Transformer层数
    d_ff = 2048           # 前馈网络维度
    dropout = 0.1         # Dropout比例
    num_classes = 4       # AG News数据集的类别数
    
    # 训练参数
    epochs = 10           # 训练轮数
    learning_rate = 1e-4  # 学习率
    weight_decay = 1e-4   # 权重衰减
    warmup_steps = 4000   # 预热步数
    clip_grad_norm = 1.0  # 梯度裁剪
    
    # 其他参数
    seed = 42             # 随机种子
    save_path = "./checkpoints"  # 模型保存路径
    device = "cuda"       # 训练设备，如果没有GPU则设为"cpu"