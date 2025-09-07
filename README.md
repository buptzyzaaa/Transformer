# Transformer 文本分类实现

本项目是对论文 "Attention Is All You Need" 中 Transformer 模型的复现，实现了一个基于 Transformer 编码器的文本分类模型，并在 AG News 数据集上进行了评估。

## 项目结构

```
.
├── data/                  # 数据处理相关代码
│   └── dataset.py         # 数据集加载和预处理
├── model/                 # 模型相关代码
│   ├── attention.py       # 注意力机制实现
│   ├── encoder.py         # Transformer 编码器实现
│   ├── feed_forward.py    # 前馈神经网络实现
│   └── model.py           # 完整的分类模型
├── train.py               # 训练脚本
├── evaluate.py            # 评估脚本
├── utils.py               # 工具函数
├── config.py              # 配置文件
├── requirements.txt       # 依赖包
└── README.md              # 项目说明
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python train.py
```

### 评估模型

```bash
python evaluate.py
```

## 实现细节

本项目实现了 Transformer 编码器的核心组件，包括：

1. 多头自注意力机制 (Multi-Head Self-Attention)
2. 位置编码 (Positional Encoding)
3. 前馈神经网络 (Feed-Forward Network)
4. 残差连接和层归一化 (Residual Connection & Layer Normalization)

在此基础上，添加了分类头（全连接层）用于文本分类任务。

## 数据集

使用 AG News 数据集，这是一个包含 4 个类别的新闻文本分类数据集。通过 Hugging Face 的 datasets 库加载。

## 参考

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Hugging Face Datasets](https://huggingface.co/datasets/ag_news)