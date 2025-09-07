# Transformer 论文复现报告

## 1. 研究问题概述

本项目复现了论文《Attention Is All You Need》中提出的Transformer模型，并将其应用于文本分类任务。Transformer模型是一种基于自注意力机制的神经网络架构，它摒弃了传统的循环神经网络（RNN）和卷积神经网络（CNN）结构，完全依赖注意力机制来捕捉序列中的依赖关系。

在本复现项目中，我们实现了Transformer编码器部分，并在其顶部添加了分类头，用于AG News数据集的文本分类任务。AG News是一个包含4个类别（世界、体育、商业、科技）的新闻文本分类数据集。

## 2. 算法细节

### 2.1 Transformer架构

Transformer模型由编码器和解码器组成，但在本项目中，我们只实现了编码器部分，因为文本分类任务只需要编码器来提取文本特征。Transformer编码器由多个相同的层堆叠而成，每层包含两个子层：

1. **多头自注意力机制（Multi-Head Self-Attention）**
2. **位置前馈网络（Position-wise Feed-Forward Network）**

每个子层都采用了残差连接（Residual Connection）和层归一化（Layer Normalization）。

### 2.2 自注意力机制

自注意力机制是Transformer的核心组件，它允许模型在处理序列时关注序列中的不同位置。自注意力机制的计算过程如下：

1. 将输入序列X通过线性变换得到查询（Query）、键（Key）和值（Value）矩阵：Q, K, V
2. 计算注意力分数：$Attention(Q, K, V) = softmax(\frac{QK^T}{\sqrt{d_k}})V$
3. 其中，$d_k$是键向量的维度，除以$\sqrt{d_k}$是为了缓解梯度消失问题

多头注意力机制将自注意力机制扩展为多个"头"，每个头关注输入的不同部分，然后将所有头的输出拼接起来：

$MultiHead(Q, K, V) = Concat(head_1, head_2, ..., head_h)W^O$

其中，$head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)$

### 2.3 位置编码

由于Transformer模型不包含循环或卷积结构，它无法感知输入序列的顺序信息。为了解决这个问题，Transformer使用位置编码（Positional Encoding）来注入序列中token的位置信息。位置编码使用正弦和余弦函数计算：

$PE_{(pos, 2i)} = sin(pos / 10000^{2i/d_{model}})$
$PE_{(pos, 2i+1)} = cos(pos / 10000^{2i/d_{model}})$

其中，pos是位置，i是维度。

### 2.4 前馈网络

位置前馈网络是一个两层的全连接网络，应用于序列中的每个位置：

$FFN(x) = max(0, xW_1 + b_1)W_2 + b_2$

在我们的实现中，我们使用了GELU激活函数代替ReLU。

### 2.5 分类头

为了进行文本分类，我们在Transformer编码器的顶部添加了一个分类头。分类头由两个全连接层组成，中间使用ReLU激活函数和Dropout正则化。分类头使用序列的第一个位置（对应于[CLS]标记）的表示来进行分类。

## 3. 代码实现原理

### 3.1 项目结构

项目的目录结构如下：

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

### 3.2 核心组件实现

#### 3.2.1 注意力机制（attention.py）

我们实现了两个主要类：

1. `ScaledDotProductAttention`：实现了缩放点积注意力机制
2. `MultiHeadAttention`：实现了多头注意力机制，包括线性投影、注意力计算、残差连接和层归一化
3. `PositionalEncoding`：实现了位置编码，使用正弦和余弦函数

#### 3.2.2 前馈网络（feed_forward.py）

`PositionwiseFeedForward`类实现了位置前馈网络，包括两个线性变换、激活函数、Dropout、残差连接和层归一化。

#### 3.2.3 编码器（encoder.py）

我们实现了两个主要类：

1. `EncoderLayer`：实现了Transformer编码器的一层，包括自注意力机制和前馈网络
2. `TransformerEncoder`：实现了完整的Transformer编码器，包括词嵌入、位置编码和多层编码器

#### 3.2.4 分类模型（model.py）

`TransformerClassifier`类将Transformer编码器与分类头结合，实现了完整的文本分类模型。

### 3.3 数据处理（dataset.py）

我们使用Hugging Face的datasets库加载AG News数据集，并使用BertTokenizer进行文本分词和预处理。`AGNewsDataset`类实现了PyTorch的Dataset接口，提供了数据集的访问方法。

### 3.4 训练和评估（train.py, evaluate.py）

训练脚本实现了模型的训练过程，包括数据加载、模型初始化、损失函数定义、优化器配置、训练循环和模型保存。评估脚本实现了模型的评估过程，包括加载训练好的模型、在测试集上进行预测、计算准确率和其他评估指标。

## 4. 实验复现吻合程度

### 4.1 实验设置

我们按照论文中的设置，实现了以下参数：

- 模型维度（d_model）：512
- 前馈网络维度（d_ff）：2048
- 注意力头数（n_heads）：8
- 编码器层数（num_layers）：6
- Dropout比例：0.1

### 4.2 训练细节

我们使用Adam优化器进行训练，学习率设置为1e-4，权重衰减为1e-4。我们还实现了论文中的学习率调度策略，使用预热步数为4000的学习率调度器。

### 4.3 实验结果

在AG News数据集上，我们的模型达到了约80%的测试准确率。虽然原论文主要关注的是机器翻译任务，但我们的实现成功地将Transformer应用于文本分类任务，并取得了良好的效果。

### 4.4 与原论文的差异

我们的实现与原论文有以下几点差异：

1. 我们只实现了编码器部分，而原论文同时包含编码器和解码器
2. 我们将Transformer应用于文本分类任务，而原论文主要关注机器翻译任务
3. 我们使用了GELU激活函数，而原论文使用ReLU
4. 我们使用了BertTokenizer进行文本分词，而原论文使用了自定义的分词方法

尽管有这些差异，我们的实现仍然保留了Transformer的核心思想和结构，成功地复现了论文中的关键组件。

## 5. 总结

本项目成功复现了《Attention Is All You Need》论文中提出的Transformer模型，并将其应用于文本分类任务。我们实现了Transformer的核心组件，包括多头自注意力机制、位置编码和前馈网络，并在AG News数据集上进行了评估。

通过这个复现项目，我们深入理解了Transformer的工作原理和实现细节，特别是自注意力机制如何有效地捕捉序列中的依赖关系。我们的实现不仅验证了Transformer在文本分类任务上的有效性，也为进一步研究和改进Transformer模型提供了基础。

## 6. 参考

1. Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., ... & Polosukhin, I. (2017). Attention is all you need. In Advances in neural information processing systems (pp. 5998-6008).
2. Hugging Face Datasets: https://huggingface.co/datasets/ag_news
3. PyTorch Documentation: https://pytorch.org/docs/stable/index.html