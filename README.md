# 基于眼底图像分析的高原人体适应性识别

二分类：**normal** / **abnormal**，使用 ResNet18 迁移学习，并针对类别不平衡（normal ≈ 3.7× abnormal）做了 WeightedRandomSampler + 类别权重处理。

## 环境

- Python 3.9+
- 推荐使用虚拟环境做包隔离（项目内已提供 `venv/`）：

```bash
# 创建并激活虚拟环境（若尚未创建）
python3 -m venv venv
source venv/bin/activate   # Linux/macOS
# 或 Windows: venv\Scripts\activate

# 在 venv 中安装依赖
pip install -r requirements.txt
```

## 数据准备

- 将眼底图像按类别放入两个文件夹：
  - `data/normal/`：正常
  - `data/abnormal/`：异常
- 若你的数据已在项目根目录的 `normal/` 与 `abnormal/` 下，可直接用 `--data_dir .` 划分。

## 运行步骤

### 1. 安装依赖（在虚拟环境 venv 中）

```bash
# 进入项目目录并激活 venv
cd eye-class
source venv/bin/activate   # Linux/macOS

# 安装依赖（已安装可跳过）
pip install -r requirements.txt
```

### 2. 自动划分数据（70% train / 20% val / 10% test）

**请先激活 venv**（`source venv/bin/activate`），再执行：

数据在 `data/` 下时：

```bash
python data_processing.py
```

数据在项目根目录的 `normal/`、`abnormal/` 下时：

```bash
python data_processing.py --data_dir . --output_dir dataset
```

划分后会得到 `dataset/train/`、`dataset/val/`、`dataset/test/`，每级下含 `normal/` 与 `abnormal/`。

### 3. 训练模型

```bash
python train.py
```

若你的硬件配置为 **RTX A5000 + 8 核 / 16 线程 CPU（2.5GHz 左右）**，推荐直接使用如下命令，以更充分利用 GPU 和 CPU 资源：

```bash
python train.py --batch_size 256 --num_workers 8
```

默认配置（已为类别极不均衡场景优化，推荐直接使用）：

- **epoch**: 60（配合早停，通常不会跑满）
- **batch_size**: 32
- **优化器**: AdamW，初始学习率 `1e-4`（只训练分类头）
- **backbone 解冻**: 第 5 个 epoch 开始解冻全部参数，backbone 学习率为 `1e-5`（分类头的 1/10）
- **dropout**: 0.5（分类头前，减轻过拟合）
- **类别不平衡处理**:
  - DataLoader 采用 `WeightedRandomSampler`，使 normal / abnormal 在一个 batch 中采样更均衡；
  - 损失函数使用 `CrossEntropyLoss(weight=[1.0, 4.0])`，对 abnormal 给予约 4× 的权重（接近样本比例 3.7×）。
- **分类阈值**: 0.4（以 `P(abnormal) > 0.4` 判为 abnormal，略偏向召回异常样本）
- **监控指标**: 使用带偏差惩罚的综合分（balanced_acc - 差值惩罚），在 normal/abnormal 都较高且差距小的时候得分最高。

训练过程中会自动把每一轮的指标写入 `outputs/logs/training_log.csv`，并按上述综合分在验证集上选出最佳模型，保存为 `outputs/checkpoints/best_model.pth`。

### 4. 测试集评估

```bash
python evaluate.py
# 或指定 checkpoint：
python evaluate.py --checkpoint outputs/checkpoints/best_model.pth
```

评估时会自动使用 checkpoint 中保存的分类阈值（与训练/验证一致）。输出：Accuracy、Precision、Recall、F1、Confusion Matrix、Normal/Abnormal Accuracy。

### 5. 单张图像推理

```bash
python inference.py path/to/image.jpg
# 或指定 checkpoint：
python inference.py path/to/image.jpg --checkpoint outputs/checkpoints/best_model.pth
```

推理时使用与训练相同的分类阈值。输出：预测类别（normal/abnormal）及两类概率。

## 项目结构

```
eye-class/
├── venv/                 # 虚拟环境（包隔离）
├── data/                 # 原始数据（需自行准备）
│   ├── normal/
│   └── abnormal/
├── dataset/              # 划分后的数据（由 data_processing.py 生成）
│   ├── train/
│   ├── val/
│   └── test/
├── data_processing.py    # 划分 + DataLoader
├── model_architecture.py # ResNet18 二分类
├── train.py              # 训练
├── evaluate.py           # 测试集评估
├── inference.py          # 单图推理
├── utils.py              # 种子、指标等
├── requirements.txt
├── README.md
└── outputs/
    ├── checkpoints/
    │   └── best_model.pth   # 训练后生成
    └── logs/
        └── training_log.csv
```

## 类别与不平衡

- 标签：0 = normal，1 = abnormal。
- 训练时使用 **WeightedRandomSampler** 提高 abnormal 被采样频率，并用 **CrossEntropyLoss(weight=[1.0, 4.0])** 提高对 abnormal 的重视。
- 选模和日志中重点关注：
  - `val_normal_recall` 与 `val_abnormal_recall` 是否都在可接受区间（例如 ≥ 0.7）；
  - 二者差距是否较小（越接近越好）；  
  这两个指标越接近、越高，实际部署时模型越稳定。
