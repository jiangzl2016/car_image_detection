# car_image_detection

10 类细粒度车辆品牌识别。基于 ImageNet 预训练 ResNet50 微调，测试集 top-1 准确率 **99.9%**。

---

## 中文版

### 项目概述

针对 10 类常见家用 / 合资轿车的细粒度图像分类：

| 类别 | 中文名 | 英文名 |
|---|---|---|
| 1 | 丰田凯美瑞 | Toyota_Camry |
| 2 | 丰田卡罗拉 | Toyota_Corolla |
| 3 | 丰田花冠 | Toyota_Corolla_EX |
| 4 | 别克君越 | Buick_LaCrosse |
| 5 | 大众迈腾 | Volkswagen_Magotan |
| 6 | 奥迪 A4 | Audi_A4 |
| 7 | 日产轩逸 | Nissan_Sylphy |
| 8 | 日产骐达 | Nissan_Tiida |
| 9 | 本田雅阁 | Honda_Accord |
| 10 | 福特福克斯 | Ford_Focus |

**验收门槛**：测试集 top-1 ≥ 80%。

### 数据集

- 数据根目录：`CV-车辆检测/`
- 图像目录结构：`image/{1..10}/License_{1..100}/{image_id}.jpg`
- 索引文件：`re_id_1000_train.txt`（5000 行）/ `re_id_1000_test.txt`（5000 行），均按品牌均衡（每类 500 张）
- 总规模：10 brand × 100 License × 10 images = **10,000** 张 JPEG，每张约 720–800 px

**两点关键事实（EDA 阶段确认）**：

1. 路径使用 Windows 反斜杠（如 `1\License_1\xxx.jpg`），需规范化为 POSIX
2. 训练与测试索引引用**同一批 License 子文件夹**（同车不同帧），属"同车不同 shot"设定 — 这使得验证集只需从训练集随机切 10%，难度与测试集一致

数据完整性（EDA 输出）：训练 / 测试均 0 缺失文件、0 损坏图像、0 图像级重叠。详见 `reports/eda.md`。

### 数据处理流水线

每张图从磁盘到送进模型的处理：

```
JPEG 路径
  └─ normalize_path()                 Windows \ → POSIX /，拼绝对路径
  └─ PIL.Image.open().convert("RGB")  统一 3 通道
  └─ Transform pipeline
        训练增强（每次随机）              评估增强（确定性）
          Resize(256)                     Resize(256)
          RandomCrop(224)                 CenterCrop(224)
          RandomHorizontalFlip(p=0.5)
          ColorJitter(0.2, 0.2, 0.2)
          ToTensor()                      ToTensor()
          Normalize(ImageNet μ/σ)         Normalize(ImageNet μ/σ)
  → Tensor[3, 224, 224]
  → DataLoader batch [B, 3, 224, 224]
```

**为何用 ImageNet 均值方差归一化**：backbone 是在 ImageNet 上预训练的，必须沿用同分布的归一化，预训练权重才能生效。

**为何不重新切 train/val/test**：
- 训练集 5000 张随机抽 10%（500 张）作验证集，剩 4500 作训练集，seed=42 可复现
- val 子集在数据集对象层面切换到 eval transform（确定性），保证验证指标稳定

### 模型与训练

- **Backbone**：torchvision `resnet50` + `ResNet50_Weights.IMAGENET1K_V2`（25.5M 参数）
- **分类头**：最后的 `fc` 层从 ImageNet 1000 类换成 10 类的 `nn.Linear(2048, 10)`
- **设备**：Apple MPS（自动回退 CPU）
- **优化器**：`AdamW`，分组学习率
  - backbone: `lr = 1e-4`
  - fc head: `lr = 1e-3`
  - `weight_decay = 1e-4`
- **学习率调度**：`CosineAnnealingLR(T_max=epochs)`
- **损失**：`CrossEntropyLoss`
- **批大小**：32
- **早停**：patience=3（验证集 acc 连续 3 个 epoch 无严格提升则停）
- **最佳权重选择标准**：验证集 top-1 准确率

### 模型表现

**测试集结果（5000 张，模型从未见过）**：

| 指标 | 值 |
|---|---|
| Overall top-1 准确率 | **0.9990** |
| Macro F1 | **0.9990** |
| 错分图像数 | 5 / 5000 |
| 训练 epoch 数 | 4（第 5 个 epoch 因早停未执行）|
| 最佳 checkpoint | epoch 1，val_acc=1.0 |

**每类准确率**：

| 品牌 | 准确率 |
|---|---|
| Toyota_Camry | 1.000 |
| Toyota_Corolla | 0.998 |
| Toyota_Corolla_EX | 0.994 |
| Buick_LaCrosse | 1.000 |
| Volkswagen_Magotan | 1.000 |
| Audi_A4 | 1.000 |
| Nissan_Sylphy | 1.000 |
| Nissan_Tiida | 1.000 |
| Honda_Accord | 1.000 |
| Ford_Focus | 0.998 |

**训练曲线**：

| Epoch | train_loss | train_acc | val_loss | val_acc | 耗时 |
|---|---|---|---|---|---|
| 1 | 0.3210 | 0.9273 | 0.0012 | **1.0000** | 155 s |
| 2 | 0.0072 | 0.9980 | 0.0007 | 1.0000 | 139 s |
| 3 | 0.0024 | 0.9993 | 0.0001 | 1.0000 | 138 s |
| 4 | 0.0010 | 1.0000 | <0.0001 | 1.0000 | 138 s |

第 1 个 epoch 验证准确率即达到 1.0，后 3 个 epoch 无严格改进 → 早停。

**错分诊断**：5 张错分图全部为夜间 / 极暗曝光帧（详见 `reports/eda_assets/misclassified.png`）。每张错分图同 License 还有 4 张白天兄弟图全部预测正确，证明标签无误 — 失败原因是训练数据夜间样本覆盖不足，而非数据噪声。4/5 错分倾向 Honda_Accord（模型的"默认 fallback"类）。

### 复现命令

```bash
# 0. 环境（仅首次）
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. EDA
.venv/bin/python -m src.eda

# 2. 单元 + 集成测试
.venv/bin/python -m pytest tests/test_data.py tests/test_model.py tests/test_training.py -q

# 3. 训练（MPS 上 ~10 min，含早停）
.venv/bin/python -m src.train --epochs 10 --batch-size 32

# 4. 测试集评估
.venv/bin/python -m src.eval --checkpoint checkpoints/best.pt

# 5. 验收门：acc ≥ 0.80
.venv/bin/python -m pytest tests/test_acceptance.py -m slow -q
```

### 项目结构

```
src/
  config.py     # 路径常量、品牌映射、ImageNet 归一化参数
  data.py       # 路径规范化 + CarDataset + transforms + make_loaders
  model.py      # ResNet50 + ImageNet V2 权重 + fc 替换 + MPS 设备选择
  train.py      # train_one_epoch / evaluate / save+load checkpoint / fit
  eval.py       # 测试集推理 + 混淆矩阵 + per-class 指标
  eda.py        # 数据探索性分析脚本
tests/
  conftest.py            # tiny_index fixture
  test_data.py           # 11 fast + 1 slow（防泄漏 / 形状 / 平衡）
  test_model.py          # 4 fast（forward shape / pretrained / 设备）
  test_training.py       # 4（loss finite / overfit tiny batch / checkpoint）
  test_acceptance.py     # slow，acc ≥ 0.80 验收门
reports/                 # EDA 报告、训练日志、测试指标、混淆矩阵
checkpoints/best.pt      # 训练好的权重（90 MB）
```

---

## English Version

### Overview

Fine-grained image classification of 10 common sedan models commonly seen in China:

| Class | English |
|---|---|
| 1 | Toyota_Camry |
| 2 | Toyota_Corolla |
| 3 | Toyota_Corolla_EX |
| 4 | Buick_LaCrosse |
| 5 | Volkswagen_Magotan |
| 6 | Audi_A4 |
| 7 | Nissan_Sylphy |
| 8 | Nissan_Tiida |
| 9 | Honda_Accord |
| 10 | Ford_Focus |

**Acceptance gate**: test-set top-1 accuracy ≥ 80%.

### Dataset

- Root: `CV-车辆检测/`
- Layout: `image/{1..10}/License_{1..100}/{image_id}.jpg`
- Index files: `re_id_1000_train.txt` (5000 lines) and `re_id_1000_test.txt` (5000 lines), each class-balanced at 500 images per class
- Total: 10 brands × 100 Licenses × 10 images = **10,000** JPEGs, ~720–800 px each

**Two key facts (confirmed in EDA)**:

1. Paths use Windows backslashes (`1\License_1\xxx.jpg`); must normalize to POSIX
2. Train and test indices reference **the same License folders** (same vehicle, different frames). This means a random 10% validation split from training is sufficient — same difficulty as the test set

Integrity (from EDA): 0 missing files, 0 corrupt images, 0 image-level overlap between train and test. See `reports/eda.md`.

### Data Processing Pipeline

For each image, from disk to model input:

```
JPEG path
  └─ normalize_path()                 Windows \ → POSIX /, build absolute path
  └─ PIL.Image.open().convert("RGB")  3-channel guarantee
  └─ Transform pipeline
        Train (random)                  Eval (deterministic)
          Resize(256)                     Resize(256)
          RandomCrop(224)                 CenterCrop(224)
          RandomHorizontalFlip(p=0.5)
          ColorJitter(0.2, 0.2, 0.2)
          ToTensor()                      ToTensor()
          Normalize(ImageNet μ/σ)         Normalize(ImageNet μ/σ)
  → Tensor[3, 224, 224]
  → DataLoader batch [B, 3, 224, 224]
```

**Why ImageNet mean/std**: the backbone was pretrained under that distribution; using project-specific stats would break the pretrained weights.

**Train/val split**: a fixed random 10% of the 5000 training samples (seed=42) becomes the validation set; the remaining 4500 are used for training. The validation subset is wrapped in the deterministic eval transform so metrics are stable across epochs.

### Model and Training

- **Backbone**: torchvision `resnet50` with `ResNet50_Weights.IMAGENET1K_V2` (25.5M params)
- **Classifier head**: final `fc` replaced with `nn.Linear(2048, 10)`
- **Device**: Apple MPS (with automatic CPU fallback)
- **Optimizer**: `AdamW`, parameter groups with split learning rates
  - backbone: `lr = 1e-4`
  - fc head: `lr = 1e-3`
  - `weight_decay = 1e-4`
- **LR schedule**: `CosineAnnealingLR(T_max=epochs)`
- **Loss**: `CrossEntropyLoss`
- **Batch size**: 32
- **Early stopping**: patience=3 epochs with no strict val-acc improvement
- **Best-checkpoint criterion**: validation top-1 accuracy

### Model Performance

**Test set (5000 unseen images)**:

| Metric | Value |
|---|---|
| Overall top-1 accuracy | **0.9990** |
| Macro F1 | **0.9990** |
| Misclassified | 5 / 5000 |
| Trained epochs | 4 (early stop) |
| Best checkpoint | epoch 1, val_acc=1.0 |

**Per-class accuracy**:

| Class | Accuracy |
|---|---|
| Toyota_Camry | 1.000 |
| Toyota_Corolla | 0.998 |
| Toyota_Corolla_EX | 0.994 |
| Buick_LaCrosse | 1.000 |
| Volkswagen_Magotan | 1.000 |
| Audi_A4 | 1.000 |
| Nissan_Sylphy | 1.000 |
| Nissan_Tiida | 1.000 |
| Honda_Accord | 1.000 |
| Ford_Focus | 0.998 |

**Training history**:

| Epoch | train_loss | train_acc | val_loss | val_acc | elapsed |
|---|---|---|---|---|---|
| 1 | 0.3210 | 0.9273 | 0.0012 | **1.0000** | 155 s |
| 2 | 0.0072 | 0.9980 | 0.0007 | 1.0000 | 139 s |
| 3 | 0.0024 | 0.9993 | 0.0001 | 1.0000 | 138 s |
| 4 | 0.0010 | 1.0000 | <0.0001 | 1.0000 | 138 s |

Validation accuracy reached 1.0 in the first epoch; no strict improvement followed, so early stopping triggered after epoch 4.

**Error analysis**: All 5 misclassified images are night-time / very dark frames (see `reports/eda_assets/misclassified.png`). Each has 4 daytime sibling frames in the same License that were classified correctly, confirming the labels are correct. The failure mode is a coverage gap in low-light training samples, not label noise. Four of the five errors fall to Honda_Accord (the model's apparent "fallback class").

### Reproduce

```bash
# 0. Environment (first time only)
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. EDA
.venv/bin/python -m src.eda

# 2. Unit + integration tests
.venv/bin/python -m pytest tests/test_data.py tests/test_model.py tests/test_training.py -q

# 3. Training (~10 min on MPS, with early stop)
.venv/bin/python -m src.train --epochs 10 --batch-size 32

# 4. Test-set evaluation
.venv/bin/python -m src.eval --checkpoint checkpoints/best.pt

# 5. Acceptance gate: acc ≥ 0.80
.venv/bin/python -m pytest tests/test_acceptance.py -m slow -q
```

### Project Layout

```
src/
  config.py     # paths, brand mapping, ImageNet norm constants
  data.py       # path normalize + CarDataset + transforms + make_loaders
  model.py      # ResNet50 + ImageNet V2 + fc replacement + device picker
  train.py      # train_one_epoch / evaluate / save+load checkpoint / fit
  eval.py       # test-set inference + confusion matrix + per-class metrics
  eda.py        # EDA script
tests/
  conftest.py            # tiny_index fixture
  test_data.py           # 11 fast + 1 slow (no-leakage / shape / balance)
  test_model.py          # 4 fast (forward shape / pretrained / device)
  test_training.py       # 4 (loss finite / overfit tiny batch / checkpoint)
  test_acceptance.py     # slow, acc ≥ 0.80 gate
reports/                 # EDA report, training log, test metrics, confusion matrix
checkpoints/best.pt      # trained weights (~90 MB)
```
