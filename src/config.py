"""项目级常量与路径配置，包含：
- 数据集根目录与索引文件路径
- 10 个品牌 folder index → 中文/英文名称的mapping
- ImageNet 归一化常量
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "CV-车辆检测"
IMAGE_ROOT = DATASET_ROOT / "image"
TRAIN_INDEX = DATASET_ROOT / "re_id_1000_train.txt"
TEST_INDEX = DATASET_ROOT / "re_id_1000_test.txt"

REPORTS_DIR = PROJECT_ROOT / "reports"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

NUM_CLASSES = 10

# folder index (1-based) → (中文名, 英文名)
BRAND_NAMES: dict[int, tuple[str, str]] = {
    1: ("丰田凯美瑞", "Toyota_Camry"),
    2: ("丰田卡罗拉", "Toyota_Corolla"),
    3: ("丰田花冠", "Toyota_Corolla_EX"),
    4: ("别克君越", "Buick_LaCrosse"),
    5: ("大众迈腾", "Volkswagen_Magotan"),
    6: ("奥迪A4", "Audi_A4"),
    7: ("日产轩逸", "Nissan_Sylphy"),
    8: ("日产骐达", "Nissan_Tiida"),
    9: ("本田雅阁", "Honda_Accord"),
    10: ("福特福克斯", "Ford_Focus"),
}

# ImageNet 预训练模型使用的归一化参数
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
