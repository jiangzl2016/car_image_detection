"""验收测试：测试集 top-1 准确率 ≥ 80%。

这是最后一道门，要求 ``checkpoints/best.pt`` 已经训练好。
被标记为 slow（默认不跑），用 ``pytest -m slow tests/test_acceptance.py`` 触发。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import CHECKPOINTS_DIR, NUM_CLASSES, REPORTS_DIR


CHECKPOINT = CHECKPOINTS_DIR / "best.pt"
METRICS = REPORTS_DIR / "test_metrics.json"


@pytest.mark.slow
def test_test_set_accuracy_at_least_80_percent():
    """加载最佳权重 → 在 5000 张测试图上评估 → acc 必须 ≥ 0.80。"""
    if not CHECKPOINT.exists():
        pytest.skip(f"checkpoint 不存在: {CHECKPOINT}；请先 `python -m src.train`")

    # 优先复用 metrics 缓存（如果 src.eval 已经跑过），否则现场推理
    if METRICS.exists():
        m = json.loads(METRICS.read_text(encoding="utf-8"))
        acc = m["overall_acc"]
    else:
        from src.eval import predict_test_set, write_reports
        result = predict_test_set(CHECKPOINT)
        write_reports(result)
        acc = result["acc"]

    assert acc >= 0.80, f"测试集 top-1 准确率 {acc:.4f} < 0.80，需重新调参/训练"


@pytest.mark.slow
def test_no_class_completely_collapsed():
    """没有任何一类的 acc 低于 0.5（避免某一类被全部预测错）。"""
    if not METRICS.exists():
        pytest.skip(f"先运行 src.eval 产出 {METRICS}")
    m = json.loads(METRICS.read_text(encoding="utf-8"))
    bad = {name: a for name, a in m["per_class_acc"].items() if a < 0.5}
    assert not bad, f"以下类别准确率 < 0.5：{bad}"
    assert len(m["per_class_acc"]) == NUM_CLASSES
