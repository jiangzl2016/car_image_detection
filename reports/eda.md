# 车辆数据集 EDA 报告

- 训练集: **5000** 张
- 测试集: **5000** 张

## 数据完整性
- 训练索引中找不到的图像: **0**
- 测试索引中找不到的图像: **0**
- 训练 / 测试图像级重叠: **0**（防泄漏，必须为 0）

## 类别分布
![class distribution](eda_assets/class_distribution.png)

| brand | name | train | test |
|---|---|---|---|
| 1 | 丰田凯美瑞 / Toyota_Camry | 500 | 500 |
| 2 | 丰田卡罗拉 / Toyota_Corolla | 500 | 500 |
| 3 | 丰田花冠 / Toyota_Corolla_EX | 500 | 500 |
| 4 | 别克君越 / Buick_LaCrosse | 500 | 500 |
| 5 | 大众迈腾 / Volkswagen_Magotan | 500 | 500 |
| 6 | 奥迪A4 / Audi_A4 | 500 | 500 |
| 7 | 日产轩逸 / Nissan_Sylphy | 500 | 500 |
| 8 | 日产骐达 / Nissan_Tiida | 500 | 500 |
| 9 | 本田雅阁 / Honda_Accord | 500 | 500 |
| 10 | 福特福克斯 / Ford_Focus | 500 | 500 |

## License (车辆) 维度
- 训练集涉及 License 数: **1000**
- 测试集涉及 License 数: **1000**
- 训练 / 测试 License 重叠: **1000** （与训练同车的图像也出现在测试集中，意味着这是 *同车不同 shot* 的设定，随机 val 切分难度与 test 一致，无需按 License 切）
- 每个 License 在训练集中图像数分布: {5: 1000}
- 每个 License 在测试集中图像数分布: {5: 1000}
![per-license counts](eda_assets/license_image_counts.png)

## 图像尺寸（训练集采样 500 张）
- 宽 (min/max/mean): (418, 876, 758.5)
- 高 (min/max/mean): (430, 916, 783.956)
- 平均长宽比: 0.970
![image sizes](eda_assets/image_size.png)

## 缩略图（每类 8 张）
![sample grid](eda_assets/sample_grid.png)

## 损坏图像扫描
- 训练集损坏: **0**
- 测试集损坏: **0**

---

**结论 → 建模决策**
- 类别均衡 (500 / 500)，无需重采样
- 图像 ~750 px 接近正方形，统一 Resize 到 256 → CenterCrop 224 没有信息损失风险
- License 完全重叠 → 随机 90/10 train/val 切分即可，验证准确率与测试可比
- 无损坏图像 → 不需要异常处理 fallback
