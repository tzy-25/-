# 实践项目八：基于语义分割的行人区域识别系统

## 1. 项目简介
本项目基于 Penn-Fudan Pedestrian 数据集完成行人前景分割任务，输出每个像素是否属于行人区域。任务内容包括图像与掩码读取、标签处理、分割模型训练、指标评估和结果可视化。

## 2. 数据集说明
本项目的 `dataset` 文件夹中已经为大家准备好了对应数据集。
- 数据目录为 `dataset/PennFudanPed`。
- `PNGImages` 存放原始街景图片，`PedMasks` 存放对应的行人掩码。
- 每张掩码图中非零区域表示行人实例，可转换为二值前景分割标签。

**如何读取数据（示例）**：
```python
from pathlib import Path
from PIL import Image

dataset_root = Path(__file__).resolve().parent / "dataset" / "PennFudanPed"
image = Image.open(dataset_root / "PNGImages" / "FudanPed00001.png").convert("RGB")
mask = Image.open(dataset_root / "PedMasks" / "FudanPed00001_mask.png")
```

## 3. 具体要求
1. 完成图像和掩码的读取、预处理与训练集/测试集划分，并说明标签如何从实例掩码转换为二值分割标签。
2. 至少实现 1 个像素级分割模型，例如 U-Net、FCN 或 SegNet，并在测试集上评估分割效果。
3. 评价指标除损失外，至少需要给出 Dice、IoU 或 Pixel Accuracy。
4. 展示若干可视化结果，包括原图、真实掩码和预测掩码，并分析失败案例。
5. 实验报告应包含数据处理、模型结构、评价指标、可视化结果和结论；可选扩展为数据增强或结构改动对比。

## 4. 建议分组与分工
建议 3-4 人一组：
- 队员A：负责图像/掩码读取和数据预处理。
- 队员B：负责分割模型设计与训练。
- 队员C：负责 Dice / IoU 评价和可视化结果生成。
- 队员D：负责失败案例分析和实验报告。

