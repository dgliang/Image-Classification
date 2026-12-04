# Image-Classification 图像分类实验

PJ2 使用 HSV 直方图和 SIFT 词袋进行分类。PJ3 使用 ResNet-18 进行端到端分类，沿用 PJ2 在 Food-101 六类子集和 Imagenette 上的样本划分。

| 位置 | 用途 |
| --- | --- |
| `data/` | 共用的实验数据压缩包、解压后的图像与数据清单 |
| `src/data.py`、`src/evaluate.py` | 共用的数据准备、样本划分和分类指标计算 |
| `src/pj2/` | 手工特征、分类器、命令行入口与结果校验 |
| `src/pj3/` | ResNet-18 数据加载、训练、评估与特征导出 |
| `results/pj2/` | PJ2 基线任务，含模型、逐图预测、指标和划分清单 |

## 运行 PJ2

在仓库根目录执行。完整参数与结果说明见 [PJ2 实验说明](docs/PJ2.md)。

```sh
python main.py prepare
python main.py run --profile full --stage all
python -m unittest discover -s tests -v
```

## 运行 PJ3

PJ3使用深度学习网络进行图像分类，实验环境最好选用带 GPU 的算力服务器。在服务器仓库根目录执行。以下以 Food-101 六类子集为例，完整参数、Imagenette 命令与复测步骤见 [PJ3 实验说明](docs/PJ3.md)。

```sh
python main.py prepare
python -m src.pj3 train --dataset food --refit --output outputs/pj3/food/train
python -m src.pj3 evaluate --checkpoint outputs/pj3/food/train/final.pt --output outputs/pj3/food/test
```

## 对比 PJ2 和 PJ3 的实验结果

PJ2 的完整实验结果保存至 `results/pj2`，PJ3 完整的实验结果保存至 `results/pj3`, 运行以下命令对比二者结果

```sh
python -m src.pj3.compare --output outputs/pj2-pj3-comparison-retest
```
