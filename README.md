# 图像分类实验

PJ2 使用 HSV 直方图和 SIFT 词袋进行分类。PJ3 预留给 ResNet-18，沿用 PJ2 在 Food-101 六类子集和 Imagenette 上的样本划分。

| 位置 | 用途 |
| --- | --- |
| `data/` | 共用的课程数据压缩包、解压后的图像与数据清单 |
| `src/data.py`、`src/evaluate.py` | 共用的数据准备、样本划分和分类指标计算 |
| `src/pj2/` | 手工特征、分类器、命令行入口与结果校验 |
| `src/pj3/` | ResNet-18 实验代码的预留位置 |
| `results/pj2/` | PJ2 基线归档，含模型、逐图预测、指标和划分清单 |
| `outputs/pj2/`、`cache/pj2/` | 运行 PJ2 时生成的输出与特征缓存 |

## 运行 PJ2

在仓库根目录执行。完整参数与结果说明见 [PJ2 实验说明](docs/PJ2.md)。

```sh
python main.py prepare
python main.py run --profile smoke --stage all
python verify_outputs.py --profile smoke
python -m unittest discover -s tests -v
```

## 接入 PJ3

训练 ResNet 时，按清单中的 `image_id` 在 `data/` 下定位图片，沿用 `label` 类别编号。使用 `dev_split=fit` 训练、`val` 选参，`test` 用于最终评估。基线最终训练使用了 `fit` 和 `val` 的并集。PJ3 的训练输出和归档分别写入 `outputs/pj3/`、`results/pj3/`。

- [Food-101 样本划分](results/pj2/full/original_outputs/full/food/bb2809800987/split_manifest.csv)
- [Imagenette 样本划分](results/pj2/full/original_outputs/full/imagenette/3d87e7f9da49/split_manifest.csv)
- [PJ2 测试集 Accuracy 与 Macro-F1](results/pj2/full/20261126T075826078890Z/test_metrics.csv)

按 `image_id` 对齐预测即可比较两项实验对同一张图片的分类结果。PJ2 归档标签为 `pj2-baseline`。
