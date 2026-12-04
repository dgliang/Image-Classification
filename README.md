# Image-Classification 图像分类实验

本项目为课程图像分类实验（PJ2 / PJ3）的实现与结果归档。两个阶段使用相同的数据集和样本划分，在统一测试集上比较手工特征与深度特征的分类效果。

- **PJ2（手工特征）**：HSV 颜色直方图、SIFT + 词袋（BoW），分别搭配 kNN 与线性 SVM，共 8 组配置。
- **PJ3（深度特征）**：微调 ImageNet 预训练 ResNet-18，进行端到端图像分类，并与 PJ2 结果逐图对比。

## 数据集

| 数据集 | 类别数 | 训练子集 `fit` | 验证集 `val` | 测试集 `test` |
| --- | ---: | ---: | ---: | ---: |
| Food-101 六类子集 | 6 | 3,600 | 900 | 1,500 |
| Imagenette | 10 | 7,575 | 1,894 | 3,925 |

样本划分固定保存在 [results/pj2](results/pj2) 的 `split_manifest.csv` 中，PJ2 与 PJ3 均按清单中的 `image_id` 和 `label` 读取图像。两个数据集的 `fit` 与 `val` 均来自官方训练集，Imagenette 的官方验证集在两项实验中均作为测试集。

## 环境要求

| 项目 | 要求 |
| --- | --- |
| Python | 3.11.4 |
| 依赖 | 见 [requirements.txt](requirements.txt) |
| 硬件 | CPU 可运行 PJ2 与 PJ3 自检；正式训练 PJ3 建议使用 CUDA GPU |

```sh
cd Image-Classification
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 快速开始

以下命令均在仓库根目录执行。数据压缩包由课程资料提供，放入 `data/` 后先执行数据准备：

```sh
python main.py prepare
```

### 1. 运行 PJ2

```sh
python main.py run --profile full --stage all
```

完整参数、单图预测与结果校验说明见 [PJ2 实验说明](docs/PJ2.md)。

### 2. 运行 PJ3

先做流程自检（Food-101 每类每划分取一张图，训练一轮）：

```sh
smoke_dir=$(mktemp -d)
python -m src.pj3 train --dataset food --weights none --epochs 1 --limit-per-class 1 --output "$smoke_dir/train"
python -m src.pj3 evaluate --checkpoint "$smoke_dir/train/best.pt" --output "$smoke_dir/test"
```

在 Food-101 六类子集和 Imagenette 上分别训练、评估：

```sh
# Food-101 六类子集
python -m src.pj3 train --dataset food --refit --output outputs/pj3/food/train
python -m src.pj3 evaluate --checkpoint outputs/pj3/food/train/final.pt --output outputs/pj3/food/test

# Imagenette
python -m src.pj3 train --dataset imagenette --refit --output outputs/pj3/imagenette/train
python -m src.pj3 evaluate --checkpoint outputs/pj3/imagenette/train/final.pt --output outputs/pj3/imagenette/test
```

`--refit` 会在 `fit+val` 上按选定轮数重训，生成用于正式评估的 `final.pt`。训练轮数依据 `training_curves.png` 中的验证准确率确定，选择方法见 [PJ3 实验说明](docs/PJ3.md)。

### 3. 对比 PJ2 与 PJ3

```sh
python -m src.pj3.compare
```

程序按测试清单的 `image_id` 对齐两种方法的逐图预测，重算指标并核对各自的 `metrics.json`，结果默认写入 `results/pj2-pj3-comparison/`。

### 4. 运行测试

```sh
python -m unittest tests.test_pipeline -v
```

该命令覆盖安全解压、样本划分、特征边界等核心逻辑。`tests/test_archiving.py` 依赖 PJ2 归档校验脚本的兼容入口 `verify_outputs.py`，该文件当前不在仓库中。

## 实验结果

正式实验在统一测试集上的结果如下（PJ2 为 CPU 环境，PJ3 使用 ImageNet 预训练 ResNet-18 微调）：

| 数据集 | 方法 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| Food-101 六类 | HSV + kNN | 27.47% | 0.2559 |
| Food-101 六类 | HSV + 线性 SVM | 36.27% | 0.3579 |
| Food-101 六类 | SIFT-BoW + kNN | 36.87% | 0.3671 |
| Food-101 六类 | SIFT-BoW + 线性 SVM | 54.20% | 0.5407 |
| Food-101 六类 | **ResNet-18** | **94.60%** | **0.9462** |
| Imagenette | HSV + kNN | 34.32% | 0.3446 |
| Imagenette | HSV + 线性 SVM | 37.04% | 0.3526 |
| Imagenette | SIFT-BoW + kNN | 37.38% | 0.3719 |
| Imagenette | SIFT-BoW + 线性 SVM | 53.02% | 0.5159 |
| Imagenette | **ResNet-18** | **96.76%** | **0.9674** |

两个数据集上 ResNet-18 均显著优于手工特征方法；PJ2 中表现最好的配置为 SIFT-BoW + 线性 SVM。

归档结果位置：

- PJ2：`results/pj2/{food,imagenette}/`
- PJ3：`results/pj3/{food,imagenette}/{train,test}/`
- 对比：`results/pj2-pj3-comparison/`，包含 `overall.csv`、`per_class.csv`、`paired_predictions.csv` 及图表

## 项目结构

```text
Image-Classification/
  main.py                 PJ2 命令行入口
  requirements.txt        Python 依赖
  data/                   数据压缩包（LFS）、解压图像、样本清单与审计文件
  docs/                   课程作业要求与 PJ2/PJ3 实验说明
  src/
    data.py               数据解压、审计与样本划分（PJ2/PJ3 共用）
    evaluate.py           分类指标与混淆矩阵（PJ2/PJ3 共用）
    features.py           PJ2 特征模块的兼容导入
    pj2/                  HSV、SIFT/BoW 特征，选参、训练、预测与校验
    pj3/                  ResNet-18 数据加载、训练、评估、绘图与结果对比
  tests/                  数据隔离、安全解压、特征边界与归档测试
  results/                已归档的实验结果
  outputs/                程序运行输出（不纳入版本控制）
```

PJ3 的训练与评估输出目录结构、命令行参数、检查点复测方法见 [PJ3 实验说明](docs/PJ3.md)；PJ2 的 8 组配置、缓存与归档说明见 [PJ2 实验说明](docs/PJ2.md)。

## 可复现性

- 样本划分由 PJ2 的 `split_manifest.csv` 固定，PJ3 检查点记录数据集、类别顺序、清单 SHA-256 与随机种子。
- PJ2 的 `run_id` 由数据清单、参数、源码与依赖版本生成；PJ3 每次运行需使用新的 `--output` 目录，避免覆盖既有结果。
- `data/` 中的原始图像不应修改；如确需变动，须重新执行 `python main.py prepare` 更新清单与审计记录。
- 数据压缩包由 Git LFS 管理，检出后若为指针文件，请先执行 `git lfs pull`。

## 文档

- [PJ2 实验说明](docs/PJ2.md)：HSV / SIFT-BoW 特征、参数搜索、结果校验
- [PJ3 实验说明](docs/PJ3.md)：ResNet-18 训练协议、检查点、输出说明
- [PJ2 作业要求](docs/PJ2-图像分类.txt)
- [PJ3 作业要求](docs/PJ3-图像分类.txt)

## 参考

- [torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)
- [OpenCV SIFT](https://docs.opencv.org/4.11.0/d7/d60/classcv_1_1SIFT.html)
- [scikit-learn LinearSVC](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html)
