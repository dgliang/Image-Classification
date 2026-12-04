# Image-Classification：ResNet-18 深度特征与图像分类

本实验在 Food-101 六类子集和 Imagenette 上分别微调 ResNet-18，使用与 PJ2 相同的样本划分和评价指标，对比深度特征、HSV 颜色直方图和 SIFT 词袋的分类效果。

## 实验目标

- 使用预训练 ResNet-18 提取图像特征，端到端训练图像分类器。
- 在同一测试集上比较 Accuracy 和 Macro-F1，按图像编号检查不同方法的预测差异。

## 实验设计

### 数据集

| 数据集 | 类别数 | 训练子集 `fit` | 验证集 `val` | 测试集 `test` |
| --- | ---: | ---: | ---: | ---: |
| [Food-101 六类子集](../results/pj2/full/original_outputs/full/food/bb2809800987/split_manifest.csv) | 6 | 3,600 | 900 | 1,500 |
| [Imagenette](../results/pj2/full/original_outputs/full/imagenette/3d87e7f9da49/split_manifest.csv) | 10 | 7,575 | 1,894 | 3,925 |

程序按 PJ2 清单中的 `image_id` 读取图像，以 `label` 作为类别编号。两个数据集的 `fit` 和 `val` 均来自官方训练集。Imagenette 的官方验证集在两项实验中均用作测试集。

### 特征与分类器

- **图像预处理**。训练图像转换为 RGB，经随机裁剪缩放至 224 × 224 像素，并随机水平翻转。验证和测试使用固定缩放与中心裁剪。三个划分均采用 ImageNet 的均值和标准差归一化。
- **深度特征**。ResNet-18 的残差块提取空间特征，全局平均池化对每个通道取均值，得到每张图像的 512 维向量。
- **分类器**。新的线性层把特征向量映射为 6 个或 10 个类别分数，预测取分数最高的类别。训练使用交叉熵损失和 AdamW，同时更新主干网络与分类层。

### 评估协议

1. 在 `fit` 上训练，逐轮计算 `val` 准确率。将验证准确率最高的模型保存为 `best.pt`，并列时取较早的一轮。
2. 正式对比使用 `--refit`。程序从相同初始化出发，在 `fit+val` 上按选定轮数重新训练，生成 `final.pt`，训练样本与 PJ2 最终模型一致。
3. 单独运行 `evaluate`，加载检查点，在 `test` 上计算指标并导出逐图预测和深度特征。

## 环境与依赖

| 项目 | 版本 / 配置 |
| --- | --- |
| Python | 3.11.4 |
| 关键依赖 | 详见 [requirements.txt](../requirements.txt) |
| 硬件 | CUDA Version: 13.2；兼容纯 CPU 版本 |

```sh
cd ./Image-Classification
python -m venv .venv
```

激活虚拟环境后安装依赖：

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 使用说明

### 1. 数据准备

将课程数据包放在 `data/`，执行共用的数据准备命令。已通过 PJ2 解压并校验图像时，可直接进行自检或训练。

```sh
python main.py prepare
```

### 2. 流程自检（smoke）

```sh
smoke_dir=$(mktemp -d)
python -m src.pj3 train --dataset food --weights none --epochs 1 --limit-per-class 1 --output "$smoke_dir/train"
python -m src.pj3 evaluate --checkpoint "$smoke_dir/train/best.pt" --output "$smoke_dir/test"
```

自检在每个划分中每类取一张图，从随机权重开始训练一轮，用于检查数据读取、训练、模型重载和特征导出。

### 3. 正式实验

在 Food-101 六类子集上训练并评估：

```sh
python -m src.pj3 train --dataset food --refit --output outputs/pj3/food/train
python -m src.pj3 evaluate --checkpoint outputs/pj3/food/train/final.pt --output outputs/pj3/food/test
```

在 Imagenette 上训练并评估：

```sh
python -m src.pj3 train --dataset imagenette --refit --output outputs/pj3/imagenette/train
python -m src.pj3 evaluate --checkpoint outputs/pj3/imagenette/train/final.pt --output outputs/pj3/imagenette/test
```

**如何选择训练轮数。** 默认的 100 轮给预训练模型提供一次初始微调预算。先查看训练目录中的 `training_curves.png`：左图是训练交叉熵，右图是验证准确率，标记点对应 `best.pt`。如果最后几轮验证准确率仍在上升、最高点靠近末轮，可在新目录用更大的 `--epochs` 再做验证。若训练损失继续下降而验证准确率持平或回落，则沿用验证峰值对应的轮数。Food 与 Imagenette 分别选轮，测试集仅用于最终评估。

### 4. 检查点复测

已有 `final.pt` 时可直接复测。每次运行的 `--output` 都需指向新目录。以下命令保留首次评估的输出，便于对照两次预测。

```sh
python -m src.pj3 evaluate --checkpoint outputs/pj3/food/train/final.pt --output outputs/pj3/food/retest
```

### 5. 对比 PJ2 与 PJ3

完成两个数据集的正式评估后，在仓库根目录执行：

```sh
python -m src.pj3.compare
```

程序按 PJ2 测试清单的图像编号、真实标签和类别名对齐各模型预测，重算指标并核对各自的 `metrics.json`。PJ2 输入位于 `results/pj2/<dataset>/`，PJ3 输入位于 `results/pj3/<dataset>/test/`。默认输出位于 `results/pj2-pj3-comparison/`。

| 文件 | 内容 |
| --- | --- |
| `overall.csv`、`overall.png` | 两个数据集、五种方法的测试 Accuracy 与 Macro-F1 |
| `per_class.csv` | 各方法逐类别的样本数、Precision、Recall 和 F1 |
| `class_f1.png` | 各类别上 SIFT-BoW + SVM 与 ResNet-18 的 F1 对照 |
| `paired_predictions.csv` | 各 PJ2 方法与 ResNet-18 逐图对照的四种结果，以及准确率差值（百分点） |

在逐图对照表中，`pj3_only` 表示只有 ResNet-18 分对，`pj2_only` 表示只有该行的 PJ2 方法分对。两者之差就是 ResNet-18 多分对的图片数。重复运行可用 `--output` 指定新目录，`--pj2-root` 和 `--pj3-root` 可选择仓库 `results/` 内的其他归档目录。

## 命令行参数

| 子命令 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `train` | `--dataset` | 必填 | `food` 或 `imagenette`，每次训练一个数据集 |
| | `--weights` | `imagenet` | ImageNet 预训练权重、`none`（随机初始化）或本地权重文件路径 |
| | `--epochs` | `100` | 在训练子集上训练的轮数 |
| | `--lr` | `0.0001` | AdamW 学习率 |
| | `--refit` | 关闭 | 按选定轮数在完整官方训练集上重训并生成 `final.pt` |
| | `--seed` | `42` | 训练随机种子，样本划分由 PJ2 清单确定 |
| | `--limit-per-class` | `0` | 每个划分内每类的样本上限，0 表示使用全部样本 |
| `evaluate` | `--checkpoint` | 必填 | PJ3 训练生成的 `best.pt` 或 `final.pt` |
| 两者通用 | `--output` | 必填 | 本次训练或评估的新输出目录 |
| | `--data-dir` | `data/` | 解压图像的根目录 |
| | `--batch-size` | `32` | 每批图像数 |
| | `--workers` | `2` | 数据加载工作进程数 |
| | `--device` | `auto` | `auto`、`cuda` 或 `cpu` |

## 实验结果与输出

以下为正式命令生成的目录结构，两个数据集分别保存。

```text
outputs/pj3/<dataset>/
  train/
    history.csv                 每轮训练损失、验证准确率
    training_curves.png         训练损失、验证准确率与选中的轮数
    best.pt                     验证准确率最高的检查点
    final.pt                    使用 --refit 重训得到的检查点
  test/
    metrics.json                Accuracy、Macro-F1、测试样本数与模型配置
    predictions.csv             逐图真实标签、预测标签和分类正误
    features.npz                512 维深度特征、图像编号和标签
    classification_report.json  分类报告
    per_class_metrics.csv       各类别的精确率、召回率和 F1
    test_examples.png           测试图像的中心裁剪、真实类别与预测类别
    confusion_matrix.csv        混淆矩阵计数
    confusion_matrix.png        混淆矩阵图
    confusion_normalized.png    按真实类别归一化的混淆矩阵图
```

将 `metrics.json` 的 `accuracy`、`macro_f1` 与同一数据集的 [PJ2 测试指标](../results/pj2/full/20261126T075826078890Z/test_metrics.csv) 对照。分析错分样本时，按 `image_id` 关联两项实验的 `predictions.csv`。`features.npz` 中的 `features` 矩阵每行对应一张图，其编号和真实标签分别保存在同一行的 `image_id` 与 `label` 中。

测试样例图上排展示正确预测，下排展示错误预测，每排最多三张。按固定种子抽取，优先展示不同真实类别。两排的图片数量仅用于举例，整体错误分布见归一化混淆矩阵。

## 可复现性说明

检查点记录数据集、类别顺序、划分清单的 SHA-256 和自检样本上限。复测会核对清单摘要和类别顺序，并沿用训练时的样本设置。正式对比应使用全量数据训练所得的检查点。

## 项目结构

```text
src/pj3/
  __main__.py        train、evaluate 命令行入口
  data.py            PJ2 清单读取、图像变换与批次加载
  experiment.py      模型、训练、检查点选择、复测与特征导出
src/evaluate.py      两项实验共用的分类指标与混淆矩阵
```

## 方法参考

- ResNet-18 的模型接口、ImageNet 权重及推理预处理见 [torchvision 官方说明](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)。
