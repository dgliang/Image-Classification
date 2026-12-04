# Image-Classification: HSV 直方图与 SIFT-BoW 特征对比

本项目在 Food-101 六类子集与 Imagenette 两个数据集上，系统比较两种手工特征（HSV 颜色直方图、SIFT + 词袋模型）与两种分类器（kNN、线性 SVM）的组合效果，共 8 组配置。实验全程在 CPU 上完成，不依赖 GPU。

## 实验目标

- 比较**全局颜色统计**与**局部特征词袋**两种图像表示的分类能力；
- 比较 kNN 与线性 SVM 在同一特征下的表现；
- 在统一的实验协议下完成参数选择、模型训练、测试评估与结果校验，避免测试集信息泄漏。

## 实验设计

### 数据集

| 数据集 | 类别 | 训练 / 测试 | 说明 |
| --- | --- | --- | --- |
| Food-101 六类子集 | sushi、tacos、takoyaki、tiramisu、tuna_tartare、waffles | 4,500 / 1,500 | 按官方 `meta/train.txt`、`meta/test.txt` 划分 |
| Imagenette | 10 类 | 9,469 / 3,925 | 按官方 `train`、`val` 划分，官方验证集在本次实验中作为测试集 |

### 特征

| 特征 | 实现要点 | 维度 |
| --- | --- | --- |
| HSV 颜色直方图 | OpenCV BGR→HSV；三维联合直方图 8×8×8；H ∈ [0,180)，S/V ∈ [0,256)；L1 归一化 | 512 |
| SIFT + BoW | 灰度图；每张图最多保留 500 个关键点的 128 维描述子；MiniBatchKMeans 聚类 256 个视觉词；最近中心硬分配；L1 归一化 | 256 |

- 图像预处理：保持宽高比，长边缩放至不超过 320 像素；小于该尺寸的图像不放大。
- 词典仅在训练数据上拟合：验证阶段使用内部训练子集，最终阶段使用完整官方训练集；两个数据集独立构建词典。
- 无 SIFT 关键点的图像保留为零向量，并单独统计数量。

### 分类器

| 分类器 | 参数搜索空间 | 实现 |
| --- | --- | --- |
| kNN | k ∈ {1, 3, 5, 7} | 欧式距离、均匀投票、暴力搜索 |
| 线性 SVM | C ∈ {0.1, 1, 10} | LinearSVC，L2 正则、squared hinge、one-vs-rest |

两种特征均使用 L1 归一化，可解释为单张图像的颜色频率或视觉词频率；不额外使用 StandardScaler 或 PCA。

### 评估协议

- 从官方训练集按类别分层抽取 20% 作为内部验证集（`seed=42`），仅用于选择 k / C。
- 参数选择规则：验证集 Accuracy 最大；并列时取较小的候选值（确定性规则，不保证最优复杂度）。
- 选定参数后，在完整官方训练集上重新拟合词典与分类器，仅在官方测试集上评估。
- 8 组配置均包含 `validate` 与 `final` 两个阶段，共 16 组结果。

## 环境与依赖

| 项目 | 版本 / 配置 |
| --- | --- |
| Python | 3.11.4 |
| 关键依赖 | numpy 2.2.6、opencv-python-headless 4.11.0.86、scikit-learn 1.6.1、matplotlib 3.10.1 |
| 硬件 | 仅 CPU；OpenCV/BLAS 默认最多 4 个线程，可用 `--threads` 调整 |

完整依赖见 [requirements.txt](../requirements.txt)。

```sh
cd ./Image-Classification
python -m venv .venv
```

激活虚拟环境后安装依赖：

```sh
python -m pip install -r requirements.txt
```

以下命令在仓库根目录执行。

## 使用说明

### 1. 数据准备

将课程提供的两个压缩包放入项目 `data/` 目录：

```text
Image-Classification/
  data/
    PJ2--food_101_dataset.tgz
    PJ2--imagenette2-320.tgz
```

压缩包由课程资料页提供（[elearning 课程资料目录](https://elearning.fudan.edu.cn/courses/114566/files/folder/2-PJ%E7%9B%B8%E5%85%B3%E6%96%87%E6%A1%A3)）。两个文件由 Git LFS 管理；若检出后为 LFS 指针文件，请先执行 `git lfs pull`。

执行数据准备：

```sh
python main.py prepare
```

该命令会安全解压压缩包、逐张解码图片、计算 SHA-256、校验样本数量，并生成 JSON/CSV 样本清单与审计文件。默认路径相对于项目根目录，而非终端工作目录；可用 `--archives` 指定压缩包目录，用 `--data-dir` 指定解压目标目录。重复执行会复用已成功解压的数据，但会重新校验全部图片。已解压的原图不应修改；如需修改，须重新运行 `prepare` 更新清单，否则缓存无法识别改动。

### 2. 流程自检（smoke）

```sh
python main.py run --profile smoke --stage all
```

smoke 配置每个类别分别抽取 20 张官方训练图片和 20 张官方测试图片，内部训练/验证约为 16/4，词典规模 32、描述子预算 5,000。**smoke 结果仅用于验证程序流程，不能作为实验结论。**

### 3. 正式实验

先用内部验证集选择参数：

```sh
python main.py run --profile full --stage validate
```

确认方案后，用完整官方训练集重新训练并评估官方测试集：

```sh
python main.py run --profile full --stage final
```

`validate` 与 `final` 必须使用相同参数。若方案已确定，也可一次完成：

```sh
python main.py run --profile full --stage all
```

仅运行特定数据集或特征：

```sh
python main.py run --dataset food --features hsv --stage validate
python main.py run --dataset imagenette --features bow --stage validate
```

`--dataset` 可选 `food`、`imagenette`、`all`；`--features` 可选 `hsv`、`bow` 或同时指定。默认阶段为 `validate`，不会计算测试集指标；`final` 要求同一配置已存在验证阶段的选参文件。

### 4. 单图预测

```sh
python main.py predict --model "outputs/pj2/full/food/<run_id>/bow/final/svm/model.joblib" --image "./path/to/image.jpg"
```

请将示例路径替换为实际实验生成的模型路径。仅加载自行生成或来源可信的 joblib 文件。

### 5. 结果校验与测试

```sh
python verify_outputs.py --profile full
python -m unittest discover -s tests -v
python -m pip check
```

`verify_outputs.py` 默认校验 smoke 输出；正式实验完成后使用 `--profile full`，核对 16 组验证/测试结果，包括指标重算、样本覆盖、词典训练样本隔离、模型重载后预测一致性，以及最终评估是否使用完整官方训练/测试集。**全部校验通过后，脚本会自动创建 `results/pj2/full/<归档时间戳>/`**，保存八组测试指标、16 组验证/测试指标、两个数据集的配置及核验记录。

## 命令行参数

| 子命令 | 参数 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `prepare` | `--archives` | `data/` | 压缩包所在目录 |
| | `--data-dir` | `data/` | 解压目标目录 |
| | `--dataset` | `all` | `food` / `imagenette` / `all` |
| `run` | `--dataset` | `all` | 同 `prepare` |
| | `--features` | `hsv bow` | 可指定一个或多个 |
| | `--profile` | `full` | `full` / `smoke` |
| | `--stage` | `validate` | `validate` / `final` / `all` |
| | `--seed` | `42` | 随机种子 |
| | `--val-fraction` | `0.2` | 内部验证集比例 |
| | `--max-side` | `320` | 图像长边上限 |
| | `--bins` | `8 8 8` | HSV 直方图分箱数 |
| | `--max-keypoints` | `500` | 每张图 SIFT 关键点上限 |
| | `--vocab-size` | `256`（smoke 为 32） | BoW 词典规模 |
| | `--descriptor-budget` | `100000`（smoke 为 5000） | 词典训练描述子预算 |
| | `--knn-k` | `1 3 5 7` | kNN 候选值 |
| | `--svm-c` | `0.1 1 10` | SVM 候选值 |
| | `--threads` | `4` | OpenCV/BLAS 线程数 |
| `predict` | `--model` | 必填 | 保存的模型路径 |
| | `--image` | 必填 | 待预测图片路径 |

参数调整示例（`validate` 与 `final` 需保持一致）：

```sh
python main.py run --stage validate --vocab-size 128 --descriptor-budget 50000 --max-keypoints 300 --threads 4
```

若需比较多个词典规模或其他特征配置，应分别运行 `validate` 并依据验证结果选定配置，再对选定配置运行 `final`。程序不会跨配置自动选优。

## 实验结果

`results/pj2/full/original_outputs` 中保存了最新一次的完整实验结果。实验环境：Python 3.11.4，CPU，默认 4 线程。全量流程：

```sh
python main.py prepare
python main.py run --profile full --stage all
python verify_outputs.py --profile full
```

| 数据集 | 特征 | 分类器 | 验证集选定参数 | 测试 Accuracy | 测试 Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| Food-101 六类 | HSV 颜色直方图 | kNN | k=5 | 27.47% | 0.2559 |
| Food-101 六类 | HSV 颜色直方图 | 线性 SVM | C=10 | 36.27% | 0.3579 |
| Food-101 六类 | SIFT/BoW | kNN | k=7 | 36.87% | 0.3671 |
| Food-101 六类 | SIFT/BoW | 线性 SVM | C=10 | **54.20%** | **0.5407** |
| Imagenette | HSV 颜色直方图 | kNN | k=7 | 34.32% | 0.3446 |
| Imagenette | HSV 颜色直方图 | 线性 SVM | C=10 | 37.04% | 0.3526 |
| Imagenette | SIFT/BoW | kNN | k=7 | 37.38% | 0.3719 |
| Imagenette | SIFT/BoW | 线性 SVM | C=10 | **53.02%** | **0.5159** |

结论：

- 两个数据集上均为 **SIFT/BoW + 线性 SVM** 表现最好；
- 固定为线性 SVM 时，BoW 相比颜色直方图的准确率分别提升 **17.93** 和 **15.97** 个百分点；
- 固定特征时，线性 SVM 在两个数据集上的准确率与 Macro-F1 均高于 kNN。

结果表明，在当前配置下，局部特征的词袋表示比全局颜色统计更有效。

结果归档位于 `results/pj2/full/20261126T075826078890Z/`：[八组测试指标](../results/pj2/full/20261126T075826078890Z/test_metrics.csv)、[验证与测试完整指标](../results/pj2/full/20261126T075826078890Z/all_metrics.csv)、[Food-101 配置](../results/pj2/full/20261126T075826078890Z/food_config.json)、[Imagenette 配置](../results/pj2/full/20261126T075826078890Z/imagenette_config.json)、[运行核验记录](../results/pj2/full/20261126T075826078890Z/run_info.json)。16 组验证/测试输出均已通过指标重算、样本覆盖、词典训练样本隔离和模型重载预测一致性检查。

## 输出与缓存

```text
Image-Classification/
  results/pj2/
    full/                  已校验的正式实验归档
      latest.json          指向最近一次成功归档的相对目录
      <归档时间戳>/
        test_metrics.csv   八组正式测试结果
        all_metrics.csv    16 组验证/测试结果
        food_config.json
        imagenette_config.json
        run_info.json      实验编号、校验时间及源汇总文件摘要
    smoke/                 已校验的小样本流程归档
  outputs/pj2/
    smoke/                 流程自检结果，不作为正式结论
    full/                  正式实验结果
      latest_summary.csv   本次命令涉及的数据集结果汇总
      food/<run_id>/
        config.json        数据清单、参数、源码与依赖版本摘要
        environment.json   运行环境信息
        split_manifest.csv 样本划分清单
        summary.csv
        hsv/ 或 bow/
          selection.json
          search.csv
          validate/ 或 final/
            features.npz
            feature_timing.json
            vocabulary.joblib / vocabulary.json    仅 BoW
            knn/ 或 svm/
              model.joblib
              metrics.json
              predictions.csv
              classification_report.json
              per_class_metrics.csv
              confusion_matrix.csv
              confusion_matrix.png
              confusion_normalized.png
```

- 描述子缓存以原图 SHA-256、图像 ID、特征提取配置和 OpenCV 版本命名。
- BoW 词典文件记录实际参与拟合的图像 ID，可用于检查词典与验证/测试集是否存在交集。
- 特征矩阵文件保存图像 ID 与标签，不应假定不同文件之间的遍历顺序一致。
- 耗时分开记录：分类器训练/预测时间、特征矩阵实际处理时间、缓存中的原始单图提取时间、词典训练时间。缓存命中时的墙钟时间不代表重新提取特征的成本；BoW 词典训练成本由两个分类器共享，不应在总成本中重复累加。

## 可复现性说明

- `run_id` 由数据清单、参数、源码与关键依赖版本共同生成。更改代码、数据或参数会产生新目录，避免结果混淆；因此代码修改后运行 `final` 可能要求先重新运行 `validate`。
- 重复执行相同实验会更新相同目录；重要结果请先另行备份。同一配置不建议同时启动多个写入进程。
- 分类器出现收敛警告时程序会直接失败，避免在未收敛模型上产出结果。
- 审计会记录训练集与测试集之间内容重复（SHA-256 相同）的图片，但保留官方划分不变。

## 项目结构

```text
Image-Classification/
  main.py                  命令行入口
  verify_outputs.py        结果校验脚本
  src/data.py              数据解压、审计与划分
  src/pj2/features.py          HSV、SIFT、BoW 特征与缓存
  src/pj2/experiment.py        选参、训练、模型保存、单图预测
  src/evaluate.py          指标计算与混淆矩阵
  tests/test_pipeline.py   数据隔离、安全解压、特征边界测试
  data/                    LFS 数据压缩包、解压图像、清单与审计结果
  cache/pj2/                   按图像内容与特征配置区分的缓存
  results/pj2/                 归档的实验结果
  outputs/pj2/                 程序运行输出
```

## 方法参考

- HSV 直方图：将 HSV 空间划分为固定区间，统计各区间像素频率，不显式保留像素空间位置。
- SIFT：尺度空间关键点检测、主方向分配与局部梯度描述。[OpenCV SIFT](https://docs.opencv.org/4.11.0/d7/d60/classcv_1_1SIFT.html)
- BoW：以训练描述子的聚类中心作为视觉词，将每张图像的局部描述子映射为词频。[MiniBatchKMeans](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.MiniBatchKMeans.html)
- kNN：按特征欧式距离选择最近的 k 个训练样本并投票。[KNeighborsClassifier](https://scikit-learn.org/1.6/modules/generated/sklearn.neighbors.KNeighborsClassifier.html)
- 线性 SVM：学习线性分类边界，以 one-vs-rest 方式实现多分类。[LinearSVC](https://scikit-learn.org/1.6/modules/generated/sklearn.svm.LinearSVC.html)
- 训练与评价隔离：[scikit-learn 数据泄漏说明](https://scikit-learn.org/1.6/common_pitfalls.html)
