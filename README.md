# MSTAR 图像分类鲁棒性实验

模式识别课程 D03 项目。实验使用 MSTAR 标准工况（SOC）的十类幅度、相位双通道图像，在 A-ConvNet 基线上比较普通训练、仅噪声增强、仅遮挡增强和联合增强。主要指标为总体分类准确率。退化工况下的准确率差值以百分点表示。

## 数据与环境

原始数据采用 `soc_complex` 划分，训练集包含 2,747 幅原始图像，测试集包含 2,425 幅。训练样本按图块构造，测试指标按原始测试图像计数。[MSTAR 数据集](https://github.com/omae11/MSTAR-dataset)

本机环境记录为 Windows、Python 3.12.14、NumPy 2.5.2 和 PyTorch 2.14.0（CUDA 13.0 构建）。实验历史和遮挡评估明细为 JSON，噪声与遮挡两项评估另有 CSV 汇总，可直接用表格软件查看。

## 分支说明

| 分支 | 包含的代码和材料 |
| --- | --- |
| `main` | A-ConvNet 基线的数据读取、样本构造、模型和训练代码。基线与三种增强实验的已有结果统一收录在 [experiments/](experiments/)。 |
| `feature-speckle-noise` | 相干斑噪声增强模块及其测试，以及噪声实验结果的汇总、绘图脚本。 |
| `feature-occlusion` | 块状遮挡增强模块及其检查脚本，另含遮挡实验的逐轮训练记录和评估结果。 |
| `feature-joint-augmentation` | 四种训练模式的统一实现，含噪声、遮挡和联合增强模块，以及联合增强实验的九份训练记录。 |

## 主分支文件

| 材料 | 位置 |
| --- | --- |
| 原始数据读取、样本构造 | [数据读取](baseline/read_mstar.py)、[数据集](baseline/dataset.py) |
| 基线模型、训练与训练期间的评估 | [模型](baseline/model.py)、[训练入口](baseline/train.py) |
| 各种子的逐轮训练记录 | [实验历史](experiments/history/) |
| 相干斑噪声评估 | [逐种子指标 CSV](experiments/degraded/degraded_accuracy.csv) |
| 遮挡评估 | [评估明细 JSON](experiments/robustness/robustness-evaluation-final.json)、[汇总 CSV](experiments/robustness/robustness-comparison-final.csv) |

## 随机种子与报告口径

核心训练使用 **12456、12457、12477** 三个随机种子，每次 100 轮。报告表 4 取每个种子在标准工况 S0 下的最佳测试准确率，再对三个种子求平均，得到 **99.11%**。下表列出与表 4 对应的记录，便于区分同目录中其他基线实验。

| 随机种子 | 表 4 对应的训练记录 | 最佳轮次 |
| --- | --- | ---: |
| 12456 | [baseline1](experiments/history/history-baseline1-seed12456.json) | 28 |
| 12457 | [baseline2](experiments/history/history-baseline2-seed12457.json) | 23 |
| 12477 | [baseline2](experiments/history/history-baseline2-seed12477.json) | 53 |

报告表 5 展示 10%、20% 两组遮挡增强的三种子结果，目录中另收录 30% 组的训练记录。表 7 汇总三组联合增强各自的三种子结果。表 8 的复合退化对比和表 9 的全遮挡负对照均使用种子 12456，表 9 的基线列沿用表 4、表 5 的三种子均值。

## 四种训练模式的统一入口

**分支：`feature-joint-augmentation`　入口文件：`baseline/train.py`**

该分支的训练入口同时支持普通基线（`baseline`）、仅噪声增强（`noise`）、仅遮挡增强（`occlusion`）和联合增强（`joint`）。四组实验共用同一套训练代码。`main` 下的同名文件对应普通基线训练。

该入口覆盖训练及训练期间的标准工况测试。报告中的独立退化评估属于另一环节，已有评估结果见主分支的 `experiments/`。
