# 手写数字识别中的错分偏向

**为什么模型会把不同的数字都认成 8？** 在 scikit-learn Digits 的一次顺序划分中，把 RBF SVM 的 `gamma` 从 0.001 调到 0.01 后，272 个错误里有 265 个被预测成了 8。换掉数据划分，这个现象还在吗？

[查看可执行分析笔记和错分矩阵](analysis.ipynb) · [逐次实验数据](results/sensitivity.csv) · [其他三个实验](#其他三个实验)

![20 组配对实验。每列使用同一份分层划分，上下两点分别表示两个 gamma 的准确率，底部数字为大 gamma 下最常见的错误预测。](results/splits.png)

每列是一组配对实验。两次训练使用完全相同的 898 张训练图、899 张测试图、原始 64 维像素和 `C=1`，只改变 `gamma`。底部方框标出大 `gamma` 下最常出现的错误预测。

- **性能下降在 20 次划分中都出现。** 平均准确率从 98.77% 降至 80.01%，相差 18.76 个百分点。
- **最常被错猜的数字会变。** 20 次中有 12 次是 5，7 次是 8，1 次是 3。种子 0 下，203 次错误全被判成 8。种子 2 下，198 次错误里只有 3 次被判成 8。

## 怎么区分参数影响和划分影响

先复现课程的顺序划分，然后检查训练集内的五折预测，最后固定训练规模做 20 次分层随机划分。表中“误判成 8”只统计真实类别不为 8、模型却预测为 8 的样本。

| 评估方式 | gamma | 准确率 | 误判成 8 / 全部错误 |
|---|---:|---:|---:|
| 按原顺序留出后 899 张 | 0.001 | 96.89% | 6 / 28 |
| 同一顺序划分 | 0.01 | 69.74% | 265 / 272 |
| 前 898 张内分层五折，合并折外预测 | 0.001 | 98.89% | 1 / 10 |
| 同一组折外预测的另一参数 | 0.01 | 81.40% | 60 / 167 |

五折中每个模型只用约 718 张训练图，所以和原实验的差异不能只归因于划分方式。配对实验把训练规模固定为 898。完整数据见 [分类指标](results/svm.csv) 和 [混淆矩阵](results/confusion.csv)。

**局限与下一步。** 这项探索始于观察原测试集。20 次划分重复使用同一批 1,797 张图，也没有按书写者分组。结论仅适用于当前数据、像素尺度和两组参数。RBF 核随距离平方指数衰减，增大 `gamma` 会缩小相似样本的影响范围。下一步可以固定划分，统计每张测试图与训练集的最大核相似度，再比较正确与错误样本的分布，检验局部相似度是否有助于解释错分集中。

## 复现主实验

在 Python 3.13 虚拟环境中，从仓库根目录运行以下命令。Digits 随 scikit-learn 提供。主实验无需 GPU、TensorFlow 或外部数据文件。

```bash
python -m pip install -r requirements.txt
python digits.py
python sensitivity.py
python plot.py
python -m unittest -v
```

- [digits.py](digits.py) 生成 SVM、错分矩阵和聚类指标。[sensitivity.py](sensitivity.py) 使用种子 0 至 19，每次划分输出两行。
- [plot.py](plot.py) 读取结果表并重绘上图。[测试](test_digits.py) 核对错误计数、原始划分、种子 0 的预测和配对统计。
- 交互运行可额外安装 `python -m pip install notebook ipykernel`，然后执行 `python -m notebook analysis.ipynb`。

## 其他三个实验

| 实验 | 控制变量与观察 | 结果 |
|---|---|---|
| Digits 无监督聚类 | 在标准化的 64 维特征上拟合 K-Means，标签仅用于事后评价。固定 k-means++ 和 10 次初始化，簇数从 10 减至 8 | [ARI 从 0.5344 降至 0.4687](results/kmeans.csv) |
| MNIST 单层 Softmax 分类 | 55,000 张训练图，每批 100 张。固定学习率 0.1，将更新次数从 1,000 增至 2,000 | [测试准确率从 91.02% 升至 91.67%](results/mnist.csv)，多答对 65 张 |
| OpenFace 特征与线性 SVM | 使用预训练网络编码为 128 维向量。在 30 张训练图内进行[分层五折验证](results/face_cv.csv)，固定 C=1 后评估留出照片 | [15/15](results/face_test.csv)，仅覆盖三个已知身份，未评估陌生人拒识 |

### 可选复现

**MNIST**　安装 `python -m pip install -r requirements-mnist.txt`，运行 `python mnist.py`。首次运行可能由 Keras 下载数据。已有原始 Keras 文件可用 `python mnist.py --data /path/to/mnist.npz`。

**人脸分类**　安装 `python -m pip install -r requirements-faces.txt`。准备有权使用的本地照片，训练和测试目录均按 `身份编号/*.jpg` 组织，每张图中应有一张可检出的脸。两个目录的身份集合要相同，每人至少 5 张训练图。模型目录下需要 `shape_predictor_68_face_landmarks.dat` 和 `nn4.small2.v1.t7`。

```bash
python faces.py --train data/train --test data/test --models models
```

本次使用 Georgia Tech 的 s01、s02、s03，每人 01–10 号训练、11–15 号测试。脚本检查重复文件，只写汇总指标。仓库不包含人脸图片、特征向量、分类器或模型权重。使用其他数据时，结果会随照片、身份数和划分变化。

## 来源与范围

这是一份基于[课程示例](https://github.com/liuhuijiayou/MachineLearningClass)整理的学习项目。课程部分复现分类、聚类、单层网络和人脸识别。扩展部分考察错分集中现象，补充了折外预测、配对实验和自动测试。代码整理和扩展实验使用了 AI 编程工具辅助。

- 数据来自 [scikit-learn Digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)、[Keras MNIST](https://keras.io/api/datasets/mnist/) 和 [Georgia Tech Face Database](https://www.anefian.com/research/face_reco.htm)。
- [OpenFace 模型](https://cmusatyalab.github.io/openface/models-and-accuracies/)与 [dlib 关键点模型](https://github.com/davisking/dlib-models)需另行获取，使用前请查看各自的使用条件。
- [对齐代码](third_party/align_dlib.py)来自 [CMU OpenFace 0.2.1](https://github.com/cmusatyalab/openface/blob/0.2.1/openface/align_dlib.py)，保留原版权声明和 [Apache 2.0 许可](third_party/LICENSE-OpenFace.txt)。
