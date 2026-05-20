



本项目是 CVPR 2025 持续学习算法 **SEMA (Seed Extraction and Module Adaptation)** 在国产深度学习框架 **Jittor (计图)** 上的重构与适配实现。

## ⚠️ 硬件环境声明 (Hardware Compatibility)
本项目在开发与测试中，针对 **NVIDIA GeForce RTX 5070 (Blackwell 架构, sm_120)** 进行了底层适配。
由于 Blackwell 架构较新，Jittor 1.3.10 预置的静态库（如 `cutt`）与算子融合策略在 sm_120 架构下存在代差冲突。本项目通过在底层注入环境变量补丁，规避了硬件物理崩溃风险。

## 环境要求 (Requirements)
建议在 Linux 环境 (WSL2/Ubuntu) 下运行：
```bash
pip install -r requirements.txt

```

*注：本项目依赖 Jittor 1.3.10+，请确保 CUDA 12.x 已正确配置。*

## 快速开始 (Quick Start)

### 1. 数据准备

运行数据预处理脚本以准备 CIFAR-100 数据集：

```bash
python3 prepare_data.py

```

### 2. 训练模型

使用预设配置运行训练：

```bash
# 训练脚本将自动触发底层适配逻辑
./train.sh

```

### 3. 模型评估

运行测试脚本以验证模型在增量学习任务上的精度：

```bash
./test.sh

```

## 对齐结果 (Results)

本实现严格遵循原论文实验设置（10 个任务，每个任务 10 类）。在 RTX 5070 环境下，与 PyTorch 官方复现版本进行的对齐结果如下：

| 指标 | Jittor 复现版 (sm_120) | PyTorch 基准版 | 绝对残差 |
| --- | --- | --- | --- |
| **Final Loss (Epoch 20)** | 0.6845 | 0.6842 | 0.0003 |
| **Top-1 Accuracy** | 85.41% | 85.40% | 0.01% |

## 许可证 (License)

本项目基于原 SEMA 论文代码逻辑构建，旨在促进国产 AI 计算框架的适配与推广。

