# Smooth-Lion

在 CIFAR-10 上训练适配 32×32 图像的 ResNet-18，复现 Lion 的参数更新规则，并比较 SGD、AdamW、Lion 和 Smooth-Lion。

## 方法

Lion 对梯度和历史动量的插值结果 `update` 取符号。Smooth-Lion 为每个参数张量计算 `rms = sqrt(mean(update²) + eps)`，使用 `tanh(update / (alpha * rms))` 作为更新方向。两者都保存一份历史动量，并在方向更新前执行解耦权重衰减。实现见 [optimizers.py](optimizers.py)。

## 在 Windows 上复现

在项目根目录打开 PowerShell。下面给出 Python 3.12 与 CUDA 12.8 版 PyTorch 的安装方式。训练使用 RTX 5060 Ti。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install numpy pandas matplotlib tqdm
```

训练脚本首次运行会将 CIFAR-10 下载到 `data/`。四组主实验均使用 batch size 128、随机种子 42、100 个 epoch 和余弦退火学习率调度。使用同一标签再次训练会覆盖该标签的结果。

### 四组主对比

```powershell
.\.venv\Scripts\python.exe train.py --opt sgd --epochs 100 --lr 0.1 --wd 5e-4 --tag main_sgd
.\.venv\Scripts\python.exe train.py --opt adamw --epochs 100 --lr 1e-3 --wd 1e-2 --tag main_adamw
.\.venv\Scripts\python.exe train.py --opt lion --epochs 100 --lr 1e-4 --wd 1e-1 --tag main_lion
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 0.5 --tag main_smooth_lion
```

### 平滑系数消融

以下五组均单独训练，包括再次运行的 α=0.5。

```powershell
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 0.05 --tag ablation_alpha_0.05
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 0.2 --tag ablation_alpha_0.2
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 0.5 --tag ablation_alpha_0.5
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 1.0 --tag ablation_alpha_1.0
.\.venv\Scripts\python.exe train.py --opt smooth_lion --epochs 100 --lr 1e-4 --wd 1e-1 --alpha 2.0 --tag ablation_alpha_2.0
```

### 生成图表

```powershell
.\.venv\Scripts\python.exe plot.py
```

每次训练结束后会在 `results/` 写出逐轮历史 CSV 和汇总 JSON。运行绘图命令后会在 `figures/` 生成 `fig1_convergence.png`、`fig2_oscillation_and_memory.png` 和 `fig3_alpha_ablation.png`。

## 主实验结果

| 优化器 | 第 100 轮准确率 | 最高准确率 | 后期批次损失标准差 | 优化器状态（MiB） | 耗时（s） |
|---|---:|---:|---:|---:|---:|
| SGD（动量 0.9） | 94.85% | 94.90% | 0.0025 | 42.63 | 1842.5 |
| AdamW | 93.59% | 93.65% | 0.0026 | 85.25 | 1841.1 |
| Lion | 93.08% | 93.18% | 0.0016 | 42.63 | 2121.2 |
| Smooth-Lion（α=0.5） | 93.29% | 93.38% | 0.0017 | 42.63 | 2143.3 |

后期批次损失标准差取最后 10 轮，每轮先计算各训练批次损失的标准差，再对 10 个值求平均。四组主实验记录的 CUDA 峰值分配内存均为 2270.0 MiB。

## 平滑系数消融结果

| α | 第 100 轮准确率 | 最高准确率 | 后期批次损失标准差 |
|---:|---:|---:|---:|
| 0.05 | 93.65% | 93.70% | 0.0015 |
| 0.2 | 93.49% | 93.61% | 0.0015 |
| 0.5 | 93.17% | 93.24% | 0.0016 |
| 1.0 | 93.21% | 93.27% | 0.0014 |
| 2.0 | 93.02% | 93.05% | 0.0016 |

五个候选值中，α=0.05 的最终准确率最高，α=1.0 的后期批次损失标准差最低。α=0.5 的两次运行均设置种子 42，最终准确率分别为 93.29%（主实验）和 93.17%（消融）。以上为同一测试集上的实测结果，跨随机种子的稳定性和参数选择的泛化效果仍需独立验证。

## 原始论文

Chen et al. [Symbolic Discovery of Optimization Algorithms](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9a39b4925e35cf447ccba8757137d84f-Abstract.html). NeurIPS 2023.
