# IFDM 稀疏导频跟踪数据集

[下载训练数据和完整说明（ZIP，约 1.53 MB）](./IFDM-Dataset-9000.zip?raw=true)

本数据集用于比较普通条件扩散和 Diffusion Forcing 在稀疏导频下的因果信道跟踪能力。实验在同一批轨迹上配对重放不同导频间隔，测量未编码 BER，并报告满足 1% BER 门限的最大已测间隔。

## 数据组成

全部 9,000 条独立轨迹使用相位连续四径信道。**帧首前导和所有周期叠加导频均为上扫 chirp。** 每块含 128 个有效采样和 16 个 CP 采样，采样率为 3.84 MHz。

| 集合 | 轨迹数 | 每条载荷块数 |
| --- | ---: | ---: |
| 训练 | 5,000 | 600 |
| 验证 | 500 | 600 |
| 同分布测试 | 1,000 | 600 |
| 跨分布测试 | 1,500 | 600 |
| 长时间跟踪 | 1,000 | 12,120 |

训练集的四径时延为 `[0, 2, 5, 9]` 个采样点，最大归一化多普勒为 0.025。跨分布测试在同一信道模型内分别留出时延档、多普勒档和噪声条件。每块输入为 128 个复接收采样及公开参数，标签为与该块对齐的 128 点复块均值信道频响。

## 快速读取

需要提前生成固定条件的接收波形和 CSI 数组时，请看[从种子生成训练数据的教程](./GENERATE_DATASET.md)，可用随附脚本先生成两条轨迹跑通流程。

下载并解压 ZIP，进入解压目录。HDF5 分片存储实际生成的路径参数和波形种子，读取时按指定条件生成接收波形与 CSI 标签。

```sh
python -m pip install numpy h5py
python verify_dataset.py
```

```python
from read_dataset import read_window, split_files

shard = split_files("data", "train")[0]
x, label, ids = read_window(shard, row=0, start=121, count=32, k=24)
assert x["y"].shape == label["H_bar"].shape == (32, 256)
```

解压目录里的 `README.md` 说明原方案的改动、训练步骤、评估口径和完整文件树。`manifest.json` 记录分片、轨迹编号和参数。运行包内的 MATLAB OAMP 接口需要访问原 MATLAB 实现；读取与重放使用 NumPy 和 h5py 即可。
