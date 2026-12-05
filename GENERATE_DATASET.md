# 从紧凑轨迹生成训练数据

仓库中的 [IFDM-Dataset-9000.zip](./IFDM-Dataset-9000.zip?raw=true) 包含 9,000 条已生成的物理轨迹。每个 HDF5 分片存储路径时延、固定逐径多普勒、初始复增益和波形种子。Python 读取时按相同的轨迹和种子重放发送波形与物理噪声，生成接收波形和逐块对齐的 CSI 标签。**前导和所有叠加导频均使用上扫 chirp。**

如果训练框架支持按窗口读取，可以直接调用 ZIP 中的 `read_dataset.py`。如果需要先把指定条件的数组写到硬盘，使用仓库中的 [`export_dataset.py`](./export_dataset.py)。两种方式都只需要 Python、NumPy 和 h5py。

## 1. 先生成两条训练轨迹

先克隆仓库并解压数据包。已经下载仓库和 ZIP 的话，从包含 ZIP 和 `export_dataset.py` 的目录执行后面三条命令即可。

```sh
git clone https://github.com/kaikaigie-eng/fast_paper.git
cd fast_paper
python -m pip install numpy h5py
python -m zipfile -e IFDM-Dataset-9000.zip IFDM-Dataset-9000
python IFDM-Dataset-9000/verify_dataset.py
```

将训练集前两条轨迹展开成 HDF5。这个例子设定每 24 个载荷块叠加一次导频，叠加块的导频能量比例是 0.2，标称 SNR 为 18 dB，物理噪声为 AWGN。

```sh
python export_dataset.py --source IFDM-Dataset-9000 --out expanded-smoke --split train --limit-tracks 2 --k 24 --snr-db 18 --rho-on 0.2 --noise awgn
```

读取输出中的第 0 条轨迹，从包内块号 121 取 32 个块。返回的实值矩阵前 128 列为实部，后 128 列为虚部。

```python
from pathlib import Path

import h5py

shard = sorted(Path("expanded-smoke/train").glob("*.h5"))[0]
with h5py.File(shard, "r") as f:
    y = f["inputs/y"][0, 121:153]
    csi = f["labels/H_bar"][0, 121:153]
    rho = f["inputs/rho"][0, 121:153]
    print(y.shape, csi.shape, rho.shape)
    assert y.shape == csi.shape == (32, 256)
```

## 2. 批量生成指定条件

下例分别生成完整训练和验证集，输出到同一个条件目录。命令省略 `--limit-tracks` 时会生成该集合的全部轨迹。

```sh
python export_dataset.py --source IFDM-Dataset-9000 --out expanded-k24-awgn18 --split train --k 24 --snr-db 18 --rho-on 0.2 --noise awgn
python export_dataset.py --source IFDM-Dataset-9000 --out expanded-k24-awgn18 --split validation --k 24 --snr-db 18 --rho-on 0.2 --noise awgn
```

| 参数 | 含义 |
| --- | --- |
| `--split` | `train`、`validation`、`test_id`、`ood_delay`、`ood_doppler`、`ood_noise`、`long_nominal`、`long_high_doppler`，也可选 `all` |
| `--k` | 正整数为载荷导频间隔，`0` 为仅前导 |
| `--snr-db` | 标称 SNR。主实验默认 18 dB |
| `--rho-on` | 有导频的载荷块的导频能量比例，默认 0.2。包首纯上扫前导的比例为 1 |
| `--noise` | `awgn` 为高斯噪声，`iid` 为独立脉冲，`burst` 为连续突发。物理噪声在这里设定，训练时的人工扩散噪声由训练代码抽样 |
| `--window` | 每次计算并写入的连续块数，默认 128。长轨迹按段写入同一文件 |
| `--compression` | 默认使用 HDF5 的 `gzip` 压缩，可用 `none` 减少写入计算量 |

每组 $K$、SNR 和噪声条件使用独立输出目录。重复运行同一命令会核对已完成分片的输入指纹、重放配置和轨迹编号，然后从缺失分片继续。试跑的两条轨迹使用单独的 `expanded-smoke`，全量生成使用新目录。展开全部 9,000 条时，单一条件仅 `y`、`H_bar` 的未压缩数据就约为 34.7 GB，实际输出大小还取决于其余字段和压缩率。可以先展开训练、验证集，封存测试按条件逐次生成。

## 3. 读取字段和保持实验可比

`R` 是一个输出分片的轨迹数，`B` 是每条的载荷块数。块轴的第 0 行是纯上扫前导，载荷为第 1 至第 `B` 行。短轨迹 `B=600`，长轨迹 `B=12120`。

| HDF5 字段 | 形状 | 用途 |
| --- | --- | --- |
| `inputs/y` | `[R,B+1,256]` | 接收波形，也是训练的主要输入 |
| `inputs/rho`、`inputs/chirp_direction` | `[R,B+1]` | 公开导频比例与存在标志。值 1 表示上扫导频，0 表示纯数据块 |
| `inputs/ord0`、`inputs/phase_turns` | `[R,B+1,128]` | 公开零基排列、相位，供检测器复现调制矩阵 |
| `inputs/chirp_up` | `[256]` | 公开上扫 chirp，实部和虚部拼接 |
| `labels/H_bar` | `[R,B+1,256]` | 块均值真频响，训练监督来源 |
| `labels/symbol_id`、`labels/noise_state` | `[R,B+1,128]` | 发送符号真值供 BER 评分，真实噪声状态供离线诊断 |
| `labels/payload_mask`、`labels/ber_mask` | `[R,B+1]` | 标记载荷及 BER 计分块。从包内第 121 块开始计 BER |
| `trajectory_id`、`family_id` | `[R]` | 用于保持集合隔离、配对重放与逐轨迹统计 |

分片的根属性 `replay_json` 记录导出条件，`chirp_sweep=up_only`，还有采样率、CP 长度和标称多普勒。相同 `family_id` 的不同重放与窗口都属于原集合。训练与归一化使用 `train`，调参使用 `validation`，两组接收机冻结后再使用测试目录。部署输入取 `inputs` 和公开属性，评分时才使用发送真值。

普通条件扩散与 Diffusion Forcing 使用相同的输入、CSI 目标及检测器。普通条件扩散对整个窗口抽取一个扩散等级，Diffusion Forcing 对各块独立抽取等级。更完整的研究改动、训练步骤与 BER–导频间隔评估口径见 ZIP 内的 `README.md`。
