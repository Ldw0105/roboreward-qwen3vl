# 面向具身操作的视觉语言奖励建模（RoboReward）

给定自然语言任务指令和真实机器人的操作视频，用 Qwen3-VL-2B-Instruct 判断回合结束时的任务达成程度，输出 1–5 分的回合奖励，供具身操作轨迹的离线评估使用。项目对照末帧呈现的物体终态与多帧补充的动作过程，并回看途中失败和部分完成的典型轨迹。在 RTX 4060 Laptop 8 GB 上完成 BF16 LoRA 训练和固定测试集评测。

## 实测结果

测试来自 RoboRewardBench 的人工核验划分，共 40 条，参考分 1–5 各 8 条。原模型与 LoRA 使用同一批视频、同样的采帧和提示词、贪心解码。多帧输入最多 4 帧，并与末帧条件共享最终帧。

| 输入 | 原模型 MAE | LoRA MAE | 变化 | 改善 / 变差 / 持平 | 原模型 / LoRA 有效输出 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 末帧 | 1.225 | 1.450 | +0.225 | 12 / 18 / 10 | 40/40 · 40/40 |
| 多帧 | 1.300 | 1.200 | −0.100 | 13 / 11 / 16 | 40/40 · 40/40 |

两种输入中，参考分 1–2 的样本误差下降，3–5 分样本误差上升。多帧的前两档合计少了 18 分绝对误差，后三档增加 14 分，40 条合计减少 4 分。`test-02726` 的视频只有 3 帧，它贡献了这 4 分中的 2 分。其余 39 条多帧 MAE 从 1.282 降到 1.231。 [配对汇总](results/test-comparison/summary.json) · [逐题记录](results/test-comparison/paired.jsonl) · [典型案例](cases.md)

10 条验证样本的先导试跑中，末帧和多帧 MAE 分别为 1.000 和 1.100，有效输出均为 10/10。首条 `val-00000` 要求把绿布扫到桌子的另一侧，参考分是 5，末帧 `[100]` 和多帧 `[0, 33, 67, 100]` 均预测 3。 [先导试跑](results/pilot-paired)

## 训练和选检查点

先用 10 条训练视频作显存试跑，实测 2 次参数更新，显存分配峰值 4,198.264 MiB、保留峰值 4,228 MiB。正式训练选 100 条，每个参考分 20 条。用 1 个视频作为微批次，累积 4 次再更新，共 200 个微批次和 50 次更新。LoRA rank 为 8、alpha 为 16，调整语言主干 Q/V 投影中的 1,605,632 个参数。训练实测分配峰值 **4,212.445 MiB（4.11 GiB）**，保留峰值 4,296 MiB。 [试跑汇总](results/train-probe/summary.json) · [正式训练记录](results/train-main)

| 检查点 | 30 条验证视频 MAE | 有效输出 |
| --- | ---: | ---: |
| 原模型 | 1.200 | 30/30 |
| LoRA 第 15 步 | 1.367 | 30/30 |
| LoRA 第 30 步 | 1.167 | 30/30 |
| LoRA 第 50 步 | **1.100** | 30/30 |

按验证集误差选择第 50 步。原始输出去掉首尾空白后恰好为一个 1–5 的数字时计为有效。检查点选择时，每条无效输出按 4 分绝对误差计入。 [选定的适配器](results/train-main/step-0050/adapter)

## 在 CPU 上复核存档

在仓库根目录运行以下命令。脚本检查索引和适配器的 SHA-256、测试逐题输入及结果，并用保存的预测重新计算两组配对统计。该入口只需 Python 3.10 或更新版本的标准库。

~~~bash
python verify_results.py
~~~

## GPU 复跑

本次实测环境为 WSL2、Python 3.10、PyTorch 2.5.1+cu124、Transformers 4.57.3、PyAV 15.1.0 和 PEFT 0.17.1。 [硬件记录](results/hardware.txt) · [依赖版本](results/environment-lock.txt)

在有 NVIDIA CUDA 和 BF16 支持的 Linux 或 WSL2 里安装依赖。模型与数据文件由脚本按固定提交下载，视频只取样本清单选中的片段。模型约 4.26 GB，下载及核验时需要额外的临时磁盘空间。

~~~bash
ROBOREWARD_PYTHON=python3.10 ROBOREWARD_ENV="$PWD/.venv" bash setup_env.sh
py="$PWD/.venv/bin/python"
"$py" fetch_model.py
"$py" data.py metadata
"$py" data.py pilot
"$py" data.py lock --val-per-score 6 --test-per-score 8
"$py" data.py train --per-score 2 --name probe
"$py" data.py train --per-score 20
"$py" data.py fetch data/pilot.jsonl data/probe.jsonl data/train.jsonl data/validation.jsonl data/test.jsonl
mkdir -p runs
"$py" data.py audit data/pilot.jsonl data/train.jsonl data/validation.jsonl data/test.jsonl --output runs/data-audit.json
~~~

WSL 无法直连时，在 Windows PowerShell 中进入同一个检出目录，用 Windows Python 执行同样的 `fetch_model.py` 和 `data.py` 下载命令。脚本把文件放在项目目录，WSL 可通过 `/mnt/d` 读取。Qwen 权重也可以用 `fetch_model.py --mirror-url` 切换到字节一致的镜像，最终仍会按官方 SHA-256 校验。

~~~bash
"$py" -u evaluate.py --index data/smoke.jsonl --out runs/replay-smoke
"$py" -u evaluate.py --index data/pilot.jsonl --out runs/replay-pilot
"$py" -u train.py --train-index data/probe.jsonl --out runs/replay-probe --steps 2 --grad-accum 4 --probe
"$py" -u train.py --train-index data/train.jsonl --out runs/replay-train --steps 50 --grad-accum 4 --validate-at 15 30 50
"$py" -u evaluate.py --index data/test.jsonl --out runs/replay-base
"$py" -u evaluate.py --index data/test.jsonl --out runs/replay-lora --adapter results/train-main/step-0050/adapter
"$py" compare.py --base runs/replay-base --adapted runs/replay-lora --out runs/replay-comparison
~~~

上述测试命令重载随仓库归档的第 50 步适配器。要测试新一轮训练得到的适配器，从 `runs/replay-train/summary.json` 读取 `selected.adapter` 并替换 `--adapter` 参数。评测结果保存每题的帧序号、时间戳、图像哈希、原始输出、解析分数和 CUDA 分配器峰值。 [数据版本和索引哈希](data/eval-lock.json) · [样本核验](results/data-audit.json) · [上游来源](NOTICE.md)
