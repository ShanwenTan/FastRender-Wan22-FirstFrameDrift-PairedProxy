# 运行、续训、验证与推理

[首页](../README.md) · [环境与数据](data.md) · [训练目标](training.md)

## 运行训练

在项目根目录选择机器上实际可用的六张卡。启动器默认用 `0,1,4,5,6,7`，设备编号和运行目录可由命令行环境覆盖。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
mkdir -p logs
set -o pipefail
bash scripts/train_paired_proxy_drift.sh train 2>&1 | tee logs/stage1.log
```

长时间作业可先用 `tmux new -s paired-proxy` 创建会话，在会话里执行以上训练命令。再次连接服务器时用 `tmux attach -t paired-proxy` 回到该会话。

| 环境变量 | 用途 |
| --- | --- |
| `CONFIG` | 默认 `configs/train_paired_proxy_drift.json`，自定义使用 `configs/*.local.json` |
| `PYTHON` | 默认使用 `.venv/bin/python` |
| `CUDA_VISIBLE_DEVICES` / `NPROC_PER_NODE` | GPU 编号或 UUID、每台机器启动的进程数，默认六进程 |
| `WANDB_MODE` | 默认 `disabled`，有需要可设置为 `offline` 或 `online` |
| `TMPDIR` / `XDG_CACHE_HOME` | 临时目录与 CUDA、Triton 缓存根目录 |
| `OMP_NUM_THREADS` / `MKL_NUM_THREADS` | 每进程默认为 2 |

JSON 的 `curriculum.stage1` 覆盖阶段入口参数，包括两组学习率、预热长度、最大步数和输出目录。全局批量须等于可见进程数乘以每卡批量再乘以累积次数。默认 `gradient_accumulation_steps: null` 会自动得到 2。数据轮数、有效批量和最大步数必须与全覆盖采样计划一致。

## 检查点和续训

```bash
bash scripts/train_paired_proxy_drift.sh train --resume
```

使用与原作业匹配的配置、GPU 数量、资料路径和输出目录。训练器保存并恢复 DiT、EMA、AdamW、各 rank 随机数状态与优化步。下一条训练样本由原种子和进度确定。新实验用自己的 `curriculum.stage1.output_dir`。

输出结构如下。数字目录随实际检查点更新。

```text
output/FirstFrameDrift-PairedProxy/stage1/
  training_config.json
  metrics/stage1-*.jsonl
  last -> step-000100
  step-000100/
    .metadata
    __*_0.distcp
    trainer-rank-*.pt
    ema/
      .metadata
      __*_0.distcp
  validation/
    step-000100/
      cases.json
      <case>.mp4
```

每 `save_every` 步和最后一步保存。新检查点完整写入并发布后，训练器会删除上一个受 `last` 管理的权重目录。长期保留某一步时，在下一次保存前把该完整目录归档到训练输出之外。验证视频按步数保留，供离线评估使用。每步的 JSONL 独立落盘，暂停与续训可能在同一阶段目录留下多个日志文件。

## EMA 验证与离线指标

每次保存后在固定五条视频上做单步推理。每个案例的噪声由配置随机种子和案例 ID 派生，同一案例可在不同步数对齐。验证直接在 latent 空间计算生成段相对于真实视频的 RMS，将分数和噪声种子写入 `validation/step-*/cases.json`。

下面的命令在 CPU 上读取已完成的验证目录，并把每条视频以及五条均值写成 CSV。计算像素 L1 时，原分辨率解码生成 MP4 与真实 MP4，检查帧数、帧率和时间对齐，把 RGB 归一化到 0–1，对首帧后的 157 帧计算平均绝对差。不同步数使用同一批案例和相同种子。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/evaluate_paired_proxy.py \
  --run-dir output/FirstFrameDrift-PairedProxy/stage1 \
  --output output/FirstFrameDrift-PairedProxy/stage1/ema_validation.csv
```

使用 `--steps 100 200` 只评估指定的已保存验证点。CSV 里的 `case_id=mean` 行可直接按 checkpoint 步数画两项验证曲线。迁移到另一台机器时，若验证清单记录的真值绝对路径不可用，用 `--target-root data/FastRender/validation` 指定本机对应数据根目录。

## 单卡推理

```bash
mkdir -p output/inference
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_large.py \
  --config configs/train_paired_proxy_drift.json render \
  --checkpoint output/FirstFrameDrift-PairedProxy/stage1/last \
  --weights ema --proxy input/condition.mp4 --reference input/first_frame.png \
  --seed 42 --output output/inference/generated.mp4
```

`--checkpoint` 指向某一步的完整 DCP 目录，`--weights ema` 读取该目录的 `ema/`。也可以把 `last` 换成保留的 `step-XXXXXX` 目录。默认 `auto` 在可用时选择 EMA，`live` 选择在线权重。生成帧数、分辨率和帧率与输入代理一致，已知 RGB 首帧在有损 MP4 编码前写回。
