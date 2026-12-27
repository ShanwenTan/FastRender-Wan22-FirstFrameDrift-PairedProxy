# FastRender-Wan22-FirstFrameDrift-PairedProxy

给定一段白模代理视频和一张真实 RGB 首帧，微调 **Wan2.2-TI2V-5B**，用一次 DiT 前向生成后续视频。训练使用四对正反高斯噪声与代理参照漂移，在 latent 空间为八个预测构造回归监督。

- [环境、基础权重与数据准备](docs/data.md)
- [训练目标与实现](docs/training.md)
- [CPU 检查与六卡预检](docs/preflight.md)
- [续训、日志、EMA 验证和推理](docs/operations.md)

## 快速开始

在有六张支持 BF16 和 PyTorch FlashAttention 的 Linux NVIDIA GPU 机器上执行。项目配置面向单机六卡。用 Windows 操作时，可以从 PowerShell 用 SSH 在 Linux 机器上执行这些命令。

```bash
git clone git@github.com:ShanwenTan/FastRender-Wan22-FirstFrameDrift-PairedProxy.git
cd FastRender-Wan22-FirstFrameDrift-PairedProxy
```

按[数据文档](docs/data.md)准备 `.venv`、Wan2.2-TI2V-5B 权重、Magpie 分片和五条验证样本。然后检查完整训练资产，运行预检和正式训练。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/check_paired_proxy_assets.py
bash scripts/train_paired_proxy_drift.sh preflight --steps 1 --check-validation
bash scripts/train_paired_proxy_drift.sh train
```

示例的 GPU 编号按机器调整。启动器在未指定设备时使用 `0,1,4,5,6,7`。正式输出在 `output/FirstFrameDrift-PairedProxy/stage1`，训练时每 100 步保存最近的 checkpoint，并用 EMA 渲染固定验证集。

## 默认训练设置

完整配置在 [train_paired_proxy_drift.json](configs/train_paired_proxy_drift.json)。本项目只有这一阶段，它在目录和命令中沿用 `stage1` 名称。

| 项目 | 默认设置 |
| --- | --- |
| 输入 | 白模代理视频和真实 RGB 首帧 |
| 训练媒体 | 1344×768，24 FPS，158 帧，末帧补齐到 161 帧供 Wan VAE 编码 |
| 分布式训练 | 单机 6 卡，FSDP2，每卡 1 条，每次优化器更新累积 2 批，全局批量 12 |
| 数据遍历 | 9,600 条训练视频，2 轮，共 1,600 次优化器更新 |
| 可训练参数 | Wan DiT 全参和零初始化的独立代理投影，VAE 冻结 |
| 确定性设置 | 数据划分种子 42，训练种子 42，验证每条视频固定噪声种子 |
| DiT / 代理学习率 | 分别为 `1e-5` 与 `1e-4`，共同线性预热 200 步，之后保持目标值 |
| 优化器 | BF16 AdamW，weight decay 0.01，梯度裁剪 1.0，EMA 0.995 |
| 前向 | 训练每条视频 4 对正反噪声，每批处理 4 个分支，推理每条视频 1 次 DiT 前向 |
| 精度 | DiT 和冻结 VAE 使用 BF16，漂移、核权重和回归损失使用 FP32 |

## 恢复和推理

```bash
bash scripts/train_paired_proxy_drift.sh train --resume
```

```bash
mkdir -p output/inference
CUDA_VISIBLE_DEVICES=0 .venv/bin/python train_large.py \
  --config configs/train_paired_proxy_drift.json render \
  --checkpoint output/FirstFrameDrift-PairedProxy/stage1/last \
  --weights ema --proxy input/condition.mp4 --reference input/first_frame.png \
  --seed 42 --output output/inference/generated.mp4
```

单卡推理加载一份完整模型。输入代理必须是原尺寸、24 FPS、158 帧，参考图是对应的 RGB 首帧。也可以用 `--weights live` 读取在线 DiT，或用默认 `auto` 优先读取 EMA。

## 代码结构

| 文件 | 职责 |
| --- | --- |
| [train_large.py](train_large.py) · [scripts/train_paired_proxy_drift.sh](scripts/train_paired_proxy_drift.sh) | 训练、预检、分布式启动和单卡渲染 |
| [paired_proxy_drift.py](paired_proxy_drift.py) · [first_frame_drift.py](first_frame_drift.py) | 正反噪声、代理参照核、冻结目标、分批回传和单步端点 |
| [wan_velocity.py](wan_velocity.py) · [forward_precision.py](forward_precision.py) · [large_dit.py](large_dit.py) | Wan DiT 前向、时间与精度优化、FSDP2 和分片权重 |
| [solar_pairs.py](solar_pairs.py) · [train_bridge.py](train_bridge.py) · [gpu_vae_recompute.py](gpu_vae_recompute.py) | 数据划分、帧对齐、条件与 VAE 编码 |
| [bf16_adamw.py](bf16_adamw.py) · [training_microbatch.py](training_microbatch.py) · [training_recovery.py](training_recovery.py) | 梯度累积、裁剪、优化器、EMA 和续训状态 |
| [validation.py](validation.py) · [step_metrics.py](step_metrics.py) · [scripts/evaluate_paired_proxy.py](scripts/evaluate_paired_proxy.py) | 固定验证数据、指标日志与离线 EMA 验证汇总 |

训练器的共享模块沿用 [FastRender-Wan22-MaskDISTS](https://github.com/ShanwenTan/FastRender-Wan22-MaskDISTS)。PairedProxy 使用本页指定的独立配置与启动器。基础权重和数据请从 [Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)、[SolarRenderer-Data](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data) 获取，遵守对应使用条款。
