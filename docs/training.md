# 正反噪声与代理参照漂移

[首页](../README.md) · [默认配置](../configs/train_paired_proxy_drift.json) · [运行与恢复](operations.md)

## 条件编码与单步生成

训练样本提供逐帧对齐的白模代理、真实 RGB 视频和真实首帧。对两个完整视频分别重复最后一帧三次，从 158 帧变为 161 帧。冻结的 Wan VAE 编码代理和真实视频，并单独编码真实 RGB 首帧。视频 latent 的形状为通道 48、时间组 41、高 48、宽 84。

生成状态第零组是已知首帧 latent，后 40 组从标准高斯噪声开始。DiT 原有状态投影处理这个生成状态，独立的 `cond_embedding` 处理完整白模 latent。两次 patch 投影的结果相加。代理投影的权重和偏置从零开始，训练时有独立学习率。首帧 patch 的 Wan 时间为 0，其余为 1000，文本上下文为单个零向量。

设末端噪声为 `ε`，DiT 输出的速度为 `v`。预测的未知 latent 取 `ε - v`。推理只使用一份噪声和一次 DiT 调用，随后把已知首帧 latent 拼回，VAE 解码后裁到 158 帧，并在 MP4 编码前写回原始 RGB 首帧。

## 八个分支如何构造训练监督

从四份独立高斯噪声出发，每份噪声及其相反数各生成一次。对每一对结果，中心取两次输出的平均，半差取两次输出差的一半。所有核统计和回归都使用非首帧的 40 个 latent 组，包括补帧所在的最后一组。

记配对中心为 $m_i$，完整代理去除首组后的 latent 为 $p$，真实视频去除首组后的 latent 为 $y$。对每个中心，计算相对代理的残差 $r_i=m_i-p$，并令真实残差 $r_y=y-p$。用 $D$ 表示一个非首帧 latent 向量内的元素数。

```math
K(a,b)=\exp\!\left(\frac{a^\top b}{D}\right),\quad
V_i=K(r_i,r_y)r_y-\frac{1}{3}\sum_{j\ne i}K(r_i,r_j)r_j.
```

正侧由真实 RGB 的残差贡献，负侧使用其余三个配对中心，排除当前中心。代理同时参与 DiT 的条件投影和损失中的参照残差。核权重保留指数的尺度，偏移量在 FP32 中计算。

把当前中心与计算出的漂移相加并整体停止梯度，作为该对两个分支共享的具体目标。八个分支的半平方均值再取平均。以 $\|\cdot\|_D^2$ 表示向量元素的平方均值，目标和实际损失为

```math
t_i=\operatorname{stopgrad}(m_i+V_i),\qquad
L=\frac{1}{16}\sum_{i=1}^{4}
\left(\|x_i^{+}-t_i\|_D^2+\|x_i^{-}-t_i\|_D^2\right).
```

日志中，总损失的数值等于漂移均方与正反半差均方的平均。实际梯度由对冻结目标的回归产生。RGB 像素 L1 只在离线验证里计算。

## 梯度累积、精度与内存

- 一个训练样本是一个完整视频条件。四对噪声在同一条件内定义漂移，训练批量按视频条件计数。
- 默认每次处理四个分支。先收集完整八个预测构造目标，保留最后四个的反向图，先反传这一组。第一组用相同噪声重算，再反传。四对监督在同一参数版本下计算，每组反向结束后释放对应激活。
- DiT 的前向和分片规约使用 BF16。残差、指数、漂移与回归使用 FP32。任何 rank 检测到不可用的 loss，所有 rank 会在进入该次反向前一致失败。
- FSDP2 对 DiT 及块分片，默认启用 DiT 块激活重算。CUDA 自注意力用 PyTorch SDPA 的 FlashAttention，冻结 VAE 用时序分块编码。
- 在 6 卡上每卡处理 1 条真实视频，每个优化器更新累积两批，总批量为 12。梯度裁剪在累积后执行。AdamW 更新 DiT 和独立代理投影，EMA 记录更新后的参数。
- 两个参数组以不同的目标学习率共同预热 200 步，然后保持各自目标值。GPU 内存限额由配置和设备容量共同约束。

## 日志指标

| 字段 | 含义 |
| --- | --- |
| `latent_loss` / `bridge_loss` | 冻结目标回归的总训练损失 |
| `drift_mse` | 四个中心收到的漂移的平方均值 |
| `half_difference_mse` | 同一对正反输出半差的平方均值 |
| `positive_rms` | 八个分支各自到真实 latent 的 RMS，再取平均 |
| `center_positive_rms` | 四个配对中心各自到真实 latent 的平均 RMS |
| `center_pair_rms` | 四个中心两两间距离的平均 |
| `proxy_center_residual_rms` / `proxy_positive_residual_rms` | 中心、真值相对于代理 latent 的 RMS |
| `kernel_logit_min_clip_mean` / `kernel_logit_max_clip_mean` | 每条视频中核指数的输入极值，再跨批平均 |
| `grad_norm` | 梯度累积后、裁剪前的全局范数 |
| `learning_rate` / `proxy_learning_rate` | 本次 AdamW 更新采用的两个学习率 |
| `step_time_s` / `gpu_peak_allocated_gib` | 优化步耗时与六卡中最高 PyTorch 分配显存 |

[目标与日志字段](../paired_proxy_drift.py) · [串行回传和推理](../first_frame_drift.py) · [FSDP 训练循环](../train_large.py)
