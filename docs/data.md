# 环境、权重与数据

[首页](../README.md) · [启动前检查](preflight.md)

命令以 Linux 仓库根目录为工作目录。训练依赖 Python 3.12、CUDA 12.8 版 PyTorch、支持 BF16 和 FlashAttention 的 NVIDIA GPU，以及 NCCL。安装时需要网络访问软件包索引和模型、数据源。训练启动器从本地目录读取资产。

## 安装环境

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

[requirements.txt](../requirements.txt) 固定了训练所用的核心软件包版本，包括 DiffSynth-Studio、Accelerate、PyAV 和 NumPy。现有兼容环境可通过 `PYTHON=/path/to/venv/bin/python` 交给训练启动器。模型和数据也可以分别用符号链接放到配置路径。

## 基础模型

使用 Wan 原始 **Wan2.2-TI2V-5B** 发布格式。训练需要 DiT 权重索引、索引中列出的全部分片，以及 `Wan2.2_VAE.pth`。这套配置的文本上下文固定为零，需要安装框架依赖，权重只需 DiT 和 VAE。 [官方模型文件清单](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/main)

```bash
.venv/bin/hf download Wan-AI/Wan2.2-TI2V-5B \
  --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  diffusion_pytorch_model.safetensors.index.json \
  diffusion_pytorch_model-00001-of-00003.safetensors \
  diffusion_pytorch_model-00002-of-00003.safetensors \
  diffusion_pytorch_model-00003-of-00003.safetensors \
  Wan2.2_VAE.pth \
  --local-dir models/Wan2.2-TI2V-5B
```

## 训练数据

使用 SolarRenderer-Data 的 **Magpie** 分片。训练配置读取 [magpie_all_shards.json](../configs/magpie_all_shards.json) 中的 180 个未压缩 tar，要求可成对读取的样本总数等于 30,597。下载保留仓库中的原目录结构。 [数据集卡片](https://huggingface.co/datasets/Enderfga/SolarRenderer-Data) · [Hugging Face CLI 文档](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

```bash
.venv/bin/hf download Enderfga/SolarRenderer-Data --repo-type dataset \
  --revision 607df0191a6b928694a4abb226e262a279105f3b \
  --include 'train/magpie/magpie-*.tar' --local-dir data/FastRender
```

每个 tar 中，一条视频对应同一个 `<id>` 的以下四个成员。

| 成员 | 用途 |
| --- | --- |
| `<id>.json` | 索引记录，当前配置不读取文本提示词 |
| `<id>.condition.mp4` | 白模代理视频 |
| `<id>.render.mp4` | 配对真实 RGB 视频 |
| `<id>.first_frame.png` | 真实 RGB 的第一帧 |

训练代理视频与真实 RGB 视频均需 1344×768、24 FPS、158 帧。首帧 PNG 需为同一尺寸，配对帧的时间戳差异不得超过半帧。按「划分种子和视频 ID」的 SHA-256 字节顺序排序，取前 9,600 条用于本项目，每轮再按训练种子打乱。不同片段即使来自同一场景，也按各自的 ID 划分。

只准备 GPU 预检时，下载同一版本的单个分片。

```bash
.venv/bin/hf download Enderfga/SolarRenderer-Data --repo-type dataset \
  --revision 607df0191a6b928694a4abb226e262a279105f3b \
  train/magpie/magpie-00129.tar --local-dir data/FastRender
```

## 固定 EMA 验证数据

现有验证目录齐备时可直接复用。首次准备可运行下面的命令，它从固定的数据集版本读取官方验证索引，并下载配置中的五条案例。

```bash
.venv/bin/python validation.py --config configs/train_paired_proxy_drift.json
```

验证样本在 `scene09` 和 `scene19`。每个目录包含白模、真实 RGB 视频和首帧 PNG。若官方 PNG 与视频分辨率不同，验证入口使用该案例的 RGB 视频第零帧作为参考，同时记录实际来源。

```text
models/Wan2.2-TI2V-5B/
  diffusion_pytorch_model.safetensors.index.json
  diffusion_pytorch_model-00001-of-00003.safetensors
  diffusion_pytorch_model-00002-of-00003.safetensors
  diffusion_pytorch_model-00003-of-00003.safetensors
  Wan2.2_VAE.pth
data/FastRender/
  train/magpie/
    magpie-00000.tar
    ...
    magpie-00179.tar
  validation/magpie/
    scene09_player1_029250/
      condition.mp4
      first_frame.png
      render.mp4
    ...
```

基础模型和完整 Magpie 分片合计约 380 GiB。还要为下载缓存、分片检查点和验证视频留出空间。正式训练前先运行 [CPU 资产检查](preflight.md#cpu-检查)。
