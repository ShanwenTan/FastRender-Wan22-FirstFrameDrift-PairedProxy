# 启动前检查

[首页](../README.md) · [资产准备](data.md) · [训练与恢复](operations.md)

## CPU 检查

检查基础权重分片、训练索引和验证资产。可在训练机器有其他 GPU 作业时执行，命令显式隐藏 CUDA。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/check_paired_proxy_assets.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  .venv/bin/python -m unittest discover -s tests -v
```

如果只下载了预检分片，使用资产检查的 `--preflight`。加 `--decode-sample` 会额外解码一条已选训练视频，检查原尺寸、帧数、帧率与配对时间戳。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python scripts/check_paired_proxy_assets.py --preflight --decode-sample
```

## 六卡 GPU 预检

预检紧贴正式训练路径。它从分片 `magpie-00129.tar` 读取 170 条记录，选其中 80 条用于预检，从原始 Wan 权重启动，完整执行参数更新。显卡分组、分支数和全局批量与正式配置一致。系统为预检预留 BF16 AdamW 和 EMA 状态空间。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
bash scripts/train_paired_proxy_drift.sh preflight --steps 1
```

预检默认只跑训练步骤。加 `--check-validation` 会在预检更新后运行一次 EMA 验证前向，使用本地五条验证数据。可以用 `--save-probe /path/to/new-probe-dir` 导出预检 DiT，用 `--load-probe /path/to/probe-dir` 在预检中读取此前的 DCP 权重。预检输出与正式训练目录分开。

## 正式训练检查

- 配置中的 `world_size` 须与 `NPROC_PER_NODE` 和可见设备数一致。
- 正式训练需要完整 180 个训练分片。预检分片可以是其子集。
- `load_large_config` 检查分辨率、帧数、噪声分批和优化设置。训练的可见 GPU、缓存目录、日志和权重使用[运行文档](operations.md)中的入口管理。
- 启动新训练时，输出目录必须是新的。中断后使用 `train --resume` 从最近完整检查点恢复。
