"""Check PairedProxy weights and dataset files without loading weights on a GPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_bridge import setup_data
from train_large import load_large_config
from training_microbatch import EpochPaddedSampler, configure_global_batch
from validation import load_validation_cases


def check_weights(root):
    index_path = root / "diffusion_pytorch_model.safetensors.index.json"
    tensors_by_file = defaultdict(set)
    index = json.loads(index_path.read_text(encoding="utf-8"))
    for tensor, filename in index["weight_map"].items():
        tensors_by_file[filename].add(tensor)
    if not tensors_by_file:
        raise ValueError(f"No model shards listed in {index_path}")
    for filename, tensors in sorted(tensors_by_file.items()):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            missing = tensors - set(shard.keys())
            if missing:
                raise ValueError(f"Missing {len(missing)} tensors in {filename}")
    vae = root / "Wan2.2_VAE.pth"
    if not vae.is_file() or vae.stat().st_size == 0:
        raise FileNotFoundError(f"Missing VAE weights: {vae}")
    print(f"Found {len(tensors_by_file)} valid DiT shard headers and the VAE weight file.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_paired_proxy_drift.json")
    parser.add_argument("--preflight", action="store_true", help="Check the single-shard preflight split")
    parser.add_argument("--decode-sample", action="store_true", help="Also decode the first selected clip")
    args = parser.parse_args()
    cfg = load_large_config(args.config, "stage1")
    if cfg.get("objective") != "paired_proxy_drift":
        parser.error("Expected a PairedProxy config")

    _, accumulation, global_batch = configure_global_batch(cfg, cfg["world_size"])
    check_weights(Path(cfg["model_dir"]))
    if args.preflight:
        cfg.update(expected_pairs=170, selected_shards="configs/magpie_preflight_shards.json")
        cfg["curriculum"]["stage1_pairs"] = 80
    elif cfg.get("validation"):
        cases = load_validation_cases(cfg["validation"], default_proxy_type=cfg["default_proxy_type"],
                                      use_text_conditioning=False)
        print(f"Found {len(cases)} fixed validation cases.")

    data = setup_data(cfg)
    if not args.preflight and cfg.get("pad_epoch_to_global_batch", False):
        sampler = EpochPaddedSampler(len(data), global_batch, cfg["seed"])
        expected_steps = len(sampler) // global_batch * cfg["epochs"]
        if cfg["max_steps"] != expected_steps:
            raise ValueError(f"The selected dataset and batch size require max_steps={expected_steps}")
    print(f"Indexed {len(data)} selected clips. Global batch {global_batch}, accumulation {accumulation}.")
    if args.decode_sample:
        sample = data[0]
        print(f"Decoded {sample['id']}, {len(sample['target'])} aligned frames at {sample['reference'].size}.")


if __name__ == "__main__":
    main()
