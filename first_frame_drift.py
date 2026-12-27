"""One-step latent distribution matching with a proxy clip and an RGB first frame."""

import hashlib
import math
from itertools import combinations

import torch
from torch import nn

from large_dit import LargeBridge, WanDenoiser
from wan_velocity import wan_velocity


QUERIES = 8
WAN_NOISE_TIMESTEP = 1000
OBJECTIVE = "first_frame_drift"


def validate_drift_config(cfg):
    if cfg["stage"] != "stage1" or (cfg["source_frames"], cfg["frames"]) != (158, 161):
        raise ValueError("First-frame drift uses one stage with 158 real frames padded to 161")
    if (cfg["width"], cfg["height"], cfg["fps"]) != (1344, 768, 24) or not cfg["require_native_size"]:
        raise ValueError("Expected native 1344×768 videos at 24 fps")
    if (cfg.get("use_text_conditioning", True) or not cfg.get("compact_wan_timestep")
            or cfg.get("wan_max_timestep") != WAN_NOISE_TIMESTEP or cfg.get("inference_steps") != 1):
        raise ValueError("Expected singleton zero context, Wan noise timestep 1000, and one-step inference")
    if cfg["loss_micro_batch_size"] != 1 or cfg.get("segments_per_video", 1) != 1:
        raise ValueError("Compute each drift on one full source clip")
    if not 0 < cfg["proxy_learning_rate"] < math.inf:
        raise ValueError("proxy_learning_rate must be finite and positive")
    batch = cfg["noise_microbatch"]
    if type(batch) is not int or not 1 <= batch <= QUERIES or QUERIES % batch:
        raise ValueError("noise_microbatch must divide the eight queries")


def add_proxy_patch_embedding(dit):
    """Project the shared proxy separately so its parameters can learn faster."""
    projection = dit.patch_embedding
    if not isinstance(projection, nn.Conv3d) or projection.groups != 1:
        raise TypeError("Expected the Wan TI2V Conv3d patch projection")
    if projection.in_channels != dit.in_dim:
        raise ValueError("Wan input channel count disagrees with its patch projection")
    cond = nn.Conv3d(
        projection.in_channels, projection.out_channels, projection.kernel_size,
        stride=projection.stride, padding=projection.padding, dilation=projection.dilation,
        padding_mode=projection.padding_mode, device=projection.weight.device, dtype=projection.weight.dtype,
    )
    with torch.no_grad():
        cond.weight.zero_()
        cond.bias.zero_()
    dit.cond_embedding = cond


def latent_rms(vectors):
    return torch.linalg.vector_norm(vectors, dim=-1) / math.sqrt(vectors.shape[-1])


@torch.no_grad()
def drift_target(predictions, truth):
    """Build frozen targets from one positive and the leave-one-out negatives."""
    if predictions.shape != (QUERIES, *truth.shape):
        raise ValueError("Expected eight predictions and one positive latent of the same shape")
    flat = predictions.float().flatten(1)
    positive_delta = truth.float().reshape(1, -1) - flat
    positive_rms = latent_rms(positive_delta)

    # A zero displacement has a zero direction. All nonzero distances are exact.
    def nonzero_divisor(distance):
        return torch.where(distance == 0, 1., distance)

    drift = positive_delta / nonzero_divisor(positive_rms)[:, None]
    pair_distances = []
    for i, j in combinations(range(QUERIES), 2):
        negative_delta = flat[i] - flat[j]
        distance = latent_rms(negative_delta)
        repulsion = negative_delta / nonzero_divisor(distance) / (QUERIES - 1)
        drift[i].add_(repulsion)
        drift[j].sub_(repulsion)
        pair_distances.append(distance)
    paired = torch.stack(pair_distances)
    energy = positive_rms.mean() - paired.sum() / (QUERIES * (QUERIES - 1))
    metrics = {
        "energy_score": energy,
        "positive_rms": positive_rms.mean(),
        "generated_pair_rms": paired.mean(),
        "drift_rms": latent_rms(drift).mean(),
    }
    return (flat + drift).reshape_as(predictions), metrics


def drift_regression(predictions, frozen):
    return 0.5 * (predictions.float() - frozen).square().mean()


class FirstFrameDriftBridge(LargeBridge):
    query_description = "8 independent noise queries per clip"

    def __init__(self, cfg, device, *, mesh=None):
        validate_drift_config(cfg)
        self.cfg = cfg
        self.stage2 = False
        super().__init__(cfg, device, mesh=mesh)

    def make_denoiser(self, dit):
        if (dit.in_dim != 48 or tuple(dit.patch_size) != (1, 2, 2) or not dit.seperated_timestep
                or dit.head.head.out_features != 48 * math.prod(dit.patch_size)):
            raise ValueError("Expected the stock Wan2.2 TI2V-5B DiT architecture")
        add_proxy_patch_embedding(dit)
        return WanDenoiser(dit, wan_velocity)

    def optimizer_groups(self):
        proxy = list(self.denoiser.dit.cond_embedding.parameters())
        proxy_ids = {id(parameter) for parameter in proxy}
        backbone = [p for p in self.denoiser.parameters() if p.requires_grad and id(p) not in proxy_ids]
        return [
            {"params": backbone, "lr": self.cfg["learning_rate"], "lr_key": "learning_rate"},
            {"params": proxy, "lr": self.cfg["proxy_learning_rate"], "lr_key": "proxy_learning_rate"},
        ]

    @staticmethod
    def sample_noise(source, count, generator=None):
        return torch.randn(
            (count, source.shape[1], source.shape[2] - 1, *source.shape[3:]),
            device=source.device, dtype=torch.float32, generator=generator,
        )

    def endpoint(self, noise, source, anchor, context):
        count = len(noise)
        state = torch.cat((anchor.expand(count, -1, -1, -1, -1), noise.to(source.dtype)), dim=2)
        t = source.new_full((count,), WAN_NOISE_TIMESTEP)
        velocity = self.denoiser(state, t, context.expand(count, -1, -1), proxy=source)
        return noise - velocity[:, :, 1:].float()

    def training_noise(self, source):
        return self.sample_noise(source, QUERIES)

    def training_targets(self, predictions, source, truth):
        return drift_target(predictions, truth[0, :, 1:])

    def forward(self, pairs, sample_mask=None):
        """Yield parts of one clip loss, one FSDP backward at a time."""
        pair, = pairs
        source, truth, anchor, context = self.training_latents(pairs)
        noises = self.training_noise(source).split(self.cfg["noise_microbatch"])
        with torch.no_grad():
            predictions = [self.endpoint(noise, source, anchor, context) for noise in noises[:-1]]
        last = self.endpoint(noises[-1], source, anchor, context)
        with torch.no_grad():
            observed = torch.cat((*predictions, last.detach()))
            frozen, metrics = self.training_targets(observed, source, truth)
            loss = drift_regression(observed, frozen)
        del predictions, observed, truth

        keep = int(sample_mask is None or sample_mask[0])
        self.loss_components = {"latent_loss": loss * keep, **{name: value * keep for name, value in metrics.items()}}
        self.per_sample_metrics = [(loss, 0., 1, len(pair["target"]))]
        targets = frozen.split(self.cfg["noise_microbatch"])
        scale = keep / len(noises)
        # Consume the retained graph first. Recompute each earlier chunk with the
        # original noise and frozen targets after the previous FSDP backward ends.
        # Validate the full observed clip before any rank backpropagates a chunk.
        yield (drift_regression(last, targets[-1]) * scale).masked_fill(~torch.isfinite(loss), float("nan"))
        del last
        for noise, target in zip(noises[:-1], targets[:-1], strict=True):
            yield drift_regression(self.endpoint(noise, source, anchor, context), target) * scale

    def predict_once(self, proxy, reference, *, seed=None):
        if len(proxy) != self.cfg["source_frames"]:
            raise ValueError("Expected the full source clip and one RGB first frame")
        source, anchor, context = self.conditions([proxy], [reference], None, model_frames=self.model_frames)
        generator = None if seed is None else torch.Generator(device=source.device).manual_seed(seed)
        prediction = self.endpoint(self.sample_noise(source, 1, generator), source, anchor, context)
        return anchor, prediction

    def decode_prediction(self, anchor, prediction, reference, frame_count):
        latent = torch.cat((anchor, prediction.to(anchor.dtype)), dim=2)
        video = self.pipe.vae.decode(latent, device=latent.device, tiled=False)
        frames = self.pipe.vae_output_to_video(video[:, :, :frame_count])
        frames[0] = reference.copy()
        return frames

    @torch.no_grad()
    def render(self, proxy, reference, prompt=None, steps=1, *, proxy_type=None, seed=None):
        if prompt is not None or steps != 1:
            raise ValueError("First-frame drift uses one step and singleton zero text context")
        anchor, prediction = self.predict_once(proxy, reference, seed=seed)
        return self.decode_prediction(anchor, prediction, reference, len(proxy))

    @torch.no_grad()
    def score_validation(self, proxy, reference, target, case_id, seed):
        digest = hashlib.sha256(f"{seed}:{case_id}".encode()).digest()
        case_seed = int.from_bytes(digest[:8], "little")
        anchor, prediction = self.predict_once(proxy, reference, seed=case_seed)
        truth = self.encode_batch([target], model_frames=self.model_frames)
        rms = latent_rms((prediction - truth[:, :, 1:].float()).flatten(1)).item()
        frames = self.decode_prediction(anchor, prediction, reference, len(proxy))
        return frames, {"paired_latent_rms": rms, "noise_seed": case_seed}
