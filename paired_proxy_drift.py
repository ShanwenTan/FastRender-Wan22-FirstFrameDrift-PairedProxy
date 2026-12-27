"""Antithetic one-step latent drift with a shared proxy reference."""

from itertools import combinations

import torch

from first_frame_drift import QUERIES, FirstFrameDriftBridge, latent_rms


OBJECTIVE = "paired_proxy_drift"
PAIRS = QUERIES // 2
CENTER_PAIRS = tuple(combinations(range(PAIRS), 2))


@torch.no_grad()
def paired_proxy_targets(predictions, proxy, truth):
    """Return eight frozen branch targets in (+, -) order and clip diagnostics."""
    if predictions.shape != (QUERIES, *truth.shape) or proxy.shape != truth.shape:
        raise ValueError("Expected eight branch predictions and matching proxy and RGB latents")
    plus, minus = predictions.float().flatten(1).reshape(PAIRS, 2, -1).unbind(dim=1)
    centers = (plus + minus) * 0.5
    half_difference = (plus - minus) * 0.5
    reference = proxy.float().reshape(-1)
    positive = truth.float().reshape(-1)
    residuals = centers - reference
    positive_residual = positive - reference

    # FP32 reductions over a single clip's full non-anchor region (D).
    positive_logits = (residuals * positive_residual).mean(dim=1)
    negative_logits = torch.stack([(residuals[i] * residuals[j]).mean() for i, j in CENTER_PAIRS])
    positive_weights = positive_logits.exp()
    negative_weights = negative_logits.exp()
    drift = positive_weights[:, None] * positive_residual
    center_distances = []
    for (i, j), weight in zip(CENTER_PAIRS, negative_weights / (PAIRS - 1), strict=True):
        drift[i].sub_(weight * residuals[j])
        drift[j].sub_(weight * residuals[i])
        center_distances.append(latent_rms(centers[i] - centers[j]))

    logits = torch.cat((positive_logits, negative_logits))
    metrics = {
        "positive_rms": (latent_rms(plus - positive).mean() + latent_rms(minus - positive).mean()) * 0.5,
        "center_positive_rms": latent_rms(centers - positive).mean(),
        "center_pair_rms": torch.stack(center_distances).mean(),
        "half_difference_mse": half_difference.square().mean(),
        "drift_mse": drift.square().mean(),
        "proxy_center_residual_rms": latent_rms(residuals).mean(),
        "proxy_positive_residual_rms": latent_rms(positive_residual),
        "kernel_logit_min_clip_mean": logits.min(),
        "kernel_logit_max_clip_mean": logits.max(),
    }
    weights = torch.cat((positive_weights, negative_weights))
    valid = torch.isfinite(logits).all() & torch.isfinite(weights).all()
    # Signal overflow to the shared all-rank loss check. Leave the kernel intact.
    centers.add_(drift).masked_fill_(~valid, float("nan"))
    return centers.repeat_interleave(2, dim=0).reshape_as(predictions), metrics


class PairedProxyDriftBridge(FirstFrameDriftBridge):
    query_description = "4 antithetic noise pairs (8 branches) per clip"

    def training_noise(self, source):
        bases = self.sample_noise(source, PAIRS)
        return torch.stack((bases, -bases), dim=1).flatten(0, 1)

    def training_targets(self, predictions, source, truth):
        return paired_proxy_targets(predictions, source[0, :, 1:], truth[0, :, 1:])
