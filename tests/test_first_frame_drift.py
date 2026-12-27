from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from torch import nn

from diffsynth.models.wan_video_dit import WanModel
from bf16_adamw import BF16AdamW
from first_frame_drift import FirstFrameDriftBridge, drift_regression, drift_target
from forward_precision import configure_wan_bf16
from train_large import load_large_config
from training_microbatch import configure_global_batch
from training_recovery import learning_rate_at_step


class SmallDriftBridge(FirstFrameDriftBridge):
    def __init__(self, cfg):
        nn.Module.__init__(self)
        self.cfg = cfg
        self.model_frames = cfg["frames"]
        self.calls = []
        dit = WanModel(dim=24, in_dim=48, ffn_dim=48, out_dim=48, text_dim=8, freq_dim=8,
                       eps=1e-6, patch_size=(1, 2, 2), num_heads=1, num_layers=1,
                       has_image_input=False, seperated_timestep=True, require_vae_embedding=False,
                       require_clip_embedding=False, fuse_vae_embedding_in_latents=True).bfloat16()
        configure_wan_bf16(dit, compact_time=True, max_timestep=1000)
        self.pretrained_weight = dit.patch_embedding.weight.detach().clone()
        self.pretrained_bias = dit.patch_embedding.bias.detach().clone()
        self.denoiser = self.make_denoiser(dit)
        self.register_buffer("proxy", torch.randn(1, 48, 3, 4, 4, dtype=torch.bfloat16))
        self.register_buffer("anchor", torch.randn_like(self.proxy[:, :, :1]))
        self.denoiser.register_forward_pre_hook(self.capture_inputs, with_kwargs=True)

    def capture_inputs(self, module, args, kwargs):
        values = (*args, kwargs["proxy"]) if "proxy" in kwargs else args
        self.calls.append(tuple(value.detach().clone() for value in values))

    def conditions(self, proxies, references, prompts, *, model_frames):
        return self.proxy, self.anchor, self.proxy.new_zeros((1, 1, 8))

    def training_latents(self, pairs):
        proxy, anchor, context = self.conditions(None, None, None, model_frames=self.model_frames)
        return proxy, torch.zeros_like(proxy), anchor, context


class FirstFrameDriftTests(unittest.TestCase):
    def test_surrogate_gradient_matches_unbiased_energy_gradient(self):
        torch.manual_seed(11)
        predictions = torch.randn(8, 2, 3, requires_grad=True)
        truth = torch.randn(2, 3, requires_grad=True)
        target, metrics = drift_target(predictions, truth)
        loss = drift_regression(predictions, target)
        gradient, truth_gradient = torch.autograd.grad(loss, (predictions, truth), allow_unused=True)
        flat = predictions.flatten(1)
        energy = torch.linalg.vector_norm(flat - truth.detach().flatten(), dim=1).mean()
        energy -= torch.pdist(flat).sum() / 56
        energy /= flat.shape[1] ** 0.5
        expected, = torch.autograd.grad(energy, predictions)
        self.assertIsNone(truth_gradient)
        torch.testing.assert_close(gradient, expected, atol=1e-7, rtol=1e-5)
        torch.testing.assert_close(metrics["energy_score"], energy.detach())

    def test_exact_collisions_have_zero_direction(self):
        predictions = torch.ones(8, 2, 3, requires_grad=True)
        truth = predictions[0].detach().clone()
        frozen, metrics = drift_target(predictions, truth)
        self.assertFalse(frozen.requires_grad)
        torch.testing.assert_close(frozen, predictions.detach())
        self.assertTrue(all(value.item() == 0 for value in metrics.values()))
        loss = drift_regression(predictions, frozen)
        loss.backward()
        self.assertEqual(predictions.grad.count_nonzero().item(), 0)

    def test_eight_shared_condition_queries_backpropagate_to_new_proxy_weights(self):
        cfg = load_large_config("configs/train_first_frame_drift.json")
        model = SmallDriftBridge(cfg)
        projection = model.denoiser.dit.patch_embedding
        cond = model.denoiser.dit.cond_embedding
        torch.testing.assert_close(projection.weight, model.pretrained_weight)
        torch.testing.assert_close(projection.bias, model.pretrained_bias)
        self.assertEqual(cond.weight.shape, projection.weight.shape)
        self.assertEqual(cond.weight.count_nonzero().item(), 0)
        self.assertEqual(cond.bias.count_nonzero().item(), 0)
        with torch.no_grad():
            state = torch.randn_like(model.proxy).expand(4, -1, -1, -1, -1)
            timestep = state.new_full((4,), 1000)
            context = state.new_zeros((4, 1, 8))
            baseline = model.denoiser(state, timestep, context)
            conditioned = model.denoiser(state, timestep, context, proxy=model.proxy)
            torch.testing.assert_close(baseline, conditioned, atol=0, rtol=0)
        model.calls.clear()

        losses = model([{"target": [None] * 158}])
        last_loss = next(losses)
        self.assertEqual(len(model.calls), 2)
        inputs = torch.cat([x for x, _, _, _ in model.calls])
        torch.testing.assert_close(inputs[:, :, :1], model.anchor.expand(8, -1, -1, -1, -1))
        self.assertEqual(inputs[:, :, 1:].flatten(1).unique(dim=0).shape[0], 8)
        for _, timestep, context, proxy in model.calls:
            torch.testing.assert_close(proxy, model.proxy)
            self.assertTrue((timestep == 1000).all())
            self.assertEqual(context.shape[1], 1)
            self.assertEqual(context.count_nonzero().item(), 0)
        last_loss.backward()
        first_loss = next(losses)
        self.assertEqual(len(model.calls), 3)
        for original, replay in zip(model.calls[0], model.calls[2], strict=True):
            torch.testing.assert_close(original, replay)
        torch.testing.assert_close((first_loss + last_loss).detach(), model.loss_components["latent_loss"])
        first_loss.backward()
        with self.assertRaises(StopIteration):
            next(losses)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(cond.weight.grad.count_nonzero().item(), 0)
        self.assertGreater(cond.bias.grad.count_nonzero().item(), 0)

    def test_optimizer_groups_and_shared_warmup_preserve_epoch_coverage(self):
        cfg = load_large_config("configs/train_first_frame_drift.json")
        model = SmallDriftBridge(cfg)
        optimizer = BF16AdamW(model.optimizer_groups(), lr=cfg["learning_rate"],
                              weight_decay=cfg["weight_decay"], ema_decay=cfg["ema_decay"])
        base, proxy = optimizer.param_groups
        proxy_ids = {id(p) for p in proxy["params"]}
        base_ids = {id(p) for p in base["params"]}
        self.assertEqual(proxy_ids, {id(p) for p in model.denoiser.dit.cond_embedding.parameters()})
        self.assertFalse(base_ids & proxy_ids)
        self.assertEqual(base_ids | proxy_ids, {id(p) for p in model.denoiser.parameters()})
        for step, expected in ((1, 5e-8), (100, 5e-6), (200, 1e-5), (201, 1e-5)):
            self.assertAlmostEqual(learning_rate_at_step(cfg, step, key=base["lr_key"]), expected, delta=1e-12)
            self.assertAlmostEqual(learning_rate_at_step(cfg, step, key=proxy["lr_key"]), 10 * expected, delta=1e-12)
        self.assertEqual(configure_global_batch(cfg, cfg["world_size"]), (1, 2, 12))
        self.assertEqual(cfg["max_steps"] * 12, cfg["epochs"] * cfg["curriculum"]["stage1_pairs"])

    def test_render_uses_one_endpoint_then_crops_and_restores_reference(self):
        cfg = load_large_config("configs/train_first_frame_drift.json")
        model = SmallDriftBridge(cfg).eval()
        decoded = torch.zeros(1, 3, 161, 4, 4)

        def decode(latent, *, device, tiled):
            torch.testing.assert_close(latent[:, :, :1], model.anchor)
            return decoded

        model.pipe = SimpleNamespace(
            vae=SimpleNamespace(decode=decode),
            vae_output_to_video=lambda video: [Image.new("RGB", (4, 4)) for _ in range(video.shape[2])],
        )
        reference = Image.new("RGB", (4, 4), (12, 34, 56))
        frames = model.render([None] * 158, reference, seed=3)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(len(model.calls[0][0]), 1)
        self.assertEqual(len(frames), 158)
        self.assertEqual(frames[0].tobytes(), reference.tobytes())
        self.assertIsNot(frames[0], reference)


if __name__ == "__main__":
    unittest.main()
