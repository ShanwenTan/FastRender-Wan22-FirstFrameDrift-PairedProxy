from itertools import combinations
from types import SimpleNamespace
import unittest

import torch

from first_frame_drift import drift_regression
from paired_proxy_drift import PairedProxyDriftBridge, paired_proxy_targets
from test_first_frame_drift import SmallDriftBridge
from train_large import DRIFT_BRIDGES, load_large_config
from training_microbatch import backward_training_batch, configure_global_batch


class SmallPairedProxyDriftBridge(SmallDriftBridge, PairedProxyDriftBridge):
    pass


class PairedProxyDriftTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_large_config("configs/train_paired_proxy_drift.json")

    def test_frozen_regression_matches_pdf_sample_objective_gradient(self):
        rng = torch.Generator().manual_seed(17)
        branches = (0.5 * torch.randn(8, 2, 3, generator=rng)).requires_grad_()
        proxy = torch.randn(2, 3, generator=rng).requires_grad_()
        truth = torch.randn(2, 3, generator=rng).requires_grad_()
        frozen, metrics = paired_proxy_targets(branches, proxy, truth)
        self.assertFalse(frozen.requires_grad)
        torch.testing.assert_close(frozen[0::2], frozen[1::2])
        loss = drift_regression(branches, frozen)
        actual, proxy_grad, truth_grad = torch.autograd.grad(loss, (branches, proxy, truth), allow_unused=True)
        self.assertIsNone(proxy_grad)
        self.assertIsNone(truth_grad)

        centers = (branches[0::2] + branches[1::2]) / 2
        differences = (branches[0::2] - branches[1::2]) / 2
        p = proxy.detach()

        def kernel(x, z):
            return ((x - p) * (z - p)).mean().exp()

        attraction = sum(kernel(center, truth.detach()) for center in centers) / 4
        repulsion = sum(kernel(centers[i], centers[j]) for i, j in combinations(range(4), 2)) / 12
        objective = -attraction + repulsion + differences.square().mean() / 2
        expected, = torch.autograd.grad(objective, branches)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-8)
        torch.testing.assert_close(loss.detach(), (metrics["half_difference_mse"] + metrics["drift_mse"]) / 2)

    def test_linear_noise_leaves_center_drift_unchanged(self):
        offset = torch.tensor([0.25, -0.5])
        noise = torch.tensor([[1., 2.], [-1., 1.], [3., 2.], [-4., 2.]])
        branches = torch.stack((offset + noise, offset - noise), dim=1).flatten(0, 1)
        proxy, truth = torch.tensor([0.5, 0.25]), torch.tensor([-0.25, 0.5])
        targets, metrics = paired_proxy_targets(branches, proxy, truth)
        clean_targets, clean = paired_proxy_targets(offset.expand_as(branches), proxy, truth)
        torch.testing.assert_close(targets, clean_targets)
        torch.testing.assert_close(metrics["center_pair_rms"], torch.tensor(0.))
        torch.testing.assert_close(metrics["half_difference_mse"], noise.square().mean())
        torch.testing.assert_close(metrics["drift_mse"], clean["drift_mse"])

    def test_four_pairs_replay_and_backpropagate_through_the_wan_endpoint(self):
        model = SmallPairedProxyDriftBridge(self.cfg)
        losses = model([{"target": [None] * 158}])
        retained = next(losses)
        self.assertEqual(len(model.calls), 2)
        states = torch.cat([state for state, _, _, _ in model.calls], dim=0)
        torch.testing.assert_close(states[0::2, :, 1:], -states[1::2, :, 1:], atol=0, rtol=0)
        torch.testing.assert_close(states[:, :, :1], model.anchor.expand(8, -1, -1, -1, -1))
        self.assertEqual(states[0::2, :, 1:].flatten(1).unique(dim=0).shape[0], 4)
        for _, timestep, context, proxy in model.calls:
            torch.testing.assert_close(proxy, model.proxy)
            self.assertTrue((timestep == 1000).all())
            self.assertEqual(context.count_nonzero().item(), 0)
        retained.backward()
        replay = next(losses)
        self.assertEqual(len(model.calls), 3)
        for original, recomputed in zip(model.calls[0], model.calls[2], strict=True):
            torch.testing.assert_close(original, recomputed, atol=0, rtol=0)
        torch.testing.assert_close((replay + retained).detach(), model.loss_components["latent_loss"])
        replay.backward()
        with self.assertRaises(StopIteration):
            next(losses)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(model.denoiser.dit.cond_embedding.weight.grad.count_nonzero().item())

    def test_kernel_overflow_rejects_clip_before_backward(self):
        model = SmallPairedProxyDriftBridge(self.cfg)
        model.proxy.fill_(100)
        accelerator = SimpleNamespace(backward=lambda loss: self.fail("An invalid clip reached backward"))
        pair = {"id": "overflow-clip", "target": [None] * 158}
        with self.assertRaisesRegex(RuntimeError, "overflow-clip.*kernel_logit_max_clip_mean"):
            backward_training_batch(model, (pair,), accelerator, loss_micro_batch_size=1)

    def test_six_gpu_settings_match_wizard_except_objective_and_output(self):
        wizard = load_large_config("configs/train_first_frame_drift.json")
        self.assertIs(DRIFT_BRIDGES[self.cfg["objective"]], PairedProxyDriftBridge)
        stage = self.cfg["curriculum"]["stage1"]
        self.assertNotEqual(stage["output_dir"], wizard["output_dir"])
        stage["output_dir"] = wizard["output_dir"]
        self.cfg.update(objective=wizard["objective"], output_dir=wizard["output_dir"])
        self.assertEqual(self.cfg, wizard)
        self.assertEqual(configure_global_batch(self.cfg, self.cfg["world_size"]), (1, 2, 12))


if __name__ == "__main__":
    unittest.main()
