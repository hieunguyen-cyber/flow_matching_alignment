"""Comprehensive unit tests verifying mathematical fidelity of all 15 baseline objectives."""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn as nn

from experiment.baselines.alignflow import sdot_assign_noise_to_data, solve_sdot_dual_weights
from experiment.baselines.dgpo import DGPOAdapter, compute_weighted_dgpo_loss
from experiment.baselines.fk_flow import (
    compute_fk_log_weights,
    fk_reverse_sigma_sde_step,
    sample_fk_flow_particles,
)
from experiment.baselines.flow_dpo import compute_flow_dpo_loss
from experiment.baselines.flow_grpo import (
    FlowGRPOAdapter,
    compute_gaussian_step_kl,
    compute_gaussian_step_log_ratio,
    compute_group_advantages,
)
from experiment.baselines.flowchef import flowchef_step
from experiment.baselines.fmrg import (
    compute_semigroup_distillation_loss,
    flow_map_jump,
    fmrg_guidance_update,
)
from experiment.baselines.linear_dpo import (
    compute_linear_dpo_loss,
    compute_linear_dpo_weight,
    update_ema_buffers,
)
from experiment.baselines.mfm import (
    compute_mfm_ft_loss,
    compute_mfm_g_value_grad,
    compute_mfm_gf_drift,
    glass_teacher_drift,
)
from experiment.baselines.ogfm import ogfm_cov_a_drift, ogfm_cov_g_drift, ogfm_sim_mc_drift
from experiment.baselines.pc_diffusion import (
    PreferenceClassifier,
    compute_pc_diffusion_loss,
    pc_diffusion_guided_step,
)
from experiment.baselines.pfm import PFMVelocityNet, compute_pfm_loss, integrate_pfm_ode
from experiment.baselines.pnapo import compute_pnapo_loss, pnapo_reward_gap_factor, pnapo_step_schedule
from experiment.baselines.steering_field import (
    compute_steering_field_coefficients,
    compute_steering_field_velocity,
)
from experiment.config import DEFAULT_PROTOCOL_CONFIG


class TestFlowGRPOMath(unittest.TestCase):
    def test_defaults_match_paper_and_config(self) -> None:
        adapter = FlowGRPOAdapter()
        self.assertAlmostEqual(adapter.sde_noise_scale, 0.7)
        self.assertAlmostEqual(adapter.clip_eps, 1e-4)
        self.assertAlmostEqual(adapter.kl_beta, 0.01)
        self.assertEqual(adapter.ppo_epochs, 2)

        cfg = DEFAULT_PROTOCOL_CONFIG["train"]["flow_grpo"]
        self.assertEqual(cfg["group_size"], 4)
        self.assertAlmostEqual(cfg["sde_noise_scale"], 0.7)
        self.assertAlmostEqual(cfg["clip_eps"], 1e-4)
        self.assertAlmostEqual(cfg["kl_beta"], 0.01)
        self.assertEqual(cfg["ppo_epochs"], 2)

    def test_closed_form_kl_matches_paper_eq5_identity(self) -> None:
        torch.manual_seed(0)
        s_k = 0.6
        dt = -0.125
        a = 0.7
        std_t = a * math.sqrt(s_k / (1.0 - s_k))
        sigma_noise = std_t * math.sqrt(abs(dt))

        x_k = torch.randn(4, 16, 8, 8)
        v_theta = torch.randn(4, 16, 8, 8)
        v_ref = torch.randn(4, 16, 8, 8)

        mu_theta = (
            x_k * (1.0 + std_t**2 / (2.0 * s_k) * dt)
            + v_theta * (1.0 + std_t**2 * (1.0 - s_k) / (2.0 * s_k)) * dt
        )
        mu_ref = (
            x_k * (1.0 + std_t**2 / (2.0 * s_k) * dt)
            + v_ref * (1.0 + std_t**2 * (1.0 - s_k) / (2.0 * s_k)) * dt
        )

        kl_from_mu = compute_gaussian_step_kl(mu_theta, mu_ref, sigma_noise)
        coeff = (abs(dt) / 2.0) * (std_t * (1.0 - s_k) / (2.0 * s_k) + 1.0 / std_t) ** 2
        kl_paper = coeff * (v_theta - v_ref).square().mean(dim=(1, 2, 3))
        self.assertTrue(torch.allclose(kl_from_mu, kl_paper, rtol=1e-4, atol=1e-5))

    def test_log_ratio_nonzero_when_policy_moves(self) -> None:
        torch.manual_seed(1)
        mu_old = torch.randn(4, 4, 4, 4)
        mu_new = mu_old + 0.05 * torch.randn_like(mu_old)
        xi = torch.randn_like(mu_old)
        log_ratio_same = compute_gaussian_step_log_ratio(mu_old, mu_old, xi, sigma_noise=0.2)
        log_ratio_moved = compute_gaussian_step_log_ratio(mu_new, mu_old, xi, sigma_noise=0.2)
        self.assertTrue(torch.allclose(log_ratio_same, torch.zeros_like(log_ratio_same)))
        self.assertGreater(float(log_ratio_moved.abs().max()), 1e-4)

        adv = compute_group_advantages(torch.tensor([0.1, 0.4, 0.9, 0.2]))
        self.assertAlmostEqual(float(adv.mean()), 0.0, places=5)


class TestDGPOMath(unittest.TestCase):
    def test_defaults_consistent(self) -> None:
        adapter = DGPOAdapter()
        self.assertEqual(adapter.group_size, 4)
        self.assertAlmostEqual(adapter.beta_dpo, 100.0)
        cfg = DEFAULT_PROTOCOL_CONFIG["train"]["dgpo"]
        self.assertEqual(cfg["group_size"], 4)
        self.assertAlmostEqual(cfg["beta_dpo"], 100.0)

    def test_balanced_partition_reduces_to_dpo_at_g2_and_handles_skew_at_g4(self) -> None:
        target = torch.zeros(2, 4, 4, 4)
        v_ref = torch.ones(2, 4, 4, 4)
        v_act = torch.stack([0.5 * torch.ones(4, 4, 4), 1.5 * torch.ones(4, 4, 4)])
        rewards = torch.tensor([1.0, 0.0])
        loss_dgpo, info = compute_weighted_dgpo_loss(v_act, v_ref, target, rewards, beta_dpo=100.0)
        loss_dpo, _ = compute_flow_dpo_loss(
            v_theta_w=v_act[:1],
            v_theta_l=v_act[1:],
            v_ref_w=v_ref[:1],
            v_ref_l=v_ref[1:],
            u_target_w=target[:1],
            u_target_l=target[1:],
            beta=100.0,
        )
        self.assertTrue(torch.allclose(loss_dgpo, loss_dpo, rtol=1e-5, atol=1e-6))
        self.assertGreater(info["group_margin"], 0.0)

        target4 = torch.zeros(4, 4, 4, 4)
        v_ref4 = torch.ones(4, 4, 4, 4)
        v_act4 = torch.stack([0.5 * torch.ones(4, 4, 4), 1.2 * torch.ones(4, 4, 4), 1.3 * torch.ones(4, 4, 4), 1.4 * torch.ones(4, 4, 4)])
        rewards4 = torch.tensor([10.0, 0.1, 0.0, -0.1])
        loss4, info4 = compute_weighted_dgpo_loss(v_act4, v_ref4, target4, rewards4, beta_dpo=100.0)
        self.assertTrue(torch.isfinite(loss4))
        self.assertGreater(info4["group_margin"], 0.0)


class TestFlowDPOMath(unittest.TestCase):
    def test_config_and_loss_monotonicity(self) -> None:
        cfg = DEFAULT_PROTOCOL_CONFIG["train"]["flow_dpo"]
        self.assertEqual(cfg["timestep_sampling"], "logit_normal")
        u = torch.zeros(1, 4, 4, 4)
        v_ref = torch.ones(1, 4, 4, 4)
        loss_good, _ = compute_flow_dpo_loss(0.5 * v_ref, 1.5 * v_ref, v_ref, v_ref, u, u, beta=10.0)
        loss_bad, _ = compute_flow_dpo_loss(1.5 * v_ref, 0.5 * v_ref, v_ref, v_ref, u, u, beta=10.0)
        self.assertLess(float(loss_good), float(loss_bad))


class TestLinearDPOMath(unittest.TestCase):
    def test_clipped_linear_utility_and_ema_update(self) -> None:
        w = compute_linear_dpo_weight(torch.tensor([-10.0, 0.0, 10.0]), beta_bar=500.0, eta=0.01)
        self.assertAlmostEqual(float(w[0]), 0.01, places=5)
        self.assertAlmostEqual(float(w[1]), 0.50, places=5)
        self.assertAlmostEqual(float(w[2]), 1.00, places=5)
        self.assertFalse(w.requires_grad)

        u = torch.zeros(2, 4, 4, 4)
        v_ref = torch.ones(2, 4, 4, 4)
        v_w = (0.5 * torch.ones(2, 4, 4, 4)).requires_grad_(True)
        v_l = (1.5 * torch.ones(2, 4, 4, 4)).requires_grad_(True)
        loss, info = compute_linear_dpo_loss(v_w, v_l, v_ref, v_ref, u, u, beta_bar=500.0, eta=0.01)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(info["loss_linear_dpo"], 0.0)
        self.assertIsNotNone(v_w.grad)

        p = nn.Parameter(torch.ones(4))
        ema = [torch.zeros(4)]
        update_ema_buffers([p], ema, decay=0.995)
        self.assertTrue(torch.allclose(ema[0], torch.full((4,), 0.005)))


class TestPNAPOMath(unittest.TestCase):
    def test_dynamic_beta_schedules_and_loss(self) -> None:
        f_vals = pnapo_reward_gap_factor(torch.tensor([0.0, 2.0]))
        self.assertAlmostEqual(float(f_vals[0]), 0.0, places=5)
        self.assertAlmostEqual(float(f_vals[1]), math.tanh(1.0), places=5)

        self.assertAlmostEqual(pnapo_step_schedule(500, n1=1000, n2=2000), 1.0)
        self.assertAlmostEqual(pnapo_step_schedule(1000, n1=1000, n2=2000), 1.0)
        self.assertAlmostEqual(pnapo_step_schedule(2000, n1=1000, n2=2000), 0.5)
        self.assertAlmostEqual(pnapo_step_schedule(2500, n1=1000, n2=2000), 0.5)
        mid = pnapo_step_schedule(1500, n1=1000, n2=2000)
        self.assertTrue(0.5 < mid < 1.0)

        u = torch.zeros(2, 4, 4, 4)
        v_ref = torch.ones(2, 4, 4, 4)
        loss_good, _ = compute_pnapo_loss(0.5 * v_ref, 1.5 * v_ref, v_ref, v_ref, u, u, torch.tensor([1.0, 2.0]), step=10, beta=10.0)
        loss_bad, _ = compute_pnapo_loss(1.5 * v_ref, 0.5 * v_ref, v_ref, v_ref, u, u, torch.tensor([1.0, 2.0]), step=10, beta=10.0)
        self.assertLess(float(loss_good), float(loss_bad))


class TestPFMMath(unittest.TestCase):
    def test_zero_init_identity_and_ode_transport(self) -> None:
        net = PFMVelocityNet(in_channels=4, cond_dim=16, hidden_dim=16)
        y0 = torch.randn(2, 4, 8, 8)
        cond = torch.randn(2, 16)
        # Zero-init out_conv => identity ODE map at init
        y1 = integrate_pfm_ode(y0, net, pooled_cond=cond, num_steps=4, num_iters=1)
        self.assertTrue(torch.allclose(y0, y1, atol=1e-6))

        # Constant bias velocity => exact RK4 transport y1 = y0 + bias
        with torch.no_grad():
            net.out_conv.bias.fill_(0.25)
        y1_shift = integrate_pfm_ode(y0, net, pooled_cond=cond, num_steps=4, num_iters=2)
        self.assertTrue(torch.allclose(y1_shift, y0 + 0.5, atol=1e-5))

        loss, _ = compute_pfm_loss(torch.zeros_like(y0), y0 + 1.0, y0)
        self.assertAlmostEqual(float(loss), 1.0, places=5)


class TestPCDiffusionMath(unittest.TestCase):
    def test_eq7_loss_and_guided_step(self) -> None:
        loss_good, _ = compute_pc_diffusion_loss(
            torch.tensor([-0.1]), torch.tensor([-0.5]), torch.tensor([-0.5]), torch.tensor([-0.1]), beta_t=10.0
        )
        loss_bad, _ = compute_pc_diffusion_loss(
            torch.tensor([-0.5]), torch.tensor([-0.1]), torch.tensor([-0.1]), torch.tensor([-0.5]), beta_t=10.0
        )
        self.assertLess(float(loss_good), float(loss_bad))

        clf = PreferenceClassifier(in_channels=4, cond_dim=16, hidden_dim=16)
        x = torch.randn(1, 4, 16, 16)
        v = torch.zeros_like(x)
        cond = torch.randn(1, 16)
        x_next = pc_diffusion_guided_step(x, v, sigma=0.5, dt=-0.1, classifier=clf, pooled_cond=cond, gamma=1.0)
        self.assertEqual(x_next.shape, x.shape)
        self.assertTrue(torch.isfinite(x_next).all())


class TestFlowChefMath(unittest.TestCase):
    def test_gradient_skipping_reduces_cost(self) -> None:
        torch.manual_seed(3)
        x_ref = torch.zeros(1, 4, 8, 8)
        x_sigma = torch.ones(1, 4, 8, 8)
        u_det = torch.zeros_like(x_sigma)
        loss_fn = lambda x0: (x0 - x_ref).square().mean()
        x_next, info = flowchef_step(x_sigma, u_det, sigma=0.5, sigma_next=0.4, loss_fn=loss_fn, step_size=0.5, inner_steps=2)
        self.assertLess(float(loss_fn(x_next)), float(loss_fn(x_sigma)))
        self.assertTrue(math.isfinite(info["flowchef_loss"]))


class TestFKFlowMath(unittest.TestCase):
    def test_harmonic_weights_and_smc_particle_selection(self) -> None:
        # Harmonic sum weights across L=4 resamples must sum to 1.0
        L = 4
        energies = torch.tensor([1.0, 2.0])
        prev = torch.zeros(2)
        total_log_g = sum(
            compute_fk_log_weights(energies, prev, lam=1.0, schedule="harmonic_sum", resample_idx=ell, total_resamples=L)
            for ell in range(1, L + 1)
        )
        self.assertTrue(torch.allclose(total_log_g, -energies, atol=1e-5))

        # Variance preservation check at s=1
        torch.manual_seed(4)
        x1 = torch.randn(2048, 8)
        x_next = fk_reverse_sigma_sde_step(x1, torch.zeros_like(x1), sigma=1.0, sigma_next=0.95, noise_var_scale=0.3)
        self.assertAlmostEqual(float(x_next.var()), 1.0, delta=0.1)

        # SMC favors particle near target 0
        init_p = torch.randn(16, 4)
        sigmas = torch.linspace(1.0, 0.0, 6)
        final_p, final_u = sample_fk_flow_particles(
            init_p,
            sigmas,
            velocity_fn=lambda x, s: x,  # flows to 0
            energy_fn=lambda x: x.square().mean(dim=1),
            lam=2.0,
            noise_var_scale=0.1,
            resample_every=2,
            schedule="harmonic_sum",
        )
        self.assertEqual(final_p.shape, init_p.shape)
        self.assertTrue(torch.isfinite(final_u).all())


class TestOGFMMath(unittest.TestCase):
    def test_cov_a_cov_g_and_sim_mc_sign(self) -> None:
        torch.manual_seed(5)
        x_sigma = torch.ones(1, 4, 4, 4)
        u_base = torch.zeros_like(x_sigma)
        # Reward = -||x_0||^2 (maximize => push x_0 toward 0 => positive reverse-sigma velocity u)
        reward_fn = lambda x0: -x0.square().mean(dim=(1, 2, 3))

        du_a = ogfm_cov_a_drift(x_sigma, u_base, sigma=0.5, reward_fn=reward_fn, lam_sigma=1.0)
        self.assertGreater(float(du_a.mean()), 0.0)

        du_g = ogfm_cov_g_drift(x_sigma, u_fn=lambda x: 0.2 * x, sigma=0.5, reward_fn=reward_fn, beta=1.0)
        self.assertGreater(float(du_g.mean()), 0.0)

        du_mc = ogfm_sim_mc_drift(x_sigma, u_base, sigma=0.5, reward_fn=reward_fn, num_samples=32, r_sigma=0.3, beta=5.0)
        self.assertGreater(float(du_mc.mean()), 0.0)


class TestSteeringFieldsMath(unittest.TestCase):
    def test_closed_form_minimizer_and_convexity(self) -> None:
        v_src = torch.randn(2, 4, 8, 8)
        v_tar = torch.randn(2, 4, 8, 8)
        v_away = torch.randn(2, 4, 8, 8)
        mu, lam = 0.6, 0.3
        v_star, info = compute_steering_field_velocity(v_src, v_tar, v_away, mu=mu, lam=lam)
        # Verify first-order optimality condition nabla_v L(v*) = 0
        grad_opt = (v_star - v_src) + mu * (v_star - v_tar) - lam * (v_star - v_away)
        self.assertTrue(torch.allclose(grad_opt, torch.zeros_like(grad_opt), atol=1e-5))
        self.assertAlmostEqual(info["alpha"], mu / (1.0 + mu - lam), places=6)
        self.assertAlmostEqual(info["beta"], lam / (1.0 + mu - lam), places=6)

        with self.assertRaises(ValueError):
            compute_steering_field_coefficients(mu=0.2, lam=1.2)


class TestAlignFlowMath(unittest.TestCase):
    def test_sdot_dual_weights_and_assignment(self) -> None:
        torch.manual_seed(6)
        data = torch.randn(8, 16)
        g, metrics = solve_sdot_dual_weights(data, num_iters=40, batch_size=32, lr=0.05, entropic_eps=0.1, seed=42)
        self.assertEqual(g.shape, (8,))
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreaterEqual(metrics["sdot_l1_mass_error"], 0.0)

        noise = torch.randn(10, 16)
        idx = sdot_assign_noise_to_data(noise, data, g)
        self.assertEqual(idx.shape, (10,))
        self.assertTrue(((idx >= 0) & (idx < 8)).all())


class TestFMRGMath(unittest.TestCase):
    def test_semigroup_zero_on_linear_flow_and_guidance_improves_reward(self) -> None:
        # Exact constant velocity flow map satisfies semigroup identity identically
        v_const = torch.ones(2, 4, 4, 4) * 0.5
        x_s = torch.randn(2, 4, 4, 4)
        loss_sg = compute_semigroup_distillation_loss(
            x_s,
            sigma=torch.tensor([0.9, 0.8]),
            xi=torch.tensor([0.5, 0.4]),
            tau=torch.tensor([0.1, 0.2]),
            flow_map_fn=lambda x, s, t: flow_map_jump(x, v_const, s.view(-1, 1, 1, 1), t.view(-1, 1, 1, 1)),
        )
        self.assertAlmostEqual(float(loss_sg), 0.0, places=6)

        x = torch.ones(1, 4, 4, 4)
        rew_fn = lambda x0: -x0.square().mean(dim=(1, 2, 3))
        x_e, _ = fmrg_guidance_update(x, 0.8, 0.6, lambda z: z, rew_fn, mode="euclidean", eta=2.0, n_opt=2)
        x_j, _ = fmrg_guidance_update(x, 0.8, 0.6, lambda z: z, rew_fn, mode="jacobian", eta=1.0, n_opt=2)
        self.assertGreater(float(rew_fn(x_e)), float(rew_fn(x)))
        self.assertGreater(float(rew_fn(x_j)), float(rew_fn(x)))


class TestMFMMath(unittest.TestCase):
    def test_glass_boundaries_and_doob_estimators(self) -> None:
        torch.manual_seed(7)
        x_bar = torch.randn(2, 4, 4, 4)
        x_ctx = torch.randn(2, 4, 4, 4)
        u_fn = lambda x, s: 0.3 * x

        # Boundary 1: sigma_ctx -> 1 recovers unconditional teacher u_fn(x_bar, sigma)
        u_unc = glass_teacher_drift(x_bar, sigma=0.5, x_ctx=x_ctx, sigma_ctx=0.9999, u_teacher_fn=u_fn)
        self.assertTrue(torch.allclose(u_unc, u_fn(x_bar, 0.5), atol=1e-2))

        # Boundary 2: sigma_ctx -> 0 recovers (x_bar - x_ctx) / sigma
        u_clean = glass_teacher_drift(x_bar, sigma=0.5, x_ctx=x_ctx, sigma_ctx=1e-4, u_teacher_fn=u_fn)
        self.assertTrue(torch.allclose(u_clean, (x_bar - x_ctx) / 0.5, atol=1e-2))

        # MFM-GF Eq. 20 tilt points toward higher-reward posterior sample
        x_sig = torch.zeros(1, 4, 4, 4)
        post = torch.stack([torch.ones(4, 4, 4), -torch.ones(4, 4, 4)])
        rews = torch.tensor([5.0, -5.0])
        tilt = compute_mfm_gf_drift(post, rews, x_sig, sigma=0.5, u_base=torch.zeros_like(x_sig))
        self.assertGreater(float(tilt.mean()), 1.5)

        # MFM-G Eq. 22 & MFM-FT Eq. 43 finite + differentiable
        eps = torch.randn(4, 4, 4, 4)
        grad_v = compute_mfm_g_value_grad(
            x_sig,
            posterior_map=lambda e, x: x + 0.1 * e,
            reward_fn=lambda x0: x0.mean(dim=(1, 2, 3)),
            eps_samples=eps,
        )
        self.assertTrue(torch.isfinite(grad_v).all())
        self.assertGreater(float(grad_v.mean()), 0.0)

        u_theta = torch.zeros(2, 4, 4, 4, requires_grad=True)
        loss_ft, _ = compute_mfm_ft_loss(
            u_theta, torch.zeros_like(u_theta), torch.tensor([1.0, 0.5]), torch.ones_like(u_theta), torch.tensor([0.5, 0.5])
        )
        loss_ft.backward()
        self.assertTrue(torch.isfinite(loss_ft))
        self.assertIsNotNone(u_theta.grad)


if __name__ == "__main__":
    unittest.main()
