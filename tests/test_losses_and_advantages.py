"""PyTorch mathematical property & gradient tests for SFT, Preference, and all 9 RL/OPD presets."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from posttrain_compass.losses import (  # noqa: E402
    RLObjectiveConfig,
    build_packed_position_ids,
    compute_advantages,
    compute_approx_kl,
    compute_opd_advantages,
    compute_policy_gradient_loss,
    compute_preference_loss,
    compute_sft_loss,
    filter_dynamic_sampling_groups,
)


def test_k3_kl_strictly_non_negative_and_zero_at_identity() -> None:
    log_pi = torch.tensor([[-1.2, -0.3, -4.5], [-0.1, -2.2, -0.8]])
    log_ref = torch.tensor([[-1.0, -0.9, -2.0], [-0.5, -2.2, -1.5]])

    k3 = compute_approx_kl(log_pi, log_ref, estimator="k3")
    assert torch.all(k3 >= -1e-7)
    assert torch.allclose(
        compute_approx_kl(log_pi, log_pi, estimator="k3"), torch.zeros_like(log_pi)
    )


def test_sft_loss_and_packed_position_ids() -> None:
    logits = torch.randn(2, 6, 32, requires_grad=True)
    labels = torch.tensor([[-100, -100, 5, 9, 12, -100], [-100, 3, 4, -100, -100, -100]])
    loss, metrics = compute_sft_loss(logits, labels, reduction="token_mean")
    loss.backward()
    assert logits.grad is not None
    assert metrics["sft/valid_tokens"] == 5.0

    pos = build_packed_position_ids([0, 3, 5, 9])
    assert pos.tolist() == [0, 1, 2, 0, 1, 0, 1, 2, 3]


@pytest.mark.parametrize("method", ["dpo", "ipo", "simpo", "orpo"])
def test_preference_losses_backward(method: str) -> None:
    pi_w = torch.tensor([[-0.5, -0.4, -0.6], [-0.3, -0.2, -0.0]], requires_grad=True)
    pi_l = torch.tensor([[-1.2, -1.5, -0.9], [-0.8, -1.1, -0.0]], requires_grad=True)
    mask_w = torch.tensor([[1, 1, 1], [1, 1, 0]])
    mask_l = torch.tensor([[1, 1, 1], [1, 1, 0]])
    ref_w = pi_w.detach() - 0.1
    ref_l = pi_l.detach() + 0.1

    loss, metrics = compute_preference_loss(
        pi_w, pi_l, mask_w, mask_l, ref_w, ref_l, method=method  # type: ignore[arg-type]
    )
    loss.backward()
    assert pi_w.grad is not None and pi_l.grad is not None
    assert "logps/chosen_mean" in metrics


def test_cispo_preserves_gradient_when_ppo_clips_to_zero() -> None:
    """Crucial difference between PPO/GRPO and CISPO (MiniMax-M1):
    When ratio = exp(log_pi - log_old) > 1 + eps_high and A > 0, PPO's min() clips to a constant
    so d(loss)/d(log_pi) == 0! CISPO detaches the clipped IS weight and multiplies log_pi,
    preserving positive gradient on rare reasoning-fork tokens.
    """
    log_old = torch.tensor([[-2.0, -2.0]])
    # Current policy jumped way above 1 + eps_high (exp(1.0) = 2.718 > 1.28)
    log_pi_dapo = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    log_pi_cispo = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    adv = torch.tensor([[1.5, 1.5]])
    mask = torch.ones((1, 2), dtype=torch.long)

    loss_dapo, _ = compute_policy_gradient_loss(
        log_pi_dapo, log_old, adv, mask, RLObjectiveConfig.from_preset("dapo")
    )
    loss_dapo.backward()
    assert torch.allclose(log_pi_dapo.grad, torch.zeros_like(log_pi_dapo))

    loss_cispo, _ = compute_policy_gradient_loss(
        log_pi_cispo, log_old, adv, mask, RLObjectiveConfig.from_preset("cispo")
    )
    loss_cispo.backward()
    assert torch.all(log_pi_cispo.grad < 0.0)  # Negative loss gradient -> pushes log_pi UP!


@pytest.mark.parametrize("preset", ["grpo", "dr_grpo", "dapo", "gspo", "cispo", "rloo"])
def test_all_group_rlvr_presets_end_to_end(preset: str) -> None:
    cfg = RLObjectiveConfig.from_preset(preset, max_response_len=16)  # type: ignore[arg-type]
    seq_rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    mask = torch.tensor(
        [
            [1, 1, 1, 0],
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            [1, 1, 1, 0],
            [1, 1, 0, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
        ]
    )
    adv = compute_advantages(cfg.adv_mode, response_mask=mask, seq_rewards=seq_rewards, group_size=4)
    log_old = -torch.rand(8, 4)
    log_ref = log_old - 0.05
    log_pi = (log_old + 0.02 * torch.randn(8, 4)).detach().requires_grad_(True)

    loss, metrics = compute_policy_gradient_loss(log_pi, log_old, adv, mask, cfg, log_ref=log_ref)
    loss.backward()
    assert log_pi.grad is not None
    assert torch.isfinite(loss)
    assert f"{preset}/total_loss" in metrics


def test_dapo_dynamic_sampling_and_opd_advantages() -> None:
    grouped = torch.tensor([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    keep = filter_dynamic_sampling_groups(grouped)
    assert keep.tolist() == [False, True, False]

    old_s = torch.tensor([[-1.5, -0.8, -9.0]])
    teacher = torch.tensor([[-0.5, -1.2, -0.1]])
    mask = torch.tensor([[1, 1, 0]])
    opd_adv = compute_opd_advantages(old_s, teacher, mask)
    assert torch.allclose(opd_adv, torch.tensor([[1.0, -0.4, 0.0]]))
