"""Supervised Fine-Tuning (SFT), Prompt Masking, and Sequence Packing helpers."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "token_mean",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute causal LM SFT loss with prompt-token masking.

    Args:
        logits: Model output logits of shape (B, S, V).
        labels: Target token IDs of shape (B, S), where prompt & padding positions are `ignore_index`.
        ignore_index: Mask value for tokens excluded from loss (default -100).
        reduction:
            - "token_mean": Normalize by total valid target tokens across batch (recommended; avoids
              short-response overweighting across micro-batches).
            - "seq_mean": Average per-sequence loss first, then average over batch.

    Returns:
        (loss, metrics_dict)
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels.ne(ignore_index)

    per_token_nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=ignore_index,
        reduction="none",
    ).view_as(shift_labels)

    total_valid_tokens = valid_mask.sum().clamp(min=1)
    if reduction == "token_mean":
        loss = per_token_nll.sum() / total_valid_tokens
    elif reduction == "seq_mean":
        seq_lengths = valid_mask.sum(dim=-1).clamp(min=1)
        seq_losses = per_token_nll.sum(dim=-1) / seq_lengths
        has_valid = valid_mask.any(dim=-1)
        loss = seq_losses[has_valid].mean() if has_valid.any() else per_token_nll.sum() * 0.0
    else:
        raise ValueError(f"Unknown reduction: {reduction!r}")

    with torch.no_grad():
        ppl = torch.exp(loss.clamp(max=20.0)).item()
        metrics = {
            "sft/loss": loss.item(),
            "sft/perplexity": ppl,
            "sft/valid_tokens": float(valid_mask.sum().item()),
        }
    return loss, metrics


def build_packed_position_ids(cu_seqlens: list[int], device: torch.device | str = "cpu") -> torch.Tensor:
    """Build reset position_ids for FlashAttention varlen sequence packing.

    When packing multiple SFT examples into a single 1D sequence without padding, resetting
    `position_ids` at each document boundary (together with `cu_seqlens` in FlashAttention2/3)
    prevents cross-example RoPE leakage.

    Args:
        cu_seqlens: Cumulative sequence lengths, e.g. [0, 128, 420, 1024].

    Returns:
        1D tensor of shape (cu_seqlens[-1],) resetting to 0 at every segment start.
    """
    segments = [
        torch.arange(end - start, dtype=torch.long, device=device)
        for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:])
    ]
    return torch.cat(segments, dim=0) if segments else torch.empty(0, dtype=torch.long, device=device)
