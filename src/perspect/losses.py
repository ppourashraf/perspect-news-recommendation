"""Contrastive losses: InfoNCE for augmented views, CSC and CSPC."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    B = z1.size(0)
    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)
    reps = torch.cat([z1, z2], dim=0)
    sim = reps @ reps.T / temperature
    diag = torch.eye(2 * B, dtype=torch.bool, device=z1.device)
    sim = sim.masked_fill(diag, -1e9)
    labels = torch.arange(B, device=z1.device)
    labels = torch.cat([labels + B, labels], dim=0)
    return F.cross_entropy(sim, labels)


def pairwise_csc_loss(sub_embs: torch.Tensor, temperature: float) -> torch.Tensor:
    """Exact paper-style ordered specialist pair InfoNCE.

    sub_embs: (B, M, D)
    For every ordered pair (m, m') m != m', anchor z_i^m must classify
    positive z_i^{m'} among z_j^{m'} for all j in the batch.
    """
    B, M, D = sub_embs.shape
    if B < 2 or M < 2:
        return torch.tensor(0.0, device=sub_embs.device)
    z = F.normalize(sub_embs, p=2, dim=-1)
    labels = torch.arange(B, device=sub_embs.device)
    losses = []
    for m in range(M):
        anchor = z[:, m, :]
        for mp in range(M):
            if m == mp:
                continue
            other = z[:, mp, :]
            logits = anchor @ other.T / temperature
            losses.append(F.cross_entropy(logits, labels))
    return torch.stack(losses).mean()


def pairwise_cspc_loss(
    sub_embs: torch.Tensor,
    personas: torch.Tensor,
    user_ids: torch.Tensor,
    temperature: float,
) -> Optional[torch.Tensor]:
    """Paper-style persona positives across ordered specialist pairs.

    Anchor: z_i^m
    Positives: z_j^{m'} where j != i, user_j != user_i, persona_j == persona_i.
    Denominator: all z_k^{m'} in the batch.
    """
    B, M, D = sub_embs.shape
    if B < 2 or M < 2:
        return None
    z = F.normalize(sub_embs, p=2, dim=-1)
    personas = personas.view(-1)
    user_ids = user_ids.view(-1)

    same_persona = personas[:, None] == personas[None, :]
    different_user = user_ids[:, None] != user_ids[None, :]
    not_same_session = ~torch.eye(B, dtype=torch.bool, device=sub_embs.device)
    pos_mask = same_persona & different_user & not_same_session
    valid = pos_mask.sum(dim=1) > 0
    if valid.sum() == 0:
        return None

    losses = []
    for m in range(M):
        anchor = z[:, m, :]
        for mp in range(M):
            if m == mp:
                continue
            other = z[:, mp, :]
            logits = anchor @ other.T / temperature
            log_denom = torch.logsumexp(logits, dim=1)
            pos_logits = logits.masked_fill(~pos_mask, -1e9)
            log_pos = torch.logsumexp(pos_logits, dim=1)
            losses.append(-(log_pos[valid] - log_denom[valid]).mean())
    if not losses:
        return None
    return torch.stack(losses).mean()
