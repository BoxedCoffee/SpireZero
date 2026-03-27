from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Losses:
    total: float
    policy: float
    value: float


def train_step(*, network: Any, optimizer: Any, batch: Any, device: Any | None = None) -> Losses:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as e:
        raise ImportError("train_step requires PyTorch installed") from e

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network.train()

    global_feats = batch.global_feats.to(device)
    hand_ids = batch.hand_ids.to(device)
    hand_feats = batch.hand_feats.to(device)
    hand_mask = batch.hand_mask.to(device)
    monster_ids = batch.monster_ids.to(device)
    monster_feats = batch.monster_feats.to(device)
    monster_mask = batch.monster_mask.to(device)

    target_pi = batch.pi.to(device)
    target_z = batch.z.to(device)

    optimizer.zero_grad(set_to_none=True)

    pred_pi_logits, pred_v = network(
        global_feats=global_feats,
        hand_ids=hand_ids,
        hand_feats=hand_feats,
        hand_mask=hand_mask,
        monster_ids=monster_ids,
        monster_feats=monster_feats,
        monster_mask=monster_mask,
    )

    value_loss = F.mse_loss(pred_v, target_z)

    try:
        policy_loss = F.cross_entropy(pred_pi_logits, target_pi)
    except TypeError:
        logp = F.log_softmax(pred_pi_logits, dim=-1)
        policy_loss = -(target_pi * logp).sum(dim=-1).mean()

    loss = value_loss + policy_loss
    loss.backward()
    optimizer.step()

    return Losses(
        total=float(loss.detach().cpu().item()),
        policy=float(policy_loss.detach().cpu().item()),
        value=float(value_loss.detach().cpu().item()),
    )
