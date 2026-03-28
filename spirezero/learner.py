from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Losses:
    total: float
    policy: float
    value: float


def make_scheduler(*, optimizer: Any, t_max: int = 2_500_000, eta_min: float = 1e-6) -> Any:
    import torch

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(t_max),
        eta_min=float(eta_min),
    )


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

    deck_ids = batch.deck_ids.to(device)
    deck_feats = batch.deck_feats.to(device)
    deck_mask = batch.deck_mask.to(device)

    relic_ids = batch.relic_ids.to(device)
    relic_feats = batch.relic_feats.to(device)
    relic_mask = batch.relic_mask.to(device)

    map_ids = batch.map_ids.to(device)
    map_feats = batch.map_feats.to(device)
    map_mask = batch.map_mask.to(device)

    target_pi = batch.pi.to(device)
    target_z = batch.z.to(device)
    is_mcts = batch.is_mcts.to(device)

    optimizer.zero_grad(set_to_none=True)

    pred_pi_logits, pred_v = network(
        global_feats=global_feats,
        hand_ids=hand_ids,
        hand_feats=hand_feats,
        hand_mask=hand_mask,
        monster_ids=monster_ids,
        monster_feats=monster_feats,
        monster_mask=monster_mask,
        deck_ids=deck_ids,
        deck_feats=deck_feats,
        deck_mask=deck_mask,
        relic_ids=relic_ids,
        relic_feats=relic_feats,
        relic_mask=relic_mask,
        map_ids=map_ids,
        map_feats=map_feats,
        map_mask=map_mask,
    )

    value_loss = F.mse_loss(pred_v, target_z)

    target_pi = target_pi / target_pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    logp = F.log_softmax(pred_pi_logits, dim=-1)
    per_sample = -(target_pi * logp).sum(dim=-1)
    w = is_mcts.to(per_sample.dtype)
    denom = w.sum().clamp(min=1.0)
    policy_loss = (per_sample * w).sum() / denom

    loss = policy_loss + (2.5 * value_loss)
    loss.backward()
    optimizer.step()

    return Losses(
        total=float(loss.detach().cpu().item()),
        policy=float(policy_loss.detach().cpu().item()),
        value=float(value_loss.detach().cpu().item()),
    )


def save_checkpoint(
    path: str,
    *,
    network: Any,
    optimizer: Any,
    scheduler: Any | None = None,
    version: int,
    step: int | None = None,
) -> None:
    import pathlib

    import torch

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "model": network.state_dict(),
        "optimizer": optimizer.state_dict(),
        "version": int(version),
    }
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if step is not None:
        payload["step"] = int(step)

    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(p)
