from __future__ import annotations

import pathlib
import tempfile
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class Losses:
    total: float
    policy: float
    value: float
    entropy: float = 0.0
    target_entropy: float = 0.0
    kl: float = 0.0


def make_scheduler(*, optimizer: Any, t_max: int = 2_500_000, eta_min: float = 1e-6) -> Any:
    import torch

    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(t_max),
        eta_min=float(eta_min),
    )


def train_step(
    *,
    network: Any,
    optimizer: Any,
    batch: Any,
    device: Any | None = None,
    max_grad_norm: float = 1.0,
) -> Losses:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as e:
        raise ImportError("train_step requires PyTorch installed") from e

    from dataclasses import fields

    from spirezero.network import MAX_CARD_ID, MAX_MONSTER_ID, MAX_RELIC_ID, MAX_ROOM_ID

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    network.train()

    id_specs = (
        ("hand_ids", "hand_mask", int(getattr(network, "max_card_id", MAX_CARD_ID))),
        ("monster_ids", "monster_mask", int(getattr(network, "max_monster_id", MAX_MONSTER_ID))),
        ("deck_ids", "deck_mask", int(getattr(network, "max_card_id", MAX_CARD_ID))),
        ("relic_ids", "relic_mask", int(getattr(network, "max_relic_id", MAX_RELIC_ID))),
        ("map_ids", "map_mask", int(getattr(network, "max_room_id", MAX_ROOM_ID))),
    )

    for ids_name, mask_name, vocab in id_specs:
        ids_t = getattr(batch, ids_name, None)
        mask_t = getattr(batch, mask_name, None)
        if not isinstance(ids_t, torch.Tensor) or not isinstance(mask_t, torch.Tensor):
            continue
        mask_b = mask_t.to(torch.bool)
        if not bool(mask_b.any().item()):
            continue
        sel = ids_t[mask_b]
        t_min = int(sel.min().item())
        t_max = int(sel.max().item())
        if t_min < 0 or t_max >= int(vocab):
            dump_path = pathlib.Path(tempfile.gettempdir()) / "spirezero_cursed_batch.pt"
            print("\n[FATAL ANOMALY DETECTED IN BATCH]")
            print(f"Tensor: {ids_name} | Min: {t_min} | Max: {t_max} | Vocab: {vocab} | Dump: {dump_path}")
            payload: dict[str, Any] = {
                "offender": ids_name,
                "min": t_min,
                "max": t_max,
                "vocab": int(vocab),
                "batch": {},
            }
            b = payload["batch"]
            for f in fields(batch):
                v = getattr(batch, f.name)
                if isinstance(v, torch.Tensor):
                    b[f.name] = v.detach().cpu()
            torch.save(payload, dump_path)
            raise ValueError(f"OOB data in {ids_name}")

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
    batch_legal = getattr(batch, "legal_mask", None)

    optimizer.zero_grad(set_to_none=True)

    forward_kwargs: dict[str, Any] = dict(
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
    if getattr(batch, "reward_card_ids", None) is not None and getattr(batch, "reward_card_mask", None) is not None:
        forward_kwargs["reward_card_ids"] = batch.reward_card_ids.to(device)
        forward_kwargs["reward_card_mask"] = batch.reward_card_mask.to(device)

    pred_pi_logits, pred_v = network(**forward_kwargs)

    value_loss = F.mse_loss(pred_v, target_z)

    target_pi = target_pi / target_pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    # Use true environment legal mask so unvisited legal moves are penalized properly.
    if isinstance(batch_legal, torch.Tensor):
        legal_mask = batch_legal.to(device=device, dtype=torch.bool) | (target_pi > 0)
    else:
        legal_mask = target_pi > 0

    masked_logits = pred_pi_logits.masked_fill(~legal_mask, -1e9)
    logp = F.log_softmax(masked_logits, dim=-1)
    probs = F.softmax(masked_logits, dim=-1)

    ce_per_sample = -torch.where(target_pi > 0, target_pi * logp, torch.zeros_like(logp)).sum(dim=-1)
    target_entropy_per_sample = -torch.where(
        target_pi > 0,
        target_pi * torch.log(target_pi.clamp(min=1e-8)),
        torch.zeros_like(target_pi),
    ).sum(dim=-1)
    kl_per_sample = ce_per_sample - target_entropy_per_sample
    entropy_per_sample = -torch.where(
        legal_mask,
        probs * torch.log(probs.clamp(min=1e-8)),
        torch.zeros_like(probs),
    ).sum(dim=-1)

    entropy_coef = 0.01
    policy_per_sample = ce_per_sample - (entropy_coef * entropy_per_sample)

    w = is_mcts.to(policy_per_sample.dtype)
    denom = w.sum()
    if float(denom.detach().cpu().item()) <= 0.0:
        policy_loss = policy_per_sample.sum() * 0.0
        entropy = entropy_per_sample.sum() * 0.0
        target_entropy = target_entropy_per_sample.sum() * 0.0
        kl = kl_per_sample.sum() * 0.0
    else:
        policy_loss = (policy_per_sample * w).sum() / denom
        entropy = (entropy_per_sample * w).sum() / denom
        target_entropy = (target_entropy_per_sample * w).sum() / denom
        kl = (kl_per_sample * w).sum() / denom

    loss = policy_loss + (0.5 * value_loss)
    if torch.isfinite(loss):
        loss.backward()
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(network.parameters(), max_grad_norm)
        optimizer.step()
    else:
        optimizer.zero_grad(set_to_none=True)

    return Losses(
        total=float(loss.detach().cpu().item()),
        policy=float(policy_loss.detach().cpu().item()),
        value=float(value_loss.detach().cpu().item()),
        entropy=float(entropy.detach().cpu().item()),
        target_entropy=float(target_entropy.detach().cpu().item()),
        kl=float(kl.detach().cpu().item()),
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
    extra: dict[str, Any] = {"version": int(version)}
    if step is not None:
        extra["step"] = int(step)

    from spirezero.checkpoint import save_checkpoint_atomic

    save_checkpoint_atomic(
        path,
        model=network,
        optimizer=optimizer,
        scheduler=scheduler,
        extra=extra,
    )
