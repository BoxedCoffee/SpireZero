"""spirezero/checkpoint.py

Unified atomic checkpoint save/load helpers compatible with both AlphaZero
(`model`/`optimizer`) and PPO (`model_state`/`optimizer_state`) checkpoint schemas.
"""
from __future__ import annotations

import logging
import os
import pathlib
from typing import Any

logger = logging.getLogger(__name__)


def save_checkpoint_atomic(
    path: str | pathlib.Path,
    *,
    model: Any,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> pathlib.Path:
    """Atomically save a checkpoint with fsync + os.replace."""
    import torch

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "schema_version": 2,
        "model": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler"] = scheduler.state_dict()
    if extra:
        payload.update(extra)

    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)
    return p


def load_checkpoint_compat(
    path: str | pathlib.Path,
    *,
    model: Any,
    optimizer: Any | None = None,
    scheduler: Any | None = None,
    device: Any | None = None,
    strict: bool = False,
    lr_override: float | None = None,
) -> dict[str, Any]:
    """Load AlphaZero or PPO checkpoint with vocab/hand_feat compatibility."""
    import torch

    from spirezero.network import load_policy_value_net_state_dict, sanitize_optimizer_state

    p = pathlib.Path(path)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected dict checkpoint at {p}, got {type(ckpt).__name__}")

    model_sd = ckpt.get("model")
    if not isinstance(model_sd, dict):
        model_sd = ckpt.get("model_state")
    if not isinstance(model_sd, dict):
        model_sd = ckpt

    load_policy_value_net_state_dict(model, model_sd, strict=strict)

    if optimizer is not None:
        opt_sd = ckpt.get("optimizer")
        if not isinstance(opt_sd, dict):
            opt_sd = ckpt.get("optimizer_state")
        if isinstance(opt_sd, dict):
            try:
                optimizer.load_state_dict(opt_sd)
                if device is not None:
                    for state in optimizer.state.values():
                        for k, v in list(state.items()):
                            if torch.is_tensor(v):
                                state[k] = v.to(device)
                sanitize_optimizer_state(optimizer)
            except Exception as exc:
                logger.warning("Could not restore optimizer state from %s: %s", p, exc)
        if lr_override is not None:
            for group in optimizer.param_groups:
                group["lr"] = float(lr_override)

    if scheduler is not None and isinstance(ckpt.get("scheduler"), dict):
        try:
            scheduler.load_state_dict(ckpt["scheduler"])
        except Exception as exc:
            logger.warning("Could not restore scheduler state from %s: %s", p, exc)

    return ckpt
