from __future__ import annotations

from pathlib import Path
from typing import Final

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG

try:
    import torch
    from torch import nn
except ImportError as e:  # pragma: no cover
    raise ImportError("`spirezero.network` requires PyTorch. Install with `pip install torch`.") from e


ACTION_SPACE_SIZE: Final[int] = DEFAULT_ACTION_SPACE_CONFIG.size


def _count_enum_members(header_path: Path, enum_name: str) -> int:
    text = header_path.read_text(encoding="utf-8", errors="ignore")
    in_enum = False
    count = 0
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not in_enum:
            if f"enum class {enum_name}" in line:
                in_enum = True
            continue
        if line.startswith("};") or line.endswith("};"):
            break
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        if "//" in line:
            line = line.split("//", 1)[0].strip()
        if not line:
            continue
        if line.endswith(","):
            line = line[:-1].strip()
        if not line:
            continue
        name = line.split("=", 1)[0].strip()
        if not name:
            continue
        count += 1
    return count


def _infer_max_ids() -> tuple[int, int]:
    repo_root = Path(__file__).resolve().parents[1]
    cards_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "Cards.h"
    monsters_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "MonsterIds.h"

    max_card_id = 2048
    max_monster_id = 512

    try:
        if cards_h.exists():
            max_card_id = max(_count_enum_members(cards_h, "CardId"), 1)
        if monsters_h.exists():
            max_monster_id = max(_count_enum_members(monsters_h, "MonsterId"), 1)
    except Exception:
        pass

    return max_card_id, max_monster_id


MAX_CARD_ID, MAX_MONSTER_ID = _infer_max_ids()


class PolicyValueNet(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 256,
        id_embed_dim: int = 128,
        global_proj_dim: int = 128,
        nhead: int = 8,
        num_layers: int = 2,
        mlp_hidden: int = 256,
    ) -> None:
        super().__init__()

        if d_model != 2 * id_embed_dim:
            raise ValueError("d_model must equal 2 * id_embed_dim")

        self.hand_id_embed = nn.Embedding(MAX_CARD_ID, id_embed_dim)
        self.hand_feat_proj = nn.Linear(8, id_embed_dim)

        self.monster_id_embed = nn.Embedding(MAX_MONSTER_ID, id_embed_dim)
        self.monster_feat_proj = nn.Linear(12, id_embed_dim)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.hand_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.monster_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.global_proj = nn.Sequential(nn.Linear(16, global_proj_dim), nn.GELU())

        ctx_dim = d_model + d_model + global_proj_dim

        self.policy_head = nn.Sequential(
            nn.Linear(ctx_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, ACTION_SPACE_SIZE),
        )

        self.value_head = nn.Sequential(
            nn.Linear(ctx_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        *,
        global_feats: torch.Tensor,
        hand_ids: torch.Tensor,
        hand_feats: torch.Tensor,
        hand_mask: torch.Tensor,
        monster_ids: torch.Tensor,
        monster_feats: torch.Tensor,
        monster_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_x = self.global_proj(global_feats)

        hand_x = torch.cat(
            [self.hand_id_embed(hand_ids.to(torch.long)), self.hand_feat_proj(hand_feats)],
            dim=-1,
        )
        hand_pad = ~hand_mask.to(torch.bool)
        hand_x = self.hand_encoder(hand_x, src_key_padding_mask=hand_pad)

        hand_w = hand_mask.to(hand_x.dtype).unsqueeze(-1)
        hand_sum = (hand_x * hand_w).sum(dim=1)
        hand_den = hand_w.sum(dim=1).clamp(min=1.0)
        hand_pool = hand_sum / hand_den

        monster_x = torch.cat(
            [
                self.monster_id_embed(monster_ids.to(torch.long)),
                self.monster_feat_proj(monster_feats),
            ],
            dim=-1,
        )
        monster_pad = ~monster_mask.to(torch.bool)
        monster_x = self.monster_encoder(monster_x, src_key_padding_mask=monster_pad)

        monster_w = monster_mask.to(monster_x.dtype).unsqueeze(-1)
        monster_sum = (monster_x * monster_w).sum(dim=1)
        monster_den = monster_w.sum(dim=1).clamp(min=1.0)
        monster_pool = monster_sum / monster_den

        ctx = torch.cat([hand_pool, monster_pool, global_x], dim=-1)

        policy_logits = self.policy_head(ctx)
        value = self.value_head(ctx)
        return policy_logits, value
