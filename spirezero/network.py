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
CARD_REWARD_OFFSET: Final[int] = DEFAULT_ACTION_SPACE_CONFIG.card_reward_offset
MAX_CARD_REWARD: Final[int] = DEFAULT_ACTION_SPACE_CONFIG.max_card_reward
CARD_REWARD_SKIP_INDEX: Final[int] = DEFAULT_ACTION_SPACE_CONFIG.card_reward_skip_index
CARD_REWARD_BOWL_INDEX: Final[int] = DEFAULT_ACTION_SPACE_CONFIG.card_reward_bowl_index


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


def _infer_max_ids() -> tuple[int, int, int, int]:
    repo_root = Path(__file__).resolve().parents[1]
    cards_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "Cards.h"
    monsters_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "MonsterIds.h"
    relics_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "Relics.h"
    rooms_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "Rooms.h"

    max_card_id = 2048
    max_monster_id = 512
    max_relic_id = 512
    max_room_id = 16

    try:
        if cards_h.exists():
            max_card_id = max(_count_enum_members(cards_h, "CardId"), 1)
        if monsters_h.exists():
            max_monster_id = max(_count_enum_members(monsters_h, "MonsterId"), 1)
        if relics_h.exists():
            max_relic_id = max(_count_enum_members(relics_h, "RelicId"), 1)
        if rooms_h.exists():
            max_room_id = max(_count_enum_members(rooms_h, "Room"), 1)
    except Exception:
        pass

    return max_card_id, max_monster_id, max_relic_id, max_room_id


MAX_CARD_ID, MAX_MONSTER_ID, MAX_RELIC_ID, MAX_ROOM_ID = _infer_max_ids()


def load_policy_value_net_state_dict(model: "PolicyValueNet", state_dict: dict, *, strict: bool = True):
    if "hand_feat_proj.weight" in state_dict:
        w = state_dict["hand_feat_proj.weight"]
        if isinstance(w, torch.Tensor) and w.ndim == 2 and w.shape[1] == 8 and model.hand_feat_proj.weight.shape[1] == 9:
            w2 = torch.zeros((w.shape[0], 9), dtype=w.dtype)
            w2[:, :8] = w
            state_dict = dict(state_dict)
            state_dict["hand_feat_proj.weight"] = w2
    return model.load_state_dict(state_dict, strict=strict)


def sanitize_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    moment_keys = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
    for group in optimizer.param_groups:
        for param in group.get("params", []):
            if not torch.is_tensor(param):
                continue
            state = optimizer.state.get(param)
            if not isinstance(state, dict):
                continue

            step = state.get("step")
            if torch.is_tensor(step):
                if step.numel() == 0:
                    state["step"] = torch.tensor(0, dtype=torch.int64, device=step.device)
                elif step.numel() != 1:
                    state["step"] = torch.tensor(int(step.flatten()[0].item()), dtype=torch.int64, device=step.device)
                elif step.ndim != 0:
                    state["step"] = step.reshape(())

            for key in moment_keys:
                value = state.get(key)
                if not torch.is_tensor(value):
                    continue
                if value.shape == param.shape:
                    continue

                new_value = torch.zeros_like(param, dtype=value.dtype, device=value.device)
                if value.ndim == param.ndim and value.ndim > 0:
                    prefix_ok = True
                    for d in range(value.ndim - 1):
                        if value.shape[d] != param.shape[d]:
                            prefix_ok = False
                            break
                    if prefix_ok:
                        last = min(value.shape[-1], param.shape[-1])
                        new_value[..., :last] = value[..., :last]
                state[key] = new_value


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
        self.hand_feat_proj = nn.Linear(9, id_embed_dim)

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
        self.hand_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.monster_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)

        deck_enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.deck_id_embed = self.hand_id_embed
        self.deck_feat_proj = nn.Linear(4, id_embed_dim)
        self.deck_encoder = nn.TransformerEncoder(deck_enc_layer, num_layers=max(1, num_layers), enable_nested_tensor=False)
        self.deck_pool_proj = nn.Sequential(nn.Linear(d_model, 128), nn.GELU())

        self.relic_id_embed = nn.Embedding(MAX_RELIC_ID, 64)
        self.relic_feat_proj = nn.Linear(2, 64)
        self.relic_mlp = nn.Sequential(nn.Linear(128, 64), nn.GELU())

        self.map_id_embed = nn.Embedding(MAX_ROOM_ID, 32)
        self.map_feat_proj = nn.Linear(3, 32)
        self.map_mlp = nn.Sequential(nn.Linear(64, 64), nn.GELU())

        self.global_proj = nn.Sequential(nn.Linear(16, global_proj_dim), nn.GELU())

        ctx_dim = d_model + d_model + global_proj_dim + 128 + 64 + 64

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

        self.reward_pick_head = nn.Sequential(
            nn.Linear(ctx_dim + id_embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )
        self.reward_skip_head = nn.Sequential(
            nn.Linear(ctx_dim + id_embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )
        self.reward_bowl_head = nn.Sequential(
            nn.Linear(ctx_dim + id_embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )

        for head in (self.reward_pick_head, self.reward_skip_head, self.reward_bowl_head):
            last = head[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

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
        deck_ids: torch.Tensor,
        deck_feats: torch.Tensor,
        deck_mask: torch.Tensor,
        relic_ids: torch.Tensor,
        relic_feats: torch.Tensor,
        relic_mask: torch.Tensor,
        map_ids: torch.Tensor,
        map_feats: torch.Tensor,
        map_mask: torch.Tensor,
        reward_card_ids: torch.Tensor | None = None,
        reward_card_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        global_x = self.global_proj(global_feats)

        hand_ids_safe = torch.where(
            hand_mask.to(torch.bool),
            hand_ids.to(torch.long),
            torch.zeros_like(hand_ids, dtype=torch.long),
        ).clamp(min=0, max=MAX_CARD_ID - 1)

        hand_x = torch.cat([self.hand_id_embed(hand_ids_safe), self.hand_feat_proj(hand_feats)], dim=-1)
        hand_pad = ~hand_mask.to(torch.bool)
        all_hand_pad = hand_pad.all(dim=1)
        if bool(all_hand_pad.any()):
            hand_pad = hand_pad.clone()
            hand_pad[all_hand_pad, 0] = False
            hand_x = hand_x.clone()
            hand_x[all_hand_pad, 0] = 0.0
        hand_x = self.hand_encoder(hand_x, src_key_padding_mask=hand_pad)

        hand_w = hand_mask.to(hand_x.dtype).unsqueeze(-1)
        hand_sum = (hand_x * hand_w).sum(dim=1)
        hand_den = hand_w.sum(dim=1).clamp(min=1.0)
        hand_pool = hand_sum / hand_den

        monster_ids_safe = torch.where(
            monster_mask.to(torch.bool),
            monster_ids.to(torch.long),
            torch.zeros_like(monster_ids, dtype=torch.long),
        ).clamp(min=0, max=MAX_MONSTER_ID - 1)

        monster_x = torch.cat([self.monster_id_embed(monster_ids_safe), self.monster_feat_proj(monster_feats)], dim=-1)
        monster_pad = ~monster_mask.to(torch.bool)
        all_monster_pad = monster_pad.all(dim=1)
        if bool(all_monster_pad.any()):
            monster_pad = monster_pad.clone()
            monster_pad[all_monster_pad, 0] = False
            monster_x = monster_x.clone()
            monster_x[all_monster_pad, 0] = 0.0
        monster_x = self.monster_encoder(monster_x, src_key_padding_mask=monster_pad)

        monster_w = monster_mask.to(monster_x.dtype).unsqueeze(-1)
        monster_sum = (monster_x * monster_w).sum(dim=1)
        monster_den = monster_w.sum(dim=1).clamp(min=1.0)
        monster_pool = monster_sum / monster_den

        deck_ids_safe = torch.where(
            deck_mask.to(torch.bool),
            deck_ids.to(torch.long),
            torch.zeros_like(deck_ids, dtype=torch.long),
        ).clamp(min=0, max=MAX_CARD_ID - 1)
        deck_x = torch.cat([self.deck_id_embed(deck_ids_safe), self.deck_feat_proj(deck_feats)], dim=-1)
        deck_pad = ~deck_mask.to(torch.bool)
        deck_x = self.deck_encoder(deck_x, src_key_padding_mask=deck_pad)
        deck_w = deck_mask.to(deck_x.dtype).unsqueeze(-1)
        deck_sum = (deck_x * deck_w).sum(dim=1)
        deck_den = deck_w.sum(dim=1).clamp(min=1.0)
        deck_pool = self.deck_pool_proj(deck_sum / deck_den)

        relic_ids_safe = torch.where(
            relic_mask.to(torch.bool),
            relic_ids.to(torch.long),
            torch.zeros_like(relic_ids, dtype=torch.long),
        ).clamp(min=0, max=MAX_RELIC_ID - 1)
        relic_x = torch.cat([self.relic_id_embed(relic_ids_safe), self.relic_feat_proj(relic_feats)], dim=-1)
        relic_x = self.relic_mlp(relic_x)
        relic_w = relic_mask.to(relic_x.dtype).unsqueeze(-1)
        relic_sum = (relic_x * relic_w).sum(dim=1)
        relic_den = relic_w.sum(dim=1).clamp(min=1.0)
        relic_pool = relic_sum / relic_den

        map_ids_safe = torch.where(
            map_mask.to(torch.bool),
            map_ids.to(torch.long),
            torch.zeros_like(map_ids, dtype=torch.long),
        ).clamp(min=0, max=MAX_ROOM_ID - 1)
        map_x = torch.cat([self.map_id_embed(map_ids_safe), self.map_feat_proj(map_feats)], dim=-1)
        map_x = self.map_mlp(map_x)
        map_w = map_mask.to(map_x.dtype).unsqueeze(-1)
        map_sum = (map_x * map_w).sum(dim=1)
        map_den = map_w.sum(dim=1).clamp(min=1.0)
        map_pool = map_sum / map_den

        ctx = torch.cat([hand_pool, monster_pool, global_x, deck_pool, relic_pool, map_pool], dim=-1)

        policy_logits = self.policy_head(ctx)

        if reward_card_ids is not None and reward_card_mask is not None:
            if reward_card_ids.dim() == 2 and reward_card_mask.dim() == 2 and reward_card_ids.shape[1] == MAX_CARD_REWARD:
                mask = reward_card_mask.to(torch.bool)
                ids_safe = torch.where(mask, reward_card_ids.to(torch.long), torch.zeros_like(reward_card_ids, dtype=torch.long))
                ids_safe = ids_safe.clamp(min=0, max=MAX_CARD_ID - 1)

                opt = self.hand_id_embed(ids_safe)
                w = mask.to(opt.dtype).unsqueeze(-1)
                denom = w.sum(dim=1).clamp(min=1.0)
                pooled = (opt * w).sum(dim=1) / denom

                ctx_e = ctx.unsqueeze(1).expand(-1, MAX_CARD_REWARD, -1)
                pick_in = torch.cat([ctx_e, opt], dim=-1)
                pick_logits = self.reward_pick_head(pick_in).squeeze(-1)
                pick_logits = pick_logits.masked_fill(~mask, -1e9)

                policy_logits = policy_logits.clone()
                policy_logits[:, CARD_REWARD_OFFSET : CARD_REWARD_OFFSET + MAX_CARD_REWARD] = pick_logits

                skip_in = torch.cat([ctx, pooled], dim=-1)
                policy_logits[:, CARD_REWARD_SKIP_INDEX] = self.reward_skip_head(skip_in).squeeze(-1)
                policy_logits[:, CARD_REWARD_BOWL_INDEX] = self.reward_bowl_head(skip_in).squeeze(-1)
        value = self.value_head(ctx)
        return policy_logits, value
