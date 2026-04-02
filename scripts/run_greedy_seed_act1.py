from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import sys

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import numpy as np
import torch

from spirezero.action_mask import get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.network import PolicyValueNet
from spirezero.network import load_policy_value_net_state_dict


def _load_model(checkpoint_path: Path) -> PolicyValueNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PolicyValueNet()
    if "model_state" in ckpt:
        load_policy_value_net_state_dict(model, ckpt["model_state"], strict=False)
    elif "model" in ckpt:
        load_policy_value_net_state_dict(model, ckpt["model"], strict=False)
    else:
        load_policy_value_net_state_dict(model, ckpt, strict=False)
    model.eval()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--char-class", type=str, default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    args = ap.parse_args()

    model = _load_model(Path(args.checkpoint))
    env = LightspeedSimEnv()

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)
    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)
    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)
    reward_card_ids = np.zeros((5,), dtype=np.int32)
    reward_card_mask = np.zeros((5,), dtype=np.bool_)

    def _t(arr: np.ndarray) -> torch.Tensor:
        a = arr
        if a.dtype == np.int32:
            a = a.astype(np.int64)
        return torch.from_numpy(a).unsqueeze(0)

    trace = deque(maxlen=30)
    steps = 0
    reason = "unknown"

    try:
        env.reset_tensor_v1(seed=int(args.seed), character_class=str(args.char_class), ascension=int(args.ascension))
        while steps < int(args.max_steps):
            obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
            screen = str(obs.get("screen_type", "NONE")).upper()
            floor = int(obs.get("floor") or 0)
            hp = int(obs.get("current_hp") or 0)

            screen_state = obs.get("screen_state") if isinstance(obs.get("screen_state"), dict) else {}
            card_select_task = str(screen_state.get("card_select_task", "")) if isinstance(screen_state, dict) else ""
            pick_count = screen_state.get("pick_count") if isinstance(screen_state, dict) else None
            can_pick_zero = screen_state.get("can_pick_zero") if isinstance(screen_state, dict) else None
            available_commands = obs.get("available_commands")

            trace.append({
                "step": int(steps),
                "screen": screen,
                "floor": floor,
                "hp": hp,
                "card_select_task": str(card_select_task).upper(),
                "pick_count": pick_count,
                "can_pick_zero": can_pick_zero,
                "cmds": available_commands,
            })

            if screen == "GAME_OVER" or hp <= 0:
                reason = "game_over"
                break
            if floor >= 17:
                reason = "boss_kill"
                break

            legal_mask = get_legal_action_mask(obs)
            legal_indices = np.flatnonzero(legal_mask)
            if legal_indices.size == 0:
                reason = "no_legal"
                break

            trace[-1]["n_legal"] = int(legal_indices.size)
            trace[-1]["legal_head"] = [int(x) for x in legal_indices[:20]]

            if env._sim is not None:
                env._sim.write_state_v2_into(
                    deck_ids, deck_feats, deck_mask,
                    relic_ids, relic_feats, relic_mask,
                    map_ids, map_feats, map_mask,
                )
                try:
                    env._sim.write_card_reward_into(reward_card_ids, reward_card_mask)
                except Exception:
                    reward_card_ids.fill(0)
                    reward_card_mask.fill(False)

            policy_inputs = {
                "global_feats": _t(env._tensor_global_feats),
                "hand_ids": _t(env._tensor_hand_ids),
                "hand_feats": _t(env._tensor_hand_feats),
                "hand_mask": _t(env._tensor_hand_mask),
                "monster_ids": _t(env._tensor_monster_ids),
                "monster_feats": _t(env._tensor_monster_feats),
                "monster_mask": _t(env._tensor_monster_mask),
                "deck_ids": _t(deck_ids),
                "deck_feats": _t(deck_feats),
                "deck_mask": _t(deck_mask),
                "relic_ids": _t(relic_ids),
                "relic_feats": _t(relic_feats),
                "relic_mask": _t(relic_mask),
                "map_ids": _t(map_ids),
                "map_feats": _t(map_feats),
                "map_mask": _t(map_mask),
                "reward_card_ids": _t(reward_card_ids),
                "reward_card_mask": _t(reward_card_mask),
            }
            with torch.no_grad():
                policy_logits, _ = model(**policy_inputs)

            logits = policy_logits.squeeze(0)
            logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
            mask_t = torch.from_numpy(legal_mask)
            masked = logits.masked_fill(~mask_t, float("-inf"))
            action = int(torch.argmax(masked).item())

            trace[-1]["action"] = int(action)

            try:
                env.step_tensor_v1(int(action))
            except Exception as e:
                trace[-1]["step_exc"] = repr(e)
                trace[-1]["screen_state"] = obs.get("screen_state")
                try:
                    env.step_tensor_v1(int(legal_indices[0]))
                    trace[-1]["fallback_action"] = int(legal_indices[0])
                except Exception as e2:
                    trace[-1]["fallback_exc"] = repr(e2)
                    trace[-1]["fallback_screen_state"] = obs.get("screen_state")
                    reason = "step_exception"
                    break

            steps += 1

        if steps >= int(args.max_steps):
            reason = "max_steps"

    except Exception as e:
        reason = "episode_exception"
        trace.append({"episode_exc": repr(e)})

    final_obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
    out = {
        "seed": int(args.seed),
        "steps": int(steps),
        "reason": reason,
        "final_floor": int(final_obs.get("floor") or 0),
        "final_screen": str(final_obs.get("screen_type", "NONE")).upper(),
        "trace": list(trace),
    }
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
