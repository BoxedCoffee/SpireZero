from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.action_mask import get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.network import PolicyValueNet
from spirezero.network import load_policy_value_net_state_dict


def _load_seeds(path: Path) -> list[int]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("seeds json must be a list")
        return [int(x) for x in data]
    out: list[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            out.append(int(s))
    return out


def _load_model(checkpoint_path: Path) -> PolicyValueNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PolicyValueNet()
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        load_policy_value_net_state_dict(model, ckpt["model_state"], strict=False)
    elif isinstance(ckpt, dict) and "model" in ckpt:
        load_policy_value_net_state_dict(model, ckpt["model"], strict=False)
    else:
        load_policy_value_net_state_dict(model, ckpt, strict=False)
    model.eval()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--seeds", type=str, default="seeds/quick_200.json")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--break-on-stagnant", type=int, default=400)
    ap.add_argument("--char-class", type=str, default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    args = ap.parse_args()

    seeds = _load_seeds(Path(args.seeds))[: int(args.episodes)]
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

    counts: Counter[str] = Counter()
    stuck: list[dict[str, object]] = []

    for seed in seeds:
        env.reset_tensor_v1(seed=int(seed), character_class=str(args.char_class), ascension=int(args.ascension))

        steps = 0
        last_state_sig: tuple[str, int, int] | None = None
        stagnant = 0
        reason = "unknown"

        while steps < int(args.max_steps):
            obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
            screen = str(obs.get("screen_type", "NONE")).upper()
            floor = int(obs.get("floor") or 0)
            hp = int(obs.get("current_hp") or 0)

            sig = (screen, floor, hp)
            if sig == last_state_sig:
                stagnant += 1
            else:
                stagnant = 0
                last_state_sig = sig

            if int(args.break_on_stagnant) > 0 and stagnant >= int(args.break_on_stagnant):
                reason = "stagnant"
                break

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

            try:
                env.step_tensor_v1(action)
            except Exception:
                try:
                    env.step_tensor_v1(int(legal_indices[0]))
                except Exception:
                    reason = "step_exception"
                    break

            steps += 1

        if reason == "unknown" and steps >= int(args.max_steps):
            reason = "max_steps"

        final_obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
        counts[reason] += 1

        if reason in {"stagnant", "max_steps", "step_exception"}:
            stuck.append({
                "seed": int(seed),
                "reason": reason,
                "steps": int(steps),
                "final_screen": str(final_obs.get("screen_type", "NONE")).upper(),
                "final_floor": int(final_obs.get("floor") or 0),
                "final_hp": int(final_obs.get("current_hp") or 0),
                "cmds": final_obs.get("available_commands"),
                "screen_state": final_obs.get("screen_state"),
            })

        print(json.dumps({"seed": int(seed), "reason": reason, "steps": int(steps)}), flush=True)

    print(json.dumps({"counts": dict(counts), "stuck": stuck}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
