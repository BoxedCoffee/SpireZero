from __future__ import annotations

import argparse
import json
import sys
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.checkpoint import load_checkpoint_compat
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.mcts import NeuralMCTS
from spirezero.network import PolicyValueNet
from spirezero.self_play import _pi_from_visits, _sample_action


def _load_model(path: str, *, device: torch.device) -> PolicyValueNet:
    model = PolicyValueNet().to(device)
    load_checkpoint_compat(path, model=model, strict=False)
    model.eval()
    return model


def _t(arr: np.ndarray, *, device: torch.device) -> torch.Tensor:
    a = arr
    if a.dtype == np.int32:
        a = a.astype(np.int64)
    return torch.from_numpy(a).unsqueeze(0).to(device)


def _policy_action(
    *,
    model: PolicyValueNet,
    device: torch.device,
    obs: dict,
    env: LightspeedSimEnv,
    deck_ids: np.ndarray,
    deck_feats: np.ndarray,
    deck_mask: np.ndarray,
    relic_ids: np.ndarray,
    relic_feats: np.ndarray,
    relic_mask: np.ndarray,
    map_ids: np.ndarray,
    map_feats: np.ndarray,
    map_mask: np.ndarray,
    reward_card_ids: np.ndarray,
    reward_card_mask: np.ndarray,
    temperature: float,
) -> int:
    legal_mask = get_legal_action_mask(obs)
    legal_indices = np.flatnonzero(legal_mask)
    if legal_indices.size == 0:
        return 0

    env._sim.write_state_v2_into(
        deck_ids,
        deck_feats,
        deck_mask,
        relic_ids,
        relic_feats,
        relic_mask,
        map_ids,
        map_feats,
        map_mask,
    )
    if callable(getattr(env._sim, "write_card_reward_into", None)):
        try:
            env._sim.write_card_reward_into(reward_card_ids, reward_card_mask)
        except Exception:
            reward_card_ids.fill(0)
            reward_card_mask.fill(False)
    else:
        reward_card_ids.fill(0)
        reward_card_mask.fill(False)

    deck_ids_safe = np.where(deck_mask, deck_ids, 0).astype(np.int64)
    relic_ids_safe = np.where(relic_mask, relic_ids, 0).astype(np.int64)
    map_ids_safe = np.where(map_mask, map_ids, 0).astype(np.int64)

    hand_feats = env._tensor_hand_feats
    if hand_feats.shape[-1] == 8:
        pad = np.zeros((hand_feats.shape[0], 1), dtype=hand_feats.dtype)
        hand_feats = np.concatenate([hand_feats, pad], axis=-1)

    with torch.no_grad():
        policy_logits, _ = model(
            global_feats=_t(env._tensor_global_feats, device=device),
            hand_ids=_t(env._tensor_hand_ids, device=device),
            hand_feats=_t(hand_feats, device=device),
            hand_mask=_t(env._tensor_hand_mask, device=device),
            monster_ids=_t(env._tensor_monster_ids, device=device),
            monster_feats=_t(env._tensor_monster_feats, device=device),
            monster_mask=_t(env._tensor_monster_mask, device=device),
            deck_ids=_t(deck_ids_safe, device=device),
            deck_feats=_t(deck_feats, device=device),
            deck_mask=_t(deck_mask, device=device),
            relic_ids=_t(relic_ids_safe, device=device),
            relic_feats=_t(relic_feats, device=device),
            relic_mask=_t(relic_mask, device=device),
            map_ids=_t(map_ids_safe, device=device),
            map_feats=_t(map_feats, device=device),
            map_mask=_t(map_mask, device=device),
            reward_card_ids=_t(reward_card_ids, device=device),
            reward_card_mask=_t(reward_card_mask, device=device),
        )

    logits = policy_logits.squeeze(0)
    logits = torch.nan_to_num(logits, nan=0.0, posinf=10.0, neginf=-10.0)
    mask_t = torch.from_numpy(legal_mask).to(device)
    logits = logits.masked_fill(~mask_t, float("-inf"))

    if temperature <= 0.0:
        action = int(torch.argmax(logits).item())
        if not bool(mask_t[action].item()):
            action = int(legal_indices[0])
        return action

    probs = torch.softmax(logits / float(temperature), dim=-1)
    if torch.isfinite(probs).all() and float(probs.sum().item()) > 0.0:
        return int(torch.multinomial(probs, 1).item())
    return int(legal_indices[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy-checkpoint", type=str, required=True)
    ap.add_argument("--combat-checkpoint", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--char-class", type=str, default="ironclad")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=1200)

    ap.add_argument("--num-simulations", type=int, default=100)
    ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-epsilon", type=float, default=0.0)
    ap.add_argument("--visit-temperature", type=float, default=0.0)
    ap.add_argument("--sample-actions", action="store_true")

    ap.add_argument("--strategy-temperature", type=float, default=0.0)
    ap.add_argument("--combat-temperature", type=float, default=0.0)
    ap.add_argument("--seed-base", type=int, default=7000042)

    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    strategy_model = _load_model(args.strategy_checkpoint, device=device)
    combat_model = _load_model(args.combat_checkpoint, device=device)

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

    floors: list[int] = []
    wins = 0
    act1_clears = 0
    hp_end: list[int] = []
    hp_lost: list[int] = []

    hp_at_floor: dict[int, list[int]] = defaultdict(list)

    for i in range(int(args.episodes)):
        seed = int(args.seed_base) + int(i)
        rng = random.Random(int(seed))

        env.reset_tensor_v1(seed=seed, character_class=str(args.char_class), ascension=int(args.ascension))

        try:
            first_obs = env._to_obs_v1(env._sim.get_state_dict())
        except Exception:
            first_obs = {}

        start_hp_i = int(first_obs.get("current_hp") or 0)
        prev_floor = int(first_obs.get("floor") or 0)
        if 1 <= prev_floor <= 17:
            hp_at_floor[int(prev_floor)].append(int(start_hp_i))

        steps = 0
        while steps < int(args.max_steps):
            obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
            screen = str(obs.get("screen_type", "NONE")).upper()
            cur_hp = int(obs.get("current_hp") or 0)
            floor = int(obs.get("floor") or 0)

            if screen == "GAME_OVER" or cur_hp <= 0:
                break
            if floor >= 17:
                act1_clears += 1
                break
            if screen in {"VICTORY", "COMPLETE"}:
                wins += 1
                break

            in_combat = isinstance(obs.get("combat_state"), dict) and screen == "NONE"

            action: int | None = None
            legal_mask = get_legal_action_mask(obs)
            legal = np.flatnonzero(legal_mask)
            if legal.size == 0:
                break

            supports_clone = callable(getattr(env._sim, "clone", None))
            root_bytes: bytes | None = None
            if in_combat and not supports_clone:
                try:
                    root_bytes = env._sim.save_state_to_bytes()
                except Exception:
                    root_bytes = None

            if in_combat and (supports_clone or root_bytes is not None):
                mcts_rng = random.Random(int(seed + steps))
                mcts = NeuralMCTS(
                    sim=env._sim,
                    model=combat_model,
                    c_puct=float(args.c_puct),
                    dirichlet_alpha=float(args.dirichlet_alpha),
                    dirichlet_epsilon=float(args.dirichlet_epsilon),
                    rng=mcts_rng,
                )
                root = mcts.run(root_state_bytes=root_bytes, num_simulations=int(args.num_simulations))
                if root.children:
                    pi = _pi_from_visits(root, temperature=float(args.visit_temperature))
                else:
                    pi = np.zeros((DEFAULT_ACTION_SPACE_CONFIG.size,), dtype=np.float32)
                pi = pi * legal_mask.astype(np.float32)
                s = float(pi.sum())
                if s <= 0.0:
                    pi = np.zeros((DEFAULT_ACTION_SPACE_CONFIG.size,), dtype=np.float32)
                    pi[legal] = 1.0 / float(legal.size)
                else:
                    pi = pi / s

                if bool(args.sample_actions):
                    action = _sample_action(pi, rng=mcts_rng)
                else:
                    action = int(pi.argmax())

                if root_bytes is not None:
                    env._sim.load_state_from_bytes(root_bytes)
            else:
                model = combat_model if in_combat else strategy_model
                temp = float(args.combat_temperature) if in_combat else float(args.strategy_temperature)
                action = _policy_action(
                    model=model,
                    device=device,
                    obs=obs,
                    env=env,
                    deck_ids=deck_ids,
                    deck_feats=deck_feats,
                    deck_mask=deck_mask,
                    relic_ids=relic_ids,
                    relic_feats=relic_feats,
                    relic_mask=relic_mask,
                    map_ids=map_ids,
                    map_feats=map_feats,
                    map_mask=map_mask,
                    reward_card_ids=reward_card_ids,
                    reward_card_mask=reward_card_mask,
                    temperature=float(temp),
                )

            if action is None:
                break

            try:
                env.step_tensor_v1(int(action))
            except Exception:
                candidates = legal
                if in_combat:
                    candidates = candidates[candidates <= int(DEFAULT_ACTION_SPACE_CONFIG.end_turn_index)]
                if candidates.size == 0:
                    break
                try:
                    env.step_tensor_v1(int(candidates[0]))
                except Exception:
                    break

            next_obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
            next_floor = int(next_obs.get("floor") or 0)
            next_hp = int(next_obs.get("current_hp") or 0)
            if next_floor != prev_floor and 1 <= next_floor <= 17:
                hp_at_floor[int(next_floor)].append(int(next_hp))
            prev_floor = next_floor

            steps += 1

        final_obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
        final_floor = int(final_obs.get("floor") or 0)
        final_hp = int(final_obs.get("current_hp") or 0)
        final_screen = str(final_obs.get("screen_type", "NONE")).upper()
        if final_floor >= 17:
            act1_clears += 1
        if final_screen in {"VICTORY", "COMPLETE"}:
            wins += 1

        floors.append(final_floor)
        hp_end.append(final_hp)
        hp_lost.append(max(0, int(start_hp_i) - int(final_hp)))

    floors_arr = np.asarray(floors, dtype=np.int32)
    uniq, cnt = np.unique(floors_arr, return_counts=True)

    out = {
        "strategy_checkpoint": str(args.strategy_checkpoint),
        "combat_checkpoint": str(args.combat_checkpoint),
        "episodes": int(args.episodes),
        "device": str(device),
        "num_simulations": int(args.num_simulations),
        "c_puct": float(args.c_puct),
        "dirichlet_epsilon": float(args.dirichlet_epsilon),
        "visit_temperature": float(args.visit_temperature),
        "sample_actions": bool(args.sample_actions),
        "floor_mean": float(np.mean(floors_arr)) if floors_arr.size else 0.0,
        "floor_max": int(np.max(floors_arr)) if floors_arr.size else 0,
        "act1_rate": float(act1_clears) / float(max(1, int(args.episodes))),
        "win_rate": float(wins) / float(max(1, int(args.episodes))),
        "hp_end_mean": float(np.mean(np.asarray(hp_end, dtype=np.float32))) if hp_end else 0.0,
        "hp_lost_mean": float(np.mean(np.asarray(hp_lost, dtype=np.float32))) if hp_lost else 0.0,
        "floor_hist": {str(int(k)): int(v) for k, v in zip(uniq, cnt, strict=False)},
        "hp_at_floor_mean": {str(int(f)): float(np.mean(np.asarray(v, dtype=np.float32))) if v else 0.0 for f, v in sorted(hp_at_floor.items())},
        "hp_at_floor_n": {str(int(f)): int(len(v)) for f, v in sorted(hp_at_floor.items())},
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
