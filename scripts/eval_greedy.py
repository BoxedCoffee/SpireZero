from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

repo_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import torch

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.network import PolicyValueNet


def _load_model(*, checkpoint_path: str, device: torch.device) -> tuple[PolicyValueNet, int | None, int | None]:
    model = PolicyValueNet().to(device)

    version: int | None = None
    step: int | None = None

    p = pathlib.Path(checkpoint_path)
    if p.exists():
        ckpt = torch.load(p, map_location=device)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("model_state"), dict):
            model.load_state_dict(ckpt["model_state"], strict=False)
            if "episode" in ckpt:
                step = int(ckpt["episode"])
        elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
            model.load_state_dict(ckpt["model"], strict=False)
            if "version" in ckpt:
                version = int(ckpt["version"])
            if "step" in ckpt:
                step = int(ckpt["step"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=False)

    model.eval()
    return model, version, step


def _greedy_action(
    *,
    model: PolicyValueNet,
    device: torch.device,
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
    legal_mask: np.ndarray,
    reward_card_ids: np.ndarray,
    reward_card_mask: np.ndarray,
) -> int:
    if env._sim is None:
        raise RuntimeError("env._sim is None")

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

    try:
        env._sim.write_card_reward_into(reward_card_ids, reward_card_mask)
    except Exception:
        reward_card_ids.fill(0)
        reward_card_mask.fill(False)

    with torch.no_grad():
        logits_t, _ = model(
            global_feats=torch.from_numpy(env._tensor_global_feats).unsqueeze(0).to(device),
            hand_ids=torch.from_numpy(env._tensor_hand_ids).unsqueeze(0).to(device),
            hand_feats=torch.from_numpy(env._tensor_hand_feats).unsqueeze(0).to(device),
            hand_mask=torch.from_numpy(env._tensor_hand_mask).unsqueeze(0).to(device),
            monster_ids=torch.from_numpy(env._tensor_monster_ids).unsqueeze(0).to(device),
            monster_feats=torch.from_numpy(env._tensor_monster_feats).unsqueeze(0).to(device),
            monster_mask=torch.from_numpy(env._tensor_monster_mask).unsqueeze(0).to(device),
            deck_ids=torch.from_numpy(deck_ids).unsqueeze(0).to(device),
            deck_feats=torch.from_numpy(deck_feats).unsqueeze(0).to(device),
            deck_mask=torch.from_numpy(deck_mask).unsqueeze(0).to(device),
            relic_ids=torch.from_numpy(relic_ids).unsqueeze(0).to(device),
            relic_feats=torch.from_numpy(relic_feats).unsqueeze(0).to(device),
            relic_mask=torch.from_numpy(relic_mask).unsqueeze(0).to(device),
            map_ids=torch.from_numpy(map_ids).unsqueeze(0).to(device),
            map_feats=torch.from_numpy(map_feats).unsqueeze(0).to(device),
            map_mask=torch.from_numpy(map_mask).unsqueeze(0).to(device),
            reward_card_ids=torch.from_numpy(reward_card_ids.astype(np.int64)).unsqueeze(0).to(device),
            reward_card_mask=torch.from_numpy(reward_card_mask).unsqueeze(0).to(device),
        )

    mask_t = torch.from_numpy(legal_mask).to(device)
    logits = logits_t[0].masked_fill(~mask_t, -1e9)
    return int(torch.argmax(logits).item())


def run_episode(
    *,
    model: PolicyValueNet,
    device: torch.device,
    seed: int,
    character_class: str,
    ascension: int,
    max_steps: int,
    verbose: bool,
    trace_fh: object | None,
    episode_index: int,
) -> dict[str, object]:
    env = LightspeedSimEnv()
    env.reset_tensor_v1(seed=int(seed), character_class=str(character_class), ascension=int(ascension))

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

    t0 = time.perf_counter()

    steps = 0
    obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
    last_screen = str(obs.get("screen_type", ""))

    def dump_trace(*, action_index: int, decoded: dict[str, object], legal_count: int) -> None:
        if trace_fh is None:
            return
        entry: dict[str, object] = {
            "t": time.time(),
            "episode": int(episode_index),
            "step": int(steps),
            "floor": int(obs.get("floor") or 0),
            "hp": int(obs.get("current_hp") or 0),
            "max_hp": int(obs.get("max_hp") or 0),
            "gold": int(obs.get("gold") or 0),
            "screen": str(obs.get("screen_type", "")),
            "room_type": str(obs.get("room_type", "")),
            "legal_count": int(legal_count),
            "action_index": int(action_index),
            "reward_card_ids": [int(x) for x in reward_card_ids.tolist()],
            "reward_card_mask": [bool(x) for x in reward_card_mask.tolist()],
        }
        entry.update(decoded)

        screen_state = obs.get("screen_state")
        if isinstance(screen_state, dict):
            if entry["screen"] in {"MAP", "EVENT", "REST", "SHOP_ROOM", "CARD_REWARD", "BOSS_REWARD", "COMBAT_REWARD", "GRID"}:
                entry["screen_state"] = screen_state

        combat_state = obs.get("combat_state")
        if isinstance(combat_state, dict):
            player = combat_state.get("player")
            hand = combat_state.get("hand")
            monsters = combat_state.get("monsters")
            if isinstance(player, dict):
                entry["combat_player"] = {
                    "hp": int(player.get("current_hp") or 0),
                    "max_hp": int(player.get("max_hp") or 0),
                    "block": int(player.get("block") or 0),
                    "energy": int(player.get("energy") or 0),
                }
            if isinstance(hand, list):
                entry["combat_hand"] = [str(c.get("id")) for c in hand if isinstance(c, dict)]
            if isinstance(monsters, list):
                entry["combat_monsters"] = [
                    {
                        "id": str(m.get("id")),
                        "hp": int(m.get("current_hp") or 0),
                        "intent": str(m.get("intent") or ""),
                    }
                    for m in monsters
                    if isinstance(m, dict)
                ]

        trace_fh.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))

    def decode_action(action_index: int) -> dict[str, object]:
        cfg = DEFAULT_ACTION_SPACE_CONFIG
        play_size = cfg.max_hand * cfg.num_targets
        potion_size = cfg.max_potions * cfg.num_targets
        ss = obs.get("screen_state") if isinstance(obs.get("screen_state"), dict) else {}
        cs = obs.get("combat_state") if isinstance(obs.get("combat_state"), dict) else {}

        if cfg.play_card_offset <= action_index < cfg.play_card_offset + play_size:
            rel = action_index - cfg.play_card_offset
            hand_idx = int(rel // cfg.num_targets)
            target_idx = int(rel % cfg.num_targets)
            hand = cs.get("hand") if isinstance(cs.get("hand"), list) else []
            card_id = None
            if 0 <= hand_idx < len(hand) and isinstance(hand[hand_idx], dict):
                card_id = str(hand[hand_idx].get("id"))
            target = None
            if target_idx > 0:
                monsters = cs.get("monsters") if isinstance(cs.get("monsters"), list) else []
                midx = target_idx - 1
                if 0 <= midx < len(monsters) and isinstance(monsters[midx], dict):
                    target = str(monsters[midx].get("id"))
            return {"action": "PLAY", "card": card_id, "hand_idx": hand_idx, "target": target, "target_idx": target_idx}

        if cfg.use_potion_offset <= action_index < cfg.use_potion_offset + potion_size:
            rel = action_index - cfg.use_potion_offset
            potion_idx = int(rel // cfg.num_targets)
            target_idx = int(rel % cfg.num_targets)
            target = None
            if target_idx > 0:
                monsters = cs.get("monsters") if isinstance(cs.get("monsters"), list) else []
                midx = target_idx - 1
                if 0 <= midx < len(monsters) and isinstance(monsters[midx], dict):
                    target = str(monsters[midx].get("id"))
            return {"action": "POTION", "potion_idx": potion_idx, "target": target, "target_idx": target_idx}

        if action_index == cfg.end_turn_index:
            return {"action": "END"}

        if cfg.map_offset <= action_index < cfg.map_offset + cfg.max_map_nodes:
            idx = int(action_index - cfg.map_offset)
            nodes = ss.get("next_nodes") if isinstance(ss.get("next_nodes"), list) else []
            node = nodes[idx] if 0 <= idx < len(nodes) and isinstance(nodes[idx], dict) else None
            return {"action": "MAP", "choice": idx, "node": node}

        if cfg.event_offset <= action_index < cfg.event_offset + cfg.max_event_options:
            idx = int(action_index - cfg.event_offset)
            opts = ss.get("options") if isinstance(ss.get("options"), list) else []
            opt = opts[idx] if 0 <= idx < len(opts) and isinstance(opts[idx], dict) else None
            return {"action": "EVENT", "choice": idx, "option": opt}

        if cfg.card_reward_offset <= action_index < cfg.card_reward_offset + cfg.max_card_reward:
            idx = int(action_index - cfg.card_reward_offset)
            cards = ss.get("cards") if isinstance(ss.get("cards"), list) else []
            picked = cards[idx] if 0 <= idx < len(cards) and isinstance(cards[idx], dict) else None
            options = [str(c.get("id")) for c in cards if isinstance(c, dict)]
            return {"action": "CARD_REWARD", "choice": idx, "picked": picked, "options": options}

        if action_index == cfg.card_reward_skip_index:
            cards = ss.get("cards") if isinstance(ss.get("cards"), list) else []
            options = [str(c.get("id")) for c in cards if isinstance(c, dict)]
            return {"action": "CARD_REWARD", "choice": "SKIP", "options": options}

        if action_index == cfg.card_reward_bowl_index:
            cards = ss.get("cards") if isinstance(ss.get("cards"), list) else []
            options = [str(c.get("id")) for c in cards if isinstance(c, dict)]
            return {"action": "CARD_REWARD", "choice": "BOWL", "options": options}

        if cfg.boss_relic_offset <= action_index < cfg.boss_relic_offset + cfg.max_boss_relics:
            idx = int(action_index - cfg.boss_relic_offset)
            relics = ss.get("relics") if isinstance(ss.get("relics"), list) else []
            picked = relics[idx] if 0 <= idx < len(relics) and isinstance(relics[idx], dict) else None
            options = [str(r.get("id")) for r in relics if isinstance(r, dict)]
            return {"action": "BOSS_RELIC", "choice": idx, "picked": picked, "options": options}

        if action_index == cfg.boss_relic_skip_index:
            relics = ss.get("relics") if isinstance(ss.get("relics"), list) else []
            options = [str(r.get("id")) for r in relics if isinstance(r, dict)]
            return {"action": "BOSS_RELIC", "choice": "SKIP", "options": options}

        if cfg.shop_buy_card_offset <= action_index < cfg.shop_buy_card_offset + cfg.max_shop_cards:
            idx = int(action_index - cfg.shop_buy_card_offset)
            cards = ss.get("cards") if isinstance(ss.get("cards"), list) else []
            picked = cards[idx] if 0 <= idx < len(cards) and isinstance(cards[idx], dict) else None
            return {"action": "SHOP_CARD", "choice": idx, "picked": picked}

        if cfg.shop_buy_relic_offset <= action_index < cfg.shop_buy_relic_offset + cfg.max_shop_relics:
            idx = int(action_index - cfg.shop_buy_relic_offset)
            relics = ss.get("relics") if isinstance(ss.get("relics"), list) else []
            picked = relics[idx] if 0 <= idx < len(relics) and isinstance(relics[idx], dict) else None
            return {"action": "SHOP_RELIC", "choice": idx, "picked": picked}

        if cfg.shop_buy_potion_offset <= action_index < cfg.shop_buy_potion_offset + cfg.max_shop_potions:
            idx = int(action_index - cfg.shop_buy_potion_offset)
            potions = ss.get("potions") if isinstance(ss.get("potions"), list) else []
            picked = potions[idx] if 0 <= idx < len(potions) and isinstance(potions[idx], dict) else None
            return {"action": "SHOP_POTION", "choice": idx, "picked": picked}

        if action_index == cfg.shop_purge_index:
            return {"action": "SHOP_PURGE"}

        if cfg.campfire_offset <= action_index < cfg.campfire_offset + 6:
            idx = int(action_index - cfg.campfire_offset)
            opts = ss.get("rest_options") if isinstance(ss.get("rest_options"), list) else []
            opt = str(opts[idx]) if 0 <= idx < len(opts) else None
            return {"action": "CAMPFIRE", "choice": idx, "option": opt}

        if cfg.combat_reward_offset <= action_index < cfg.combat_reward_offset + cfg.max_combat_rewards:
            idx = int(action_index - cfg.combat_reward_offset)
            rewards = ss.get("rewards") if isinstance(ss.get("rewards"), list) else []
            picked = rewards[idx] if 0 <= idx < len(rewards) and isinstance(rewards[idx], dict) else None
            return {"action": "COMBAT_REWARD", "choice": idx, "picked": picked}

        if action_index == cfg.combat_reward_proceed_index:
            return {"action": "COMBAT_REWARD", "choice": "PROCEED"}

        if cfg.grid_select_offset <= action_index < cfg.grid_select_offset + cfg.max_grid_cards:
            idx = int(action_index - cfg.grid_select_offset)
            cards = ss.get("cards") if isinstance(ss.get("cards"), list) else []
            picked = cards[idx] if 0 <= idx < len(cards) and isinstance(cards[idx], dict) else None
            return {"action": "GRID", "choice": idx, "picked": picked}

        if action_index == cfg.grid_confirm_index:
            return {"action": "GRID", "choice": "CONFIRM"}

        if cfg.generic_choose_offset <= action_index < cfg.generic_choose_offset + cfg.max_generic_choices:
            return {"action": "CHOOSE", "choice": int(action_index - cfg.generic_choose_offset)}

        if action_index == cfg.generic_proceed_index:
            return {"action": "PROCEED"}

        if action_index == cfg.generic_cancel_index:
            return {"action": "CANCEL"}

        return {"action": "UNKNOWN"}

    while steps < int(max_steps):
        if env.is_terminal(obs):
            break

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        screen = str(obs.get("screen_type", ""))
        if verbose and screen != last_screen:
            print("screen:", screen)
            last_screen = screen

        action = _greedy_action(
            model=model,
            device=device,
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
            legal_mask=legal_mask,
            reward_card_ids=reward_card_ids,
            reward_card_mask=reward_card_mask,
        )

        dump_trace(action_index=action, decoded=decode_action(action), legal_count=int(legal_mask.sum()))

        ok = False
        for cand in [int(action), *[int(x) for x in legal.tolist()]]:
            try:
                env.step_tensor_v1(cand)
                ok = True
                break
            except Exception:
                continue
        if not ok:
            break
        obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
        steps += 1

    elapsed = time.perf_counter() - t0
    floor = int(obs.get("floor") or 0)
    hp = int(obs.get("current_hp") or 0)
    st = str(obs.get("screen_type", ""))

    return {
        "steps": int(steps),
        "elapsed_s": float(elapsed),
        "sps": float(steps / max(elapsed, 1e-9)),
        "floor": int(floor),
        "hp": int(hp),
        "screen_type": st,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--load", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--class", dest="character_class", type=str, default="ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--episode-trace", type=str, default=None)
    args = parser.parse_args()

    if args.load:
        args.checkpoint = args.load

    if str(args.device).lower() == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))

    model, version, step = _load_model(checkpoint_path=str(args.checkpoint), device=device)
    print("loaded:", str(args.checkpoint), "device:", str(device), "version:", version, "step:", step)

    trace_fh = None
    if args.episode_trace:
        p = pathlib.Path(args.episode_trace)
        p.parent.mkdir(parents=True, exist_ok=True)
        trace_fh = p.open("ab")

    try:
        for ep in range(int(args.episodes)):
            summary = run_episode(
                model=model,
                device=device,
                seed=int(args.seed) + ep,
                character_class=str(args.character_class),
                ascension=int(args.ascension),
                max_steps=int(args.max_steps),
                verbose=bool(args.verbose),
                trace_fh=trace_fh,
                episode_index=ep,
            )
            print(
                "episode",
                ep,
                "steps=",
                summary["steps"],
                "sps=",
                f"{summary['sps']:.1f}",
                "floor=",
                summary["floor"],
                "hp=",
                summary["hp"],
                "end=",
                summary["screen_type"],
            )
    finally:
        if trace_fh is not None:
            trace_fh.close()


if __name__ == "__main__":
    main()
