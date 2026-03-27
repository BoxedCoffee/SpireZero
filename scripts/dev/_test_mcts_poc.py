from __future__ import annotations

import math
import pathlib
import random
import sys
from dataclasses import dataclass, field

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG
from spirezero.action_mask import get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv


def _step_until_combat(sim: lightspeed_core.Simulator, max_steps: int = 400) -> None:
    for _ in range(max_steps):
        obs = sim.get_state_dict()
        if isinstance(obs.get("combat_state"), dict):
            return
        mask = get_legal_action_mask(obs)
        legal = mask.nonzero()[0]
        if legal.size == 0:
            raise RuntimeError(f"no legal actions in screen_type={obs.get('screen_type')}")
        sim.step(int(legal[0]))
    raise RuntimeError("failed to reach combat")


def _hp_summary(obs: dict) -> tuple[int, int]:
    cs = obs.get("combat_state")
    if not isinstance(cs, dict):
        return 0, 0

    player = cs.get("player") if isinstance(cs.get("player"), dict) else {}
    player_hp = int(player.get("current_hp") or 0)

    monsters = cs.get("monsters") if isinstance(cs.get("monsters"), list) else []
    enemy_hp = 0
    for m in monsters:
        if not isinstance(m, dict):
            continue
        if m.get("is_dead") is True or m.get("is_gone") is True or m.get("half_dead") is True:
            continue
        enemy_hp += int(m.get("current_hp") or 0)

    return player_hp, enemy_hp


def _is_terminal(obs: dict) -> bool:
    if not isinstance(obs.get("combat_state"), dict):
        return True
    return str(obs.get("screen_type") or "").upper() != "NONE"


def _turn(obs: dict) -> int:
    cs = obs.get("combat_state")
    if not isinstance(cs, dict):
        return 0
    return int(cs.get("turn") or 0)


def _rollout(sim: lightspeed_core.Simulator, max_turn: int = 3) -> float:
    obs = sim.get_state_dict()
    start_player, start_enemy = _hp_summary(obs)

    while True:
        obs = sim.get_state_dict()
        if _is_terminal(obs):
            break
        if _turn(obs) >= max_turn:
            break

        mask = get_legal_action_mask(obs)
        legal = mask.nonzero()[0]
        if legal.size == 0:
            break
        sim.step(int(random.choice(legal)))

    obs = sim.get_state_dict()
    end_player, end_enemy = _hp_summary(obs)

    enemy_delta = start_enemy - end_enemy
    player_loss = start_player - end_player
    return float(enemy_delta - 2 * player_loss)


@dataclass
class Node:
    state_bytes: bytes
    parent: "Node | None" = None
    action_from_parent: int | None = None
    children: dict[int, "Node"] = field(default_factory=dict)
    expanded: bool = False
    visits: int = 0
    total_value: float = 0.0

    @property
    def q(self) -> float:
        if self.visits <= 0:
            return 0.0
        return self.total_value / self.visits


def _uct_score(parent: Node, child: Node, c_puct: float) -> float:
    q = child.q
    u = c_puct * math.sqrt(math.log(parent.visits + 1) / (child.visits + 1))
    return q + u


def _describe_action(action_index: int, root_obs: dict) -> str:
    cfg = DEFAULT_ACTION_SPACE_CONFIG
    if action_index < cfg.use_potion_offset:
        target_count = cfg.num_targets
        hand_idx = action_index // target_count
        target_idx = action_index % target_count
        cs = root_obs.get("combat_state") if isinstance(root_obs.get("combat_state"), dict) else {}
        hand = cs.get("hand") if isinstance(cs.get("hand"), list) else []
        card_id = "?"
        if 0 <= hand_idx < len(hand):
            card = hand[hand_idx]
            if isinstance(card, dict) and isinstance(card.get("id"), str):
                card_id = card["id"]
        return f"play[{hand_idx}]={card_id} target={target_idx}"

    if action_index < cfg.end_turn_index:
        return "use_potion"
    if action_index == cfg.end_turn_index:
        return "end_turn"
    return "other"


def main() -> None:
    env = LightspeedSimEnv()
    env.reset_tensor_v1(seed=123, character_class="ironclad", ascension=0)
    if env._sim is None:
        raise RuntimeError("sim not initialized")

    sim = env._sim
    _step_until_combat(sim)

    root_obs = sim.get_state_dict()

    root_bytes = sim.save_state_to_bytes()
    root = Node(state_bytes=root_bytes)

    n_iters = 100
    c_puct = 1.5

    for _ in range(n_iters):
        node = root
        path = [node]

        while node.expanded and node.children:
            items = list(node.children.items())
            random.shuffle(items)
            action, child = max(items, key=lambda kv: _uct_score(node, kv[1], c_puct))
            node = child
            path.append(node)

        sim.load_state_from_bytes(node.state_bytes)
        obs = sim.get_state_dict()

        if _is_terminal(obs):
            value = 0.0
            for n in path:
                n.visits += 1
                n.total_value += value
            continue

        if not node.expanded:
            mask = get_legal_action_mask(obs)
            legal = mask.nonzero()[0]
            for action in legal:
                sim.load_state_from_bytes(node.state_bytes)
                sim.step(int(action))
                child_bytes = sim.save_state_to_bytes()
                node.children[int(action)] = Node(
                    state_bytes=child_bytes,
                    parent=node,
                    action_from_parent=int(action),
                )
            node.expanded = True

        if not node.children:
            value = 0.0
        else:
            children = list(node.children.values())
            random.shuffle(children)
            child = max(children, key=lambda c: _uct_score(node, c, c_puct))
            sim.load_state_from_bytes(child.state_bytes)
            value = _rollout(sim)
            path.append(child)

        for n in path:
            n.visits += 1
            n.total_value += value

    best = max(root.children.values(), key=lambda n: n.visits)
    print("mcts_poc_ok")
    best_action = int(best.action_from_parent or 0)
    print(
        "best_action",
        best_action,
        _describe_action(best_action, root_obs),
        "visits",
        best.visits,
        "q",
        round(best.q, 3),
    )

    top = sorted(root.children.values(), key=lambda n: n.visits, reverse=True)[:10]
    print("top10")
    for c in top:
        action = int(c.action_from_parent or 0)
        print(action, _describe_action(action, root_obs), c.visits, round(c.q, 3))


if __name__ == "__main__":
    random.seed(0)
    main()
