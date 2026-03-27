from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core

from spirezero.action_mask import get_legal_action_mask


def main() -> None:
    sim = lightspeed_core.Simulator(123, "ironclad", 0, auto_resolve_neow=True)

    for _ in range(300):
        obs = sim.get_state_dict()
        if isinstance(obs.get("combat_state"), dict):
            break
        mask = get_legal_action_mask(obs)
        legal = mask.nonzero()[0]
        if legal.size == 0:
            raise RuntimeError(f"no legal actions in screen_type={obs.get('screen_type')}")
        sim.step(int(legal[0]))

    obs = sim.get_state_dict()
    if not isinstance(obs.get("combat_state"), dict):
        raise RuntimeError("failed to reach combat")

    global_feats = np.zeros((16,), dtype=np.float32)
    hand_ids = np.zeros((20,), dtype=np.int32)
    hand_feats = np.zeros((20, 8), dtype=np.float32)
    hand_mask = np.zeros((20,), dtype=np.bool_)
    monster_ids = np.zeros((6,), dtype=np.int32)
    monster_feats = np.zeros((6, 12), dtype=np.float32)
    monster_mask = np.zeros((6,), dtype=np.bool_)

    sim.write_state_v1_into(
        global_feats,
        hand_ids,
        hand_feats,
        hand_mask,
        monster_ids,
        monster_feats,
        monster_mask,
    )

    print("tensor_v1_ok")
    print("global_feats[:6]", global_feats[:6].tolist())
    print("hand_count", int(hand_mask.sum()))
    print("monster_count", int(monster_mask.sum()))


if __name__ == "__main__":
    main()
