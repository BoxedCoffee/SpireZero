from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core


def main() -> None:
    try:
        import torch
    except ImportError:
        print("torch_not_installed")
        return

    from spirezero.lightspeed_env import LightspeedSimEnv
    from spirezero.network import PolicyValueNet

    env = LightspeedSimEnv()
    v1_env = env.reset_tensor_v1(seed=123, character_class="ironclad", ascension=0)
    if v1_env["global_feats"].shape != (16,):
        raise RuntimeError("reset_tensor_v1 shape mismatch")

    env2 = LightspeedSimEnv()
    v2_env = env2.reset_tensor_v2(seed=123, character_class="ironclad", ascension=0)
    if v2_env["deck_ids"].shape != (100,):
        raise RuntimeError("reset_tensor_v2 shape mismatch")

    sim = lightspeed_core.Simulator(123, "ironclad", 0, auto_resolve_neow=True)

    global_feats = np.zeros((16,), dtype=np.float32)
    hand_ids = np.zeros((20,), dtype=np.int32)
    hand_feats = np.zeros((20, 8), dtype=np.float32)
    hand_mask = np.zeros((20,), dtype=np.bool_)
    monster_ids = np.zeros((6,), dtype=np.int32)
    monster_feats = np.zeros((6, 12), dtype=np.float32)
    monster_mask = np.zeros((6,), dtype=np.bool_)

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)
    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)
    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    sim.write_state_v1_into(
        global_feats,
        hand_ids,
        hand_feats,
        hand_mask,
        monster_ids,
        monster_feats,
        monster_mask,
    )
    sim.write_state_v2_into(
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

    model = PolicyValueNet()
    model.train()

    logits, value = model(
        global_feats=torch.from_numpy(global_feats).unsqueeze(0),
        hand_ids=torch.from_numpy(hand_ids).unsqueeze(0),
        hand_feats=torch.from_numpy(hand_feats).unsqueeze(0),
        hand_mask=torch.from_numpy(hand_mask).unsqueeze(0),
        monster_ids=torch.from_numpy(monster_ids).unsqueeze(0),
        monster_feats=torch.from_numpy(monster_feats).unsqueeze(0),
        monster_mask=torch.from_numpy(monster_mask).unsqueeze(0),
        deck_ids=torch.from_numpy(deck_ids).unsqueeze(0),
        deck_feats=torch.from_numpy(deck_feats).unsqueeze(0),
        deck_mask=torch.from_numpy(deck_mask).unsqueeze(0),
        relic_ids=torch.from_numpy(relic_ids).unsqueeze(0),
        relic_feats=torch.from_numpy(relic_feats).unsqueeze(0),
        relic_mask=torch.from_numpy(relic_mask).unsqueeze(0),
        map_ids=torch.from_numpy(map_ids).unsqueeze(0),
        map_feats=torch.from_numpy(map_feats).unsqueeze(0),
        map_mask=torch.from_numpy(map_mask).unsqueeze(0),
    )

    if logits.shape[0] != 1 or value.shape != (1, 1):
        raise RuntimeError(f"unexpected output shapes: {tuple(logits.shape)} {tuple(value.shape)}")

    loss = logits.mean() + value.mean()
    loss.backward()

    print("network_v2_ok")
    print("logits", tuple(logits.shape))
    print("value", tuple(value.shape))


if __name__ == "__main__":
    main()

