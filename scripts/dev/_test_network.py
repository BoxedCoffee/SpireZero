from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from spirezero.lightspeed_env import LightspeedSimEnv

try:
    import torch
except ImportError as e:  # pragma: no cover
    raise SystemExit("torch is required to run this smoke test") from e

from spirezero.network import ACTION_SPACE_SIZE, PolicyValueNet


def main() -> None:
    env = LightspeedSimEnv()
    obs = env.reset_tensor_v1(seed=123, character_class="ironclad", ascension=0)

    global_feats = torch.from_numpy(np.asarray(obs["global_feats"], dtype=np.float32)).unsqueeze(0)
    hand_ids = torch.from_numpy(np.asarray(obs["hand_ids"], dtype=np.int32)).unsqueeze(0)
    hand_feats = torch.from_numpy(np.asarray(obs["hand_feats"], dtype=np.float32)).unsqueeze(0)
    hand_mask = torch.from_numpy(np.asarray(obs["hand_mask"], dtype=np.bool_)).unsqueeze(0)
    monster_ids = torch.from_numpy(np.asarray(obs["monster_ids"], dtype=np.int32)).unsqueeze(0)
    monster_feats = torch.from_numpy(np.asarray(obs["monster_feats"], dtype=np.float32)).unsqueeze(0)
    monster_mask = torch.from_numpy(np.asarray(obs["monster_mask"], dtype=np.bool_)).unsqueeze(0)

    model = PolicyValueNet()
    policy_logits, value = model(
        global_feats=global_feats,
        hand_ids=hand_ids,
        hand_feats=hand_feats,
        hand_mask=hand_mask,
        monster_ids=monster_ids,
        monster_feats=monster_feats,
        monster_mask=monster_mask,
    )

    assert policy_logits.shape == (1, ACTION_SPACE_SIZE)
    assert value.shape == (1, 1)

    print("network_smoke_ok")


if __name__ == "__main__":
    main()
