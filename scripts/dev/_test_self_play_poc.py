from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.self_play import MCTSConfig, play_episode


def main() -> None:
    env = LightspeedSimEnv()
    traj, _ = play_episode(env, MCTSConfig(num_simulations=25, max_steps=5, sample_actions=True, seed=123), None)

    assert len(traj) == 5

    for tr in traj:
        assert tr.pi.dtype == np.float32
        assert tr.pi.shape == (348,)
        s = float(tr.pi.sum())
        assert abs(s - 1.0) < 1e-4

    first = traj[0]
    assert first.state_v1["global_feats"] is not env._tensor_global_feats
    before = float(first.state_v1["global_feats"][0])
    env._tensor_global_feats[0] = 999.0
    after = float(first.state_v1["global_feats"][0])
    assert before == after

    print("self_play_poc_ok")


if __name__ == "__main__":
    main()
