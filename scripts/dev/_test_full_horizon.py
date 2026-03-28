from __future__ import annotations

import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))


def main() -> None:
    os.environ["STS_AUTO_RESOLVE_NEOW"] = "0"

    from spirezero.lightspeed_env import LightspeedSimEnv
    from spirezero.self_play import MCTSConfig, play_episode

    env = LightspeedSimEnv()
    trace: list[str] = []
    episode, _ = play_episode(
        env,
        MCTSConfig(num_simulations=5, max_steps=200, sample_actions=True, seed=123),
        None,
        trace=trace,
    )

    seen = {str(s).upper() for s in trace if str(s).strip()}
    if len(seen) < 2:
        raise RuntimeError(f"expected >=2 screen types, got {sorted(seen)}")
    if len(episode) <= 0:
        raise RuntimeError("expected non-empty episode")

    print("full_horizon_ok")
    print("steps", len(episode))
    print("screen_types", sorted(seen)[:10])


if __name__ == "__main__":
    main()
