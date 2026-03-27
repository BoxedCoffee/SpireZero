from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask


CFG = DEFAULT_ACTION_SPACE_CONFIG
K_END_TURN = CFG.end_turn_index


def _step_until_combat(sim: lightspeed_core.Simulator, max_steps: int = 200) -> None:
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


def main() -> None:
    sim = lightspeed_core.Simulator(123, "ironclad", 0, auto_resolve_neow=True)
    _step_until_combat(sim)

    s1_bytes = sim.save_state_to_bytes()
    target_action = K_END_TURN

    sim.step(target_action)
    s2_bytes = sim.save_state_to_bytes()

    sim.load_state_from_bytes(s1_bytes)
    sim.step(target_action)
    s3_bytes = sim.save_state_to_bytes()

    assert s2_bytes == s3_bytes, "State restoration failed determinism check"
    print("clone_determinism_ok")


if __name__ == "__main__":
    main()
