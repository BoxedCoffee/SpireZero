from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core

from spirezero.action_mask import get_legal_action_mask
from spirezero.mcts import NeuralMCTS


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


def main() -> None:
    sim = lightspeed_core.Simulator(123, "ironclad", 0, auto_resolve_neow=True)
    _step_until_combat(sim)

    root_bytes = sim.save_state_to_bytes()
    mcts = NeuralMCTS(sim=sim, model=None)
    root = mcts.run(root_state_bytes=root_bytes, num_simulations=50)
    action = mcts.select_action(root)
    print("neural_mcts_poc_ok")
    print("chosen_action", action, "visits", root.children[action].visit_count)


if __name__ == "__main__":
    main()
