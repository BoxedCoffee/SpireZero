import gzip
import json
import os
import importlib
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from spirezero.fixtures import filter_strict_obs_v1
from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG

def _load_sim(factory_path: str):
    mod_name, _, attr = factory_path.partition(":")
    mod_name = mod_name.strip()
    attr = attr.strip()
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)()

def _maybe_override_card_reward(sim, expected_obs):
    if not isinstance(expected_obs, dict):
        return
    if expected_obs.get("screen_type") != "CARD_REWARD":
        return
    screen_state = expected_obs.get("screen_state")
    if not isinstance(screen_state, dict):
        return
    cards = screen_state.get("cards")
    if not isinstance(cards, list):
        return

    card_ids = []
    for c in cards:
        if not isinstance(c, dict):
            continue
        cid = c.get("id")
        if isinstance(cid, str):
            card_ids.append(cid)

    core = getattr(sim, "_sim", None)
    if core is None:
        return
    override = getattr(core, "override_card_reward", None)
    if override is None:
        return
    override(card_ids)

# Load simulator 
sim_factory = os.environ.get("STS_SIM_FACTORY")
if not sim_factory:
    print("Set STS_SIM_FACTORY")
    sys.exit(1)

sim = _load_sim(sim_factory)

# Load run 2
with gzip.open('trajectories/trajectories_20260325_214336.json.gz', 'rt') as f:
    for idx, line in enumerate(f):
        if idx == 2:
            run = json.loads(line)
            seed = int(run["seed"])
            character_class = str(run["player_class"])
            ascension = int(run["ascension_level"])
            
            print(f"Simulating run 2: seed={seed}, class={character_class}, asc={ascension}")
            print()
            
            obs = sim.reset(seed=seed, character_class=character_class, ascension=ascension)
            
            steps = run.get("steps") or []
            for step_idx in range(min(3, len(steps))):
                step = steps[step_idx]
                action_index = step.get("action_index")
                next_obs_expected = step.get("next_obs_v1")
                
                print(f"Step {step_idx}: action={action_index}")
                print(f"  Before step: screen_type={obs.get('screen_type')}")
                
                _maybe_override_card_reward(sim, next_obs_expected)
                next_obs = sim.step(action_index)
                
                filtered = filter_strict_obs_v1(next_obs)
                seed_counts = {k: v for k, v in filtered.items() if k.startswith('seed_count_')}
                print(f"  After step: screen_type={next_obs.get('screen_type')}")
                print(f"  actual seed_counts={seed_counts}")
                if 'seed_count_neow' in seed_counts:
                    print(f"    ^^^ WARNING: seed_count_neow should NOT be present!")
                print()
                
                obs = next_obs
            break
