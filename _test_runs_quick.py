import os
import gzip
import json
import importlib

os.environ["STS_AUTO_RESOLVE_NEOW"] = "0"

from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from spirezero.fixtures import normalize_and_hash, filter_strict_obs_v1

def _load_sim(factory_path: str):
    mod_name, _, attr = factory_path.partition(":")
    mod = importlib.import_module(mod_name)
    return getattr(mod, attr)()

sim_factory = os.environ.get("STS_SIM_FACTORY")
if not sim_factory:
    print("Set STS_SIM_FACTORY")
    sys.exit(1)

results = {}

with gzip.open('trajectories/trajectories_20260325_214336.json.gz', 'rt') as f:
    for run_idx, line in enumerate(f):
        if run_idx >= 3:  # Test first 3 runs
            break
        run = json.loads(line)
        seed = int(run["seed"])
        character_class = str(run["player_class"])
        ascension = int(run["ascension_level"])
        
        print(f"\n=== Run {run_idx} ===")
        sim = _load_sim(sim_factory)
        obs = sim.reset(seed=seed, character_class=character_class, ascension=ascension)
        steps = run.get("steps") or []
        
        failed_step = None
        for step_idx in range(min(10, len(steps))):
            step = steps[step_idx]
            action_index = step.get("action_index")
            expected_next_obs = step.get("next_obs_v1")
            
            if not isinstance(expected_next_obs, dict):
                continue
                
            expected_hash = normalize_and_hash(expected_next_obs)
            
            next_obs = sim.step(action_index)
            actual_hash = normalize_and_hash(next_obs)
            
            match = actual_hash == expected_hash
            screen_type = next_obs.get("screen_type", "?")
            print(f"  Step {step_idx}: {screen_type:12} action={action_index:3}  {'✓' if match else '✗ DIVERGE'}")
            
            if not match and failed_step is None:
                failed_step = step_idx
            
            obs = next_obs
        
        results[run_idx] = failed_step
        print(f"  Result: {'PASS (first 10 steps)' if failed_step is None else f'FAIL at step {failed_step}'}")

print(f"\n=== Summary ===")
for run_idx, failed_step in results.items():
    print(f"Run {run_idx}: {'PASS' if failed_step is None else f'FAIL at step {failed_step}'}")
