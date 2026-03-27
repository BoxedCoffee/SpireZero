import gzip
import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent
sys.path.insert(0, str(repo_root))

from spirezero.fixtures import filter_strict_obs_v1

with gzip.open('trajectories/trajectories_20260325_214336.json.gz', 'rt') as f:
    for idx, line in enumerate(f):
        if idx == 2:  # run 2
            run = json.loads(line)
            print("Neow-phase seed counts from trajectory, steps 0-3:")
            for sidx in range(4):
                if sidx >= len(run['steps']):
                    break
                step = run['steps'][sidx]
                next_obs = step.get('next_obs_v1', {})
                if isinstance(next_obs, dict):
                    filtered = filter_strict_obs_v1(next_obs)
                    seed_counts = {k: v for k, v in filtered.items() if k.startswith('seed_count_')}
                    print(f"Step {sidx}: screen_type={next_obs.get('screen_type')}, action={step.get('action_index')}")
                    print(f"  seed_counts={seed_counts}")
            break
