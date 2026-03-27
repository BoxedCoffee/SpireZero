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
            print("Step 1 expected next_obs details:")
            step1 = run['steps'][1]
            next_obs = step1.get('next_obs_v1', {})
            print(f"  screen_type: {next_obs.get('screen_type')}")
            print(f"  room_phase: {next_obs.get('room_phase')}")
            print(f"  curEvent (if combat): {next_obs.get('combat_state', {}).get('curEvent')}")
            screen_state = next_obs.get('screen_state', {})
            print(f"  screen_state.grid_type: {screen_state.get('grid_type') if isinstance(screen_state, dict) else 'N/A'}")
            print(f"  screen_state.selected_cards: {screen_state.get('selected_cards') if isinstance(screen_state, dict) else 'N/A'}")
            
            # Check if Neow is still active
            print(f"\n  Full screen_state keys: {list(screen_state.keys()) if isinstance(screen_state, dict) else 'N/A'}")
            break
