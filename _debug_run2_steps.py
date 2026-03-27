import gzip
import json

with gzip.open('trajectories/trajectories_20260325_214336.json.gz', 'rt') as f:
    for idx, line in enumerate(f):
        if idx == 2:  # run 2
            run = json.loads(line)
            print("First 5 steps of run 2:")
            for sidx, step in enumerate(run['steps'][:5]):
                next_obs = step.get('next_obs_v1', {})
                print(f"Step {sidx}:")
                print(f"  action={step.get('action_index')}")
                print(f"  current_screen_type={step.get('screen_type')}")
                print(f"  next_screen_type={next_obs.get('screen_type')}")
                if next_obs.get('screen_type') == 'GRID':
                    print(f"  next_screen_state.selected_cards={next_obs.get('screen_state', {}).get('selected_cards', 'N/A')}")
                    print(f"  next_available_commands={next_obs.get('available_commands', 'N/A')}")
            break
