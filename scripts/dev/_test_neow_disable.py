import os
os.environ['STS_AUTO_RESOLVE_NEOW'] = '0'

import lightspeed_core
sim = lightspeed_core.Simulator(8200308523772694147, 'IRONCLAD', 0, auto_resolve_neow=False)
s = sim.get_state_dict()
print(f"After init with auto_resolve_neow=False:")
print(f"  screen_type={s.get('screen_type')}")
print(f"  room_phase={s.get('room_phase')}")
