from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path


def _seed_long_to_str(seed: int) -> str:
    chars = "0123456789ABCDEFGHIJKLMNPQRSTUVWXYZ"
    base = len(chars)
    u = seed & ((1 << 64) - 1)
    out = ""
    while True:
        rem = u % base
        u //= base
        out += chars[rem]
        if u == 0:
            break
    return out[::-1]


def _gen_seed_long(rng: random.Random) -> int:
    u = rng.getrandbits(64)
    if u >= (1 << 63):
        return int(u - (1 << 64))
    return int(u)


def _write_commmod_config(*, command: str, timeout_s: int) -> Path:
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    config_dir = local_appdata / "ModTheSpire" / "CommunicationMod"
    config_path = config_dir / "config.properties"
    config_dir.mkdir(parents=True, exist_ok=True)

    cmd = command.replace("\\", "\\\\")

    out = ["# " + time.strftime("%Y-%m-%d %H:%M:%S"), "verbose=true", f"maxInitializationTimeout={timeout_s}", f"command={cmd}", "runAtGameStart=true"]
    config_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return config_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep-count", type=int, default=50)
    parser.add_argument("--sweep-max-act", type=int, default=1)
    parser.add_argument("--deep-max-act", type=int, default=3)
    parser.add_argument("--deep-seed", type=int, action="append", default=[])
    parser.add_argument("--player-class", type=str, default="IRONCLAD")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-failures", type=int, default=1)
    parser.add_argument("--max-steps-per-run", type=int, default=50000)
    parser.add_argument("--suicide-after-act", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--out-root", type=str, default=str(Path(__file__).resolve().parents[1] / "logs" / "parity"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.out_root) / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(int(args.seed))
    sweep_seeds = [_gen_seed_long(rng) for _ in range(int(args.sweep_count))]

    deep_seeds = [int(s) for s in args.deep_seed] if args.deep_seed else [8200308523772694147]

    plan = {
        "out_dir": str(out_dir),
        "settings": {
            "player_class": str(args.player_class).upper(),
            "ascension": int(args.ascension),
            "max_failures": int(args.max_failures),
            "max_steps_per_run": int(args.max_steps_per_run),
            "suicide_after_act": int(args.suicide_after_act),
        },
        "sweep": {"max_act": int(args.sweep_max_act), "seeds": sweep_seeds},
        "deep": {"max_act": int(args.deep_max_act), "seeds": deep_seeds},
    }

    plan_path = out_dir / "plan.json"
    plan_path.write_text(json.dumps(plan, sort_keys=True, indent=2), encoding="utf-8")

    python_exe = Path(sys.executable).resolve()
    entrypoint = repo_root / "commmod_parity_entrypoint.py"
    if not entrypoint.exists():
        sys.stderr.write(f"missing entrypoint: {entrypoint}\n")
        return 2

    command = f"{python_exe} -u {entrypoint} --plan {plan_path}"
    config_path = _write_commmod_config(command=command, timeout_s=int(args.timeout))

    sys.stdout.write(f"plan={plan_path}\n")
    sys.stdout.write(f"commmod_config={config_path}\n")
    sys.stdout.write(f"sweep_count={len(sweep_seeds)}\n")
    sys.stdout.write(f"deep_count={len(deep_seeds)}\n")
    sys.stdout.write("next: launch Slay the Spire with CommunicationMod enabled\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
