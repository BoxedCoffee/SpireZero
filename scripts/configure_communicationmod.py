from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]

    python_exe = Path(os.environ.get("PYTHON_EXE", sys.executable)).resolve()
    steps = os.environ.get("STS_STEPS", "1000")

    entrypoint = repo_root / "commmod_entrypoint.py"
    if not entrypoint.exists():
        sys.stderr.write(f"Missing entrypoint: {entrypoint}\n")
        return 1

    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    config_dir = local_appdata / "ModTheSpire" / "CommunicationMod"
    config_path = config_dir / "config.properties"
    config_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    if config_path.exists():
        lines = config_path.read_text(encoding="utf-8", errors="replace").splitlines()

    kv = {}
    for line in lines:
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

    kv.setdefault("verbose", "true")
    kv.setdefault("maxInitializationTimeout", "30")
    kv["runAtGameStart"] = kv.get("runAtGameStart", "true")

    cmd = f"{python_exe} -u {entrypoint} {steps}"
    cmd = cmd.replace("\\", "\\\\")
    kv["command"] = cmd

    out = []
    out.append(f"# {os.environ.get('DATE', '')}".rstrip())
    for k in ["verbose", "maxInitializationTimeout", "command", "runAtGameStart"]:
        if k in kv:
            out.append(f"{k}={kv[k]}")

    config_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    sys.stdout.write(f"Wrote {config_path}\n")
    sys.stdout.write(f"command={kv['command']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
