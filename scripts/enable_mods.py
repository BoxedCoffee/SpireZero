from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> int:
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    mod_lists_path = local_appdata / "ModTheSpire" / "mod_lists.json"

    if not mod_lists_path.exists():
        sys.stderr.write(f"Missing {mod_lists_path} (launch ModTheSpire once)\n")
        return 1

    desired = os.environ.get("STS_ENABLE_MODS", "SuperFastMode.jar")
    desired_mods = [m.strip() for m in desired.split(",") if m.strip()]

    data = json.loads(mod_lists_path.read_text(encoding="utf-8"))
    default_list = data.get("defaultList")
    lists = data.get("lists")
    if not isinstance(default_list, str) or not isinstance(lists, dict):
        sys.stderr.write("Unexpected mod_lists.json format\n")
        return 1

    cur = lists.get(default_list)
    if not isinstance(cur, list):
        cur = []

    cur_set = {str(x) for x in cur}
    changed = False
    for m in desired_mods:
        if m not in cur_set:
            cur.append(m)
            cur_set.add(m)
            changed = True

    lists[default_list] = cur
    data["lists"] = lists

    if changed:
        mod_lists_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(f"Updated {mod_lists_path}: enabled {desired_mods}\n")
    else:
        sys.stdout.write(f"No change: {desired_mods} already enabled in {default_list}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
