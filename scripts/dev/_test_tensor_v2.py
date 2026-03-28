from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import lightspeed_core


def _parse_enum_value(header_path: pathlib.Path, enum_name: str, member_name: str) -> int:
    text = header_path.read_text(encoding="utf-8", errors="ignore")
    in_enum = False
    current_value = -1
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0].strip()
        if not line:
            continue
        if not in_enum:
            if f"enum class {enum_name}" in line:
                in_enum = True
            continue
        if line.startswith("};") or line.endswith("};"):
            break

        part = line.split(",", 1)[0].strip()
        if not part:
            continue

        if "=" in part:
            name, value_s = [p.strip() for p in part.split("=", 1)]
            current_value = int(value_s, 0)
        else:
            name = part
            current_value += 1

        if name == member_name:
            return current_value

    raise RuntimeError(f"{member_name} not found in {enum_name}")


def main() -> None:
    sim = lightspeed_core.Simulator(123, "ironclad", 0, auto_resolve_neow=True)

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)

    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)

    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    sim.write_state_v2_into(
        deck_ids,
        deck_feats,
        deck_mask,
        relic_ids,
        relic_feats,
        relic_mask,
        map_ids,
        map_feats,
        map_mask,
    )

    if deck_ids.shape != (100,) or deck_feats.shape != (100, 4) or deck_mask.shape != (100,):
        raise RuntimeError("deck buffer shapes mismatch")
    if relic_ids.shape != (50,) or relic_feats.shape != (50, 2) or relic_mask.shape != (50,):
        raise RuntimeError("relic buffer shapes mismatch")
    if map_ids.shape != (15,) or map_feats.shape != (15, 3) or map_mask.shape != (15,):
        raise RuntimeError("map buffer shapes mismatch")

    header_path = pathlib.Path(__file__).resolve().parents[2] / "external" / "sts_lightspeed" / "include" / "constants" / "Relics.h"
    expected = _parse_enum_value(header_path, "RelicId", "BURNING_BLOOD")

    if not bool(relic_mask[0]):
        raise RuntimeError("expected starter relic in slot 0")
    if int(relic_ids[0]) != int(expected):
        raise RuntimeError(f"expected relic_ids[0]=={expected} got {int(relic_ids[0])}")

    print("tensor_v2_ok")
    print("relic_ids[0]", int(relic_ids[0]))
    print("deck_count", int(deck_mask.sum()))
    print("relic_count", int(relic_mask.sum()))
    print("map_count", int(map_mask.sum()))


if __name__ == "__main__":
    main()

