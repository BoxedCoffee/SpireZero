from __future__ import annotations

import functools
import re
from pathlib import Path


@functools.lru_cache(maxsize=1)
def card_id_from_string_id_map() -> dict[str, int]:
    repo_root = Path(__file__).resolve().parents[1]
    cards_h = repo_root / "external" / "sts_lightspeed" / "include" / "constants" / "Cards.h"
    text = cards_h.read_text(encoding="utf-8", errors="ignore")

    m = re.search(r"cardStringIds\s*\[\s*\]\s*=\s*\{(.*?)\};", text, flags=re.DOTALL)
    if not m:
        return {}

    body = m.group(1)
    items = re.findall(r'"(.*?)"', body)
    out: dict[str, int] = {}
    for i, s in enumerate(items):
        out[s] = int(i)
    return out


def card_id_from_string_id(s: str) -> int | None:
    if not isinstance(s, str) or not s:
        return None
    m = card_id_from_string_id_map()
    v = m.get(s)
    return int(v) if v is not None else None
