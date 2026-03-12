from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np

JsonDict = dict[str, Any]


@dataclass(frozen=True, slots=True)
class TransitionFixture:
    obs_v1: JsonDict
    legal_action_mask: list[int]
    action_index: int
    next_obs_hash: str
    category: str


_VOLATILE_KEYS: frozenset[str] = frozenset(
    {
        "uuid",
        "hovered_card",
        "hoveredCard",
        "hover",
        "animation",
        "timer",
        "timers",
        "hb",
        "hitbox",
        "just_clicked",
        "justClicked",
        "click",
        "clicked",
        "mouse",
        "x",
        "y",
    }
)


def normalize_and_hash(obs_v1: JsonDict) -> str:
    normalized = _strip_volatile(obs_v1)
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _strip_volatile(obj: Any) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _VOLATILE_KEYS:
                continue
            out[k] = _strip_volatile(v)
        return out
    if isinstance(obj, list):
        return [_strip_volatile(v) for v in obj]
    return obj


def _derive_category(screen_type: str, obs_v1: JsonDict) -> str:
    if isinstance(obs_v1.get("combat_state"), dict):
        return "COMBAT"

    st = (screen_type or "").upper()

    if st in {"SHOP_SCREEN", "SHOP_ROOM"}:
        return "SHOP"
    if st == "MAP":
        return "MAP"
    if st == "EVENT":
        return "EVENT"
    if st == "REST":
        return "REST"
    if st == "CARD_REWARD":
        return "CARD_REWARD"
    if st == "COMBAT_REWARD":
        return "COMBAT_REWARD"
    if st == "BOSS_REWARD":
        return "BOSS_REWARD"
    if st == "GRID":
        return "GRID"
    if st == "HAND_SELECT":
        return "HAND_SELECT"

    return "OTHER"


def _is_bad_terminal_reason(terminal_reason: Any) -> bool:
    if terminal_reason is None:
        return False
    if isinstance(terminal_reason, bool):
        return terminal_reason
    if not isinstance(terminal_reason, str):
        return False
    lowered = terminal_reason.strip().lower()
    return any(tok in lowered for tok in ("crash", "desync", "exception", "invalid command", "timeout"))


def _mask_to_list(mask: Any) -> list[int]:
    if isinstance(mask, np.ndarray):
        return mask.astype(np.int8, copy=False).tolist()
    if isinstance(mask, list):
        if not mask:
            return []
        if isinstance(mask[0], bool):
            return [1 if v else 0 for v in mask]
        if isinstance(mask[0], int):
            return [int(v) for v in mask]
    raise TypeError("Unsupported legal_action_mask type")


class FixtureExtractor:
    def __init__(self, *, drop_bad_terminal: bool = True) -> None:
        self._drop_bad_terminal = drop_bad_terminal

    def iter_fixtures(self, path: str | Path) -> Iterator[TransitionFixture]:
        p = Path(path)
        with p.open("rb") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue

                terminal_reason = rec.get("terminal_reason")
                if self._drop_bad_terminal and _is_bad_terminal_reason(terminal_reason):
                    continue

                obs_v1 = rec.get("obs_v1")
                next_obs_v1 = rec.get("next_obs_v1")
                if not isinstance(obs_v1, dict) or not isinstance(next_obs_v1, dict):
                    continue

                legal_action_mask = rec.get("legal_action_mask")
                if legal_action_mask is None:
                    legal_action_mask = rec.get("mask")

                try:
                    mask_list = _mask_to_list(legal_action_mask)
                except TypeError:
                    continue

                action_index = rec.get("action_index")
                if action_index is None:
                    action_index = rec.get("action_v1")
                if not isinstance(action_index, int):
                    continue

                screen_type = rec.get("screen_type")
                if not isinstance(screen_type, str):
                    screen_type = str(obs_v1.get("screen_type", ""))

                category = _derive_category(screen_type, obs_v1)
                next_obs_hash = normalize_and_hash(next_obs_v1)

                yield TransitionFixture(
                    obs_v1=_strip_volatile(obs_v1),
                    legal_action_mask=mask_list,
                    action_index=action_index,
                    next_obs_hash=next_obs_hash,
                    category=category,
                )

    def extract(self, path: str | Path, *, limit: int | None = None) -> list[TransitionFixture]:
        out: list[TransitionFixture] = []
        for fx in self.iter_fixtures(path):
            out.append(fx)
            if limit is not None and len(out) >= limit:
                break
        return out

    def save_json_gz(self, fixtures: Iterable[TransitionFixture], path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for fx in fixtures:
                f.write(json.dumps(asdict(fx), sort_keys=True, separators=(",", ":"), ensure_ascii=False))
                f.write("\n")
