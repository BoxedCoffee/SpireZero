"""
scripts/harvest_combats.py

Harvest combat state snapshots from the lightspeed simulator.
Boots full runs, serializes combat state the moment a BATTLE screen appears,
and writes JSONs to curriculum/<tier>/ directories.

Usage:
    python scripts/harvest_combats.py --count 200
    python scripts/harvest_combats.py --count 50 --tier act1_elites
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import lightspeed_core  # noqa: E402
from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG as cfg, get_legal_action_mask  # noqa: E402


def _norm_monster_id(raw: object) -> str:
    s = str(raw or "").strip()
    if not s:
        return s
    s = re.sub(r"\s*=.*$", "", s)
    return s.strip().upper()


EASY_ENCOUNTERS = {
    "JAW_WORM",
    "CULTIST",
    "GREEN_LOUSE",
    "RED_LOUSE",
    "SPIKE_SLIME_S",
    "ACID_SLIME_S",
    "SPIKE_SLIME_M",
    "ACID_SLIME_M",
    "FUNGI_BEAST",
}

HARD_ENCOUNTERS = {
    "LOOTER",
    "GREMLIN_WIZARD",
    "TASKMASTER",
    "SHELLED_PARASITE",
    "SPIKE_SLIME_L",
    "ACID_SLIME_L",
    "MUGGER",
}

ELITE_ENCOUNTERS = {
    "GREMLIN_NOB",
    "LAGAVULIN",
    "SENTRY",
}

ALL_TIERS: dict[str, set[str]] = {
    "act1_easy": EASY_ENCOUNTERS,
    "act1_hard": HARD_ENCOUNTERS,
    "act1_elites": ELITE_ENCOUNTERS,
}


def classify_encounter(state: dict) -> str | None:
    monsters = (state.get("combat_state") or {}).get("monsters") or []
    monster_ids = {_norm_monster_id(m.get("id", "")) for m in monsters if isinstance(m, dict)}
    for tier, encounter_set in ALL_TIERS.items():
        if monster_ids & encounter_set:
            return tier
    return None


def take_random_action(sim: lightspeed_core.Simulator, obs: dict) -> dict:
    try:
        mask = get_legal_action_mask(obs)
    except ValueError:
        obs["available_commands"] = ["end", "play", "state"]
        mask = get_legal_action_mask(obs)

    import numpy as np

    legal = list(np.flatnonzero(mask))
    if not legal:
        sim.step(cfg.generic_proceed())
        return sim.get_state_dict()

    action = random.choice(legal)
    sim.step(int(action))
    return sim.get_state_dict()


def harvest(
    out_dir: Path,
    target_per_tier: int,
    seeds: list[int],
    char_class: str,
    ascension: int,
    verbose: bool,
    tier: str | None,
) -> dict[str, int]:
    if tier is not None and tier not in ALL_TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(ALL_TIERS)}")

    active_tiers = [tier] if tier else list(ALL_TIERS)
    counts: dict[str, int] = {t: 0 for t in active_tiers}
    target_counts = {t: int(target_per_tier) for t in active_tiers}

    out_dir.mkdir(parents=True, exist_ok=True)
    for t in active_tiers:
        (out_dir / t).mkdir(parents=True, exist_ok=True)

    seed_iter = iter(seeds)
    runs = 0

    while any(counts[t] < target_counts[t] for t in active_tiers):
        try:
            seed = next(seed_iter)
        except StopIteration:
            print("Ran out of seeds before reaching target counts.")
            break

        try:
            sim = lightspeed_core.Simulator(seed, char_class, ascension, auto_resolve_neow=True)
        except Exception as e:
            if verbose:
                print(f"  seed={seed} init failed: {e}")
            continue

        obs = sim.get_state_dict()
        runs += 1
        steps = 0
        max_steps = 300

        while steps < max_steps:
            screen = str(obs.get("screen_type", "")).upper()

            if screen in {"GAME_OVER", "COMPLETE", "VICTORY"}:
                break

            if screen == "NONE" and isinstance(obs.get("combat_state"), dict):
                found_tier = classify_encounter(obs)
                if found_tier and found_tier in counts and counts[found_tier] < target_counts[found_tier]:
                    try:
                        snapshot_json = sim.serialize_combat_state()
                        snapshot = json.loads(snapshot_json)
                        snapshot["_meta"] = {
                            "seed": seed,
                            "char_class": char_class,
                            "ascension": ascension,
                            "floor": obs.get("floor"),
                            "room_type": obs.get("room_type"),
                            "harvested_at": time.time(),
                        }
                        fname = f"{found_tier}_{seed}_{counts[found_tier]:04d}.json"
                        fpath = out_dir / found_tier / fname
                        fpath.write_text(json.dumps(snapshot, separators=(",", ":")))
                        counts[found_tier] += 1
                        if verbose:
                            total = sum(counts.values())
                            print(
                                f"  [{total:>4}] tier={found_tier} seed={seed} "
                                f"floor={obs.get('floor')} -> {fname}"
                            )
                    except Exception as e:
                        if verbose:
                            print(f"  serialize failed seed={seed}: {e}")

            try:
                obs = take_random_action(sim, obs)
            except Exception:
                break

            steps += 1

        if runs % 50 == 0:
            total = sum(counts.values())
            print(f"Runs={runs} harvested={total} {counts}")

    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest combat state snapshots")
    ap.add_argument("--count", type=int, default=100, help="Target snapshots per tier")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(repo_root / "curriculum"),
        help="Root output directory",
    )
    ap.add_argument("--char-class", type=str, default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--seed-count", type=int, default=10_000, help="Number of seeds to try")
    ap.add_argument(
        "--tier",
        type=str,
        default=None,
        help="Harvest only this tier (act1_easy/act1_hard/act1_elites)",
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    seeds = list(range(args.seed_start, args.seed_start + args.seed_count))
    random.shuffle(seeds)

    target = int(args.count)
    print(f"Target: {target} snapshots per tier")
    print(f"Seeds: {args.seed_start} to {args.seed_start + args.seed_count - 1}")
    print(f"Output: {out_dir}")
    if args.tier:
        print(f"Tier: {args.tier}")
    print()

    t0 = time.time()
    counts = harvest(
        out_dir=out_dir,
        target_per_tier=target,
        seeds=seeds,
        char_class=str(args.char_class).upper(),
        ascension=int(args.ascension),
        verbose=bool(args.verbose),
        tier=str(args.tier) if args.tier else None,
    )
    elapsed = time.time() - t0

    print()
    print(f"Done in {elapsed:.1f}s")
    for t, n in counts.items():
        print(f"  {t}: {n} snapshots")
    total = sum(counts.values())
    print(f"  TOTAL: {total}")


if __name__ == "__main__":
    main()
