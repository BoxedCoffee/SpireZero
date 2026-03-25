from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, get_legal_action_mask
from spirezero.commmod_controller import CommModController
from spirezero.fixtures import filter_strict_obs_v1, normalize_and_hash
from spirezero.fixture_runner import load_simulator


JsonDict = dict[str, Any]


@dataclass(slots=True)
class PhaseConfig:
    name: str
    seeds: list[int]
    max_act: int


@dataclass(slots=True)
class HarnessConfig:
    player_class: str
    ascension: int
    max_failures: int
    max_steps_per_run: int
    suicide_after_act: int
    out_dir: Path


@dataclass(slots=True)
class PendingStep:
    phase: str
    seed: int
    step_idx: int
    action_index: int
    command: str
    compare: bool
    java_obs_hash: str
    cpp_obs_hash: str
    cpp_next_obs: JsonDict | None


class ParityHarness:
    def __init__(
        self,
        *,
        phases: list[PhaseConfig],
        cfg: HarnessConfig,
        resume_from: Path | None = None,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        self._phases = phases
        self._cfg = cfg
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout

        self._cmd = CommModController(stdin=self._stdin, stdout=self._stdout)
        self._phase_idx = 0
        self._seed_idx = 0

        self._in_run = False
        self._seed: int | None = None
        self._step_idx = 0
        self._failures = 0

        self._pending: PendingStep | None = None

        self._cpp_sim: Any | None = None
        self._cpp_obs: JsonDict | None = None

        self._actions: list[int] = []

        self._out_path = cfg.out_dir / "parity.jsonl"
        self._out_path.parent.mkdir(parents=True, exist_ok=True)

        self._rng: random.Random | None = None

        self._prev_in_combat = False
        self._combat_snapshot_json: str | None = None
        self._resume_snapshot_json = resume_from.read_text(encoding="utf-8") if resume_from else None
        self._resume_applied = False

    def _log(self, record: JsonDict) -> None:
        with self._out_path.open("ab") as f:
            f.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            f.write(b"\n")

    def _send(self, command: str) -> None:
        self._stdout.write(command.strip() + "\n")
        self._stdout.flush()

    async def _read_next_message(self) -> JsonDict | None:
        line = await asyncio.to_thread(self._stdin.readline)
        if line == "":
            return None
        raw = line.strip()
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict):
            return None
        return data

    def _seed_long_to_str(self, seed: int) -> str:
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

    def _current_phase(self) -> PhaseConfig | None:
        if self._phase_idx < 0 or self._phase_idx >= len(self._phases):
            return None
        return self._phases[self._phase_idx]

    def _current_seed(self) -> int | None:
        phase = self._current_phase()
        if phase is None:
            return None
        if self._seed_idx < 0 or self._seed_idx >= len(phase.seeds):
            return None
        return int(phase.seeds[self._seed_idx])

    def _advance_seed(self) -> None:
        phase = self._current_phase()
        if phase is None:
            return
        self._seed_idx += 1
        if self._seed_idx < len(phase.seeds):
            return
        self._phase_idx += 1
        self._seed_idx = 0

    def _reset_run_state(self) -> None:
        self._in_run = False
        self._seed = None
        self._step_idx = 0
        self._pending = None
        self._cpp_sim = None
        self._cpp_obs = None
        self._actions = []
        self._rng = None
        self._prev_in_combat = False
        self._combat_snapshot_json = None
        self._resume_applied = False

    def _maybe_capture_combat_snapshot(self, obs_v1: JsonDict) -> None:
        in_combat = isinstance(obs_v1.get("combat_state"), dict)
        if not in_combat:
            self._prev_in_combat = False
            self._combat_snapshot_json = None
            return
        first_seen = not self._prev_in_combat
        self._prev_in_combat = True

        if self._cpp_sim is None:
            return

        if first_seen and self._resume_snapshot_json is not None and not self._resume_applied:
            try:
                self._cpp_obs = self._cpp_sim.load_combat_state(self._resume_snapshot_json)
                self._combat_snapshot_json = self._resume_snapshot_json
            except Exception:
                pass
            self._resume_applied = True
            return

        if self._combat_snapshot_json is not None:
            return

        try:
            self._combat_snapshot_json = self._cpp_sim.serialize_combat_state()
        except Exception:
            self._combat_snapshot_json = None

    def _maybe_dump_snapshot_on_fail(self, *, fail_step_idx: int, java_obs: JsonDict) -> None:
        if not isinstance(java_obs.get("combat_state"), dict):
            return
        if self._combat_snapshot_json is None:
            return
        snap_path = self._cfg.out_dir / f"snap_step_{fail_step_idx}.json"
        if snap_path.exists():
            return
        snap_path.write_text(self._combat_snapshot_json, encoding="utf-8")

    def _start_next_run(self) -> str | None:
        phase = self._current_phase()
        seed = self._current_seed()
        if phase is None or seed is None:
            return None
        seed_str = self._seed_long_to_str(seed)
        cmd = f"START {self._cfg.player_class} {self._cfg.ascension} {seed_str}"
        self._seed = seed
        self._in_run = True
        self._step_idx = 0
        self._actions = []
        self._rng = random.Random(seed & ((1 << 64) - 1))
        self._log(
            {
                "t": time.time(),
                "kind": "run_start",
                "phase": phase.name,
                "seed": seed,
                "seed_str": seed_str,
                "player_class": self._cfg.player_class,
                "ascension": self._cfg.ascension,
                "max_act": phase.max_act,
            }
        )
        return cmd

    def _maybe_init_cpp(self) -> None:
        if self._cpp_sim is not None or self._seed is None:
            return
        os.environ["STS_SIM_FACTORY"] = "spirezero.lightspeed_env:make_sim"
        os.environ["STS_AUTO_RESOLVE_NEOW"] = "0"
        self._cpp_sim = load_simulator(os.environ["STS_SIM_FACTORY"])
        self._cpp_obs = self._cpp_sim.reset(
            seed=int(self._seed), character_class=self._cfg.player_class, ascension=self._cfg.ascension
        )

    def _compare_hashes(self, a: JsonDict, b: JsonDict) -> tuple[str, str, bool]:
        ha = normalize_and_hash(a)
        hb = normalize_and_hash(b)
        return ha, hb, ha == hb

    def _choose_action_index(self, obs_v1: JsonDict, *, parity_enabled: bool) -> int:
        mask = get_legal_action_mask(obs_v1)
        legal = np.flatnonzero(mask)
        if legal.size == 0:
            return int(np.argmax(mask))

        if not parity_enabled:
            if mask[self._cmd._cfg.end_turn_index]:
                return int(self._cmd._cfg.end_turn_index)
            return int(legal[0])

        screen_type = str(obs_v1.get("screen_type", "")).upper()
        if screen_type == "EVENT":
            return int(self._cmd._prefer_non_skip_neow(mask, obs_v1))

        if screen_type == "HAND_SELECT":
            screen_state = obs_v1.get("screen_state")
            if isinstance(screen_state, dict):
                max_cards = screen_state.get("max_cards")
                selected = screen_state.get("selected")
                selected_count = len(selected) if isinstance(selected, list) else 0
                if isinstance(max_cards, int) and selected_count >= max_cards and mask[self._cmd._cfg.generic_proceed()]:
                    return int(self._cmd._cfg.generic_proceed())
                choose_idx = int(np.flatnonzero(mask[self._cmd._cfg.generic_choose_offset : self._cmd._cfg.generic_choose_offset + self._cmd._cfg.max_generic_choices])[0])
                return int(self._cmd._cfg.generic_choose_index(choose_idx))

        if screen_type == "GRID":
            screen_state = obs_v1.get("screen_state")
            if isinstance(screen_state, dict) and mask[self._cmd._cfg.grid_confirm_index]:
                if bool(screen_state.get("confirm_up", False)):
                    return int(self._cmd._cfg.grid_confirm_index)

                num_cards = screen_state.get("num_cards")
                any_number = bool(screen_state.get("any_number", False))
                selected_cards = screen_state.get("selected_cards")
                selected_count = len(selected_cards) if isinstance(selected_cards, list) else 0

                if (isinstance(num_cards, int) and selected_count >= num_cards) or (
                    any_number and selected_count > 0
                ):
                    return int(self._cmd._cfg.grid_confirm_index)

        if self._rng is None:
            return int(legal[0])

        return int(self._rng.choice(list(legal)))

    async def run(self) -> int:
        while True:
            message = await self._read_next_message()
            if message is None:
                return 0

            if isinstance(message.get("error"), str) and message.get("error"):
                self._log({"t": time.time(), "kind": "error", "error": message.get("error")})
                self._send("STATE")
                continue

            if not bool(message.get("ready_for_command", False)):
                await asyncio.sleep(0)
                continue

            in_game = bool(message.get("in_game", False))
            obs_v1 = self._cmd.prepare_obs_v1(message)

            if self._pending is not None and obs_v1 is not None:
                pending = self._pending
                self._pending = None

                java_next = obs_v1
                cpp_next = pending.cpp_next_obs

                match = True
                java_next_hash = normalize_and_hash(java_next)
                cpp_next_hash = None
                if pending.compare:
                    if cpp_next is None:
                        match = False
                    else:
                        cpp_next_hash = normalize_and_hash(cpp_next)
                        match = java_next_hash == cpp_next_hash

                rec: JsonDict = {
                    "t": time.time(),
                    "kind": "step",
                    "phase": pending.phase,
                    "seed": pending.seed,
                    "step_idx": pending.step_idx,
                    "action_index": pending.action_index,
                    "command": pending.command,
                    "java_obs_hash": pending.java_obs_hash,
                    "cpp_obs_hash": pending.cpp_obs_hash,
                    "java_next_hash": java_next_hash,
                    "cpp_next_hash": cpp_next_hash,
                    "compare": pending.compare,
                    "match": match,
                    "act": java_next.get("act"),
                    "floor": java_next.get("floor"),
                    "room_type": java_next.get("room_type"),
                    "screen_type": java_next.get("screen_type"),
                }
                self._log(rec)

                if pending.compare and not match:
                    self._failures += 1
                    fail_path = self._cfg.out_dir / f"fail_{pending.phase}_{pending.seed}_{pending.step_idx}.json"
                    fail = {
                        **rec,
                        "java_next": filter_strict_obs_v1(java_next),
                        "cpp_next": filter_strict_obs_v1(cpp_next) if cpp_next is not None else None,
                        "actions": list(self._actions),
                    }
                    fail_path.write_text(json.dumps(fail, sort_keys=True, indent=2), encoding="utf-8")
                    self._maybe_dump_snapshot_on_fail(fail_step_idx=pending.step_idx, java_obs=java_next)
                    if self._failures >= self._cfg.max_failures:
                        return 2

                if cpp_next is not None:
                    self._cpp_obs = cpp_next

            if not in_game:
                if self._in_run:
                    phase = self._current_phase()
                    seed = self._seed
                    if phase is not None and seed is not None:
                        self._log({"t": time.time(), "kind": "run_end", "phase": phase.name, "seed": seed})
                    self._advance_seed()
                    self._reset_run_state()

                phase = self._current_phase()
                if phase is None:
                    self._send("STATE")
                    continue

                available = message.get("available_commands")
                if not isinstance(available, list):
                    available = []
                available_set = {str(c).strip().lower() for c in available if isinstance(c, str)}
                if "start" in available_set:
                    cmd = self._start_next_run()
                    if cmd is None:
                        self._send("STATE")
                        continue
                    self._send(cmd)
                    continue

                self._send("STATE")
                continue

            if obs_v1 is None:
                self._send("STATE")
                continue

            self._maybe_init_cpp()

            self._maybe_capture_combat_snapshot(obs_v1)

            phase = self._current_phase()
            if phase is None or self._seed is None:
                self._send("STATE")
                continue

            act = obs_v1.get("act")
            act_i = int(act) if isinstance(act, int) else 0
            parity_enabled = act_i <= phase.max_act
            if phase.name == "sweep" and act_i > self._cfg.suicide_after_act:
                parity_enabled = False

            if self._resume_snapshot_json is not None and not self._resume_applied:
                parity_enabled = False

            java_obs_hash = None
            cpp_obs_hash = None
            if parity_enabled:
                if self._cpp_obs is None:
                    self._failures += 1
                    fail_path = self._cfg.out_dir / f"fail_obs_{phase.name}_{self._seed}_{self._step_idx}.json"
                    fail = {
                        "t": time.time(),
                        "kind": "obs_mismatch",
                        "phase": phase.name,
                        "seed": self._seed,
                        "step_idx": self._step_idx,
                        "java_obs_hash": normalize_and_hash(obs_v1),
                        "cpp_obs_hash": None,
                        "java_obs": filter_strict_obs_v1(obs_v1),
                        "cpp_obs": None,
                        "actions": list(self._actions),
                    }
                    fail_path.write_text(json.dumps(fail, sort_keys=True, indent=2), encoding="utf-8")
                    self._maybe_dump_snapshot_on_fail(fail_step_idx=self._step_idx, java_obs=obs_v1)
                    if self._failures >= self._cfg.max_failures:
                        return 2
                else:
                    java_obs_hash, cpp_obs_hash, ok = self._compare_hashes(obs_v1, self._cpp_obs)
                    if not ok:
                        self._failures += 1
                        fail_path = self._cfg.out_dir / f"fail_obs_{phase.name}_{self._seed}_{self._step_idx}.json"
                        fail = {
                            "t": time.time(),
                            "kind": "obs_mismatch",
                            "phase": phase.name,
                            "seed": self._seed,
                            "step_idx": self._step_idx,
                            "java_obs_hash": java_obs_hash,
                            "cpp_obs_hash": cpp_obs_hash,
                            "java_obs": filter_strict_obs_v1(obs_v1),
                            "cpp_obs": filter_strict_obs_v1(self._cpp_obs),
                            "actions": list(self._actions),
                        }
                        fail_path.write_text(json.dumps(fail, sort_keys=True, indent=2), encoding="utf-8")
                        self._maybe_dump_snapshot_on_fail(fail_step_idx=self._step_idx, java_obs=obs_v1)
                        if self._failures >= self._cfg.max_failures:
                            return 2

            if self._step_idx >= self._cfg.max_steps_per_run:
                parity_enabled = False

            action_index = self._choose_action_index(obs_v1, parity_enabled=parity_enabled)
            command = self._cmd.action_index_to_command(action_index, obs_v1)

            cpp_next: JsonDict | None = None
            if self._cpp_sim is not None and self._cpp_obs is not None:
                try:
                    cpp_next = self._cpp_sim.step(action_index)
                except Exception:
                    cpp_next = None

            self._actions.append(int(action_index))
            self._pending = PendingStep(
                phase=phase.name,
                seed=int(self._seed),
                step_idx=int(self._step_idx),
                action_index=int(action_index),
                command=str(command),
                compare=bool(parity_enabled),
                java_obs_hash=str(java_obs_hash) if java_obs_hash is not None else "",
                cpp_obs_hash=str(cpp_obs_hash) if cpp_obs_hash is not None else "",
                cpp_next_obs=cpp_next,
            )

            self._send(command)
            self._step_idx += 1


def _load_plan(path: Path) -> tuple[list[PhaseConfig], HarnessConfig]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("plan must be a JSON object")

    out_dir = Path(str(raw.get("out_dir")))
    settings = raw.get("settings")
    if not isinstance(settings, dict):
        settings = {}

    player_class = str(settings.get("player_class", "IRONCLAD")).upper()
    ascension = int(settings.get("ascension", 0) or 0)
    max_failures = int(settings.get("max_failures", 1) or 1)
    max_steps_per_run = int(settings.get("max_steps_per_run", 50000) or 50000)
    suicide_after_act = int(settings.get("suicide_after_act", 1) or 1)

    phases: list[PhaseConfig] = []
    for name in ("sweep", "deep"):
        phase_raw = raw.get(name)
        if not isinstance(phase_raw, dict):
            continue
        seeds_raw = phase_raw.get("seeds")
        if not isinstance(seeds_raw, list):
            continue
        seeds: list[int] = []
        for s in seeds_raw:
            if isinstance(s, int):
                seeds.append(int(s))
        if not seeds:
            continue
        max_act = int(phase_raw.get("max_act", 1) or 1)
        phases.append(PhaseConfig(name=name, seeds=seeds, max_act=max_act))

    cfg = HarnessConfig(
        player_class=player_class,
        ascension=ascension,
        max_failures=max_failures,
        max_steps_per_run=max_steps_per_run,
        suicide_after_act=suicide_after_act,
        out_dir=out_dir,
    )
    return phases, cfg


async def _main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=str, required=True)
    parser.add_argument("--resume-from", type=str, default="")
    args = parser.parse_args(argv)

    phases, cfg = _load_plan(Path(args.plan))
    resume_from = Path(args.resume_from) if str(args.resume_from).strip() else None
    if resume_from is not None and not resume_from.exists():
        raise SystemExit(2)
    harness = ParityHarness(phases=phases, cfg=cfg, resume_from=resume_from)
    code = await harness.run()
    raise SystemExit(code)
