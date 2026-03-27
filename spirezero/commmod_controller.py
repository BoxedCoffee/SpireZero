from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from spirezero.action_mask import DEFAULT_ACTION_SPACE_CONFIG, ActionSpaceConfig, get_legal_action_mask
from spirezero.cards_played_tracker import CardsPlayedTracker


JsonDict = dict[str, Any]


@dataclass(slots=True)
class SmokeTestStats:
    steps: int = 0
    stalls: int = 0
    errors: int = 0


class CommModController:
    def __init__(
        self,
        *,
        cfg: ActionSpaceConfig = DEFAULT_ACTION_SPACE_CONFIG,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
        log_path: str | Path | None = None,
        log_max_bytes: int = 10 * 1024 * 1024,
        log_backups: int = 3,
        stall_repeat_threshold: int = 8,
    ) -> None:
        self._cfg = cfg
        self._stdin = stdin if stdin is not None else sys.stdin
        self._stdout = stdout if stdout is not None else sys.stdout

        if log_path is None:
            log_path = Path(__file__).resolve().parents[1] / "logs" / "smoke_test.jsonl"
        self._log_path = Path(log_path)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

        self._log_max_bytes = int(log_max_bytes)
        self._log_backups = int(log_backups)
        self._log_fh: Any | None = None
        self._log_bytes = 0
        self._open_log()

        self._stall_repeat_threshold = stall_repeat_threshold

        self._cards_played_tracker = CardsPlayedTracker()
        self._last_action_was_play = False

    def __del__(self) -> None:
        try:
            self._close_log()
        except Exception:
            pass

    def _close_log(self) -> None:
        fh = self._log_fh
        self._log_fh = None
        if fh is not None:
            fh.close()

    def _rotate_log_files(self) -> None:
        self._close_log()

        if self._log_backups <= 0:
            if self._log_path.exists():
                self._log_path.unlink()
            return

        base = str(self._log_path)
        for i in range(self._log_backups, 0, -1):
            src = f"{base}.{i}"
            dst = f"{base}.{i + 1}"
            if i == self._log_backups:
                if Path(src).exists():
                    Path(src).unlink()
            else:
                if Path(src).exists():
                    Path(src).replace(dst)

        if self._log_path.exists():
            self._log_path.replace(f"{base}.1")

    def _open_log(self) -> None:
        if self._log_max_bytes > 0 and self._log_path.exists():
            try:
                if self._log_path.stat().st_size >= self._log_max_bytes:
                    self._rotate_log_files()
            except OSError:
                pass

        self._log_fh = self._log_path.open("ab")
        try:
            self._log_bytes = int(self._log_fh.tell())
        except Exception:
            self._log_bytes = 0

    def _ensure_log_capacity(self, incoming: int) -> None:
        if self._log_max_bytes <= 0:
            return
        if (self._log_bytes + incoming) < self._log_max_bytes:
            return
        self._rotate_log_files()
        self._open_log()

    def prepare_obs_v1(self, message: JsonDict) -> JsonDict | None:
        if not bool(message.get("in_game", False)):
            self._cards_played_tracker.reset()
            return None
        game_state = message.get("game_state")
        if not isinstance(game_state, dict):
            return None

        available_commands = message.get("available_commands")
        if not isinstance(available_commands, list):
            available_commands = []
        game_state["available_commands"] = available_commands

        combat_state = game_state.get("combat_state")
        if isinstance(combat_state, dict):
            engine_value = combat_state.get("cards_played_this_turn")
            self._cards_played_tracker.update(game_state, action_was_play=self._last_action_was_play)

            if not isinstance(engine_value, int):
                player = combat_state.get("player")
                powers = (player.get("powers") if isinstance(player, dict) else None) or []
                hand = combat_state.get("hand") or []
                normality_active = any(
                    isinstance(p, dict) and str(p.get("id", "")).lower() == "normality" for p in powers
                ) or any(
                    isinstance(c, dict) and str(c.get("id", "")) == "Normality" for c in hand
                )
                combat_state["cards_played_this_turn"] = self._cards_played_tracker.get_count(
                    normality_active=normality_active
                )
        else:
            self._cards_played_tracker.reset()

        self._last_action_was_play = False

        return game_state

    def action_index_to_command(self, action_index: int, obs_v1: JsonDict) -> str:
        cfg = self._cfg

        available = {
            str(c).strip().lower()
            for c in (obs_v1.get("available_commands") or [])
            if isinstance(c, str)
        }

        play_size = cfg.max_hand * cfg.num_targets
        potion_size = cfg.max_potions * cfg.num_targets

        if cfg.play_card_offset <= action_index < (cfg.play_card_offset + play_size):
            rel = action_index - cfg.play_card_offset
            hand_idx = rel // cfg.num_targets
            target_idx = rel % cfg.num_targets
            card_index_1b = hand_idx + 1
            if target_idx == cfg.NO_TARGET:
                return f"PLAY {card_index_1b}"
            return f"PLAY {card_index_1b} {target_idx - 1}"

        if cfg.use_potion_offset <= action_index < (cfg.use_potion_offset + potion_size):
            rel = action_index - cfg.use_potion_offset
            potion_slot = rel // cfg.num_targets
            target_idx = rel % cfg.num_targets
            if target_idx == cfg.NO_TARGET:
                return f"POTION USE {potion_slot}"
            return f"POTION USE {potion_slot} {target_idx - 1}"

        if action_index == cfg.end_turn_index:
            if "end" in available:
                return "END"
            return self._cancel_command(available)

        if cfg.map_offset <= action_index < (cfg.map_offset + cfg.max_map_nodes):
            return f"CHOOSE {action_index - cfg.map_offset}"

        if cfg.event_offset <= action_index < (cfg.event_offset + cfg.max_event_options):
            return f"CHOOSE {action_index - cfg.event_offset}"

        if cfg.card_reward_offset <= action_index < (cfg.card_reward_offset + cfg.max_card_reward):
            return f"CHOOSE {action_index - cfg.card_reward_offset}"

        if action_index == cfg.card_reward_bowl_index:
            cards = (obs_v1.get("screen_state") or {}).get("cards") or []
            if isinstance(cards, list):
                return f"CHOOSE {len(cards)}"
            return "STATE"

        if action_index == cfg.card_reward_skip_index:
            return self._cancel_command(available)

        if cfg.boss_relic_offset <= action_index < (cfg.boss_relic_offset + cfg.max_boss_relics):
            return f"CHOOSE {action_index - cfg.boss_relic_offset}"

        if action_index == cfg.boss_relic_skip_index:
            return self._cancel_command(available)

        if cfg.shop_buy_card_offset <= action_index < (cfg.shop_buy_card_offset + cfg.max_shop_cards):
            idx = action_index - cfg.shop_buy_card_offset
            choose_idx = self._shop_choose_index(obs_v1, section="cards", item_index=idx)
            return f"CHOOSE {choose_idx}" if choose_idx is not None else "STATE"

        if cfg.shop_buy_relic_offset <= action_index < (cfg.shop_buy_relic_offset + cfg.max_shop_relics):
            idx = action_index - cfg.shop_buy_relic_offset
            choose_idx = self._shop_choose_index(obs_v1, section="relics", item_index=idx)
            return f"CHOOSE {choose_idx}" if choose_idx is not None else "STATE"

        if cfg.shop_buy_potion_offset <= action_index < (cfg.shop_buy_potion_offset + cfg.max_shop_potions):
            idx = action_index - cfg.shop_buy_potion_offset
            choose_idx = self._shop_choose_index(obs_v1, section="potions", item_index=idx)
            return f"CHOOSE {choose_idx}" if choose_idx is not None else "STATE"

        if action_index == cfg.shop_purge_index:
            choose_idx = self._shop_choose_index(obs_v1, section="purge", item_index=0)
            return f"CHOOSE {choose_idx}" if choose_idx is not None else "STATE"

        if cfg.campfire_offset <= action_index < (cfg.campfire_offset + 6):
            return self._campfire_command(action_index, obs_v1, available)

        if cfg.combat_reward_offset <= action_index < (cfg.combat_reward_offset + cfg.max_combat_rewards):
            return f"CHOOSE {action_index - cfg.combat_reward_offset}"

        if action_index == cfg.combat_reward_proceed_index:
            if available.intersection({"proceed", "confirm"}):
                return "PROCEED"
            return self._cancel_command(available)

        if cfg.grid_select_offset <= action_index < (cfg.grid_select_offset + cfg.max_grid_cards):
            return f"CHOOSE {action_index - cfg.grid_select_offset}"

        if action_index == cfg.grid_confirm_index:
            if available.intersection({"proceed", "confirm"}):
                return "PROCEED"
            return "STATE"

        if cfg.generic_choose_offset <= action_index < (cfg.generic_choose_offset + cfg.max_generic_choices):
            return f"CHOOSE {action_index - cfg.generic_choose_offset}"

        if action_index == cfg.generic_proceed_index:
            if available.intersection({"proceed", "confirm"}):
                return "PROCEED"
            return "STATE"

        if action_index == cfg.generic_cancel_index:
            return self._cancel_command(available)

        return "STATE"

    async def run_smoke_test(self, steps: int = 1000) -> SmokeTestStats:
        stats = SmokeTestStats()
        last_hash: str | None = None
        repeat = 0

        start_sent = False
        last_start_time = 0.0
        last_in_game = False
        pending: dict[str, Any] | None = None

        while stats.steps < steps:
            message = await self._read_next_message()
            if message is None:
                break

            state_hash = self._hash_message(message)
            if state_hash == last_hash:
                repeat += 1
            else:
                last_hash = state_hash
                repeat = 0

            error = message.get("error")
            if isinstance(error, str) and error:
                stats.errors += 1
                if pending is not None:
                    pending["terminal_reason"] = f"error:{error}"
                    self._log(pending)
                    pending = None
                self._log({"t": time.time(), "kind": "error", "error": error})
                self.send_command("STATE")
                continue

            if not bool(message.get("ready_for_command", False)):
                await asyncio.sleep(0)
                continue

            in_game = bool(message.get("in_game", False))
            obs_v1 = self.prepare_obs_v1(message)

            if last_in_game and (not in_game):
                start_sent = False

            last_in_game = in_game

            if pending is not None and obs_v1 is not None:
                pending["next_obs_v1"] = obs_v1
                pending["next_obs_hash"] = None
                pending["terminal_reason"] = None
                self._log(pending)
                pending = None

            if not in_game:
                available = {
                    str(c).strip().lower()
                    for c in (message.get("available_commands") or [])
                    if isinstance(c, str)
                }
                now = time.time()
                if ("start" in available) and ((not start_sent) or ((now - last_start_time) > 10.0)):
                    start_sent = True
                    last_start_time = now
                    player_class = str(
                        obs_v1.get("player_class")
                        if isinstance(obs_v1, dict)
                        else "IRONCLAD"
                    ).upper()
                    ascension = 0
                    seed_str = self._seed_long_to_str(8200308523772694147)
                    try:
                        import os

                        player_class = os.environ.get("STS_CLASS", player_class).upper()
                        ascension = int(os.environ.get("STS_ASCENSION", "0"))
                        env_seed_str = os.environ.get("STS_SEED")
                        if env_seed_str is not None and env_seed_str.strip():
                            seed_str = env_seed_str.strip()
                        env_seed_long = os.environ.get("STS_SEED_LONG")
                        if env_seed_long is not None and env_seed_long.strip():
                            seed_str = self._seed_long_to_str(int(env_seed_long.strip()))
                    except Exception:
                        seed_str = seed_str

                    cmd = f"START {player_class} {ascension}"
                    cmd += f" {seed_str}"
                    self._log({"t": time.time(), "kind": "start", "command": cmd})
                    self.send_command(cmd)
                else:
                    self.send_command("STATE")
                continue

            if obs_v1 is None:
                self.send_command("STATE")
                continue

            mask = get_legal_action_mask(obs_v1)
            legal = np.flatnonzero(mask)
            if legal.size == 0:
                stats.stalls += 1
                self._log({"t": time.time(), "kind": "no_legal", "screen_type": obs_v1.get("screen_type")})
                self.send_command(self._recovery_command(obs_v1))
                continue

            if repeat >= self._stall_repeat_threshold:
                stats.stalls += 1
                self._log({"t": time.time(), "kind": "stall", "repeat": repeat, "screen_type": obs_v1.get("screen_type")})
                self.send_command(self._recovery_command(obs_v1))
                continue

            screen_type = str(obs_v1.get("screen_type", "")).upper()
            if screen_type in {"SHOP_ROOM", "GAME_OVER", "COMPLETE"} and mask[self._cfg.generic_proceed()]:
                action_index = int(self._cfg.generic_proceed())
            elif screen_type == "EVENT":
                action_index = self._prefer_non_skip_neow(mask, obs_v1)
            else:
                action_index = int(np.random.choice(legal))
            command = self.action_index_to_command(action_index, obs_v1)

            pending = {
                "t": time.time(),
                "obs_v1": obs_v1,
                "legal_action_mask": mask.astype(np.int8, copy=False).tolist(),
                "action_index": action_index,
                "screen_type": obs_v1.get("screen_type"),
                "seed": obs_v1.get("seed"),
                "floor": obs_v1.get("floor"),
                "command": command,
            }

            self.send_command(command)
            stats.steps += 1

        if pending is not None:
            pending["terminal_reason"] = "ended_without_next_state"
            self._log(pending)

        return stats

    def _prefer_non_skip_neow(self, mask: np.ndarray, obs_v1: JsonDict) -> int:
        screen_state = obs_v1.get("screen_state") or {}
        if not isinstance(screen_state, dict):
            return int(np.random.choice(np.flatnonzero(mask)))

        event_id = str(screen_state.get("event_id", ""))
        event_name = str(screen_state.get("event_name", ""))
        if ("Neow" not in event_id) and ("Neow" not in event_name):
            return int(np.random.choice(np.flatnonzero(mask)))

        options = screen_state.get("options") or []
        if not isinstance(options, list):
            return int(np.random.choice(np.flatnonzero(mask)))

        for opt in options:
            if not isinstance(opt, dict):
                continue
            if bool(opt.get("disabled", False)):
                continue
            label = str(opt.get("label", "")).strip().lower()
            text = str(opt.get("text", "")).strip().lower()
            if label == "skip" or text.startswith("skip"):
                continue
            choice_index = opt.get("choice_index")
            if not isinstance(choice_index, int):
                continue
            idx = self._cfg.event_index(choice_index)
            if 0 <= idx < mask.shape[0] and bool(mask[idx]):
                return int(idx)

        return int(np.random.choice(np.flatnonzero(mask)))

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

    def send_command(self, command: str) -> None:
        self._last_action_was_play = str(command).strip().upper().startswith("PLAY")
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
            self._log({"t": time.time(), "kind": "bad_json", "raw": raw})
            return None
        if not isinstance(data, dict):
            return None
        return data

    def _hash_message(self, message: JsonDict) -> str:
        payload = {
            "available_commands": message.get("available_commands"),
            "ready_for_command": message.get("ready_for_command"),
            "in_game": message.get("in_game"),
            "game_state": message.get("game_state"),
            "error": message.get("error"),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=8).hexdigest()

    def _cancel_command(self, available: set[str]) -> str:
        if "skip" in available:
            return "SKIP"
        if "leave" in available:
            return "LEAVE"
        if "return" in available:
            return "RETURN"
        if "cancel" in available:
            return "CANCEL"
        return "RETURN"

    def _recovery_command(self, obs_v1: JsonDict) -> str:
        available = {
            str(c).strip().lower()
            for c in (obs_v1.get("available_commands") or [])
            if isinstance(c, str)
        }
        if available.intersection({"proceed", "confirm"}):
            return "PROCEED"
        if available.intersection({"skip", "leave", "return", "cancel"}):
            return self._cancel_command(available)
        return "STATE"

    def _campfire_command(self, action_index: int, obs_v1: JsonDict, available: set[str]) -> str:
        screen_state = obs_v1.get("screen_state") or {}
        rest_options = screen_state.get("rest_options")
        if not isinstance(rest_options, list):
            return "STATE"

        rel = action_index - self._cfg.campfire_offset
        if rel == 0:
            name = "rest"
        elif rel == 1:
            name = "smith"
        elif rel == 2:
            name = "recall"
        elif rel == 3:
            name = "dig"
        elif rel == 4:
            name = "lift"
        else:
            name = "toke"

        try:
            choice_idx = [str(o).strip().lower() for o in rest_options].index(name)
        except ValueError:
            return "STATE"
        return f"CHOOSE {choice_idx}"

    def _shop_choose_index(self, obs_v1: JsonDict, *, section: str, item_index: int) -> int | None:
        screen_state = obs_v1.get("screen_state") or {}
        gold = int(obs_v1.get("gold", 0) or 0)

        purge_available = bool(screen_state.get("purge_available", False))
        purge_cost = screen_state.get("purge_cost")
        purge_included = purge_available and isinstance(purge_cost, int) and purge_cost <= gold

        choose_idx = 0
        if purge_included:
            if section == "purge":
                return 0
            choose_idx = 1

        cards = screen_state.get("cards") or []
        affordable_cards = [
            (i, c)
            for i, c in enumerate(cards)
            if isinstance(c, dict) and isinstance(c.get("price"), int) and c["price"] <= gold
        ]
        if section == "cards":
            count_before = sum(1 for i, _ in affordable_cards if i < item_index)
            is_item_affordable = any(i == item_index for i, _ in affordable_cards)
            if not is_item_affordable:
                return None
            return choose_idx + count_before
        choose_idx += len(affordable_cards)

        relics = screen_state.get("relics") or []
        affordable_relics = [
            (i, r)
            for i, r in enumerate(relics)
            if isinstance(r, dict) and isinstance(r.get("price"), int) and r["price"] <= gold
        ]
        if section == "relics":
            count_before = sum(1 for i, _ in affordable_relics if i < item_index)
            is_item_affordable = any(i == item_index for i, _ in affordable_relics)
            if not is_item_affordable:
                return None
            return choose_idx + count_before
        choose_idx += len(affordable_relics)

        potions = screen_state.get("potions") or []
        affordable_potions = [
            (i, p)
            for i, p in enumerate(potions)
            if isinstance(p, dict) and isinstance(p.get("price"), int) and p["price"] <= gold
        ]
        if section == "potions":
            count_before = sum(1 for i, _ in affordable_potions if i < item_index)
            is_item_affordable = any(i == item_index for i, _ in affordable_potions)
            if not is_item_affordable:
                return None
            return choose_idx + count_before

        return None

    def _log(self, record: JsonDict) -> None:
        raw = json.dumps(record, separators=(",", ":")).encode("utf-8")
        if self._log_fh is None:
            self._open_log()
        self._ensure_log_capacity(len(raw) + 1)
        if self._log_fh is None:
            return
        self._log_fh.write(raw)
        self._log_fh.write(b"\n")
        self._log_bytes += len(raw) + 1


async def _main_with_steps(steps: int) -> None:
    controller = CommModController()
    controller.send_command("ready")
    await controller.run_smoke_test(steps=int(steps))


async def _main() -> None:
    await _main_with_steps(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)


if __name__ == "__main__":
    asyncio.run(_main())
