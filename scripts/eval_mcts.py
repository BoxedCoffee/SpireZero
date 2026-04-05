from __future__ import annotations

import argparse
import pathlib
import statistics
import sys
import time

import numpy as np

repo_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import torch
import torch.multiprocessing as mp

from spirezero.action_mask import get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.mcts import ACTION_SPACE_SIZE, NeuralMCTS
from spirezero.network import PolicyValueNet


def _load_model(*, checkpoint_path: str, device: torch.device) -> PolicyValueNet:
    model = PolicyValueNet().to(device)

    p = pathlib.Path(checkpoint_path)
    if p.exists():
        ckpt = torch.load(p, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("model_state"), dict):
            model.load_state_dict(ckpt["model_state"], strict=False)
        elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
            model.load_state_dict(ckpt["model"], strict=False)
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=False)

    model.eval()
    return model


def _obs_v1(env: LightspeedSimEnv) -> dict[str, object]:
    if env._sim is None:
        return {}
    raw = env._sim.get_state_dict()
    return env._to_obs_v1(raw)


def _episode_eval(
    *,
    model: PolicyValueNet,
    device: torch.device,
    seed: int,
    character_class: str,
    ascension: int,
    max_steps: int,
    num_simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
) -> tuple[int, int, int]:
    env = LightspeedSimEnv()
    env.reset_tensor_v1(seed=int(seed), character_class=str(character_class), ascension=int(ascension))

    deck_ids = np.zeros((100,), dtype=np.int32)
    deck_feats = np.zeros((100, 4), dtype=np.float32)
    deck_mask = np.zeros((100,), dtype=np.bool_)
    relic_ids = np.zeros((50,), dtype=np.int32)
    relic_feats = np.zeros((50, 2), dtype=np.float32)
    relic_mask = np.zeros((50,), dtype=np.bool_)
    map_ids = np.zeros((15,), dtype=np.int32)
    map_feats = np.zeros((15, 3), dtype=np.float32)
    map_mask = np.zeros((15,), dtype=np.bool_)

    steps = 0
    while steps < int(max_steps):
        obs = _obs_v1(env)
        if env.is_terminal(obs):
            break

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        in_combat = isinstance(obs.get("combat_state"), dict)

        action: int
        root_bytes: bytes | None = None
        if in_combat:
            try:
                root_bytes = env._sim.save_state_to_bytes() if env._sim is not None else None
            except Exception:
                root_bytes = None

        if in_combat and root_bytes is not None:
            mcts = NeuralMCTS(
                sim=env._sim,
                model=model,
                c_puct=float(c_puct),
                dirichlet_alpha=float(dirichlet_alpha),
                dirichlet_epsilon=float(dirichlet_epsilon),
            )
            root = mcts.run(root_state_bytes=root_bytes, num_simulations=int(num_simulations))
            action = int(mcts.select_action(root))
        else:
            if env._sim is None:
                action = int(legal[0])
            else:
                env._sim.write_state_v2_into(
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
                with torch.no_grad():
                    logits_t, _ = model(
                        global_feats=torch.from_numpy(env._tensor_global_feats).unsqueeze(0).to(device),
                        hand_ids=torch.from_numpy(env._tensor_hand_ids.astype(np.int64)).unsqueeze(0).to(device),
                        hand_feats=torch.from_numpy(env._tensor_hand_feats).unsqueeze(0).to(device),
                        hand_mask=torch.from_numpy(env._tensor_hand_mask).unsqueeze(0).to(device),
                        monster_ids=torch.from_numpy(env._tensor_monster_ids.astype(np.int64)).unsqueeze(0).to(device),
                        monster_feats=torch.from_numpy(env._tensor_monster_feats).unsqueeze(0).to(device),
                        monster_mask=torch.from_numpy(env._tensor_monster_mask).unsqueeze(0).to(device),
                        deck_ids=torch.from_numpy(deck_ids.astype(np.int64)).unsqueeze(0).to(device),
                        deck_feats=torch.from_numpy(deck_feats).unsqueeze(0).to(device),
                        deck_mask=torch.from_numpy(deck_mask).unsqueeze(0).to(device),
                        relic_ids=torch.from_numpy(relic_ids.astype(np.int64)).unsqueeze(0).to(device),
                        relic_feats=torch.from_numpy(relic_feats).unsqueeze(0).to(device),
                        relic_mask=torch.from_numpy(relic_mask).unsqueeze(0).to(device),
                        map_ids=torch.from_numpy(map_ids.astype(np.int64)).unsqueeze(0).to(device),
                        map_feats=torch.from_numpy(map_feats).unsqueeze(0).to(device),
                        map_mask=torch.from_numpy(map_mask).unsqueeze(0).to(device),
                    )

                mask_t = torch.from_numpy(legal_mask).to(device)
                logits = logits_t[0].masked_fill(~mask_t, -1e9)
                action = int(torch.argmax(logits).item())

        if root_bytes is not None and env._sim is not None:
            try:
                env._sim.load_state_from_bytes(root_bytes)
            except Exception:
                pass

        try:
            env.step_tensor_v1(int(action))
        except Exception:
            try:
                env.step_tensor_v1(int(legal[0]))
            except Exception:
                break

        steps += 1

    obs = _obs_v1(env)
    floor = int(obs.get("floor") or 0)
    st = str(obs.get("screen_type", "")).upper()
    victory = 1 if st in {"VICTORY", "COMPLETE"} else 0
    return floor, victory, steps


def _worker(
    *,
    actor_id: int,
    checkpoint: str,
    device_str: str,
    episodes: int,
    seed_base: int,
    character_class: str,
    ascension: int,
    max_steps: int,
    num_simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    out_q: mp.Queue,
) -> None:
    device = torch.device(device_str)
    model = _load_model(checkpoint_path=checkpoint, device=device)

    floors: list[int] = []
    wins = 0
    steps_list: list[int] = []

    for i in range(int(episodes)):
        seed = int(seed_base) + 10_000_000 * int(actor_id) + int(i)
        floor, victory, steps = _episode_eval(
            model=model,
            device=device,
            seed=seed,
            character_class=character_class,
            ascension=ascension,
            max_steps=max_steps,
            num_simulations=num_simulations,
            c_puct=c_puct,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
        )
        floors.append(int(floor))
        wins += int(victory)
        steps_list.append(int(steps))

    out_q.put({"actor": int(actor_id), "floors": floors, "wins": int(wins), "steps": steps_list})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--actors", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--character-class", type=str, default="ironclad")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--num-simulations", type=int, default=100)
    ap.add_argument("--c-puct", type=float, default=2.0)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-epsilon", type=float, default=0.0)
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    if int(args.actors) > 1 and str(args.device).startswith("cuda"):
        print("Refusing multi-process CUDA eval; use --actors 1 or --device cpu", file=sys.stderr)
        return 2

    mp.set_start_method("spawn", force=True)

    total_eps = int(args.episodes)
    num_actors = max(1, min(int(args.actors), total_eps))

    counts = [total_eps // num_actors for _ in range(num_actors)]
    for i in range(total_eps % num_actors):
        counts[i] += 1

    q: mp.Queue = mp.Queue()
    procs: list[mp.Process] = []

    t0 = time.perf_counter()
    for actor_id, n_eps in enumerate(counts):
        p = mp.Process(
            target=_worker,
            kwargs={
                "actor_id": int(actor_id),
                "checkpoint": str(args.checkpoint),
                "device_str": str(args.device),
                "episodes": int(n_eps),
                "seed_base": int(args.seed),
                "character_class": str(args.character_class),
                "ascension": int(args.ascension),
                "max_steps": int(args.max_steps),
                "num_simulations": int(args.num_simulations),
                "c_puct": float(args.c_puct),
                "dirichlet_alpha": float(args.dirichlet_alpha),
                "dirichlet_epsilon": float(args.dirichlet_epsilon),
                "out_q": q,
            },
            daemon=True,
            name=f"eval_actor_{actor_id}",
        )
        p.start()
        procs.append(p)

    floors_all: list[int] = []
    steps_all: list[int] = []
    wins = 0

    for _ in range(len(procs)):
        rec = q.get()
        floors_all.extend([int(x) for x in rec.get("floors", [])])
        steps_all.extend([int(x) for x in rec.get("steps", [])])
        wins += int(rec.get("wins", 0))

    for p in procs:
        p.join(timeout=1)

    elapsed = time.perf_counter() - t0

    floors_all.sort()
    n = max(1, len(floors_all))
    mean_floor = float(sum(floors_all)) / float(n)
    max_floor = int(max(floors_all))
    p50 = int(floors_all[n // 2])
    p90 = int(floors_all[min(n - 1, int(0.9 * n))])
    win_rate = float(wins) / float(n)

    mean_steps = float(statistics.mean(steps_all)) if steps_all else 0.0

    print("EVAL_MCTS_SUMMARY")
    print("episodes", n)
    print("win_rate", f"{win_rate:.3f}")
    print("floor_mean", f"{mean_floor:.2f}")
    print("floor_p50", p50)
    print("floor_p90", p90)
    print("floor_max", max_floor)
    print("steps_mean", f"{mean_steps:.1f}")
    print("elapsed_sec", f"{elapsed:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
