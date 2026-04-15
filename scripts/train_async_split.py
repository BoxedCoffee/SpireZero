from __future__ import annotations

import argparse
import pathlib
import sys
from pathlib import Path

import torch.multiprocessing as mp

import threading
import time

repo_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.distributed import learner_worker, make_shared_state, split_actor_worker
from spirezero.network import PolicyValueNet
from spirezero.self_play import MCTSConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actors", type=int, default=8)
    parser.add_argument("--queue-mult", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-ratio", type=float, default=2.0)
    parser.add_argument("--buffer-size", type=int, default=5000)
    parser.add_argument("--min-buffer-size", type=int, default=1000)
    parser.add_argument("--publish-every", type=int, default=10)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--checkpoint-path", type=str, default="checkpoints/split_latest.pt")
    parser.add_argument("--backup-every", type=int, default=50)
    parser.add_argument("--strategy-init-from", type=str, required=True)
    parser.add_argument("--combat-init-from", type=str, required=True)
    parser.add_argument("--log-dir", type=str, default="runs/run_split")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--cosine-tmax", type=int, default=2_500_000)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--load-scheduler-state", action="store_true")
    parser.add_argument("--load-optimizer-state", action="store_true")
    parser.add_argument("--temperature-start", type=float, default=0.5)
    parser.add_argument("--temperature-end", type=float, default=0.5)
    parser.add_argument("--temperature-decay-versions", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-simulations", type=int, default=100)
    parser.add_argument("--c-puct", type=float, default=1.25)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--h-tgt-floor", type=float, default=0.3)
    args = parser.parse_args()

    mp.set_start_method("spawn", force=True)

    def _fmt_exitcode(code: int | None) -> str:
        if code is None:
            return "None"
        if code < 0:
            return str(code)
        return f"{code} (0x{code:08X})"

    num_actors = int(args.actors)
    episode_queue: mp.Queue = mp.Queue(maxsize=max(1, num_actors * int(args.queue_mult)))
    version_counter = mp.Value("i", 0)
    stop_flag = mp.Value("b", 0)
    lock = mp.Lock()

    combat_shared_state = make_shared_state(PolicyValueNet())

    def _load_weights(path: str) -> None:
        import torch
        from spirezero.network import load_policy_value_net_state_dict

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_sd = None
        if isinstance(ckpt, dict):
            model_sd = ckpt.get("model")
            if not isinstance(model_sd, dict):
                model_sd = ckpt.get("model_state")
        if not isinstance(model_sd, dict):
            return

        tmp_model = PolicyValueNet().to(torch.device("cpu"))
        load_policy_value_net_state_dict(tmp_model, model_sd, strict=False)
        sd = tmp_model.state_dict()
        for key, t in combat_shared_state.items():
            if key in sd:
                t.copy_(sd[key].detach().cpu())

    if args.combat_init_from:
        p = Path(args.combat_init_from)
        if p.exists():
            _load_weights(str(p))

    learner_config = {
        "batch_size": int(args.batch_size),
        "replay_ratio": float(args.replay_ratio),
        "lr": float(args.lr),
        "buffer_size": int(args.buffer_size),
        "min_buffer_size": int(args.min_buffer_size),
        "publish_every": int(args.publish_every),
        "checkpoint_every": int(args.checkpoint_every),
        "backup_every": int(args.backup_every),
        "checkpoint_path": str(args.checkpoint_path),
        "log_dir": str(args.log_dir),
        "torch_threads": int(args.torch_threads),
        "torch_interop_threads": int(args.torch_interop_threads),
        "cosine_tmax": int(args.cosine_tmax),
        "eta_min": float(args.eta_min),
        "load_scheduler_state": bool(args.load_scheduler_state),
        "load_optimizer_state": bool(args.load_optimizer_state),
        "temperature_start": float(args.temperature_start),
        "temperature_end": float(args.temperature_end),
        "temperature_decay_versions": int(args.temperature_decay_versions),
        "filter_mcts_only": True,
        "h_tgt_floor": float(args.h_tgt_floor),
    }

    mcts_config = MCTSConfig(
        num_simulations=int(args.num_simulations),
        c_puct=float(args.c_puct),
        dirichlet_alpha=float(args.dirichlet_alpha),
        dirichlet_epsilon=float(args.dirichlet_epsilon),
        max_steps=int(args.max_steps),
        sample_actions=True,
        seed=0,
    )

    def _spawn_actor(actor_id: int) -> mp.Process:
        p = mp.Process(
            target=split_actor_worker,
            args=(
                actor_id,
                mcts_config,
                episode_queue,
                combat_shared_state,
                version_counter,
                stop_flag,
            ),
            kwargs={
                "strategy_checkpoint_path": str(args.strategy_init_from),
                "lock": lock,
                "temperature_start": float(args.temperature_start),
                "temperature_end": float(args.temperature_end),
                "temperature_decay_versions": int(args.temperature_decay_versions),
            },
            daemon=True,
            name=f"split_actor_{actor_id}",
        )
        p.start()
        return p

    actors: list[mp.Process] = []
    for actor_id in range(num_actors):
        p = _spawn_actor(actor_id)
        actors.append(p)
        print("Spawned split actor", actor_id, "pid=", p.pid)

    def _monitor_actors() -> None:
        while not bool(stop_flag.value):
            for actor_id, proc in enumerate(list(actors)):
                if not proc.is_alive() and (not bool(stop_flag.value)):
                    code = proc.exitcode
                    actors[actor_id] = _spawn_actor(actor_id)
                    print(
                        f"[System] Respawned split actor {actor_id} exit={_fmt_exitcode(code)} pid={actors[actor_id].pid}",
                        flush=True,
                    )
            time.sleep(1.0)

    monitor = threading.Thread(target=_monitor_actors, daemon=True)
    monitor.start()

    try:
        learner_worker(
            learner_config=learner_config,
            episode_queue=episode_queue,
            shared_state=combat_shared_state,
            version_counter=version_counter,
            stop_flag=stop_flag,
            lock=lock,
        )
    except KeyboardInterrupt:
        stop_flag.value = 1
        print("Stopping...")
    finally:
        stop_flag.value = 1
        for p in actors:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()


if __name__ == "__main__":
    mp.freeze_support()
    main()
