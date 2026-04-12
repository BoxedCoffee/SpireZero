from __future__ import annotations

import os
import argparse
import pathlib
import sys
from pathlib import Path

if "--cuda-launch-blocking" in sys.argv:
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import torch.multiprocessing as mp

import threading

repo_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.distributed import actor_worker, learner_worker, make_shared_state
from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict
from spirezero.self_play import MCTSConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-launch-blocking", action="store_true")
    parser.add_argument("--single-thread-bench", action="store_true")
    parser.add_argument("--actors", type=int, default=12)
    parser.add_argument("--queue-mult", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-ratio", type=float, default=2.0)
    parser.add_argument("--buffer-size", type=int, default=5000)
    parser.add_argument("--min-buffer-size", type=int, default=1000)
    parser.add_argument("--publish-every", type=int, default=10)
    parser.add_argument("--profile-time", type=float, default=0.0)
    parser.add_argument("--profile-transitions", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--checkpoint-path", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--backup-every", type=int, default=5000)
    parser.add_argument("--init-from", type=str, default="")
    parser.add_argument("--log-dir", type=str, default="runs/run_02")
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--torch-interop-threads", type=int, default=1)
    parser.add_argument("--cosine-tmax", type=int, default=2_500_000)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--load-scheduler-state", action="store_true")
    parser.add_argument("--load-optimizer-state", action="store_true")
    parser.add_argument("--temperature-start", type=float, default=1.0)
    parser.add_argument("--temperature-end", type=float, default=0.2)
    parser.add_argument("--temperature-decay-versions", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-simulations", type=int, default=100)
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--curriculum-dir", type=str, default="")
    parser.add_argument("--curriculum-tier", type=str, default="")
    args = parser.parse_args()

    if bool(args.single_thread_bench):
        import time

        from spirezero.lightspeed_env import LightspeedSimEnv
        from spirezero.self_play import play_episode

        env = LightspeedSimEnv()
        network = PolicyValueNet().to("cpu")
        cfg = MCTSConfig(num_simulations=int(args.num_simulations), sample_actions=True, seed=123)

        start = time.perf_counter()
        episode, _ = play_episode(env, cfg, network)
        elapsed = time.perf_counter() - start
        steps = len(episode)
        sps = steps / max(elapsed, 1e-9)

        print(f"Episode time: {elapsed:.2f}s, Steps: {steps}, SPS: {sps:.2f}")
        return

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

    manager = mp.Manager()
    heartbeat = manager.dict()  # actor_id -> list[dict]

    shared_state = make_shared_state(PolicyValueNet())

    def _load_weights(path: Path) -> None:
        import torch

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
        for key, t in shared_state.items():
            if key in sd:
                t.copy_(sd[key].detach().cpu())

        if isinstance(ckpt, dict) and "version" in ckpt:
            version_counter.value = int(ckpt["version"])

    checkpoint_path = str(args.checkpoint_path)
    if checkpoint_path:
        p = Path(checkpoint_path)
        if p.exists():
            _load_weights(p)
        elif isinstance(args.init_from, str) and args.init_from.strip():
            init_p = Path(args.init_from)
            if init_p.exists():
                _load_weights(init_p)

    learner_config = {
        "batch_size": int(args.batch_size),
        "replay_ratio": float(args.replay_ratio),
        "lr": float(args.lr),
        "buffer_size": int(args.buffer_size),
        "min_buffer_size": int(args.min_buffer_size),
        "publish_every": int(args.publish_every),
        "profile_time": float(args.profile_time),
        "profile_transitions": int(args.profile_transitions),
        "checkpoint_every": int(args.checkpoint_every),
        "backup_every": int(args.backup_every),
        "checkpoint_path": checkpoint_path,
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
    }

    mcts_config = MCTSConfig(
        num_simulations=int(args.num_simulations),
        c_puct=float(args.c_puct),
        dirichlet_alpha=float(args.dirichlet_alpha),
        dirichlet_epsilon=float(args.dirichlet_epsilon),
        max_steps=int(args.max_steps),
        sample_actions=True,
        seed=0,
        curriculum_dir=str(args.curriculum_dir),
        curriculum_tier=str(args.curriculum_tier),
    )
    try:
        setattr(mcts_config, "heartbeat", heartbeat)
    except Exception:
        pass

    actors: list[mp.Process] = []
    for actor_id in range(num_actors):
        p = mp.Process(
            target=actor_worker,
            args=(
                actor_id,
                mcts_config,
                episode_queue,
                shared_state,
                version_counter,
                stop_flag,
                lock,
                float(args.temperature_start),
                float(args.temperature_end),
                int(args.temperature_decay_versions),
            ),
            daemon=True,
            name=f"actor_{actor_id}",
        )
        p.start()
        actors.append(p)
        print("Spawned actor", actor_id, "pid=", p.pid)

    def _respawn_actor(actor_id: int) -> mp.Process:
        p = mp.Process(
            target=actor_worker,
            args=(
                actor_id,
                mcts_config,
                episode_queue,
                shared_state,
                version_counter,
                stop_flag,
                lock,
                float(args.temperature_start),
                float(args.temperature_end),
                int(args.temperature_decay_versions),
            ),
            daemon=True,
            name=f"actor_{actor_id}",
        )
        p.start()
        return p

    def _monitor_actors() -> None:
        while not bool(stop_flag.value):
            for i, p in enumerate(list(actors)):
                if not p.is_alive():
                    code = p.exitcode
                    actor_id = i
                    try:
                        try:
                            hb = heartbeat.get(actor_id)
                        except Exception:
                            hb = None
                        if isinstance(hb, list) and hb:
                            print(f"[System] Heartbeat actor {actor_id}: {hb}")
                        actors[i] = _respawn_actor(actor_id)
                        print(
                            f"[System] actor {actor_id} died (exitcode={_fmt_exitcode(code)}); respawned pid={actors[i].pid}"
                        )
                    except Exception:
                        pass
            try:
                threading.Event().wait(1.0)
            except Exception:
                pass

    threading.Thread(target=_monitor_actors, daemon=True).start()

    try:
        learner_worker(
            learner_config=learner_config,
            episode_queue=episode_queue,
            shared_state=shared_state,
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
