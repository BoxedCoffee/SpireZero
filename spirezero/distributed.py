from __future__ import annotations

import dataclasses
import collections
import queue
import os
import time
from typing import Any


def make_shared_state(model: Any) -> dict[str, Any]:
    import torch

    shared: dict[str, Any] = {}
    for key, tensor in model.state_dict().items():
        t = tensor.detach().cpu().clone()
        if isinstance(t, torch.Tensor):
            t.share_memory_()
        shared[key] = t
    return shared


def copy_weights_to_shared(model: Any, shared_state: dict[str, Any]) -> None:
    import torch

    src_state = model.state_dict()
    with torch.no_grad():
        for key, dst in shared_state.items():
            if key in src_state:
                dst.copy_(src_state[key])


def copy_weights_from_shared(model: Any, shared_state: dict[str, Any]) -> None:
    import torch

    dst_state = model.state_dict()
    with torch.no_grad():
        for key, src in shared_state.items():
            if key in dst_state:
                dst_state[key].copy_(src)


def actor_worker(
    actor_id: int,
    mcts_config: Any,
    episode_queue: Any,
    shared_state: dict[str, Any],
    version_counter: Any,
    stop_flag: Any,
    lock: Any | None = None,
    temperature_start: float = 1.0,
    temperature_end: float = 0.2,
    temperature_decay_versions: int = 10_000,
) -> None:
    import torch

    try:
        _actor_worker_impl(
            actor_id=actor_id,
            mcts_config=mcts_config,
            episode_queue=episode_queue,
            shared_state=shared_state,
            version_counter=version_counter,
            stop_flag=stop_flag,
            lock=lock,
            temperature_start=temperature_start,
            temperature_end=temperature_end,
            temperature_decay_versions=temperature_decay_versions,
        )
    except KeyboardInterrupt:
        return


def split_actor_worker(
    actor_id: int,
    mcts_config: Any,
    episode_queue: Any,
    shared_state: dict[str, Any],
    version_counter: Any,
    stop_flag: Any,
    *,
    strategy_checkpoint_path: str,
    lock: Any | None = None,
    temperature_start: float = 1.0,
    temperature_end: float = 0.2,
    temperature_decay_versions: int = 10_000,
) -> None:
    try:
        _split_actor_worker_impl(
            actor_id=actor_id,
            mcts_config=mcts_config,
            episode_queue=episode_queue,
            shared_state=shared_state,
            version_counter=version_counter,
            stop_flag=stop_flag,
            strategy_checkpoint_path=strategy_checkpoint_path,
            lock=lock,
            temperature_start=temperature_start,
            temperature_end=temperature_end,
            temperature_decay_versions=temperature_decay_versions,
        )
    except KeyboardInterrupt:
        return


def _actor_worker_impl(
    *,
    actor_id: int,
    mcts_config: Any,
    episode_queue: Any,
    shared_state: dict[str, Any],
    version_counter: Any,
    stop_flag: Any,
    lock: Any | None,
    temperature_start: float,
    temperature_end: float,
    temperature_decay_versions: int,
) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    from spirezero.lightspeed_env import LightspeedSimEnv
    from spirezero.network import PolicyValueNet
    from spirezero.self_play import play_episode
    from spirezero.self_play_mcts_combat import play_combat_episode

    suppress_engine_debug = os.environ.get("STS_SUPPRESS_ENGINE_DEBUG", "1").strip().lower() not in {"0", "false", "no"}
    if suppress_engine_debug:
        for k in (
            "STS_BRIDGE_DEBUG",
            "STS_PARITY_DEBUG_SHUFFLE",
            "STS_PARITY_DEBUG_CARD_RANDOM",
            "STS_PARITY_DEBUG_DRAW_ORDER",
            "STS_TRACE_SLIMED",
            "STS_TRACE_AI",
        ):
            os.environ.pop(k, None)

    env = LightspeedSimEnv()
    local_net = PolicyValueNet()
    local_net.to(torch.device("cpu"))
    local_net.eval()

    local_version = -1
    episode_index = 0

    os.environ.setdefault("STS_ENV_QUARANTINE", "1")
    quarantine = os.environ.get("STS_ENV_QUARANTINE", "1").strip().lower() in {"1", "true", "yes"}
    recycle_every = int(os.environ.get("STS_MCTS_RECYCLE_EVERY", os.environ.get("STS_ENV_RECYCLE_EVERY", "0") or 0) or 0)
    episodes_since_reset = 0

    print(f"[Actor {actor_id}] STS_ENV_QUARANTINE={int(quarantine)} STS_MCTS_RECYCLE_EVERY={recycle_every}", flush=True)

    hb_ring: collections.deque[dict[str, object]] = collections.deque(maxlen=5)
    heartbeat = None
    try:
        heartbeat = getattr(mcts_config, "heartbeat", None)
    except Exception:
        heartbeat = None

    def _dispose_env(old_env: LightspeedSimEnv) -> None:
        sim = getattr(old_env, "_sim", None)
        if sim is None:
            return
        for name in ("close", "shutdown", "terminate", "destroy"):
            fn = getattr(sim, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break

    def _hb_push(obs: dict[str, Any], step_idx: int) -> None:
        screen_type = str(obs.get("screen_type", "NONE")).upper()
        floor = int(obs.get("floor") or 0)
        hand_n = 0
        combat_state = obs.get("combat_state")
        if isinstance(combat_state, dict):
            hand = combat_state.get("hand")
            if isinstance(hand, list):
                hand_n = len(hand)
        encounter = None
        if isinstance(combat_state, dict):
            encounter = combat_state.get("encounter_id") or combat_state.get("encounter")
        hb_ring.append({
            "t": time.strftime("%H:%M:%S"),
            "seed": int(getattr(mcts_config, "seed", 0)),
            "ep": int(episode_index),
            "step": int(step_idx),
            "floor": int(floor),
            "screen": str(screen_type),
            "hand_n": int(hand_n),
            "encounter": encounter if isinstance(encounter, (str, int)) else None,
        })
        if heartbeat is not None:
            try:
                heartbeat[int(actor_id)] = list(hb_ring)
            except Exception:
                pass

    while not bool(stop_flag.value):
        current_version = int(version_counter.value)
        if current_version != local_version:
            if lock is None:
                copy_weights_from_shared(local_net, shared_state)
            else:
                with lock:
                    copy_weights_from_shared(local_net, shared_state)
            local_version = current_version

        seed = int(getattr(mcts_config, "seed", 0))
        cfg = mcts_config
        try:
            t = float(temperature_start)
            if int(temperature_decay_versions) > 0:
                frac = min(1.0, float(current_version) / float(int(temperature_decay_versions)))
                t = float(temperature_start) + (float(temperature_end) - float(temperature_start)) * frac
            cfg = dataclasses.replace(
                mcts_config,
                seed=seed + 10_000 * int(actor_id) + int(episode_index),
                temperature=t,
                progress=int(current_version),
            )
        except Exception:
            pass

        try:
            if recycle_every > 0 and episodes_since_reset >= recycle_every:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0
            curriculum_dir = str(getattr(cfg, "curriculum_dir", "") or "")
            curriculum_tier = str(getattr(cfg, "curriculum_tier", "") or "")
            if curriculum_dir and curriculum_tier:
                episode, metrics = play_combat_episode(
                    env,
                    cfg,
                    local_net,
                    curriculum_dir=curriculum_dir,
                    curriculum_tier=curriculum_tier,
                    heartbeat_fn=_hb_push,
                )
            else:
                episode, metrics = play_episode(env, cfg, local_net, heartbeat_fn=_hb_push)
            episodes_since_reset += 1
        except Exception:
            if quarantine:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0
            continue

        while not bool(stop_flag.value):
            try:
                episode_queue.put((episode, metrics), timeout=1.0)
                break
            except queue.Full:
                pass

        episode_index += 1


def _split_actor_worker_impl(
    *,
    actor_id: int,
    mcts_config: Any,
    episode_queue: Any,
    shared_state: dict[str, Any],
    version_counter: Any,
    stop_flag: Any,
    strategy_checkpoint_path: str,
    lock: Any | None,
    temperature_start: float,
    temperature_end: float,
    temperature_decay_versions: int,
) -> None:
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    from spirezero.lightspeed_env import LightspeedSimEnv
    from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict
    from spirezero.self_play import play_episode_split

    suppress_engine_debug = os.environ.get("STS_SUPPRESS_ENGINE_DEBUG", "1").strip().lower() not in {"0", "false", "no"}
    if suppress_engine_debug:
        for k in (
            "STS_BRIDGE_DEBUG",
            "STS_PARITY_DEBUG_SHUFFLE",
            "STS_PARITY_DEBUG_CARD_RANDOM",
            "STS_PARITY_DEBUG_DRAW_ORDER",
            "STS_TRACE_SLIMED",
            "STS_TRACE_AI",
        ):
            os.environ.pop(k, None)

    env = LightspeedSimEnv()

    combat_net = PolicyValueNet()
    combat_net.to(torch.device("cpu"))
    combat_net.eval()

    strategy_net = PolicyValueNet()
    strategy_net.to(torch.device("cpu"))
    strategy_net.eval()

    try:
        ckpt = torch.load(strategy_checkpoint_path, map_location="cpu", weights_only=False)
        model_sd = None
        if isinstance(ckpt, dict):
            model_sd = ckpt.get("model")
            if not isinstance(model_sd, dict):
                model_sd = ckpt.get("model_state")
        if isinstance(model_sd, dict):
            load_policy_value_net_state_dict(strategy_net, model_sd, strict=False)
    except Exception:
        pass

    local_version = -1
    episode_index = 0

    os.environ.setdefault("STS_ENV_QUARANTINE", "1")
    quarantine = os.environ.get("STS_ENV_QUARANTINE", "1").strip().lower() in {"1", "true", "yes"}
    recycle_every = int(os.environ.get("STS_MCTS_RECYCLE_EVERY", os.environ.get("STS_ENV_RECYCLE_EVERY", "0") or 0) or 0)
    episodes_since_reset = 0

    print(
        f"[SplitActor {actor_id}] strategy={strategy_checkpoint_path} STS_ENV_QUARANTINE={int(quarantine)} STS_MCTS_RECYCLE_EVERY={recycle_every}",
        flush=True,
    )

    hb_ring: collections.deque[dict[str, object]] = collections.deque(maxlen=5)
    heartbeat = None
    try:
        heartbeat = getattr(mcts_config, "heartbeat", None)
    except Exception:
        heartbeat = None

    def _dispose_env(old_env: LightspeedSimEnv) -> None:
        sim = getattr(old_env, "_sim", None)
        if sim is None:
            return
        for name in ("close", "shutdown", "terminate", "destroy"):
            fn = getattr(sim, name, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
                break

    def _hb_push(obs: dict[str, Any], step_idx: int) -> None:
        screen_type = str(obs.get("screen_type", "NONE")).upper()
        floor = int(obs.get("floor") or 0)
        hand_n = 0
        combat_state = obs.get("combat_state")
        if isinstance(combat_state, dict):
            hand = combat_state.get("hand")
            if isinstance(hand, list):
                hand_n = len(hand)
        encounter = None
        if isinstance(combat_state, dict):
            encounter = combat_state.get("encounter_id") or combat_state.get("encounter")
        hb_ring.append({
            "t": time.strftime("%H:%M:%S"),
            "seed": int(getattr(mcts_config, "seed", 0)),
            "ep": int(episode_index),
            "step": int(step_idx),
            "floor": int(floor),
            "screen": str(screen_type),
            "hand_n": int(hand_n),
            "encounter": encounter if isinstance(encounter, (str, int)) else None,
        })
        if heartbeat is not None:
            try:
                heartbeat[int(actor_id)] = list(hb_ring)
            except Exception:
                pass

    while not bool(stop_flag.value):
        current_version = int(version_counter.value)
        if current_version != local_version:
            if lock is None:
                copy_weights_from_shared(combat_net, shared_state)
            else:
                with lock:
                    copy_weights_from_shared(combat_net, shared_state)
            local_version = current_version

        seed = int(getattr(mcts_config, "seed", 0))
        cfg = mcts_config
        try:
            t = float(temperature_start)
            if int(temperature_decay_versions) > 0:
                frac = min(1.0, float(current_version) / float(int(temperature_decay_versions)))
                t = float(temperature_start) + (float(temperature_end) - float(temperature_start)) * frac
            cfg = dataclasses.replace(
                mcts_config,
                seed=seed + 10_000 * int(actor_id) + int(episode_index),
                temperature=t,
                progress=int(current_version),
            )
        except Exception:
            pass

        try:
            if recycle_every > 0 and episodes_since_reset >= recycle_every:
                new_env = LightspeedSimEnv()
                _dispose_env(env)
                env = new_env
                episodes_since_reset = 0

            episode, metrics = play_episode_split(
                env,
                cfg,
                strategy_network=strategy_net,
                combat_network=combat_net,
                heartbeat_fn=_hb_push,
            )
            episodes_since_reset += 1
        except Exception:
            if quarantine:
                try:
                    new_env = LightspeedSimEnv()
                    _dispose_env(env)
                    env = new_env
                    episodes_since_reset = 0
                except Exception:
                    pass
                continue
            raise

        while not bool(stop_flag.value):
            try:
                episode_queue.put((episode, metrics), timeout=1.0)
                break
            except queue.Full:
                pass

        episode_index += 1


def learner_worker(
    learner_config: Any,
    episode_queue: Any,
    shared_state: dict[str, Any],
    version_counter: Any,
    stop_flag: Any,
    lock: Any | None = None,
) -> None:
    import torch

    from torch.utils.tensorboard import SummaryWriter

    from spirezero.buffer import ReplayBuffer
    from spirezero.learner import save_checkpoint, train_step
    from spirezero.network import PolicyValueNet

    try:
        torch.set_num_threads(int(getattr(learner_config, "torch_threads", 0) or learner_config.get("torch_threads", 4)))
        torch.set_num_interop_threads(
            int(getattr(learner_config, "torch_interop_threads", 0) or learner_config.get("torch_interop_threads", 1))
        )
    except Exception:
        pass

    batch_size = int(getattr(learner_config, "batch_size", 0) or learner_config.get("batch_size", 32))
    lr = float(getattr(learner_config, "lr", 0.0) or learner_config.get("lr", 1e-4))
    max_size = int(getattr(learner_config, "buffer_size", 0) or learner_config.get("buffer_size", 200_000))
    min_buffer_size = int(getattr(learner_config, "min_buffer_size", 0) or learner_config.get("min_buffer_size", batch_size))
    min_buffer_size = max(int(batch_size), int(min_buffer_size))
    min_buffer_size = min(int(min_buffer_size), int(max_size))
    publish_every = int(
        getattr(learner_config, "publish_every", 0) or learner_config.get("publish_every", 10)
    )
    profile_time = float(getattr(learner_config, "profile_time", 0.0) or learner_config.get("profile_time", 0.0))
    profile_transitions = int(
        getattr(learner_config, "profile_transitions", 0) or learner_config.get("profile_transitions", 0)
    )
    checkpoint_every = int(
        getattr(learner_config, "checkpoint_every", 0) or learner_config.get("checkpoint_every", 500)
    )
    h_tgt_floor = float(getattr(learner_config, "h_tgt_floor", 0.0) or learner_config.get("h_tgt_floor", 0.0) or 0.0)
    backup_every = int(getattr(learner_config, "backup_every", 0) or learner_config.get("backup_every", 0))
    checkpoint_path = str(
        getattr(learner_config, "checkpoint_path", "") or learner_config.get("checkpoint_path", "checkpoints/latest.pt")
    )
    log_dir = str(getattr(learner_config, "log_dir", "") or learner_config.get("log_dir", "runs/spirezero_v1"))
    cosine_tmax = int(getattr(learner_config, "cosine_tmax", 0) or learner_config.get("cosine_tmax", 2_500_000))
    eta_min = float(getattr(learner_config, "eta_min", 0.0) or learner_config.get("eta_min", 1e-6))
    temperature_start = float(
        getattr(learner_config, "temperature_start", 0.0) or learner_config.get("temperature_start", 1.0)
    )
    temperature_end = float(
        getattr(learner_config, "temperature_end", 0.0) or learner_config.get("temperature_end", 0.2)
    )
    temperature_decay_versions = int(
        getattr(learner_config, "temperature_decay_versions", 0) or learner_config.get("temperature_decay_versions", 10_000)
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = PolicyValueNet().to(device)
    copy_weights_from_shared(model, shared_state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    from spirezero.learner import make_scheduler

    scheduler = make_scheduler(optimizer=optimizer, t_max=cosine_tmax, eta_min=eta_min) if cosine_tmax > 0 else None

    load_scheduler_state = bool(
        getattr(learner_config, "load_scheduler_state", False) or learner_config.get("load_scheduler_state", False)
    )

    load_optimizer_state = bool(
        getattr(learner_config, "load_optimizer_state", False) or learner_config.get("load_optimizer_state", False)
    )

    step = 0

    if checkpoint_path:
        import pathlib

        p = pathlib.Path(checkpoint_path)
        if p.exists():
            ckpt = torch.load(p, map_location="cpu")
            if isinstance(ckpt, dict):
                if isinstance(ckpt.get("model"), dict):
                    model.load_state_dict(ckpt["model"], strict=False)
                if load_optimizer_state and isinstance(ckpt.get("optimizer"), dict):
                    try:
                        optimizer.load_state_dict(ckpt["optimizer"])
                    except Exception:
                        pass
                elif isinstance(ckpt.get("optimizer"), dict):
                    print("[System] Loaded weights; skipping optimizer state")
                for group in optimizer.param_groups:
                    group["lr"] = float(lr)

                if load_scheduler_state and scheduler is not None and isinstance(ckpt.get("scheduler"), dict):
                    try:
                        scheduler.load_state_dict(ckpt["scheduler"])
                    except Exception:
                        pass
                if "version" in ckpt:
                    version_counter.value = int(ckpt["version"])
                if "step" in ckpt:
                    try:
                        step = int(ckpt["step"])
                    except Exception:
                        pass

            copy_weights_to_shared(model, shared_state)

    buffer = ReplayBuffer(max_size=max_size, seed=0)
    last_publish = -1
    transitions_processed = 0
    episodes_seen = 0

    recent_window = 50
    recent_floors: list[float] = []
    recent_wins: list[float] = []
    recent_act1: list[float] = []
    recent_combat_steps: list[float] = []
    recent_strat_steps: list[float] = []

    start_time = time.time()
    last_rate_t = time.perf_counter()
    last_rate_eps = 0
    last_rate_transitions = 0
    last_rate_step = int(step)

    last_episode_report_t = time.perf_counter()
    last_episode_report_eps = 0
    next_episode_report = int(recent_window)

    writer = SummaryWriter(log_dir=log_dir)
    max_idle_updates = int(os.environ.get("STS_MAX_IDLE_UPDATES", "0") or 0)
    idle_updates = 0
    skipped_updates = 0
    replay_ratio_default = float(
        getattr(learner_config, "replay_ratio", 0.0) or learner_config.get("replay_ratio", 2.0)
    )
    last_drain_transitions = 0
    last_drain_updates = 0
    drain_seconds_default = 1.0

    try:
        while not bool(stop_flag.value):
            if profile_time > 0.0 and (time.time() - start_time) >= profile_time:
                stop_flag.value = 1
                break

            if profile_transitions > 0 and int(transitions_processed) >= int(profile_transitions):
                stop_flag.value = 1
                if checkpoint_path:
                    save_checkpoint(
                        checkpoint_path,
                        network=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        version=int(version_counter.value),
                        step=step,
                    )
                break

            drained = 0
            drained_transitions = 0
            drain_seconds = drain_seconds_default
            try:
                s = os.environ.get("STS_DRAIN_SECONDS", "")
                if isinstance(s, str) and s.strip():
                    drain_seconds = float(s.strip())
            except Exception:
                drain_seconds = drain_seconds_default
            drain_seconds = float(max(0.05, min(5.0, drain_seconds)))

            drain_deadline = time.monotonic() + drain_seconds
            while time.monotonic() < drain_deadline:
                try:
                    item = episode_queue.get(timeout=0.01)
                except queue.Empty:
                    break

                metrics = None
                episode = item
                if isinstance(item, tuple) and len(item) == 2:
                    episode, metrics = item
                
                buffer.add_episode(episode)
                ep_len = len(episode)
                transitions_processed += ep_len
                drained_transitions += ep_len
                drained += 1

                if profile_transitions > 0 and int(transitions_processed) >= int(profile_transitions):
                    stop_flag.value = 1
                    break

                if isinstance(metrics, dict):
                    episodes_seen += 1
                    steps_i = float(metrics.get("steps", 0.0) or 0.0)
                    mcts_steps_i = float(metrics.get("mcts_steps", 0.0) or 0.0)
                    ratio = mcts_steps_i / max(1.0, steps_i)

                    floor_i = float(metrics.get("floor", 0.0) or 0.0)
                    victory_i = float(metrics.get("victory", 0.0) or 0.0)
                    act1_i = float(metrics.get("act1_clear", 0.0) or 0.0)
                    combat_steps_i = float(metrics.get("combat_steps", 0.0) or 0.0)
                    strat_steps_i = float(metrics.get("strat_steps", 0.0) or 0.0)
                    recent_floors.append(floor_i)
                    recent_wins.append(victory_i)
                    recent_act1.append(act1_i)
                    recent_combat_steps.append(combat_steps_i)
                    recent_strat_steps.append(strat_steps_i)
                    if len(recent_floors) > recent_window:
                        recent_floors = recent_floors[-recent_window:]
                    if len(recent_wins) > recent_window:
                        recent_wins = recent_wins[-recent_window:]
                    if len(recent_act1) > recent_window:
                        recent_act1 = recent_act1[-recent_window:]
                    if len(recent_combat_steps) > recent_window:
                        recent_combat_steps = recent_combat_steps[-recent_window:]
                    if len(recent_strat_steps) > recent_window:
                        recent_strat_steps = recent_strat_steps[-recent_window:]

                    while episodes_seen >= next_episode_report and recent_floors and recent_act1:
                        dt_eps = max(1e-6, float(time.perf_counter() - last_episode_report_t))
                        de_eps = int(episodes_seen - last_episode_report_eps)
                        eps_per_s = float(de_eps) / dt_eps
                        floor_mean = float(sum(recent_floors)) / float(len(recent_floors))
                        floor_max = float(max(recent_floors))
                        act1_pct = 100.0 * float(sum(recent_act1)) / float(len(recent_act1))
                        win_pct = 100.0 * float(sum(recent_wins)) / float(len(recent_wins)) if recent_wins else 0.0
                        combat_steps_mean = float(sum(recent_combat_steps)) / float(max(1, len(recent_combat_steps)))
                        strat_steps_mean = float(sum(recent_strat_steps)) / float(max(1, len(recent_strat_steps)))
                        print(
                            f"[Episodes] n={recent_window} floor_mean={floor_mean:.1f} "
                            f"floor_max={floor_max:.0f} act1%={act1_pct:.1f}% win%={win_pct:.1f}% eps/s={eps_per_s:.3f}",
                            flush=True,
                        )
                        print(
                            f"[Episodes] combat_steps={combat_steps_mean:.1f} strat_steps={strat_steps_mean:.1f}",
                            flush=True,
                        )
                        last_episode_report_t = time.perf_counter()
                        last_episode_report_eps = int(episodes_seen)
                        next_episode_report += int(recent_window)

                    writer.add_scalar("Episode/Floor", floor_i, episodes_seen)
                    writer.add_scalar("Episode/Steps", steps_i, episodes_seen)
                    writer.add_scalar("Episode/MCTS_Ratio", float(ratio), episodes_seen)
                    writer.add_scalar("Episode/Combat_Steps", float(combat_steps_i), episodes_seen)
                    writer.add_scalar("Episode/Strat_Steps", float(strat_steps_i), episodes_seen)
                    writer.add_scalar("Episode/Win", victory_i, episodes_seen)
                    writer.add_scalar("Episode/HP_End", float(metrics.get("hp_end", 0.0) or 0.0), episodes_seen)
                    writer.add_scalar("Episode/HP_Lost", float(metrics.get("hp_lost", 0.0) or 0.0), episodes_seen)
                    writer.add_scalar("Episode/Gold_End", float(metrics.get("gold_end", 0.0) or 0.0), episodes_seen)
                    writer.add_scalar("Episode/Terminal", float(metrics.get("terminal", 0.0) or 0.0), episodes_seen)
                    writer.add_scalar(
                        f"Episode/Floor_Mean_{recent_window}",
                        float(sum(recent_floors)) / float(max(1, len(recent_floors))),
                        episodes_seen,
                    )
                    floors_sorted = sorted(recent_floors)
                    if floors_sorted:
                        writer.add_scalar("Episode/Floor_Max_100", float(floors_sorted[-1]), episodes_seen)
                        p90_idx = min(len(floors_sorted) - 1, int(0.9 * len(floors_sorted)))
                        writer.add_scalar("Episode/Floor_P90_100", float(floors_sorted[p90_idx]), episodes_seen)
                    writer.add_scalar(
                        f"Episode/Win_Rate_{recent_window}",
                        float(sum(recent_wins)) / float(max(1, len(recent_wins))),
                        episodes_seen,
                    )

                    writer.add_scalar("Gameplay/Max_Floor", float(metrics.get("floor", 0.0) or 0.0), step)
                    writer.add_scalar("Gameplay/Episode_Steps", steps_i, step)
                    writer.add_scalar("Gameplay/MCTS_Ratio", float(ratio), step)
                    writer.add_scalar("Gameplay/Win_Rate", float(metrics.get("victory", 0.0) or 0.0), step)

            if drained > 0:
                idle_updates = 0
            else:
                idle_updates += 1

            if len(buffer) < min_buffer_size:
                if drained == 0:
                    time.sleep(0.1)
                continue

            if drained == 0 and idle_updates > max_idle_updates:
                time.sleep(0.1)
                continue

            replay_ratio = replay_ratio_default
            try:
                s = os.environ.get("STS_REPLAY_RATIO", "")
                if isinstance(s, str) and s.strip():
                    replay_ratio = float(s.strip())
            except Exception:
                replay_ratio = replay_ratio_default

            if drained_transitions > 0:
                updates = max(1, int(float(replay_ratio) * float(drained_transitions) / float(batch_size)))
            else:
                updates = 1
            updates = min(int(updates), 20)
            last_drain_transitions = int(drained_transitions)
            last_drain_updates = int(updates)

            if bool(stop_flag.value):
                if checkpoint_path:
                    save_checkpoint(
                        checkpoint_path,
                        network=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        version=int(version_counter.value),
                        step=step,
                    )
                break

            try:
                qsize = int(episode_queue.qsize())
            except Exception:
                qsize = -1

            for _ in range(int(updates)):
                batch = buffer.sample(batch_size)

                if h_tgt_floor > 0.0:
                    try:
                        import torch

                        target_pi = batch.pi
                        is_mcts = batch.is_mcts
                        tgt = target_pi / target_pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                        legal = tgt > 0
                        ent = -((tgt * torch.log(tgt + 1e-8)) * legal.to(tgt.dtype)).sum(dim=-1)
                        w = is_mcts.to(ent.dtype)
                        denom = w.sum().clamp(min=1.0)
                        h_tgt = float((ent * w).sum().detach().cpu().item() / float(denom.detach().cpu().item()))
                        writer.add_scalar("Policy/H_tgt_batch", float(h_tgt), step)
                        if h_tgt < float(h_tgt_floor):
                            skipped_updates += 1
                            writer.add_scalar("System/Skipped_Updates", float(skipped_updates), step)
                            print(f"[Learner] H_tgt={h_tgt:.4f} below floor={h_tgt_floor:.2f}, skipping update", flush=True)
                            continue
                    except Exception:
                        pass
                losses = train_step(network=model, optimizer=optimizer, batch=batch, device=device)
                if scheduler is not None:
                    scheduler.step()
                step += 1

                writer.add_scalar("Loss/Total", float(losses.total), step)
                writer.add_scalar("Loss/Policy", float(losses.policy), step)
                writer.add_scalar("Loss/Value", float(losses.value), step)
                writer.add_scalar("Policy/Entropy", float(getattr(losses, "entropy", 0.0)), step)
                writer.add_scalar("Policy/Target_Entropy", float(getattr(losses, "target_entropy", 0.0)), step)
                writer.add_scalar("Policy/KL_Target_Pred", float(getattr(losses, "kl", 0.0)), step)
                writer.add_scalar("System/QueueSize", float(qsize), step)
                writer.add_scalar("System/Buffer_Size", float(len(buffer)), step)
                writer.add_scalar("System/Episodes_Seen", float(episodes_seen), step)
                writer.add_scalar("System/Replay_Fill", float(len(buffer)) / float(max_size), step)
                writer.add_scalar("System/LR", float(optimizer.param_groups[0]["lr"]), step)
                writer.add_scalar("System/Updates_Per_Drain", float(updates), step)
                if temperature_decay_versions > 0:
                    frac = min(1.0, float(int(version_counter.value)) / float(temperature_decay_versions))
                else:
                    frac = 0.0
                tau = float(temperature_start) + (float(temperature_end) - float(temperature_start)) * float(frac)
                writer.add_scalar("System/Temperature", float(tau), step)

                now_t = time.perf_counter()
                dt = float(now_t - last_rate_t)
                if dt >= 5.0:
                    de = int(episodes_seen - last_rate_eps)
                    dtr = int(transitions_processed - last_rate_transitions)
                    ds = int(step - last_rate_step)
                    writer.add_scalar("Throughput/Episodes_per_sec", float(de) / dt, step)
                    writer.add_scalar("Throughput/Transitions_per_sec", float(dtr) / dt, step)
                    writer.add_scalar("Throughput/Learner_Steps_per_sec", float(ds) / dt, step)
                    last_rate_t = now_t
                    last_rate_eps = int(episodes_seen)
                    last_rate_transitions = int(transitions_processed)
                    last_rate_step = int(step)

                if step % 200 == 0:
                    try:
                        import psutil

                        p = psutil.Process()
                        writer.add_scalar("System/RSS_GB", float(p.memory_info().rss) / float(1024**3), step)
                        writer.add_scalar("System/CPU_Pct", float(psutil.cpu_percent()), step)
                    except Exception:
                        pass

                    try:
                        if torch.cuda.is_available():
                            writer.add_scalar(
                                "System/GPU_Mem_Allocated_GB",
                                float(torch.cuda.memory_allocated(0)) / float(1024**3),
                                step,
                            )
                            writer.add_scalar(
                                "System/GPU_Mem_Reserved_GB",
                                float(torch.cuda.memory_reserved(0)) / float(1024**3),
                                step,
                            )
                    except Exception:
                        pass

                if checkpoint_every > 0 and step % checkpoint_every == 0:
                    save_checkpoint(
                        checkpoint_path,
                        network=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        version=int(version_counter.value),
                        step=step,
                    )

                    if backup_every > 0 and step % int(backup_every) == 0:
                        import pathlib

                        base = pathlib.Path(checkpoint_path)
                        backup_dir = base.parent
                        stem = base.stem
                        suffix = base.suffix or ".pt"
                        backup_path = str(backup_dir / f"{stem}_backup_{step}{suffix}")
                        save_checkpoint(
                            backup_path,
                            network=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            version=int(version_counter.value),
                            step=step,
                        )

                if publish_every > 0 and step % publish_every == 0 and step != last_publish:
                    if lock is None:
                        copy_weights_to_shared(model, shared_state)
                        version_counter.value = int(version_counter.value) + 1
                    else:
                        with lock:
                            copy_weights_to_shared(model, shared_state)
                            version_counter.value = int(version_counter.value) + 1
                    last_publish = step

                    print(
                        "[Learner]",
                        "step=",
                        step,
                        "loss=",
                        f"{losses.total:.4f}",
                        "policy=",
                        f"{losses.policy:.4f}",
                        "value=",
                        f"{losses.value:.4f}",
                        "H_tgt=",
                        f"{getattr(losses, 'target_entropy', 0.0):.4f}",
                        "KL=",
                        f"{getattr(losses, 'kl', 0.0):.4f}",
                        "buffer=",
                        len(buffer),
                        "drain_tr=",
                        last_drain_transitions,
                        "upd=",
                        last_drain_updates,
                        "queue=",
                        qsize,
                    )
    except KeyboardInterrupt:
        if checkpoint_path:
            print(f"\n[Learner] Caught KeyboardInterrupt; saving checkpoint at step {step}...")
            save_checkpoint(
                checkpoint_path,
                network=model,
                optimizer=optimizer,
                scheduler=scheduler,
                version=int(version_counter.value),
                step=step,
            )
        raise
    finally:
        writer.flush()
        writer.close()

    elapsed = max(1e-6, time.time() - start_time)
    try:
        final_qsize = int(episode_queue.qsize())
    except Exception:
        final_qsize = -1
    print("PROFILE SUMMARY")
    print("Total Transitions Processed:", transitions_processed)
    print("Average TPS:", transitions_processed / elapsed)
    print("Final Queue Size:", final_qsize)
