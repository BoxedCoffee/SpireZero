from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

repo_root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

import torch

from spirezero.action_mask import get_legal_action_mask
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.network import PolicyValueNet


def _load_model(*, checkpoint_path: str, device: torch.device) -> tuple[PolicyValueNet, int | None, int | None]:
    model = PolicyValueNet().to(device)

    version: int | None = None
    step: int | None = None

    p = pathlib.Path(checkpoint_path)
    if p.exists():
        ckpt = torch.load(p, map_location=device)
        if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
            model.load_state_dict(ckpt["model"], strict=False)
            if "version" in ckpt:
                version = int(ckpt["version"])
            if "step" in ckpt:
                step = int(ckpt["step"])
        elif isinstance(ckpt, dict):
            model.load_state_dict(ckpt, strict=False)

    model.eval()
    return model, version, step


def _greedy_action(
    *,
    model: PolicyValueNet,
    device: torch.device,
    env: LightspeedSimEnv,
    deck_ids: np.ndarray,
    deck_feats: np.ndarray,
    deck_mask: np.ndarray,
    relic_ids: np.ndarray,
    relic_feats: np.ndarray,
    relic_mask: np.ndarray,
    map_ids: np.ndarray,
    map_feats: np.ndarray,
    map_mask: np.ndarray,
    legal_mask: np.ndarray,
) -> int:
    if env._sim is None:
        raise RuntimeError("env._sim is None")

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
            hand_ids=torch.from_numpy(env._tensor_hand_ids).unsqueeze(0).to(device),
            hand_feats=torch.from_numpy(env._tensor_hand_feats).unsqueeze(0).to(device),
            hand_mask=torch.from_numpy(env._tensor_hand_mask).unsqueeze(0).to(device),
            monster_ids=torch.from_numpy(env._tensor_monster_ids).unsqueeze(0).to(device),
            monster_feats=torch.from_numpy(env._tensor_monster_feats).unsqueeze(0).to(device),
            monster_mask=torch.from_numpy(env._tensor_monster_mask).unsqueeze(0).to(device),
            deck_ids=torch.from_numpy(deck_ids).unsqueeze(0).to(device),
            deck_feats=torch.from_numpy(deck_feats).unsqueeze(0).to(device),
            deck_mask=torch.from_numpy(deck_mask).unsqueeze(0).to(device),
            relic_ids=torch.from_numpy(relic_ids).unsqueeze(0).to(device),
            relic_feats=torch.from_numpy(relic_feats).unsqueeze(0).to(device),
            relic_mask=torch.from_numpy(relic_mask).unsqueeze(0).to(device),
            map_ids=torch.from_numpy(map_ids).unsqueeze(0).to(device),
            map_feats=torch.from_numpy(map_feats).unsqueeze(0).to(device),
            map_mask=torch.from_numpy(map_mask).unsqueeze(0).to(device),
        )

    mask_t = torch.from_numpy(legal_mask).to(device)
    logits = logits_t[0].masked_fill(~mask_t, -1e9)
    return int(torch.argmax(logits).item())


def run_episode(
    *,
    model: PolicyValueNet,
    device: torch.device,
    seed: int,
    character_class: str,
    ascension: int,
    max_steps: int,
    verbose: bool,
) -> dict[str, object]:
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

    t0 = time.perf_counter()

    steps = 0
    obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
    last_screen = str(obs.get("screen_type", ""))

    while steps < int(max_steps):
        if env.is_terminal(obs):
            break

        legal_mask = get_legal_action_mask(obs)
        legal = legal_mask.nonzero()[0]
        if legal.size <= 0:
            break

        screen = str(obs.get("screen_type", ""))
        if verbose and screen != last_screen:
            print("screen:", screen)
            last_screen = screen

        action = _greedy_action(
            model=model,
            device=device,
            env=env,
            deck_ids=deck_ids,
            deck_feats=deck_feats,
            deck_mask=deck_mask,
            relic_ids=relic_ids,
            relic_feats=relic_feats,
            relic_mask=relic_mask,
            map_ids=map_ids,
            map_feats=map_feats,
            map_mask=map_mask,
            legal_mask=legal_mask,
        )

        env.step_tensor_v1(int(action))
        obs = env._to_obs_v1(env._sim.get_state_dict() if env._sim is not None else {})
        steps += 1

    elapsed = time.perf_counter() - t0
    floor = int(obs.get("floor") or 0)
    hp = int(obs.get("current_hp") or 0)
    st = str(obs.get("screen_type", ""))

    return {
        "steps": int(steps),
        "elapsed_s": float(elapsed),
        "sps": float(steps / max(elapsed, 1e-9)),
        "floor": int(floor),
        "hp": int(hp),
        "screen_type": st,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="checkpoints/latest.pt")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--class", dest="character_class", type=str, default="ironclad")
    parser.add_argument("--ascension", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if str(args.device).lower() == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))

    model, version, step = _load_model(checkpoint_path=str(args.checkpoint), device=device)
    print("loaded:", str(args.checkpoint), "device:", str(device), "version:", version, "step:", step)

    for ep in range(int(args.episodes)):
        summary = run_episode(
            model=model,
            device=device,
            seed=int(args.seed) + ep,
            character_class=str(args.character_class),
            ascension=int(args.ascension),
            max_steps=int(args.max_steps),
            verbose=bool(args.verbose),
        )
        print(
            "episode",
            ep,
            "steps=",
            summary["steps"],
            "sps=",
            f"{summary['sps']:.1f}",
            "floor=",
            summary["floor"],
            "hp=",
            summary["hp"],
            "end=",
            summary["screen_type"],
        )


if __name__ == "__main__":
    main()
