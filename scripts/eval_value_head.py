from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))

from spirezero.network import PolicyValueNet, load_policy_value_net_state_dict
from spirezero.self_play_act1 import compute_act1_returns, play_act1_episode


def _extract_floor(obs_tensors: object) -> int | None:
    if not isinstance(obs_tensors, dict):
        return None
    gf = obs_tensors.get("global_feats")
    if gf is None:
        return None
    if isinstance(gf, np.ndarray):
        arr = gf
    elif torch.is_tensor(gf):
        arr = gf.detach().cpu().numpy()
    else:
        return None
    if arr.size < 7:
        return None
    floor_norm = float(arr.reshape(-1)[6])
    if not np.isfinite(floor_norm):
        return None
    return int(round(floor_norm * 60.0))


def _pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2:
        return 0.0
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    n = min(x.size, y.size)
    if n < 2:
        return 0.0
    x = x[:n]
    y = y[:n]
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx <= 1e-12 or sy <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--char-class", type=str, default="IRONCLAD")
    ap.add_argument("--ascension", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.97)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = PolicyValueNet().to(device)
    load_policy_value_net_state_dict(model, ckpt["model_state"], strict=True)
    model.eval()

    from spirezero.lightspeed_env import LightspeedSimEnv

    env = LightspeedSimEnv()

    all_values: list[float] = []
    all_returns: list[float] = []
    floors: list[int] = []

    band_1_8: list[float] = []
    band_12_16: list[float] = []

    floor_values: dict[int, list[float]] = {i: [] for i in range(1, 18)}
    floor_returns: dict[int, list[float]] = {i: [] for i in range(1, 18)}

    seed_base = 7 * 1_000_000 + 42
    for i in range(int(args.episodes)):
        ep = play_act1_episode(
            env=env,
            model=model,
            device=device,
            seed=int(seed_base + i),
            char_class=str(args.char_class),
            ascension=int(args.ascension),
            max_steps=int(args.max_steps),
        )
        _, returns = compute_act1_returns(ep, gamma=float(args.gamma), lam=float(args.lam))
        if not returns:
            continue

        for t, ret in zip(ep.transitions, returns, strict=False):
            v = float(t.value)
            all_values.append(v)
            all_returns.append(float(ret))
            floor = _extract_floor(t.obs_tensors)
            if floor is not None:
                floors.append(int(floor))
                if 1 <= floor <= 8:
                    band_1_8.append(v)
                if 12 <= floor <= 16:
                    band_12_16.append(v)
                if 1 <= floor <= 17:
                    floor_values[int(floor)].append(v)
                    floor_returns[int(floor)].append(float(ret))

    values_arr = np.asarray(all_values, dtype=np.float32)
    returns_arr = np.asarray(all_returns, dtype=np.float32)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "checkpoint": str(args.checkpoint),
        "episodes_requested": int(args.episodes),
        "device": str(device),
        "n_transitions": int(values_arr.size),
        "pearson_r": _pearsonr(values_arr, returns_arr),
        "value_mean": float(np.mean(values_arr)) if values_arr.size else 0.0,
        "value_std": float(np.std(values_arr)) if values_arr.size else 0.0,
        "return_mean": float(np.mean(returns_arr)) if returns_arr.size else 0.0,
        "return_std": float(np.std(returns_arr)) if returns_arr.size else 0.0,
        "v_floor_1_8_mean": float(np.mean(np.asarray(band_1_8, dtype=np.float32))) if band_1_8 else 0.0,
        "v_floor_12_16_mean": float(np.mean(np.asarray(band_12_16, dtype=np.float32))) if band_12_16 else 0.0,
        "n_floor_1_8": int(len(band_1_8)),
        "n_floor_12_16": int(len(band_12_16)),
    }

    buckets: list[dict[str, float | int]] = []
    for floor in range(1, 18):
        vs = np.asarray(floor_values.get(floor, []), dtype=np.float32)
        gs = np.asarray(floor_returns.get(floor, []), dtype=np.float32)
        if vs.size == 0 or gs.size == 0:
            buckets.append({
                "floor": int(floor),
                "n_states": 0,
                "v_mean": 0.0,
                "v_std": 0.0,
                "g_mean": 0.0,
                "g_std": 0.0,
                "abs_err": 0.0,
            })
            continue
        n = int(min(vs.size, gs.size))
        vs = vs[:n]
        gs = gs[:n]
        buckets.append({
            "floor": int(floor),
            "n_states": int(n),
            "v_mean": float(np.mean(vs)),
            "v_std": float(np.std(vs)),
            "g_mean": float(np.mean(gs)),
            "g_std": float(np.std(gs)),
            "abs_err": float(np.mean(np.abs(vs - gs))),
        })

    payload["floor_buckets"] = buckets

    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    header = "Floor  N_states  V_mean   V_std   G_mean   G_std   |V-G|"
    print(header, flush=True)
    for b in buckets:
        print(
            f"{int(b['floor']):>5}  {int(b['n_states']):>8}  "
            f"{float(b['v_mean']):>6.3f}  {float(b['v_std']):>6.3f}  "
            f"{float(b['g_mean']):>6.3f}  {float(b['g_std']):>6.3f}  "
            f"{float(b['abs_err']):>6.3f}",
            flush=True,
        )

    print("", flush=True)
    print(json.dumps({k: v for k, v in payload.items() if k != 'floor_buckets'}, indent=2), flush=True)


if __name__ == "__main__":
    main()
