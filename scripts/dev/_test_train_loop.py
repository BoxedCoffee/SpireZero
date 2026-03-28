from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from spirezero.buffer import ReplayBuffer
from spirezero.learner import train_step
from spirezero.lightspeed_env import LightspeedSimEnv
from spirezero.self_play import MCTSConfig, play_episode


def main() -> None:
    try:
        import torch
    except ImportError:
        print("torch_not_installed")
        return

    from spirezero.network import PolicyValueNet

    env = LightspeedSimEnv()
    buffer = ReplayBuffer(max_size=10_000, seed=0)

    network = PolicyValueNet()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    network.to(device)

    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-4)

    batch_size = 8
    while len(buffer) < batch_size:
        episode, _ = play_episode(
            env,
            MCTSConfig(num_simulations=10, max_steps=5, sample_actions=True, seed=123 + len(buffer)),
            network,
        )
        buffer.add_episode(episode)

    batch = buffer.sample(batch_size)

    for i in range(10):
        losses = train_step(network=network, optimizer=optimizer, batch=batch, device=device)
        print("step", i, "loss", losses.total, "p", losses.policy, "v", losses.value)


if __name__ == "__main__":
    main()
