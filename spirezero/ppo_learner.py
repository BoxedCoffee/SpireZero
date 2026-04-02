"""spirezero/ppo_learner.py

PPO learner for Stage 1-2 combat curriculum training.

Loss:
    L = L_policy + c_value * L_value - c_entropy * L_entropy + c_bc * L_bc

    L_policy  = clipped PPO surrogate (importance-weighted)
    L_value   = MSE between predicted V(s) and GAE returns
    L_entropy = policy entropy bonus (prevents collapse)
    L_bc      = BC cross-entropy against heuristic teacher (annealed to 0)

The BC coefficient is annealed based on win_rate:
    c_bc = c_bc_max * max(0, 1 - win_rate / win_rate_threshold)
    = c_bc_max at 0% win rate
    = 0.0     at win_rate_threshold (default 30%)
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from spirezero.self_play_combat import Transition, compute_gae_returns, CombatEpisode


@dataclass
class PPOConfig:
    # PPO core
    lr: float = 3e-4
    clip_eps: float = 0.2
    c_value: float = 0.5
    c_entropy: float = 0.01
    gamma: float = 0.99
    lam: float = 0.95          # GAE lambda
    epochs_per_batch: int = 4  # PPO update epochs per collected batch
    minibatch_size: int = 64
    max_grad_norm: float = 0.5

    # BC heuristic annealing
    c_bc_max: float = 0.3      # BC weight at 0% win rate
    win_rate_threshold: float = 0.30  # BC weight → 0 at this win rate

    # Win rate tracking
    win_rate_window: int = 100  # rolling window for win rate estimate


class PPOLearner:
    def __init__(
        self,
        model: torch.nn.Module,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.cfg = config
        self.device = device
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=config.lr
        )

        # Win rate tracking
        self._win_history: list[int] = []
        self._win_rate: float = 0.0

        # Step counter
        self.step = 0

    @property
    def win_rate(self) -> float:
        return self._win_rate

    def record_episode(self, episode: CombatEpisode) -> None:
        """Update rolling win rate."""
        self._win_history.append(1 if episode.win else 0)
        if len(self._win_history) > self.cfg.win_rate_window:
            self._win_history.pop(0)
        self._win_rate = (
            sum(self._win_history) / len(self._win_history)
            if self._win_history else 0.0
        )

    def bc_coefficient(self) -> float:
        """BC loss weight, annealed to 0 as win rate improves."""
        ratio = min(1.0, self._win_rate / max(self.cfg.win_rate_threshold, 1e-6))
        return self.cfg.c_bc_max * max(0.0, 1.0 - ratio)

    def update(
        self, episodes: list[CombatEpisode]
    ) -> dict[str, float]:
        """
        Run PPO update on a batch of episodes.
        Returns dict of scalar losses for logging.
        """
        all_transitions: list[Transition] = []
        all_advantages: list[float] = []
        all_returns: list[float] = []

        for ep in episodes:
            if not ep.transitions:
                continue
            last_val = ep.transitions[-1].value if not ep.transitions[-1].done else 0.0
            advs, rets = compute_gae_returns(
                ep, gamma=self.cfg.gamma, lam=self.cfg.lam, last_value=last_val
            )
            all_transitions.extend(ep.transitions)
            all_advantages.extend(advs)
            all_returns.extend(rets)

        if not all_transitions:
            return {}

        return self.update_from_transitions(
            transitions=all_transitions,
            advantages=all_advantages,
            returns=all_returns,
        )

    def update_from_transitions(
        self,
        *,
        transitions: list[Transition],
        advantages: list[float],
        returns: list[float],
    ) -> dict[str, float]:
        n = len(transitions)
        if n == 0:
            return {}

        adv_arr = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        adv_std = adv_arr.std().clamp(min=1e-4)
        adv_arr = (adv_arr - adv_arr.mean()) / (adv_std + 1e-8)

        ret_arr = torch.tensor(returns, dtype=torch.float32, device=self.device)
        old_log_probs = torch.tensor(
            [t.log_prob for t in transitions],
            dtype=torch.float32, device=self.device,
        )
        actions_arr = torch.tensor(
            [t.action for t in transitions],
            dtype=torch.long, device=self.device,
        )
        heuristic_arr = torch.tensor(
            [t.heuristic_action for t in transitions],
            dtype=torch.long, device=self.device,
        )

        legal_masks = torch.stack([
            torch.from_numpy(t.legal_mask).to(self.device)
            for t in transitions
        ])

        cfg = self.cfg
        c_bc = self.bc_coefficient()

        total_losses = {
            "policy": 0.0,
            "value": 0.0,
            "entropy": 0.0,
            "bc": 0.0,
            "total": 0.0,
            "approx_kl": 0.0,
            "clip_frac": 0.0,
        }
        update_count = 0

        self.model.train()

        for _ in range(cfg.epochs_per_batch):
            indices = list(range(n))
            random.shuffle(indices)

            for start in range(0, n, cfg.minibatch_size):
                mb_idx = indices[start: start + cfg.minibatch_size]
                if len(mb_idx) == 0:
                    continue

                mb_transitions = [transitions[i] for i in mb_idx]
                try:
                    batched_tensors = _stack_obs_tensors(mb_transitions, self.device)
                except Exception:
                    continue

                policy_logits, value_pred = self.model(**batched_tensors)
                policy_logits = policy_logits.squeeze(1) if policy_logits.dim() == 3 else policy_logits
                value_pred = value_pred.squeeze(-1)

                mb_legal = legal_masks[mb_idx]
                mb_adv = adv_arr[mb_idx]
                mb_ret = ret_arr[mb_idx]
                mb_old_lp = old_log_probs[mb_idx]
                mb_actions = actions_arr[mb_idx]
                mb_heuristic = heuristic_arr[mb_idx]

                masked_logits = policy_logits.masked_fill(~mb_legal, float("-inf"))
                log_probs_all = F.log_softmax(masked_logits, dim=-1)
                probs_all = F.softmax(masked_logits, dim=-1)

                new_log_probs = log_probs_all.gather(1, mb_actions.unsqueeze(1)).squeeze(1)

                log_ratio = (new_log_probs - mb_old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                clip_mask = (ratio > (1 + cfg.clip_eps)) | (ratio < (1 - cfg.clip_eps))
                clip_frac = clip_mask.to(torch.float32).mean()
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = F.mse_loss(value_pred, mb_ret)
                entropy = -(probs_all * log_probs_all.clamp(min=-20)).sum(dim=-1).mean()

                if c_bc > 0:
                    bc_loss = F.cross_entropy(masked_logits, mb_heuristic)
                else:
                    bc_loss = torch.tensor(0.0, device=self.device)

                loss = (
                    policy_loss
                    + cfg.c_value * value_loss
                    - cfg.c_entropy * entropy
                    + c_bc * bc_loss
                )

                if not torch.isfinite(loss):
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                has_nan_grad = any(
                    p.grad is not None and not torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                )
                if has_nan_grad:
                    self.optimizer.zero_grad()
                    continue
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), cfg.max_grad_norm
                )
                self.optimizer.step()
                self.step += 1

                total_losses["policy"] += policy_loss.item()
                total_losses["value"] += value_loss.item()
                total_losses["entropy"] += entropy.item()
                total_losses["bc"] += bc_loss.item()
                total_losses["total"] += loss.item()
                total_losses["approx_kl"] += (mb_old_lp - new_log_probs).mean().item()
                total_losses["clip_frac"] += clip_frac.item()
                update_count += 1

        if update_count > 0:
            for k in total_losses:
                total_losses[k] /= update_count

        total_losses["win_rate"] = self._win_rate
        total_losses["c_bc"] = c_bc
        return total_losses


def _stack_obs_tensors(
    transitions: list[Transition],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Stack per-transition tensor dicts into a batched dict."""
    keys = transitions[0].obs_tensors.keys()
    batched: dict[str, torch.Tensor] = {}
    for key in keys:
        tensors: list[torch.Tensor] = []
        for t in transitions:
            v = t.obs_tensors[key]
            if torch.is_tensor(v):
                tensors.append(v.to(device))
            else:
                tensors.append(torch.from_numpy(v).to(device))
        # Each tensor is [1, ...] — cat along batch dim
        batched[key] = torch.cat(tensors, dim=0)
    return batched
