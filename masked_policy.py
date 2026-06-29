"""
Action-masked recurrent policy for sb3_contrib RecurrentPPO.

sb3_contrib has no maskable recurrent PPO.  We carry the per-step action mask in
the tail of the observation vector (env constructed with append_mask=True) and
apply it to the action logits before forming the MultiCategorical distribution.
Because invalid actions get logit -1e8, the sampled action is always valid, so
the logged action equals the executed action and the policy gradient is correct
(unlike clamp-based pseudo-masking, which does not learn).

The flat mask layout (n_aircraft * n_actions) matches the concatenated
MultiCategorical logits layout exactly, so masking is a direct element-wise op.
"""

import torch as th
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy

NEG = -1e8


class MaskedRecurrentPolicy(RecurrentActorCriticPolicy):
    def __init__(self, *args, mask_len: int, **kwargs):
        self.mask_len = mask_len
        self._stashed_mask = None
        super().__init__(*args, **kwargs)

    def _stash(self, obs):
        # obs: (..., obs_dim); the last mask_len entries are the action mask
        self._stashed_mask = obs[..., -self.mask_len:]

    def _get_action_dist_from_latent(self, latent_pi):
        mean_actions = self.action_net(latent_pi)
        if self._stashed_mask is not None:
            m = self._stashed_mask
            mean_actions = th.where(m > 0.5, mean_actions, th.full_like(mean_actions, NEG))
        return self.action_dist.proba_distribution(action_logits=mean_actions)

    def forward(self, obs, lstm_states, episode_starts, deterministic=False):
        self._stash(obs)
        return super().forward(obs, lstm_states, episode_starts, deterministic)

    def evaluate_actions(self, obs, actions, lstm_states, episode_starts):
        self._stash(obs)
        return super().evaluate_actions(obs, actions, lstm_states, episode_starts)

    def get_distribution(self, obs, lstm_states, episode_starts):
        self._stash(obs)
        return super().get_distribution(obs, lstm_states, episode_starts)
