"""
Train RL fleet-management policies on VertiSim (2-vertiport scenario).

  --algo ppo      -> sb3_contrib MaskablePPO  (MLP, action masking)   == paper "pure PPO"
  --algo ppolstm  -> sb3_contrib RecurrentPPO (MLP-LSTM)              == paper "PPO+LSTM"

Logs per-episode reward / served / spill% to a CSV for the training curve.
CPU-only, parallelised across SubprocVecEnv workers (the sim, not the NN, is the
bottleneck, so GPU offers little here).
"""

import argparse
import csv
import os
import sys

# This sb3 build is patched to use `billiard` for SubprocVecEnv, whose fork
# crashes here. Shim it back to the stdlib multiprocessing (API-compatible).
import multiprocessing
import multiprocessing.context
import multiprocessing.connection
sys.modules.setdefault("billiard", multiprocessing)
sys.modules.setdefault("billiard.context", multiprocessing.context)
sys.modules.setdefault("billiard.connection", multiprocessing.connection)

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from sb3_contrib import MaskablePPO, RecurrentPPO
from sb3_contrib.common.maskable.utils import get_action_masks  # noqa: F401  (ensures masking deps load)

from rl_env import VertiSimEnv

CONFIG = "config_2vp_rl.json"


def make_env(append_mask=False):
    def _f():
        return Monitor(VertiSimEnv(CONFIG, append_mask=append_mask),
                       info_keywords=("episode_served", "episode_spill_pct",
                                      "episode_revenue", "episode_demand"))
    return _f


class CurveLogger(BaseCallback):
    """Records each finished episode's stats to a CSV."""
    def __init__(self, csv_path, append=False, verbose=0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.append = append
        self.rows = []

    def _on_training_start(self):
        if self.append and os.path.exists(self.csv_path):
            return  # continue appending to existing curve
        with open(self.csv_path, "w", newline="") as f:
            csv.writer(f).writerow(["timesteps", "ep_reward", "served", "demand",
                                    "spill_pct", "revenue"])

    def _on_step(self):
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                row = [self.num_timesteps, round(ep["r"], 2),
                       info.get("episode_served", ""), info.get("episode_demand", ""),
                       round(info.get("episode_spill_pct", 0), 2),
                       round(info.get("episode_revenue", 0), 2)]
                self.rows.append(row)
                with open(self.csv_path, "a", newline="") as f:
                    csv.writer(f).writerow(row)
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["ppo", "ppolstm"], required=True)
    p.add_argument("--steps", type=int, default=2_300_000)
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--out", default=None)
    p.add_argument("--log", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--load", default=None, help="checkpoint .zip to continue from (extends curve)")
    args = p.parse_args()

    out = args.out or f"models/{args.algo}_2vp"
    log = args.log or f"models/{args.algo}_2vp_curve.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)

    append_mask = (args.algo == "ppolstm")
    venv = SubprocVecEnv([make_env(append_mask) for _ in range(args.n_envs)])
    venv = VecMonitor(venv)

    # Hyperparameters within the paper's Optuna search space (Table tab:rl_parameters):
    # gamma=1 (undiscounted -> full credit for delayed rewards), small batch (256),
    # entropy <= 0.01, n_steps in {..,1024}, hidden/LSTM sizes in given sets.
    common = dict(n_steps=1024, batch_size=256, n_epochs=10, gamma=1.0,
                  gae_lambda=0.95, ent_coef=0.005, learning_rate=3e-4, vf_coef=0.5,
                  max_grad_norm=0.5, verbose=1, seed=args.seed,
                  device="cpu", tensorboard_log=None)

    from masked_policy import MaskedRecurrentPolicy  # noqa: F401 (needed for load)
    continuing = bool(args.load)
    if continuing:
        Algo = MaskablePPO if args.algo == "ppo" else RecurrentPPO
        model = Algo.load(args.load, env=venv, device="cpu")
        print(f"continuing from {args.load} at {model.num_timesteps} steps")
    elif args.algo == "ppo":
        model = MaskablePPO("MlpPolicy", venv,
                            policy_kwargs=dict(net_arch=[256, 256]), **common)
    else:
        n_vp = len(__import__("json").load(open(CONFIG))["network_and_demand_params"]["vertiports"])
        cfgv = __import__("json").load(open(CONFIG))["network_and_demand_params"]["vertiports"]
        n_ac = sum(v["aircraft_arrival_process"]["num_initial_aircraft_at_vertiport"] for v in cfgv.values())
        mask_len = n_ac * (n_vp + 2)
        model = RecurrentPPO(MaskedRecurrentPolicy, venv,
                             policy_kwargs=dict(net_arch=[256, 256], lstm_hidden_size=256,
                                                n_lstm_layers=1, mask_len=mask_len),
                             **common)

    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
    cb = CallbackList([
        CurveLogger(log, append=continuing),
        CheckpointCallback(save_freq=max(1, 400_000 // args.n_envs),
                           save_path=os.path.dirname(out) or ".",
                           name_prefix=os.path.basename(out) + "_ckpt"),
    ])
    model.learn(total_timesteps=args.steps, callback=cb,
                reset_num_timesteps=not continuing, progress_bar=False)
    model.save(out)
    venv.close()
    print(f"saved model -> {out}.zip ; curve -> {log}")


if __name__ == "__main__":
    main()
