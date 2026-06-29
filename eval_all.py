"""
Unified evaluation of all fleet-management policies on the 2-vertiport scenario,
on ONE consistent metric (daily revenue = served_pax * 17.6, and spill %),
over a fixed set of test-day seeds.

Policies: random, greedy, myopic_ip, ppo, ppolstm  (+ ip handled separately).

All policies are driven through the same VertiSimEnv so served/spill are measured
identically.  Results: per-episode CSV + mean/std summary per policy.
"""

import argparse
import csv
import sys
import multiprocessing
import multiprocessing.context
import multiprocessing.connection
sys.modules.setdefault("billiard", multiprocessing)
sys.modules.setdefault("billiard.context", multiprocessing.context)
sys.modules.setdefault("billiard.connection", multiprocessing.connection)

import numpy as np
import statistics

from rl_env import VertiSimEnv
from vertisim.rl_methods.myopic_ip import MyopicIPOptimizer

CONFIG = "config_2vp_rl.json"
PER_PAX_REVENUE = 17.6


# ---------------------------------------------------------------- policies
def make_random(env):
    rng = np.random.default_rng(12345)

    def act(obs):
        m = env._last_mask
        return [int(rng.choice(np.where(m[k] == 1)[0])) for k in range(env.n_aircraft)]
    return act


def make_greedy(env):
    """Greedy heuristic faithful to VertiSim's native make_ondemand_decision (the
    paper's VertiSimHeuristics): for each OD, dispatch a full flight only when
    some passenger will exceed the max wait within the next decision interval OR
    >= seat-capacity passengers are waiting; otherwise hold. Idle aircraft not
    dispatched charge when SoC is low. No empty repositioning (reactive greedy)."""
    cap = env.base_config["aircraft_params"]["pax"]
    target = env.base_config["aircraft_params"].get("target_soc_constant", 80)
    max_wait = env.base_config["sim_params"]["max_passenger_waiting_time"] * 1000.0
    dt = env.base_config["external_optimization_params"]["periodic_time_step"] * 1000.0

    def act(obs):
        m = env._last_mask
        sm = env.sm
        sm0 = env.im.sim_instance.sim_setup
        vid_to_idx = sm0.vertiport_id_to_index_map
        now = sm.env.now
        actions = [env.do_nothing_idx] * env.n_aircraft
        # idle, flight-capable aircraft per origin vertiport
        idle_by_vp = {v: [] for v in env.vertiport_ids}
        for k, ac in enumerate(sm.aircraft_agents.values()):
            if str(ac.status).endswith("IDLE") and m[k, :env.n_vertiports].any():
                idle_by_vp.setdefault(ac.current_vertiport_id, []).append(k)
        for origin in env.vertiport_ids:
            wr = sm0.vertiports[origin].waiting_room_stores
            for dest in env.vertiport_ids:
                if origin == dest:
                    continue
                dest_idx = vid_to_idx[dest]
                pax = list(wr[dest].items)
                while pax and idle_by_vp.get(origin):
                    imminent = any(now - p.waiting_room_arrival_time + dt > max_wait for p in pax)
                    if imminent or len(pax) >= cap:
                        chosen = next((k for k in idle_by_vp[origin] if m[k, dest_idx] == 1), None)
                        if chosen is None:
                            break
                        actions[chosen] = dest_idx
                        idle_by_vp[origin].remove(chosen)
                        pax = pax[cap:]
                    else:
                        break
        # charge idle aircraft that weren't dispatched and are below target SoC
        for k, ac in enumerate(sm.aircraft_agents.values()):
            if actions[k] == env.do_nothing_idx and m[k, env.charge_idx] == 1 and ac.soc < target:
                actions[k] = env.charge_idx
        return actions
    return act


def make_myopic(env):
    opt = MyopicIPOptimizer(config=env.base_config, sim_setup=env.im.sim_instance.sim_setup)

    def act(obs):
        return opt.solve(env._last_mask.flatten().tolist())
    return act


def make_ppo(env, model_path):
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load(model_path, device="cpu")

    def act(obs):
        mask = env.action_masks()
        a, _ = model.predict(obs, action_masks=mask, deterministic=True)
        return np.asarray(a).tolist()
    return act


def make_ppolstm(env, model_path):
    from sb3_contrib import RecurrentPPO
    import masked_policy  # noqa: F401  (registers MaskedRecurrentPolicy for unpickling)
    model = RecurrentPPO.load(model_path, device="cpu")
    state = {"lstm": None, "start": True}

    def act(obs):
        a, state["lstm"] = model.predict(
            obs, state=state["lstm"],
            episode_start=np.array([state["start"]]), deterministic=True)
        state["start"] = False
        return np.asarray(a).tolist()
    return act, state


# ---------------------------------------------------------------- runner
def run_policy(name, n_eps, model_path=None):
    import json
    cfg = json.load(open(CONFIG))
    # Eval uses the dedicated 2-vertiport demand profile (stochastic per episode =
    # independent test days), same as training.
    # Enforced-flight masking is applied only to RL/IP (the paper's method); the
    # random and greedy baselines use their own logic, so disable it for them by
    # naming an excluded algorithm.
    if name == "random":
        cfg["sim_params"]["algorithm"] = "RandomPolicy"
    elif name == "greedy":
        cfg["sim_params"]["algorithm"] = "VertiSimHeuristics"
    env = VertiSimEnv(cfg, eval_seeds=list(range(n_eps)),
                      append_mask=(name == "ppolstm"))
    lstm_state = None
    if name == "random":
        policy = make_random(env)
    elif name == "greedy":
        policy = make_greedy(env)
    elif name == "myopic_ip":
        policy = None  # built per-episode (optimizer binds to sim_setup)
    elif name == "ppo":
        policy = make_ppo(env, model_path)
    elif name == "ppolstm":
        policy, lstm_state = make_ppolstm(env, model_path)
    else:
        raise ValueError(name)

    rows = []
    for ep in range(n_eps):
        obs, _ = env.reset()
        if name == "myopic_ip":
            policy = make_myopic(env)
        if name == "greedy":
            policy = make_greedy(env)
        if lstm_state is not None:
            lstm_state["lstm"] = None
            lstm_state["start"] = True
        done = False
        while not done:
            a = policy(obs)
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        served = info["episode_served"]; demand = info["episode_demand"]
        reward = info["episode_reward_full"]  # paper: Revenue - Expenses - SpillPenalty
        rows.append((ep, served, demand,
                     round(info["episode_spill_pct"], 2), round(info["episode_revenue"], 2),
                     round(reward, 2), int(info["truncated_flag"])))
    env.close()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True,
                   choices=["random", "greedy", "myopic_ip", "ppo", "ppolstm"])
    p.add_argument("--n_eps", type=int, default=50)
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out = args.out or f"eval_{args.policy}.csv"
    rows = run_policy(args.policy, args.n_eps, args.model)

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ep", "served", "demand", "spill_pct", "revenue", "reward", "truncated"])
        w.writerows(rows)

    rew = [r[5] for r in rows]
    spill = [r[3] for r in rows]
    print(f"=== {args.policy} ({len(rows)} eps) ===")
    print(f"reward: mean={statistics.mean(rew):.0f} std={statistics.pstdev(rew):.0f} "
          f"min={min(rew):.0f} max={max(rew):.0f}")
    print(f"spill%:  mean={statistics.mean(spill):.2f} std={statistics.pstdev(spill):.2f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
