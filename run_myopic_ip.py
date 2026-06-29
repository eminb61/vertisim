"""
Runner for the myopic single-period IP baseline.

Usage:
    python run_myopic_ip.py --config config_2vp_rl.json [--runs N] [--seed S] [--out results.csv]

Tracks per-episode metrics:
  - total_reward  : cumulative reward from rl_reward_tracker (uses configured reward function)
  - pax_served    : total passengers who completed trips
  - pax_spilled   : total passengers spilled (waited > max_waiting_time)
  - spill_pct     : pax_spilled / total_demand * 100
"""

import argparse
import csv
import json
import os
import time

from vertisim.instance_manager import InstanceManager
from vertisim.rl_methods.myopic_ip import MyopicIPOptimizer


def run_episode(config: dict, seed: int | None = None) -> dict:
    """Run one full episode under the myopic IP policy and return key metrics."""
    if seed is not None:
        config = dict(config)
        config["sim_params"] = dict(config["sim_params"])
        config["sim_params"]["random_seed"] = seed

    im = InstanceManager(config=config)
    im.reset()
    sim = im.sim_instance

    optimizer = MyopicIPOptimizer(config=config, sim_setup=sim.sim_setup)

    init = im.get_initial_state()
    action_mask = init["action_mask"]
    terminated = False
    truncated = False

    while not (terminated or truncated):
        actions = optimizer.solve(action_mask)
        response = im.step(actions)
        action_mask = response["action_mask"]
        terminated = response["terminated"]
        truncated = response["truncated"]

    # Collect metrics from the event saver
    sm = sim.sim_setup.system_manager
    total_demand = sm.total_demand or 0
    pax_served = sm.trip_counter_tracker or 0
    pax_spilled = total_demand - pax_served

    # Revenue-based reward (comparable to Figure 5 scale):
    # Well-performing policies have near-zero spill → rl_reward_tracker ≈ revenue.
    # Myopic IP with high spill accumulates large cumulative spill cost making
    # rl_reward_tracker deeply negative.  We report both, and use revenue_reward
    # (= pax_served × per-pax revenue) as the Figure 5–comparable metric.
    rfp = config["external_optimization_params"]["reward_function_parameters"]
    route_distance = sm.get_mission_length(sm.vertiport_ids[0], sm.vertiport_ids[1])
    per_pax_revenue = rfp["usd_pax_mile"] * route_distance + rfp["usd_base_fare"]
    revenue_reward = round(pax_served * per_pax_revenue, 2)
    sim_reward = sim.sim_setup.event_saver.rl_reward_tracker["total_reward"]

    im.close()

    return {
        "revenue_reward": revenue_reward,
        "sim_reward": round(sim_reward, 2),
        "pax_served": int(pax_served),
        "pax_spilled": int(pax_spilled),
        "total_demand": int(total_demand),
        "spill_pct": round(100.0 * pax_spilled / total_demand, 2) if total_demand > 0 else 0.0,
        "truncated": bool(truncated),
    }


def main():
    parser = argparse.ArgumentParser(description="Myopic IP baseline runner for VertiSim")
    parser.add_argument("--config", required=True, help="Path to RL-mode config JSON")
    parser.add_argument("--runs", type=int, default=1, help="Number of independent episodes")
    parser.add_argument("--seed", type=int, default=0,
                        help="Base random seed (incremented per run, default 0)")
    parser.add_argument("--out", default="myopic_ip_results.csv",
                        help="CSV output file for per-episode results")
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    assert config["sim_mode"].get("rl"), \
        "Config must have sim_mode.rl = true to use the myopic IP runner."

    all_metrics = []
    t0 = time.time()

    with open(args.out, "w", newline="") as csvfile:
        fieldnames = ["run", "seed", "revenue_reward", "sim_reward", "pax_served",
                      "pax_spilled", "total_demand", "spill_pct", "truncated"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for run_idx in range(args.runs):
            seed = args.seed + run_idx
            print(f"[run {run_idx + 1}/{args.runs}] seed={seed}", flush=True)
            metrics = run_episode(config, seed=seed)
            metrics["run"] = run_idx + 1
            metrics["seed"] = seed
            all_metrics.append(metrics)
            writer.writerow(metrics)
            csvfile.flush()
            print(f"  revenue_reward={metrics['revenue_reward']:.0f}  "
                  f"served={metrics['pax_served']}/{metrics['total_demand']}  "
                  f"spill={metrics['spill_pct']:.1f}%  "
                  f"truncated={metrics['truncated']}", flush=True)

    elapsed = time.time() - t0

    rewards = [m["revenue_reward"] for m in all_metrics]
    spills = [m["spill_pct"] for m in all_metrics]
    import statistics
    print(f"\n=== Summary ({args.runs} episodes, {elapsed:.1f}s) ===")
    print(f"  revenue_reward:  mean={statistics.mean(rewards):.0f}  "
          f"stdev={statistics.stdev(rewards) if len(rewards) > 1 else 0:.0f}  "
          f"min={min(rewards):.0f}  max={max(rewards):.0f}")
    print(f"  spill%:  mean={statistics.mean(spills):.2f}%  "
          f"stdev={statistics.stdev(spills) if len(spills) > 1 else 0:.2f}%  "
          f"min={min(spills):.2f}%  max={max(spills):.2f}%")
    print(f"  results saved to: {args.out}")


if __name__ == "__main__":
    main()
