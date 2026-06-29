"""
Gymnasium wrapper around VertiSim's InstanceManager for RL training/eval.

Exposes:
  - Box observation (flattened simulator state)
  - MultiDiscrete action space ([n_actions] * n_aircraft)
  - action_masks() for sb3_contrib MaskablePPO
  - a clean, interpretable per-step reward: (served_delta - spilled_delta)

The simulator's own action mask marks CHARGE valid for full-SoC aircraft on the
initial step, which causes overcharge truncation.  We refine the mask here by
disabling CHARGE when soc > (95 - soc_increment), mirroring the sim's own
non-initial logic, and clamp any invalid action to DO_NOTHING as a safety net so
non-masking algorithms (RecurrentPPO) never trigger spurious truncation.
"""

from __future__ import annotations
import copy
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from vertisim.instance_manager import InstanceManager


def _load_config(config):
    if isinstance(config, str):
        with open(config) as f:
            return json.load(f)
    return copy.deepcopy(config)


class VertiSimEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config, seed_pool=None, eval_seeds=None, reward_scale=1.0,
                 append_mask=False):
        super().__init__()
        self.append_mask = append_mask
        self.base_config = _load_config(config)
        self.n_vertiports = len(self.base_config["network_and_demand_params"]["vertiports"])
        self.n_aircraft = sum(
            v["aircraft_arrival_process"]["num_initial_aircraft_at_vertiport"]
            for v in self.base_config["network_and_demand_params"]["vertiports"].values()
        )
        self.n_actions = self.n_vertiports + 2          # fly-to-each-vp, CHARGE, DO_NOTHING
        self.charge_idx = self.n_vertiports
        self.do_nothing_idx = self.n_vertiports + 1
        self.soc_increment = self.base_config["external_optimization_params"].get(
            "soc_increment_per_charge_event", 10)
        self.reward_scale = reward_scale

        # Seeding strategy: eval_seeds -> deterministic cycling; else random demand each episode
        self.eval_seeds = list(eval_seeds) if eval_seeds is not None else None
        self._eval_ptr = 0
        self._rng = np.random.default_rng(0)

        self.im = None
        self.sm = None
        self.vertiport_ids = None
        self._prev_served = 0
        self._prev_spilled = 0
        self._last_obs = None
        self._last_mask = None

        self.mask_len = self.n_aircraft * self.n_actions
        obs_dim = self._build_initial_and_probe_dim()
        if self.append_mask:
            obs_dim += self.mask_len
        self.observation_space = spaces.Box(low=-10.0, high=1e4, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([self.n_actions] * self.n_aircraft)

    # ------------------------------------------------------------------
    def _build_initial_and_probe_dim(self):
        # Probe one reset to learn the flattened observation dimension
        self._new_instance(seed=0)
        init = self.im.get_initial_state()
        obs = self._flatten(init["initial_state"])
        self._last_obs = obs
        self._last_mask = self._refine_mask(np.array(init["action_mask"], dtype=np.int64).reshape(
            self.n_aircraft, self.n_actions))
        self.im.close()
        self.im = None
        return obs.shape[0]

    def _new_instance(self, seed):
        cfg = copy.deepcopy(self.base_config)
        cfg["sim_params"]["random_seed"] = int(seed)
        # The shared on-disk vertiport-distance cache can momentarily race across
        # parallel workers; retry a few times before giving up.
        last_err = None
        for _ in range(5):
            try:
                self.im = InstanceManager(config=cfg)
                self.im.reset()
                self.sm = self.im.sim_instance.sim_setup.system_manager
                self.vertiport_ids = self.sm.vertiport_ids
                self.route_distance = self.sm.get_mission_length(
                    self.vertiport_ids[0], self.vertiport_ids[1])
                # Paper reward params: Revenue - Expenses - SpillPenalty
                rfp = self.base_config["external_optimization_params"]["reward_function_parameters"]
                ap = self.base_config["aircraft_params"]
                cap = ap["pax"]
                self.fare = rfp["usd_pax_mile"] * self.route_distance + rfp.get("usd_base_fare", 0.0)
                self.alpha = rfp.get("spill_penalty", 50)
                # operating (CASM) cost per flight: D * CASM * seats
                self.op_cost_per_flight = self.route_distance * rfp["usd_casm"] * cap
                # energy cost per charge event: dSoC% * battery_kWh * $/kWh (energy drawn from grid)
                soc_inc = self.base_config["external_optimization_params"]["soc_increment_per_charge_event"]
                self.energy_cost_per_charge = (soc_inc / 100.0) * ap["battery_capacity"] * rfp["usd_energy_per_kwh"]
                return
            except Exception as e:  # noqa: BLE001
                last_err = e
                try:
                    if self.im is not None:
                        self.im.close()
                except Exception:
                    pass
                self.im = None
        raise last_err

    # ------------------------------------------------------------------
    def _flatten(self, state):
        if not state or "aircraft_states" not in state:
            return self._last_obs if self._last_obs is not None else np.zeros(1, dtype=np.float32)
        vec = []
        vps = state["vertiport_states"]
        for vid in self.vertiport_ids if self.vertiport_ids else list(vps.keys()):
            v = vps[vid]
            # waiting-time bins per destination (paper's W^b_ij), normalized
            if "waiting_time_bins" in v and v["waiting_time_bins"] is not None:
                for dest in sorted(v["waiting_time_bins"].keys()):
                    vec.extend(float(b) / 10.0 for b in v["waiting_time_bins"][dest])
            # spilled passengers per destination (paper's N^spilled_ij), normalized
            if "num_spilled_passengers" in v and v["num_spilled_passengers"] is not None:
                for dest in sorted(v["num_spilled_passengers"].keys()):
                    vec.append(float(v["num_spilled_passengers"][dest]) / 20.0)
            if "num_waiting_passengers" in v and v["num_waiting_passengers"] is not None:
                for dest in sorted(v["num_waiting_passengers"].keys()):
                    vec.append(float(v["num_waiting_passengers"][dest]) / 10.0)
        acs = state["aircraft_states"]
        agents = list(self.sm.aircraft_agents.values()) if self.sm is not None else []
        vid_to_idx = self.sm.vertiport_id_to_index_map if self.sm is not None else {}
        for k in range(self.n_aircraft):
            a = acs[k] if k in acs else acs[str(k)]
            vec.append(float(a["soc"]) / 10.0)              # soc field is 0..10 -> 0..1
            vec.append(float(a["time_to_arrival"]) / 10.0)
            vec.append(float(a["flight_direction"]) / 2.0)
            # paper's location state: which vertiport an aircraft is at (on ground),
            # -1 when flying. Without this the agent can't see fleet distribution.
            loc = vid_to_idx.get(getattr(agents[k], "current_vertiport_id", None), -1) if k < len(agents) else -1
            vec.append((loc + 1.0) / max(self.n_vertiports, 1))
        vec.append(float(state.get("sim_time", 0)) / 288.0)
        return np.array(vec, dtype=np.float32)

    def _obs(self, state):
        base = self._flatten(state)
        if self.append_mask:
            return np.concatenate([base, self._last_mask.flatten().astype(np.float32)])
        return base

    def _current_socs(self):
        return np.array([a.soc for a in self.sm.aircraft_agents.values()], dtype=np.float32)

    def _refine_mask(self, mask):
        socs = self._current_socs()
        m = mask.copy()
        thresh = 95 - self.soc_increment
        for k in range(self.n_aircraft):
            if socs[k] > thresh:
                m[k, self.charge_idx] = 0
            if m[k].sum() == 0:
                m[k, self.do_nothing_idx] = 1
        return m

    def _total_spilled(self):
        # spill is tracked as cumulative spilled-passenger distance; convert to pax count
        rd = getattr(self, "route_distance", None)
        if rd:
            return self.sm.spill_distance_counter / rd
        return 0.0

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.im is not None:
            self.im.close()
        if self.eval_seeds is not None:
            ep_seed = self.eval_seeds[self._eval_ptr % len(self.eval_seeds)]
            self._eval_ptr += 1
        else:
            ep_seed = int(self._rng.integers(0, 2**31 - 1))
        self._new_instance(seed=ep_seed)
        init = self.im.get_initial_state()
        self._last_obs = self._flatten(init["initial_state"])
        self._last_mask = self._refine_mask(
            np.array(init["action_mask"], dtype=np.int64).reshape(self.n_aircraft, self.n_actions))
        self._prev_served = int(self.sm.trip_counter_tracker or 0)
        self._prev_spilled = self._total_spilled()
        self._ep_flights = 0
        self._ep_charges = 0
        return self._obs(init["initial_state"]), {}

    def action_masks(self):
        return self._last_mask.flatten().astype(bool)

    def _clamp(self, action):
        a = np.asarray(action, dtype=np.int64).copy()
        for k in range(self.n_aircraft):
            if self._last_mask[k, a[k]] == 0:
                valid = np.where(self._last_mask[k] == 1)[0]
                a[k] = self.do_nothing_idx if self._last_mask[k, self.do_nothing_idx] else int(valid[0])
        return a.tolist()

    def step(self, action):
        acts = self._clamp(action)
        # Expenses (paper): operating cost per dispatched flight + energy cost per charge
        n_flights = sum(1 for a in acts if a < self.n_vertiports)
        n_charges = sum(1 for a in acts if a == self.charge_idx)
        resp = self.im.step(acts)
        state = resp["new_state"]
        terminated = bool(resp["terminated"])
        truncated = bool(resp["truncated"])

        served = int(self.sm.trip_counter_tracker or 0)
        spilled = self._total_spilled()
        served_delta = served - self._prev_served
        spilled_delta = spilled - self._prev_spilled
        self._prev_served = served
        self._prev_spilled = spilled
        # Paper reward: Revenue - Expenses - SpillPenalty; /50 keeps it O(1)
        revenue = self.fare * served_delta
        expenses = n_flights * self.op_cost_per_flight + n_charges * self.energy_cost_per_charge
        reward = (revenue - expenses - self.alpha * spilled_delta) / 50.0 * self.reward_scale
        self._ep_flights += n_flights
        self._ep_charges += n_charges

        self._last_obs = self._flatten(state)
        if not (terminated or truncated):
            self._last_mask = self._refine_mask(
                np.array(resp["action_mask"], dtype=np.int64).reshape(self.n_aircraft, self.n_actions))
        obs = self._obs(state)

        info = {}
        if terminated or truncated:
            demand = int(self.sm.total_demand or 0)
            info["episode_served"] = served
            info["episode_demand"] = demand
            info["episode_spilled"] = demand - served
            info["episode_spill_pct"] = 100.0 * (demand - served) / demand if demand else 0.0
            info["episode_revenue"] = served * self.fare
            info["episode_flights"] = self._ep_flights
            info["episode_charges"] = self._ep_charges
            info["episode_expenses"] = (self._ep_flights * self.op_cost_per_flight
                                        + self._ep_charges * self.energy_cost_per_charge)
            # full paper reward for the figure metric
            info["episode_reward_full"] = (served * self.fare
                                           - info["episode_expenses"]
                                           - self.alpha * (demand - served))
            info["truncated_flag"] = truncated
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.im is not None:
            self.im.close()
            self.im = None

    # Drop unpicklable sim handles so SubprocVecEnv can pickle the env / its
    # bound methods (e.g. action_masks) across the worker pipe.
    def __getstate__(self):
        s = self.__dict__.copy()
        s["im"] = None
        s["sm"] = None
        return s

    def __setstate__(self, s):
        self.__dict__.update(s)
        self.im = None
        self.sm = None
