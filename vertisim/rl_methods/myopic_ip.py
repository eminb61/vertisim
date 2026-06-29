"""
Myopic (single-period) IP optimizer for UAM fleet management.

At each periodic decision step, solves a single-period integer program using only
currently observable demand (waiting passengers), without knowledge of future demand.
This mirrors the structure of the full-day IP from cao_fleet_2024 but restricted to
one time period — it is the "myopic rolling-horizon" baseline for the T-ITS revision.

IP formulation (per step):
  min  alpha * sum_{i,j} s_{ij}  +  beta * sum_{i,j} f_{ij}
  s.t. sum_j f_{ij}  <=  num_flyable(i)          for all i
       s_{ij} >= p_{ij} - O * f_{ij}             for all i,j
       s_{ij} >= 0,  f_{ij} in Z_>=0

where:
  f_{ij}  = integer flights dispatched from i to j this step
  s_{ij}  = spilled passengers from i to j
  p_{ij}  = waiting passengers from i to j (currently observable)
  O       = aircraft passenger capacity
  alpha   = spill penalty weight
  beta    = flight operating cost weight
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from ..aircraft.aircraft import AircraftStatus


class MyopicIPOptimizer:
    """Solves a single-period IP at each decision step and returns per-aircraft actions."""

    def __init__(self, config: Dict, sim_setup: object) -> None:
        self.config = config
        self.sim_setup = sim_setup
        self.vertiport_ids = sim_setup.vertiport_ids
        self.vid_to_idx = sim_setup.vertiport_id_to_index_map
        self.idx_to_vid = sim_setup.vertiport_index_to_id_map
        self.n_vertiports = len(self.vertiport_ids)
        self.pax_capacity = config['aircraft_params']['pax']
        self.min_reserve_soc = config['aircraft_params']['min_reserve_soc']
        self.target_soc = config['aircraft_params'].get('target_soc_constant', 80)

        rfp = config['external_optimization_params']['reward_function_parameters']
        # spill_penalty mirrors the IP objective weight alpha
        self.spill_penalty = rfp.get('spill_penalty', rfp.get('trip_reward', 100))
        # flight_cost mirrors the IP objective weight beta
        self.flight_cost = rfp.get('flight_cost', 1)

        # Action index conventions (matches vertisim action_dict)
        self.charge_idx = self.n_vertiports       # N
        self.do_nothing_idx = self.n_vertiports + 1  # N+1

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def solve(self, action_mask: List[int]) -> List[int]:
        """
        Compute per-aircraft actions using a single-period IP.

        Parameters
        ----------
        action_mask : flat list of length num_aircraft * (n_vertiports + 2)
            1 = action allowed, 0 = masked. Produced by vertisim.action_mask().

        Returns
        -------
        actions : list of int, length num_aircraft
            Per-aircraft action indices in the same format expected by vertisim.step().
        """
        sm = self.sim_setup.system_manager
        n_aircraft = len(sm.aircraft_agents)
        n_actions = self.n_vertiports + 2

        mask = np.array(action_mask, dtype=int).reshape(n_aircraft, n_actions)

        # Classify each aircraft by what it can do this step
        # flyable[vid]   = list of aircraft_ids that can fly from vid
        # chargeable[vid] = aircraft_ids that must charge (can't fly, but can charge)
        # These two sets are disjoint; all others are forced to DO_NOTHING
        flyable: Dict[str, List[int]] = {v: [] for v in self.vertiport_ids}
        chargeable: Dict[str, List[int]] = {v: [] for v in self.vertiport_ids}

        for aid, aircraft in sm.aircraft_agents.items():
            row = mask[aid]
            can_fly = row[:self.n_vertiports].any()
            can_charge = bool(row[self.charge_idx])

            if aircraft.status != AircraftStatus.IDLE:
                continue  # forced DO_NOTHING — handled by default below

            vid = aircraft.current_vertiport_id
            if vid not in self.vertiport_ids:
                continue

            if can_fly:
                flyable[vid].append(aid)
            elif can_charge and aircraft.soc < self.target_soc:
                # Only add to chargeable if the aircraft actually needs charging
                chargeable[vid].append(aid)

        # Get current waiting passengers per OD pair
        waiting_pax: Dict[Tuple[str, str], int] = {}
        for origin in self.vertiport_ids:
            wr_stores = self.sim_setup.vertiports[origin].waiting_room_stores
            for dest in self.vertiport_ids:
                if origin != dest:
                    waiting_pax[(origin, dest)] = len(wr_stores[dest].items)

        # Solve IP
        flight_plan = self._solve_ip(flyable, waiting_pax)

        # Translate IP solution → per-aircraft action list
        actions = [self.do_nothing_idx] * n_aircraft
        self._assign_flight_actions(actions, flight_plan, flyable, mask)
        self._assign_charge_actions(actions, flyable, chargeable, mask)

        return actions

    # ------------------------------------------------------------------
    # IP construction and solve
    # ------------------------------------------------------------------

    def _solve_ip(
        self,
        flyable: Dict[str, List[int]],
        waiting_pax: Dict[Tuple[str, str], int],
    ) -> Dict[Tuple[str, str], int]:
        """
        Build and solve the single-period IP.  Returns {(i,j): num_flights}.
        Falls back to all-zeros on any Gurobi error or infeasibility.
        """
        od_pairs = [
            (i, j) for i in self.vertiport_ids for j in self.vertiport_ids if i != j
        ]

        try:
            m = gp.Model("myopic_ip")
            m.setParam("OutputFlag", 0)
            m.setParam("TimeLimit", 10)
            m.setParam("LogToConsole", 0)

            # f[i,j] = flights dispatched from i to j
            f = {
                (i, j): m.addVar(
                    vtype=GRB.INTEGER,
                    lb=0,
                    ub=len(flyable[i]),
                    name=f"f_{i}_{j}",
                )
                for i, j in od_pairs
            }

            # s[i,j] = spilled passengers (continuous, non-negative)
            s = {
                (i, j): m.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"s_{i}_{j}")
                for i, j in od_pairs
            }

            # Fleet balance: total flights from i ≤ available flyable aircraft at i
            for i in self.vertiport_ids:
                total_from_i = gp.quicksum(f[i, j] for j in self.vertiport_ids if j != i)
                m.addConstr(total_from_i <= len(flyable[i]), name=f"cap_{i}")

            # Spill definition: s[i,j] ≥ p[i,j] − f[i,j] * O
            for i, j in od_pairs:
                pax = waiting_pax.get((i, j), 0)
                m.addConstr(
                    s[i, j] >= pax - f[i, j] * self.pax_capacity,
                    name=f"spill_{i}_{j}",
                )

            # Objective: minimise weighted spill + operating cost
            obj = self.spill_penalty * gp.quicksum(s[i, j] for i, j in od_pairs) + \
                  self.flight_cost * gp.quicksum(f[i, j] for i, j in od_pairs)
            m.setObjective(obj, GRB.MINIMIZE)

            m.optimize()

            if m.Status not in (GRB.OPTIMAL, GRB.TIME_LIMIT):
                return {pair: 0 for pair in od_pairs}

            return {pair: max(0, int(round(f[pair].X))) for pair in od_pairs}

        except gp.GurobiError:
            return {pair: 0 for pair in od_pairs}

    # ------------------------------------------------------------------
    # Action assignment helpers
    # ------------------------------------------------------------------

    def _assign_flight_actions(
        self,
        actions: List[int],
        flight_plan: Dict[Tuple[str, str], int],
        flyable: Dict[str, List[int]],
        mask: np.ndarray,
    ) -> None:
        """Assign fly actions to aircraft, respecting individual SoC constraints."""
        sm = self.sim_setup.system_manager

        for origin in self.vertiport_ids:
            if not flyable[origin]:
                continue

            # Sort flyable aircraft by SoC descending (highest SoC flies first)
            candidates = sorted(
                flyable[origin],
                key=lambda aid: sm.aircraft_agents[aid].soc,
                reverse=True,
            )
            assigned = set()

            for dest in self.vertiport_ids:
                if dest == origin:
                    continue
                dest_idx = self.vid_to_idx[dest]
                n_flights = flight_plan.get((origin, dest), 0)

                dispatched = 0
                for aid in candidates:
                    if aid in assigned:
                        continue
                    if dispatched >= n_flights:
                        break
                    # Respect per-aircraft SoC mask for this destination
                    if mask[aid, dest_idx] == 1:
                        actions[aid] = dest_idx
                        assigned.add(aid)
                        dispatched += 1

    def _assign_charge_actions(
        self,
        actions: List[int],
        flyable: Dict[str, List[int]],
        chargeable: Dict[str, List[int]],
        mask: np.ndarray,
    ) -> None:
        """
        Assign CHARGE to:
          - Aircraft that can only charge (low SoC, can't fly).
          - Flyable aircraft not dispatched whose SoC is below target_soc.
        Others remain DO_NOTHING.
        """
        sm = self.sim_setup.system_manager

        # Low-SoC aircraft that must charge
        for vid in self.vertiport_ids:
            for aid in chargeable[vid]:
                if mask[aid, self.charge_idx] == 1:
                    actions[aid] = self.charge_idx

        # Flyable aircraft not dispatched: charge if SoC < target_soc
        for vid in self.vertiport_ids:
            for aid in flyable[vid]:
                if actions[aid] != self.do_nothing_idx:
                    continue  # already assigned a fly action
                aircraft = sm.aircraft_agents[aid]
                if aircraft.soc < self.target_soc and mask[aid, self.charge_idx] == 1:
                    actions[aid] = self.charge_idx
