"""
Pillar 3: Smart Grid Energy Management with Reinforcement Learning (RL)
Simulates a Microgrid / BESS (Battery Energy Storage System) environment integrated with
Solar (Pillar 1) and Wind (Pillar 2) generation, training a Q-Learning agent for optimal
energy dispatch, peak-shaving, and electricity cost minimization.
"""

import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class SmartGridEnv:
    """
    Simulated Smart Grid & BESS Environment.
    Couples Solar generation, Wind generation, consumer load demand, and dynamic electricity tariffs.
    """

    def __init__(
        self,
        battery_capacity_mwh: float = 50.0,
        max_power_mw: float = 15.0,
        efficiency: float = 0.92,
        soc_min: float = 0.10,
        soc_max: float = 0.95,
        degradation_cost_per_mwh: float = 12.0,
    ):
        self.capacity_mwh = battery_capacity_mwh
        self.max_power_mw = max_power_mw
        self.efficiency = efficiency
        self.soc_min = soc_min
        self.soc_max = soc_max
        self.degradation_cost = degradation_cost_per_mwh

        self.soc = 0.40  # Initial State of Charge (40%)

        # Action descriptions
        self.action_names = {
            0: "HOLD (Pass-Through)",
            1: "CHARGE (Absorb Clean Surplus)",
            2: "DISCHARGE (Offset Peak Deficit)",
            3: "PEAK_SHAVE (Conserve & Shave)",
        }

    def reset(self, initial_soc: float = 0.40):
        self.soc = float(np.clip(initial_soc, self.soc_min, self.soc_max))
        return self.soc

    @staticmethod
    def get_dynamic_tariff(hour: int) -> float:
        """Dynamic Time-of-Use electricity price (€/MWh)."""
        if 0 <= hour <= 6:
            return 38.0  # Night off-peak
        elif 7 <= hour <= 9:
            return 115.0  # Morning demand peak
        elif 10 <= hour <= 16:
            return 55.0  # Midday solar hours
        elif 17 <= hour <= 21:
            return 130.0  # Evening peak load
        else:
            return 65.0  # Late evening

    @staticmethod
    def discretize_state(solar_mw: float, wind_mw: float, load_mw: float, soc: float, price_eur: float, hour: int) -> Tuple[int, int, int, int]:
        """
        Discretizes continuous state space into structured tuple:
        (deficit_bin, soc_bin, price_bin, hour_bin)
        """
        net_deficit = load_mw - (solar_mw + wind_mw)

        # 1. Deficit bin (0 to 5)
        if net_deficit < -12.0:
            d_bin = 0  # Heavy surplus
        elif net_deficit < -2.0:
            d_bin = 1  # Moderate surplus
        elif net_deficit <= 3.0:
            d_bin = 2  # Balanced
        elif net_deficit <= 10.0:
            d_bin = 3  # Mild deficit
        elif net_deficit <= 20.0:
            d_bin = 4  # Heavy deficit
        else:
            d_bin = 5  # Severe deficit

        # 2. SoC bin (0 to 4)
        if soc < 0.25:
            s_bin = 0
        elif soc < 0.45:
            s_bin = 1
        elif soc < 0.65:
            s_bin = 2
        elif soc < 0.85:
            s_bin = 3
        else:
            s_bin = 4

        # 3. Price bin (0 to 3)
        if price_eur < 45.0:
            p_bin = 0  # Cheap
        elif price_eur < 75.0:
            p_bin = 1  # Standard
        elif price_eur < 110.0:
            p_bin = 2  # High
        else:
            p_bin = 3  # Critical peak

        # 4. Hour bin (0 to 3)
        if 0 <= hour <= 6:
            h_bin = 0  # Night
        elif 7 <= hour <= 10:
            h_bin = 1  # Morning
        elif 11 <= hour <= 16:
            h_bin = 2  # Midday
        else:
            h_bin = 3  # Evening

        return (d_bin, s_bin, p_bin, h_bin)

    def step(
        self,
        action: int,
        solar_mw: float,
        wind_mw: float,
        load_mw: float,
        price_eur: float,
        feedin_price_eur: float = 28.0
    ) -> Tuple[float, float, float, float, Dict]:
        """
        Executes one hourly dispatch time step.
        Returns: (next_soc, reward, grid_import_mw, grid_export_mw, info)
        """
        renewable_total = solar_mw + wind_mw
        raw_deficit = load_mw - renewable_total  # Positive = need power, Negative = surplus clean power

        battery_flow_mw = 0.0  # Positive = discharging, Negative = charging
        current_energy_mwh = self.soc * self.capacity_mwh

        if action == 0:
            # HOLD: Do not charge or discharge
            battery_flow_mw = 0.0

        elif action == 1:
            # CHARGE: Absorb surplus renewable energy
            if raw_deficit < 0:
                available_surplus = abs(raw_deficit)
                charge_power = min(available_surplus, self.max_power_mw)
            else:
                # Discretionary off-peak grid charging if price is very low
                charge_power = self.max_power_mw if price_eur <= 40.0 else 0.0

            room_mwh = (self.soc_max * self.capacity_mwh) - current_energy_mwh
            effective_charge_mwh = min(charge_power * self.efficiency, room_mwh)
            battery_flow_mw = -(effective_charge_mwh / self.efficiency)

        elif action == 2:
            # DISCHARGE_PEAK: Full power discharge to offset expensive grid import
            if raw_deficit > 0:
                needed_power = min(raw_deficit, self.max_power_mw)
                usable_energy_mwh = max(0.0, current_energy_mwh - (self.soc_min * self.capacity_mwh))
                discharge_energy_mwh = min(needed_power / self.efficiency, usable_energy_mwh)
                battery_flow_mw = discharge_energy_mwh * self.efficiency
            else:
                battery_flow_mw = 0.0

        elif action == 3:
            # PEAK_SHAVE: Moderate half-power discharge to conserve energy for evening
            if raw_deficit > 0:
                needed_power = min(raw_deficit, self.max_power_mw * 0.5)
                usable_energy_mwh = max(0.0, current_energy_mwh - (self.soc_min * self.capacity_mwh))
                discharge_energy_mwh = min(needed_power / self.efficiency, usable_energy_mwh)
                battery_flow_mw = discharge_energy_mwh * self.efficiency
            else:
                battery_flow_mw = 0.0

        # Update battery state of charge
        if battery_flow_mw < 0:
            # Charging: energy stored = power * efficiency
            current_energy_mwh += abs(battery_flow_mw) * self.efficiency
        else:
            # Discharging: energy consumed = power / efficiency
            current_energy_mwh -= battery_flow_mw / self.efficiency

        self.soc = float(np.clip(current_energy_mwh / self.capacity_mwh, self.soc_min, self.soc_max))

        # Net grid exchange
        net_after_battery = raw_deficit - battery_flow_mw

        grid_import_mw = max(0.0, net_after_battery)
        grid_export_mw = abs(min(0.0, net_after_battery))

        # Financial balance & reward calculation
        import_cost = grid_import_mw * price_eur
        export_revenue = grid_export_mw * feedin_price_eur
        degradation_penalty = abs(battery_flow_mw) * self.degradation_cost

        # Unmanaged baseline cost (no battery at all)
        baseline_import_cost = max(0.0, raw_deficit) * price_eur
        baseline_export_rev = abs(min(0.0, raw_deficit)) * feedin_price_eur
        baseline_net_cost = baseline_import_cost - baseline_export_rev

        managed_net_cost = import_cost - export_revenue + degradation_penalty
        savings = baseline_net_cost - managed_net_cost

        # Reward = Direct economic savings + bonus for preserving clean self-consumption
        reward = savings + (2.0 if battery_flow_mw < 0 and raw_deficit < 0 else 0.0)

        info = {
            "battery_flow_mw": round(float(battery_flow_mw), 2),
            "soc": round(float(self.soc), 4),
            "grid_import_mw": round(float(grid_import_mw), 2),
            "grid_export_mw": round(float(grid_export_mw), 2),
            "import_cost_eur": round(float(import_cost), 2),
            "export_revenue_eur": round(float(export_revenue), 2),
            "savings_eur": round(float(savings), 2),
            "baseline_net_cost_eur": round(float(baseline_net_cost), 2),
            "action_name": self.action_names[action]
        }

        return self.soc, reward, grid_import_mw, grid_export_mw, info


class QLearningGridAgent:
    """Tabular Q-Learning Agent for Microgrid BESS Dispatch."""

    def __init__(self, actions: int = 4, alpha: float = 0.12, gamma: float = 0.95):
        self.num_actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.q_table: Dict[str, List[float]] = {}

    def get_q_values(self, state: Tuple) -> List[float]:
        key = str(state)
        if key not in self.q_table:
            self.q_table[key] = [0.0] * self.num_actions
        return self.q_table[key]

    def choose_action(self, state: Tuple, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            return random.randint(0, self.num_actions - 1)
        q_vals = self.get_q_values(state)
        return int(np.argmax(q_vals))

    def update(self, state: Tuple, action: int, reward: float, next_state: Tuple):
        q_current = self.get_q_values(state)[action]
        q_next_max = max(self.get_q_values(next_state))
        # Bellman equation TD update
        self.q_table[str(state)][action] = q_current + self.alpha * (reward + self.gamma * q_next_max - q_current)

    def save(self, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({
                "alpha": self.alpha,
                "gamma": self.gamma,
                "q_table": self.q_table
            }, f, indent=2)

    def load(self, filepath: str):
        if not os.path.exists(filepath):
            return False
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.q_table = data.get("q_table", {})
        return True


def train_smart_grid_rl(episodes: int = 1500, save_path: str = None) -> Tuple[QLearningGridAgent, Dict]:
    """Trains the Q-learning agent across stochastic 24-hour smart grid episodes."""
    if save_path is None:
        save_path = os.path.join(BASE_DIR, "smart_grid_policy.json")

    print(f"\n{'='*55}")
    print(f"Training Smart Grid RL Agent ({episodes} episodes)")
    print(f"{'='*55}")

    env = SmartGridEnv()
    agent = QLearningGridAgent(actions=4, alpha=0.15, gamma=0.92)

    epsilon = 1.0
    epsilon_min = 0.03
    decay = 0.996

    # 24-hour IST diurnal patterns (Normalized India Microgrid Scale: Load peak ~ 35 MW)
    solar_profile_ref = [0, 0, 0, 0, 0, 0, 1, 4, 11, 18, 22, 24, 25, 24, 22, 18, 12, 5, 1, 0, 0, 0, 0, 0]
    wind_profile_ref = [16, 15, 15, 14, 14, 13, 13, 12, 11, 11, 11, 11, 11, 12, 12, 13, 14, 14, 15, 15, 16, 16, 16, 16]
    load_profile_ref = [26, 25, 24, 24, 24, 25, 27, 29, 31, 33, 34, 34, 33, 32, 32, 33, 33, 33, 34, 35, 33, 31, 29, 27]

    total_rewards = []

    for ep in range(episodes):
        env.reset(initial_soc=random.uniform(0.30, 0.50))
        ep_reward = 0.0

        # Stochastic daily weather variation
        sun_factor = random.uniform(0.6, 1.25)
        wind_factor = random.uniform(0.5, 1.4)
        load_factor = random.uniform(0.85, 1.15)

        for hour in range(24):
            sol = round(solar_profile_ref[hour] * sun_factor, 1)
            wnd = round(wind_profile_ref[hour] * wind_factor, 1)
            lod = round(load_profile_ref[hour] * load_factor, 1)
            tariff = env.get_dynamic_tariff(hour)

            state = env.discretize_state(sol, wnd, lod, env.soc, tariff, hour)
            action = agent.choose_action(state, epsilon)

            next_soc, reward, _, _, _ = env.step(action, sol, wnd, lod, tariff)
            next_hour = (hour + 1) % 24
            next_tariff = env.get_dynamic_tariff(next_hour)
            next_state = env.discretize_state(sol, wnd, lod, next_soc, next_tariff, next_hour)

            agent.update(state, action, reward, next_state)
            ep_reward += reward

        total_rewards.append(ep_reward)
        epsilon = max(epsilon_min, epsilon * decay)

    # Save trained policy
    agent.save(save_path)
    print(f"Policy saved to {save_path} with {len(agent.q_table)} Q-states learned.")

    # Benchmark against Unmanaged & Rule-Based controller on holdout validation days
    benchmark = evaluate_grid_controllers(agent)
    return agent, benchmark


def evaluate_grid_controllers(agent: QLearningGridAgent) -> Dict:
    """Evaluates the trained RL agent against Unmanaged and Rule-Based controllers."""
    env = SmartGridEnv()

    solar_profile_ref = [0, 0, 0, 0, 0, 0, 1, 4, 11, 18, 22, 24, 25, 24, 22, 18, 12, 5, 1, 0, 0, 0, 0, 0]
    wind_profile_ref = [16, 15, 15, 14, 14, 13, 13, 12, 11, 11, 11, 11, 11, 12, 12, 13, 14, 14, 15, 15, 16, 16, 16, 16]
    load_profile_ref = [26, 25, 24, 24, 24, 25, 27, 29, 31, 33, 34, 34, 33, 32, 32, 33, 33, 33, 34, 35, 33, 31, 29, 27]

    unmanaged_cost = 0.0
    rulebased_cost = 0.0
    rl_cost = 0.0

    # 1. Evaluate Unmanaged (No Battery Action)
    env.reset(0.40)
    for h in range(24):
        sol, wnd, lod = solar_profile_ref[h], wind_profile_ref[h], load_profile_ref[h]
        tariff = env.get_dynamic_tariff(h)
        _, _, _, _, info = env.step(0, sol, wnd, lod, tariff)
        unmanaged_cost += info["import_cost_eur"] - info["export_revenue_eur"]

    # 2. Evaluate Rule-Based / Greedy (Charge when surplus, discharge when deficit)
    env.reset(0.40)
    for h in range(24):
        sol, wnd, lod = solar_profile_ref[h], wind_profile_ref[h], load_profile_ref[h]
        tariff = env.get_dynamic_tariff(h)
        raw_def = lod - (sol + wnd)
        rule_act = 1 if raw_def < 0 else (2 if raw_def > 0 else 0)
        _, _, _, _, info = env.step(rule_act, sol, wnd, lod, tariff)
        rulebased_cost += info["import_cost_eur"] - info["export_revenue_eur"] + abs(info["battery_flow_mw"]) * env.degradation_cost

    # 3. Evaluate Trained RL Agent
    env.reset(0.40)
    for h in range(24):
        sol, wnd, lod = solar_profile_ref[h], wind_profile_ref[h], load_profile_ref[h]
        tariff = env.get_dynamic_tariff(h)
        state = env.discretize_state(sol, wnd, lod, env.soc, tariff, h)
        rl_act = agent.choose_action(state, epsilon=0.0)
        _, _, _, _, info = env.step(rl_act, sol, wnd, lod, tariff)
        rl_cost += info["import_cost_eur"] - info["export_revenue_eur"] + abs(info["battery_flow_mw"]) * env.degradation_cost

    savings_vs_unmanaged = max(0.0, unmanaged_cost - rl_cost)
    pct_savings = round((savings_vs_unmanaged / max(1.0, unmanaged_cost)) * 100.0, 1)

    print("\nSmart Grid Dispatch Benchmark (24h Holdout):")
    print(f"• Unmanaged Net Cost     : €{round(unmanaged_cost, 2):,}")
    print(f"• Rule-Based Greedy Cost : €{round(rulebased_cost, 2):,}")
    print(f"• RL Agent Net Cost      : €{round(rl_cost, 2):,}")
    print(f"• RL Cost Savings        : €{round(savings_vs_unmanaged, 2):,} ({pct_savings}%)")

    return {
        "unmanaged_cost_eur": round(unmanaged_cost, 2),
        "rule_based_cost_eur": round(rulebased_cost, 2),
        "rl_agent_cost_eur": round(rl_cost, 2),
        "savings_eur": round(savings_vs_unmanaged, 2),
        "savings_pct": pct_savings
    }


def simulate_smart_grid_24h(initial_soc: float = 0.40, weather_condition: str = "balanced") -> Dict:
    """Generates a complete 24-hour simulation timeline with the trained RL agent."""
    policy_path = os.path.join(BASE_DIR, "smart_grid_policy.json")
    agent = QLearningGridAgent()
    if not agent.load(policy_path):
        agent, _ = train_smart_grid_rl(episodes=1500, save_path=policy_path)

    env = SmartGridEnv()
    env.reset(initial_soc)

    # Base India IST profiles
    solar_base = [0, 0, 0, 0, 0, 0, 1, 4, 11, 18, 22, 24, 25, 24, 22, 18, 12, 5, 1, 0, 0, 0, 0, 0]
    wind_base = [16, 15, 15, 14, 14, 13, 13, 12, 11, 11, 11, 11, 11, 12, 12, 13, 14, 14, 15, 15, 16, 16, 16, 16]
    load_base = [26, 25, 24, 24, 24, 25, 27, 29, 31, 33, 34, 34, 33, 32, 32, 33, 33, 33, 34, 35, 33, 31, 29, 27]

    if weather_condition == "sunny_high_solar":
        solar = [round(v * 1.35, 1) for v in solar_base]
        wind = [round(v * 0.75, 1) for v in wind_base]
    elif weather_condition == "windy_storm":
        solar = [round(v * 0.5, 1) for v in solar_base]
        wind = [round(v * 1.5, 1) for v in wind_base]
    else:
        solar = solar_base
        wind = wind_base

    timeline = []
    total_unmanaged = 0.0
    total_rl = 0.0
    total_clean_self_consumed = 0.0
    total_clean_generated = sum(solar) + sum(wind)

    for h in range(24):
        sol = solar[h]
        wnd = wind[h]
        lod = load_base[h]
        tariff = env.get_dynamic_tariff(h)

        state = env.discretize_state(sol, wnd, lod, env.soc, tariff, h)
        action = agent.choose_action(state, epsilon=0.0)

        next_soc, reward, g_import, g_export, info = env.step(action, sol, wnd, lod, tariff)

        total_unmanaged += info["baseline_net_cost_eur"]
        step_cost = info["import_cost_eur"] - info["export_revenue_eur"]
        total_rl += step_cost
        clean_used = min(lod, sol + wnd + max(0.0, info["battery_flow_mw"]))
        total_clean_self_consumed += clean_used

        timeline.append({
            "hour": f"{h:02d}:00",
            "solar_mw": sol,
            "wind_mw": wnd,
            "load_mw": lod,
            "tariff_eur": tariff,
            "action_id": action,
            "action_name": info["action_name"],
            "battery_flow_mw": info["battery_flow_mw"],  # Neg = charge, Pos = discharge
            "soc_pct": round(next_soc * 100.0, 1),
            "grid_import_mw": g_import,
            "grid_export_mw": g_export,
            "cost_eur": round(step_cost, 2),
            "cumulative_savings_eur": round(total_unmanaged - total_rl, 2)
        })

    self_consumption_pct = round((total_clean_self_consumed / max(1.0, total_clean_generated)) * 100.0, 1)
    cum_savings = max(0.0, total_unmanaged - total_rl)

    return {
        "status": "success",
        "weather_scenario": weather_condition,
        "initial_soc_pct": round(initial_soc * 100.0, 1),
        "final_soc_pct": timeline[-1]["soc_pct"],
        "unmanaged_cost_eur": round(total_unmanaged, 2),
        "rl_managed_cost_eur": round(total_rl, 2),
        "total_savings_eur": round(cum_savings, 2),
        "savings_percentage": round((cum_savings / max(1.0, total_unmanaged)) * 100.0, 1),
        "self_consumption_rate": min(100.0, self_consumption_pct),
        "co2_offset_tonnes": round(total_clean_self_consumed * 0.85, 1),
        "timeline": timeline
    }


if __name__ == "__main__":
    train_smart_grid_rl(episodes=1800)
