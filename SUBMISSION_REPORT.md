# DRL Assignment 1 — Submission Report
**BITS Pilani WILP | Deep Reinforcement Learning**
**Group:** 93 | **Submission Files:** Team_93_MAB_CarePath.ipynb · Team_93_DP_SkyRelief.ipynb

---

## Part 1: Multi-Armed Bandit — Adaptive Treatment Recommendation System

### Dataset Configuration (Group 93)

| Parameter | Formula | Value |
|-----------|---------|-------|
| Group number G | — | 93 |
| Number of medicines K | (G mod 3) + 5 | **5** |
| Seed | random.seed(G), np.random.seed(G) | 93 |
| Total patients | — | 1000 |

**Hidden success probabilities:**

| Medicine | Formula P_i | Value | Note |
|----------|------------|-------|------|
| 0 | 0.4 + ((93+0) mod 6) × 0.07 | 0.61 | |
| 1 | 0.4 + ((93+1) mod 6) × 0.07 | 0.68 | |
| 2 | 0.4 + ((93+2) mod 6) × 0.07 | **0.75** | TRUE BEST |
| 3 | 0.4 + ((93+3) mod 6) × 0.07 | 0.40 | |
| 4 | 0.4 + ((93+4) mod 6) × 0.07 | 0.47 | |

**First 10 patient records:**

| patient_id | severity_score |
|-----------|---------------|
| 0 | 1 |
| 1 | 2 |
| 2 | 3 |
| 3 | 4 |
| 4 | 5 |
| 5 | 1 |
| 6 | 2 |
| 7 | 3 |
| 8 | 4 |
| 9 | 5 |

Severity cycles deterministically: `severity = (patient_id mod 5) + 1`
Utility formula: `utility_score = clinical_outcome × (1 − severity/10)`

---

### Task 2: Immediate Exploitation Strategy

**Policy:** Round-robin exploration across all K arms for the first K × 10 = 50 patients, then permanently exploit the arm with the highest empirical success rate.

| Metric | Value |
|--------|-------|
| Final cumulative reward | **518.60** |
| Medicine locked onto | Medicine 2 (correct — true best arm) |
| Selections | [10, 10, 960, 10, 10] |
| Estimated success rates | [0.40, 0.70, 0.754, 0.20, 0.40] |
| Convergence patient | 37 |

---

### Task 3: Epsilon-Greedy (Controlled Clinical Trial)

**Policy:** With probability ε → explore randomly; with probability (1−ε) → exploit best known arm.

| ε | Final Reward | Selections | Convergence |
|---|-------------|-----------|-------------|
| 1% | 461.10 | [1, 960, 3, 4, 32] | **Never** (locked on suboptimal arm 1) |
| 10% | 497.40 | [32, 170, 750, 22, 26] | Patient 72 |
| 50% | 470.30 | [98, 91, 613, 97, 101] | Patient 143 |

**Analysis:** ε=1% is fragile — it locked onto Medicine 1 (P=0.68) after an unlucky warmup and never recovered, demonstrating the risk of near-zero exploration. ε=10% provides the best balance. ε=50% over-explores, wasting patients on random arm choices.

---

### Task 4: UCB1 (Confidence-Based Strategy)

**Policy:** `UCB_score_i = P̂_i + √(2 ln(t) / N_i)` — arms with fewer observations receive a confidence bonus that shrinks as evidence accumulates.

| Metric | Value |
|--------|-------|
| Final cumulative reward | **478.00** |
| Selections | [128, 251, 517, 37, 67] |
| Estimated success rates | [0.586, 0.681, 0.754, 0.297, 0.463] |
| Convergence patient | 668 |

UCB1 identifies Medicine 2 as best (highest estimated rate 0.754) with no hyperparameter tuning, and provides O(ln n) regret guarantees.

---

### Task 5: Comparative Analysis

**Results table (1000 patients, Group 93):**

| Strategy | Final Reward | Converged At | Best Arm Found |
|----------|-------------|-------------|----------------|
| Immediate Exploitation | **518.60** | Patient 37 | Yes (Medicine 2) |
| Epsilon-Greedy (ε=10%) | 497.40 | Patient 72 | Yes (Medicine 2) |
| Epsilon-Greedy (ε=50%) | 470.30 | Patient 143 | Yes (Medicine 2) |
| UCB1 | 478.00 | Patient 668 | Yes (Medicine 2) |
| Epsilon-Greedy (ε=1%) | 461.10 | Never | No (stuck on Medicine 1) |

**Analysis Questions:**

**Q1. Highest cumulative reward after 1000 patients?**
Immediate Exploitation (518.60). It exploited Medicine 2 for ~950 patients after a lucky warmup, accumulating reward efficiently. However, this result is seed-dependent — a different random seed could cause it to lock onto a wrong arm permanently.

**Q2. Fastest identification of the best medicine?**
Immediate Exploitation converged at patient 37. Among principled ongoing strategies, Epsilon-Greedy ε=10% converged next (patient 72). Epsilon-Greedy ε=1% never converged — it locked onto the suboptimal Medicine 1 and had no mechanism to escape.

**Q3. Most stable performance?**
UCB1 and Immediate Exploitation (post-warmup phase) show the most stable cumulative reward trajectories. UCB1's confidence bounds ensure exploration frequency decreases automatically as evidence accumulates. Epsilon-Greedy ε=50% is the most erratic — half of all patients receive a random arm regardless of evidence.

**Q4. Recommended strategy for real-world hospital deployment?**
**UCB1** is the recommended strategy. While Immediate Exploitation achieved the highest reward in this run, it relies on a lucky 50-patient warmup — a different random seed could permanently lock onto a suboptimal medicine with no recovery mechanism. UCB1:
- Requires no hand-tuned hyperparameter (unlike ε-greedy which needs ε calibrated)
- Provides provable O(ln n) regret guarantees
- Automatically reduces exploration as clinical evidence grows
- Ethically treats most patients with the best-known medicine while still refining knowledge

**Summary:** Across 1000 simulated patients, Immediate Exploitation achieved the highest cumulative reward (518.6) by locking onto Medicine 2 (P=0.75) at patient 37 after a fortunate warmup phase; however, its lack of a recovery mechanism makes it fragile — demonstrated by ε=1%, which locked onto a suboptimal arm and never recovered (reward 461.1). Epsilon-Greedy ε=10% provided a robust balance (497.4, convergence at patient 72), while ε=50% over-explored (470.3). UCB1 converged latest (patient 668) but delivered a smooth trajectory (478.0) with theoretical guarantees. For real-world hospital deployment, UCB1 is recommended: it is hyperparameter-free, mathematically proven to minimise regret, and self-calibrates exploration as clinical evidence accumulates.

---

## Part 2: Dynamic Programming — Autonomous Drone Rescue

### Environment Configuration (Group 93)

Last digit of Group 93 = **3** (falls in range 0–4).

| Parameter | Rule | Value |
|-----------|------|-------|
| Grid size | last digit 0–4 → 5×5 | **5 × 5** |
| Max battery | last digit 3 (odd) → 15 | **15 units** |
| Max steps | 5×5 grid | **50 steps** |
| Wind probability | last digit 0–4 → 20% | **20%** |
| Rescue targets | 5×5 configuration | **2** |
| Charging stations | 5×5 configuration | **1** |
| Danger zones | 5×5 configuration | **3** |
| Blocked cells | 5×5 configuration | **2** |
| Wind zones | same count as blocked | **2** |

**Grid layout (generated from seed = 93 × 97 + 13 = 9034):**

```
S F X R F
F C W F D
F F F F W
F F F R F
X D F F D
```

| Symbol | Position(s) | Meaning |
|--------|------------|---------|
| S | (0,0) | Start — always top-left |
| R | (0,3), (3,3) | Rescue targets (+20 reward each) |
| C | (1,1) | Charging station (+5 first visit; full recharge on entry) |
| D | (1,4), (4,1), (4,4) | Danger zones (−10 reward, episode continues) |
| W | (1,2), (2,4) | Wind zones (20% directional disturbance) |
| X | (0,2), (4,0) | Blocked cells (drone bounces back, costs 1 battery) |
| F | remaining | Free/safe cells (−1 reward per move) |

**Starting battery:** 15 units. Battery = 0 → episode terminates (−20 penalty).

---

### State Space

Each MDP state is a 5-tuple: `(row, col, battery, rescue_mask, charge_reward_mask)`

| Component | Range | Description |
|-----------|-------|-------------|
| row | 0–4 | Drone row |
| col | 0–4 | Drone column |
| battery | 0–15 | Remaining battery units |
| rescue_mask | 0–3 (2 bits) | Bit i=1 if rescue target i is still active |
| charge_reward_mask | 0–1 (1 bit) | Bit 0=1 if charging station first-visit bonus not yet paid |

**Theoretical state space:** 5 × 5 × 16 × 4 × 2 = **3,200 states**
**Reachable states (BFS from start):** **1,339 states** (blocked cells and unreachable battery levels excluded)

---

### Transition Dynamics

**Deterministic (all cells except wind zones):**
- Movement: updates (row, col) by action delta; battery − 1
- Bounce: if target is out-of-bounds or blocked → stay put; battery − 1
- Charging station entry: battery → 15 (full); +5 reward on first visit
- Hover on charger: battery + 2 (capped at 15); no movement cost
- Hover elsewhere: battery − 1, no position change
- Danger zone entry: −10 reward; episode continues
- Rescue collection: +20 reward; rescue bit cleared in mask
- Battery = 0: −20 penalty; episode terminates

**Stochastic (wind zones, directional actions only):**

When the drone is on a wind cell (W) and attempts a directional action:

| Direction | Probability |
|-----------|------------|
| Intended direction | 1 − 0.20 + 0.20/4 = **0.85** |
| Each other direction | 0.20/4 = **0.05** each |

---

### Reward Structure

| Event | Reward |
|-------|--------|
| Rescue target reached | +20 |
| Enter danger zone | −10 |
| Battery exhausted | −20 (terminal) |
| Reach charging station (first visit) | +5 |
| Regular movement | −1 |
| Hover on charger | 0 (net: +2 battery) |

---

### Dynamic Programming Solution — Value Iteration

**Algorithm:** Bellman optimality update: `V(s) ← max_a Σ P(s'|s,a) [R + γ V(s')]`
**Parameters:** γ = 0.95, θ = 10⁻³, max sweeps = 500

| Metric | Value |
|--------|-------|
| Reachable states | 1,339 |
| Convergence iterations | **11 sweeps** |
| Wall-clock runtime | **0.062 s** |
| Final delta (max Bellman error) | 6.18 × 10⁻⁵ |

**Policy rollout (one episode):**
- Actions: RIGHT → DOWN → RIGHT → RIGHT → UP → DOWN → DOWN → DOWN
- Steps taken: 8
- Total reward: **37.00**
  - Charging station entry at (1,1): +5
  - Rescue at (0,3): +20
  - Rescue at (3,3): +20
  - 8 moves × −1: −8
  - Total: 37.00 ✓

---

### Policy Visualisation (Outcome 3)

The optimal policy (full battery, all rescues active) is visualised as:
- **Arrow grid** (`dp_policy_grid.png`): shows movement direction at each cell
- **Trajectory plot** (`dp_rescue_trajectory.png`): step-numbered path through the grid

The drone's optimal behaviour:
1. Moves through (0,1) → (1,1) to collect the charging station bonus and refill battery
2. Navigates to rescue target at (0,3): +20 reward
3. Routes to rescue target at (3,3): +20 reward
4. Episode terminates (rescue_mask = 0)

The policy avoids danger zones D at (1,4), (4,1), (4,4) and blocked cells X at (0,2), (4,0). Wind zones at (1,2) and (2,4) influence routing — the agent prefers paths that transit wind zones only when necessary.

---

### State-Value Heatmap (Outcome 4)

**Slice:** full battery (15), all rescue targets active, charge bonus available — varying drone position.

`dp_value_heatmap.png` shows:
- **High V\* values** near rescue targets (0,3) and (3,3) — reachable high reward
- **Moderate V\*** near charging station (1,1) — useful for battery management
- **Low V\*** adjacent to danger zones (1,4), (4,1), (4,4) — risk of −10 penalty
- **Excluded** (shown as X): blocked cells (0,2) and (4,0)

The start position (0,0) has a moderate-to-high V\* because the optimal path reaches both rescues efficiently without depleting battery.

---

### DP Scalability Discussion (Outcome 5)

**Current state space (Group 93):**
`5 × 5 × 16 × 4 × 2 = 3,200 theoretical states` → 1,339 reachable, solved in 0.06 s.

**How state space grows — Curse of Dimensionality:**

| Scenario | Theoretical States | Feasibility |
|----------|-------------------|-------------|
| Current (5×5, 2 rescues, battery 15) | 3,200 | ✅ < 1 s |
| 10×10 grid, 2 rescues, battery 15 | ~12,800 | ✅ Fast |
| 10×10 grid, 5 rescues, battery 15 | ~409,600 | ⚠️ Slow (minutes) |
| 10×10 grid, 10 rescues, battery 15 | ~13M | ❌ Impractical |
| + Dynamic weather (10 conditions) | ×10 above | ❌ Infeasible |

**Why DP becomes difficult:**
1. **Exponential growth:** Each additional rescue target doubles the state space (bitmask). Ten targets → 2¹⁰ = 1,024 × base states.
2. **Memory:** 13M states × 8 bytes = ~100 MB per value function table; a single sweep requires iterating all states × all actions.
3. **Model requirement:** DP requires a complete, known transition model P(s'|s,a). Real disaster zones have unknown, non-stationary dynamics — accurate models do not exist.
4. **Convergence slowdown:** More states → more sweeps needed to propagate values across the state space, even if individual updates remain O(|A|).

**How Deep RL methods help:**
- **DQN / PPO / SAC** approximate V\*(s) or π\*(s) with a neural network — no explicit state enumeration needed.
- **Model-free:** the agent samples transitions from the environment; no known transition model required.
- **Generalisation:** neural networks interpolate across similar states — the agent does not need to visit every state explicitly.
- **Continuous spaces:** GPS coordinates, exact battery voltage, real-time sensor readings are handled naturally as neural network inputs.

**Relation to real-world autonomous drone systems:**
Real search-and-rescue drones face continuous position/velocity spaces, partial observability (sensor noise, occlusions), multi-agent coordination (drone fleets), and unknown, changing environments (wind gusts, new debris). These factors make tabular DP infeasible:
- Continuous spaces → unsuitable for tabular methods → Deep RL required
- Partial observability → POMDP formulation → Recurrent policies (LSTM/GRU-based RL)
- Multi-drone fleets → Multi-Agent RL (MARL)
- Non-stationary environments → Online / adaptive RL with continuous learning

**Conclusion:** Value Iteration provides exact, interpretable solutions for small fully-known MDPs and is essential for building intuition about RL fundamentals. For real-world autonomous drone rescue, Deep RL methods (DQN, PPO, SAC) are necessary because they scale to high-dimensional, partially-observable, continuous environments where enumerating every state is computationally impossible.

---

## Output Files

| File | Description |
|------|-------------|
| `outputs/task5_cumulative_reward_comparison.png` | MAB: Cumulative Reward vs. Patients for all 5 strategies |
| `outputs/task2_immediate_exploitation.csv` | MAB Task 2: per-patient log |
| `outputs/task3_epsilon-greedy_ε10pct.csv` | MAB Task 3: ε=10% per-patient log |
| `outputs/task3_epsilon-greedy_ε1pct.csv` | MAB Task 3: ε=1% per-patient log |
| `outputs/task3_epsilon-greedy_ε50pct.csv` | MAB Task 3: ε=50% per-patient log |
| `outputs/task4_ucb1.csv` | MAB Task 4: UCB1 per-patient log |
| `outputs/task5_comparison_summary.csv` | MAB Task 5: strategy comparison table |
| `outputs/dp_policy_grid.png` | DP Outcome 3: optimal policy arrows on grid |
| `outputs/dp_rescue_trajectory.png` | DP Outcome 3: drone rescue trajectory |
| `outputs/dp_value_heatmap.png` | DP Outcome 4: V*(s) heatmap (position slice) |

---

## Virtual Lab Execution Note

As per assignment requirements, both notebooks must be **executed inside the virtual lab** to capture the official execution timestamp and VM identifier in the output. The submission PDFs must include:
- Execution timestamp (printed at the top of each task section via `print_execution_banner()`)
- VM / host identifier (hostname captured via `socket.gethostname()`)
- All cell outputs with each iteration result

The notebooks print this banner automatically at the start of every task section.
