# DRL Assignment 1 — Submission Report
**BITS Pilani WILP | Deep Reinforcement Learning**
**Group:** 93 | **Files:** Team_93_MAB_CarePath.ipynb · Team_93_DP_SkyRelief.ipynb

---

## Part 1: Multi-Armed Bandit — CarePath Treatment Bandit

### Dataset Setup (Group 93)

| Parameter | Formula | Value |
|-----------|---------|-------|
| Group number G | — | 93 |
| Medicines K | (G mod 3) + 5 | **5** |
| RNG seeds | random.seed(G), np.random.seed(G) | 93 |
| Total patients | — | 1000 |

**Hidden success probabilities (unknown to the agent):**

| Medicine | P_i formula | Value | |
|----------|------------|-------|-|
| 0 | 0.4 + ((93+0) mod 6) × 0.07 | 0.61 | |
| 1 | 0.4 + ((93+1) mod 6) × 0.07 | 0.68 | |
| 2 | 0.4 + ((93+2) mod 6) × 0.07 | **0.75** | TRUE BEST |
| 3 | 0.4 + ((93+3) mod 6) × 0.07 | 0.40 | |
| 4 | 0.4 + ((93+4) mod 6) × 0.07 | 0.47 | |

**First 10 patients (severity cycles 1→5 deterministically):**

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

Utility formula: `utility_score = clinical_outcome × (1 − severity/10)`
So a critical patient (severity=5) who recovers gives 0.5 reward; a mild patient (severity=1) gives 0.9.

---

### Task 2: Immediate Exploitation

**Policy:** Round-robin across all 5 arms for the first 50 patients (10 per arm),
then permanently exploit the arm with the highest empirical recovery rate.

| Metric | Value |
|--------|-------|
| Final cumulative reward | **518.60** |
| Arm locked onto | Medicine 2 (correct — true best arm) |
| Selections | [10, 10, 960, 10, 10] |
| Estimated success rates | [0.40, 0.70, 0.754, 0.20, 0.40] |
| Convergence patient | 37 |

---

### Task 3: Epsilon-Greedy

**Policy:** Explore randomly with probability ε; otherwise exploit best known arm.

| ε | Final Reward | Selections | Converged |
|---|-------------|-----------|----------|
| 1% | 461.10 | [1, 960, 3, 4, 32] | **Never** — locked on wrong arm (Medicine 1) |
| 10% | 497.40 | [32, 170, 750, 22, 26] | Patient 72 |
| 50% | 470.30 | [98, 91, 613, 97, 101] | Patient 143 |

ε=1% is a clear cautionary example — it committed to Medicine 1 after barely
exploring and never had a chance to discover that Medicine 2 is better.

---

### Task 4: UCB1

**Policy:** `UCB_i = P̂_i + √(2 ln(t) / N_i)` — arms explored less get a
bigger confidence bonus that shrinks as evidence accumulates.

| Metric | Value |
|--------|-------|
| Final cumulative reward | **478.00** |
| Selections | [128, 251, 517, 37, 67] |
| Estimated success rates | [0.586, 0.681, 0.754, 0.297, 0.463] |
| Convergence patient | 668 |

---

### Task 5: Comparison and Analysis

**Full results table:**

| Strategy | Final Reward | Converged At | Found best arm? |
|----------|-------------|-------------|----------------|
| Immediate Exploitation | **518.60** | Patient 37 | Yes (Medicine 2) |
| Epsilon-Greedy (ε=10%) | 497.40 | Patient 72 | Yes |
| UCB1 | 478.00 | Patient 668 | Yes |
| Epsilon-Greedy (ε=50%) | 470.30 | Patient 143 | Yes |
| Epsilon-Greedy (ε=1%) | 461.10 | Never | No — stuck on Medicine 1 |

**Q1 — Highest cumulative reward?**
Immediate Exploitation won with 518.6. It locked onto Medicine 2 after a lucky
warmup and exploited it for ~950 patients. This is seed-dependent — a different
random start could have sent it to the wrong arm with no recovery.

**Q2 — Fastest convergence?**
Immediate Exploitation at patient 37. Among strategies that keep running, ε=10%
was next at patient 72. ε=1% never converged — it demonstrates the danger of
near-zero exploration very clearly.

**Q3 — Most stable?**
UCB1 and the post-warmup phase of Immediate Exploitation both have smooth curves.
ε=50% is the most erratic since half the patients go to random arms throughout.

**Q4 — Recommended for real-world hospital use?**
UCB1. Immediate Exploitation's win was lucky — a different seed could permanently
commit to a bad medicine. UCB1 needs no hyperparameter tuning, its exploration
shrinks automatically as data comes in, and it has proven regret bounds. Most
patients still get the best-known treatment while a shrinking fraction help refine
the recommendation.

**Summary (in our own words):**
Immediate Exploitation scored highest (518.6) because the warmup phase happened to
point at the right arm, then it just kept using it. The ε=1% result was a useful
warning — it locked onto the wrong arm and never recovered, coming in last at 461.1.
ε=10% gave a reasonable balance (497.4, converged patient 72), ε=50% over-explored
(470.3). UCB1 took the longest to settle (patient 668) but had the most principled
behaviour (478.0). For a real hospital, we'd pick UCB1 — no tuning needed, consistent
performance, and mathematically sound.

---

## Part 2: Dynamic Programming — SkyRelief Drone Rescue

### Environment (Group 93, last digit = 3)

| Parameter | Rule | Value |
|-----------|------|-------|
| Grid | last digit 0–4 → 5×5 | **5 × 5** |
| Max battery | last digit odd → 15 | **15 units** |
| Step limit | 5×5 | **50 steps** |
| Wind probability | last digit 0–4 → 20% | **20%** |
| Rescue targets | 5×5 config | **2** |
| Charging stations | 5×5 config | **1** |
| Danger zones | 5×5 config | **3** |
| Blocked cells | 5×5 config | **2** |
| Wind zones | same count as blocked | **2** |

**Generated grid (seed = 93 × 97 + 13 = 9034):**

```
S F X R F
F C W F D
F F F F W
F F F R F
X D F F D
```

| Type | Positions |
|------|----------|
| R (Rescue) | (0,3), (3,3) |
| C (Charging) | (1,1) |
| D (Danger) | (1,4), (4,1), (4,4) |
| W (Wind) | (1,2), (2,4) |
| X (Blocked) | (0,2), (4,0) |

---

### State Representation

Each state is a 5-tuple: `(row, col, battery, rescue_mask, charge_reward_mask)`

| Component | Range | Tracks |
|-----------|-------|--------|
| row, col | 0–4 | Drone position |
| battery | 0–15 | Battery remaining |
| rescue_mask | 0–3 | Bit i=1 if rescue target i still active |
| charge_reward_mask | 0–1 | Whether first-visit +5 bonus is still available |

Theoretical states: 5×5×16×4×2 = **3,200**
Reachable after BFS: **1,339** (~42% of theoretical max)

---

### Transition Rules

| Situation | What happens |
|-----------|-------------|
| Normal move | battery −1, position updates |
| Bounce off wall/blocked | battery −1, position unchanged |
| Enter charging station | battery → 15; +5 bonus on first visit |
| Hover on charger | battery +2 (capped); no movement cost |
| Hover elsewhere | battery −1, no movement |
| Enter danger zone | −10 reward; episode continues |
| Reach rescue target | +20 reward; bit cleared in rescue_mask |
| Battery hits 0 | −20 penalty; episode ends |

**Wind zones (p = 0.20):** intended direction with probability 0.85;
each of the other three directions with probability 0.05 each.

---

### Value Iteration Results

Parameters: γ=0.95, θ=10⁻³, max sweeps=500

| Metric | Value |
|--------|-------|
| Reachable states | 1,339 |
| Sweeps to convergence | **11** |
| Runtime | **0.062 s** |
| Final delta | 6.18 × 10⁻⁵ |

**Policy rollout (one episode):**
Actions: RIGHT → DOWN → RIGHT → RIGHT → UP → DOWN → DOWN → DOWN (8 steps)

Reward breakdown:
- 8 moves × −1 = −8
- Charging station (1,1) first visit = +5
- Rescue at (0,3) = +20
- Rescue at (3,3) = +20
- **Total = 37.0** ✓

---

### Policy and Value Visualisations

`dp_policy_grid.png` — Arrows at every non-blocked cell show the optimal move
(full battery, all rescues active). The drone routes through the charging station
before heading to the rescues, avoiding all three danger zones.

`dp_rescue_trajectory.png` — The 8-step rollout path with step numbers at each cell.

`dp_value_heatmap.png` — V*(s) at every grid position (battery=15, all rescues active).
High values near (0,3) and (3,3) where rescue rewards are reachable; low values
near the danger zones at (1,4), (4,1), (4,4).

---

### DP Scalability — Curse of Dimensionality

Our 1,339-state problem solved in 0.06 s. Here's what happens as it grows:

| Scenario | State Space | Feasible? |
|----------|------------|----------|
| Current (5×5, 2 rescues, battery 15) | ~3,200 | Yes — under 1 s |
| 10×10 grid, 2 rescues | ~12,800 | Yes |
| 10×10 grid, 5 rescues | ~410,000 | Slow (minutes) |
| 10×10 grid, 10 rescues | ~13 million | No |
| + 10 dynamic weather states | ×10 | No way |

The rescue_mask bitmask is the main growth driver — each extra target doubles it.
Going from 2 targets to 10 multiplies the state space by 256 from that alone.

**Why DP stops working at scale:**
1. Memory — 13M states × 8 bytes = ~100 MB per value table; hundreds of sweeps make it worse
2. Compute — 13M states × 5 actions × 500 sweeps = billions of operations
3. No model for real environments — DP needs exact P(s'|s,a) for every transition;
   real disaster zones are unknown, dynamic, and noisy

**How Deep RL handles this:**
DQN/PPO/SAC approximate V*(s) with a neural network instead of a lookup table.
No state enumeration, no model needed — the agent learns from interaction.
Continuous inputs (GPS, battery voltage, sensor readings) go straight into the network.

**For real drones:** Continuous 3D position, partial sensor observability, fleet
coordination, changing environments — all of these make tabular DP completely
unusable. You'd need PPO or SAC for continuous spaces, LSTM layers for partial
observability, and multi-agent RL for drone fleets. Value Iteration was the right
tool for this assignment to build foundational intuition, but real-world rescue
operations require Deep RL.

---

## Output Files

| File | What it contains |
|------|-----------------|
| `outputs/task5_cumulative_reward_comparison.png` | All 5 MAB strategies on one reward plot |
| `outputs/task2_immediate_exploitation.csv` | Per-patient log for Task 2 |
| `outputs/task3_epsilon-greedy_ε10pct.csv` | Per-patient log for ε=10% |
| `outputs/task3_epsilon-greedy_ε1pct.csv` | Per-patient log for ε=1% |
| `outputs/task3_epsilon-greedy_ε50pct.csv` | Per-patient log for ε=50% |
| `outputs/task4_ucb1.csv` | Per-patient log for UCB1 |
| `outputs/task5_comparison_summary.csv` | Strategy comparison summary |
| `outputs/dp_policy_grid.png` | DP optimal policy grid with arrows |
| `outputs/dp_rescue_trajectory.png` | Drone trajectory for one rollout |
| `outputs/dp_value_heatmap.png` | V*(s) heatmap by position |

---

## Virtual Lab Note

Both notebooks print an execution banner at the start of each task section showing
the timestamp and VM hostname (via `socket.gethostname()`). For final submission,
run all cells inside the BITS virtual lab, verify those banners appear in the output,
then export as PDF.
