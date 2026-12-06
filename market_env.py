import bisect
import math
import numpy as np

# ==========================================
# Shared Market, Wealth Grid & Portfolio Menu
# ==========================================
L = 20.0
X0 = 35.0
H = 50.0
GRID_STEP = 5.0
GRID = np.arange(L, H, GRID_STEP)  # 6 states: 20, 25, 30, 35, 40, 45
GRID_LIST = GRID.tolist()
N_STATES = len(GRID)
X0_IDX = int(np.where(GRID == X0)[0][0])

ALPHA = 0.05   # Constant absolute risk aversion
GAMMA = 0.90   # Weekly discount factor

# d = 10 stocks with pairwise distinct up-probabilities p_i in (0, 1)
P_UP = np.array([0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.64])
R_UP = np.array([0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48])
R_DOWN = np.array([-0.24, -0.25, -0.26, -0.27, -0.28, -0.29, -0.30, -0.31, -0.32, -0.33])

# Finite portfolio menu D (dollar amounts invested in each of the 10 stocks)
PORTFOLIO_NAMES = ["P0 (Cons.)", "P1 (Mod-Low)", "P2 (Balanced)", "P3 (Growth)", "P4 (Aggr.)"]
PORTFOLIOS = np.array([
    [4, 4, 4, 4, 4, 0, 0, 0, 0, 0],   # P0: cost = 20 <= L
    [3, 3, 3, 3, 3, 3, 3, 4, 0, 0],   # P1: cost = 25
    [3, 3, 3, 3, 3, 3, 3, 3, 3, 3],   # P2: cost = 30
    [0, 0, 2, 2, 4, 5, 5, 5, 6, 6],   # P3: cost = 35
    [0, 0, 0, 0, 0, 6, 8, 8, 9, 9]    # P4: cost = 40
], dtype=float)
COSTS = PORTFOLIOS.sum(axis=1)
N_ACTIONS = len(PORTFOLIOS)

# Python lists for fast single-step Monte Carlo sampling
P_UP_LIST = P_UP.tolist()
R_UP_LIST = R_UP.tolist()
R_DOWN_LIST = R_DOWN.tolist()
PORTFOLIOS_LIST = PORTFOLIOS.tolist()


def print_market_diagnostics():
    """Print mean-variance trade-off for portfolios feasible at x0."""
    e_z = P_UP * R_UP + (1.0 - P_UP) * R_DOWN
    var_z = P_UP * (1.0 - P_UP) * (R_UP - R_DOWN) ** 2
    print(f"=== Portfolio Diagnostics (at x0 = {X0:.0f}) ===")
    for i, name in enumerate(PORTFOLIO_NAMES):
        mean_ret = float(PORTFOLIOS[i] @ e_z)
        var_ret = float((PORTFOLIOS[i] ** 2) @ var_z)
        max_gain = float(PORTFOLIOS[i] @ R_UP)
        feasible = "Yes" if COSTS[i] <= X0 else "No"
        print(f"{name:14s} | Cost={COSTS[i]:4.1f} | Feasible@x0={feasible:3s} | "
              f"E[a.Z]={mean_ret:6.3f} | Var(a.Z)={var_ret:7.3f} | MaxGain={max_gain:5.2f}")
    print()


def build_exact_mdp():
    """Enumerate all 2^10 = 1024 market outcomes for exact rewards and transitions."""
    d = len(P_UP)
    bits = ((np.arange(1 << d)[:, None] >> np.arange(d)) & 1)
    probs = np.prod(np.where(bits == 1, P_UP, 1.0 - P_UP), axis=1)
    Z = np.where(bits == 1, R_UP, R_DOWN)

    R = np.full((N_STATES, N_ACTIONS), -np.inf)
    P = np.zeros((N_STATES, N_ACTIONS, N_STATES))
    feasible_actions = []

    for s, x in enumerate(GRID):
        feas = [a for a in range(N_ACTIONS) if COSTS[a] <= x]
        feasible_actions.append(feas)
        for a in feas:
            y = x + Z @ PORTFOLIOS[a]
            R[s, a] = float(np.dot(probs, 1.0 - np.exp(-ALPHA * y)))
            cont_mask = (y >= L) & (y < H)
            if np.any(cont_mask):
                next_idx = np.searchsorted(GRID, y[cont_mask], side="right") - 1
                np.add.at(P[s, a], next_idx, probs[cont_mask])

    return R, P, feasible_actions


def evaluate_deterministic_policy(policy, R, P):
    """Exact policy evaluation for a deterministic policy by solving (I - gamma P_pi) v = r_pi."""
    r_pi = np.array([R[s, policy[s]] for s in range(N_STATES)])
    P_pi = np.array([P[s, policy[s]] for s in range(N_STATES)])
    return np.linalg.solve(np.eye(N_STATES) - GAMMA * P_pi, r_pi)


def evaluate_stochastic_policy(pi_probs, R, P):
    """Exact policy evaluation for a stochastic policy matrix pi_probs[s, a]."""
    r_pi = np.zeros(N_STATES)
    P_pi = np.zeros((N_STATES, N_STATES))
    for s in range(N_STATES):
        for a in range(N_ACTIONS):
            w = pi_probs[s, a]
            if w > 0.0:
                r_pi[s] += w * R[s, a]
                P_pi[s] += w * P[s, a]
    return np.linalg.solve(np.eye(N_STATES) - GAMMA * P_pi, r_pi)


def step_env(s_idx, a_idx, rng):
    """Sample one week of stock returns and return (reward, next_s_idx_or_None, exit_type)."""
    x = GRID_LIST[s_idx]
    weights = PORTFOLIOS_LIST[a_idx]
    pnl = 0.0
    for i in range(10):
        w = weights[i]
        if w > 0.0:
            z_i = R_UP_LIST[i] if rng.random() < P_UP_LIST[i] else R_DOWN_LIST[i]
            pnl += w * z_i
    y = x + pnl
    reward = 1.0 - math.exp(-ALPHA * y)
    if y < L:
        return reward, None, "Low"
    elif y >= H:
        return reward, None, "High"
    else:
        next_s = bisect.bisect_right(GRID_LIST, y) - 1
        return reward, next_s, None