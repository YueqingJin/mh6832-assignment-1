import numpy as np
import matplotlib.pyplot as plt
from market_env import (
    GRID, N_STATES, X0, X0_IDX, GAMMA, PORTFOLIO_NAMES,
    build_exact_mdp, evaluate_deterministic_policy
)
from task1 import value_iteration, ETA as VI_ETA

TIE_TOL = 1e-12


def policy_iteration(R, P, feasible_actions):
    pi = np.zeros(N_STATES, dtype=int)  # Initial feasible deterministic policy: P0 everywhere
    policy_history = [pi.copy()]
    v_x0_history = []

    while True:
        v_pi = evaluate_deterministic_policy(pi, R, P)
        v_x0_history.append(v_pi[X0_IDX])

        pi_new = pi.copy()
        stable = True
        for s in range(N_STATES):
            current_a = pi[s]
            current_q = R[s, current_a] + GAMMA * float(np.dot(P[s, current_a], v_pi))
            best_a = current_a
            best_q = current_q

            for a in feasible_actions[s]:
                q_val = R[s, a] + GAMMA * float(np.dot(P[s, a], v_pi))
                if q_val > best_q + TIE_TOL:
                    best_q = q_val
                    best_a = a

            if best_a != current_a:
                pi_new[s] = best_a
                stable = False

        if stable:
            break
        pi = pi_new
        policy_history.append(pi.copy())

    return v_pi, pi, v_x0_history, policy_history


def main():
    R, P, feasible_actions = build_exact_mdp()
    v_pi, pi_star, v_x0_history, policy_history = policy_iteration(R, P, feasible_actions)
    v_vi, pi_vi, _, _ = value_iteration(R, P, feasible_actions, VI_ETA)

    print("=== Task 2: Policy Iteration Results ===")
    print(f"Policy rounds (including initial): {len(v_x0_history)}")
    for j, val in enumerate(v_x0_history):
        print(f"  Round j={j}: v_pi(x0={X0:.0f}) = {val:.8f}, pi_j(x0) = {PORTFOLIO_NAMES[policy_history[j][X0_IDX]]}")

    max_diff = float(np.max(np.abs(v_pi - v_vi)))
    print(f"\nMax |v_PI - v_VI| across all states: {max_diff:.2e}")
    diff_states = [GRID[s] for s in range(N_STATES) if pi_star[s] != pi_vi[s]]
    print(f"States with differing choices (ties): {diff_states if diff_states else 'None'}")

    selected_wealths = [20.0, 25.0, 35.0, 40.0, 45.0]
    first_imp_idx = 1 if len(policy_history) > 1 else 0
    print("\n=== Table 1: Portfolio Choices at Selected Wealth Levels ===")
    print(f"{'Wealth':>8s} | {'Initial (j=0)':14s} | {'After 1st Imp.':14s} | {'Final':14s}")
    print("-" * 60)
    for w in selected_wealths:
        s = int(np.where(GRID == w)[0][0])
        print(f"{w:8.1f} | {PORTFOLIO_NAMES[policy_history[0][s]]:14s} | "
              f"{PORTFOLIO_NAMES[policy_history[first_imp_idx][s]]:14s} | "
              f"{PORTFOLIO_NAMES[policy_history[-1][s]]:14s}")

    plt.figure(figsize=(6.5, 3.6))
    plt.plot(range(len(v_x0_history)), v_x0_history, marker="o", color="#174778", linewidth=2.0)
    plt.xticks(range(len(v_x0_history)))
    plt.xlabel("Policy round $j$")
    plt.ylabel("$v_{\\pi_j}(x_0)$")
    plt.title(f"Policy Iteration Convergence at $x_0 = {X0:.0f}$")
    plt.tight_layout()
    plt.savefig("policy_iteration.pdf")
    print("\nSaved figure to policy_iteration.pdf")


if __name__ == "__main__":
    main()